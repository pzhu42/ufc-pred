import argparse
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import OUTPUT_PATH as FEATURES_PATH

log = logging.getLogger(__name__)

TRAIN_END = "2021-12-31"
VALID_START, VALID_END = "2022-01-01", "2023-12-31"
TEST_START = "2024-01-01"
C_GRID = (0.001, 0.01, 0.1, 1, 10)
N_FOLDS = 5
N_BOOTSTRAP = 2000
SEED = 0
CALIBRATION_BINS = 10
PROFILE_COLUMNS = ("reach_cm", "age", "stance", "height_cm")
ELO_COLUMNS = ["diff_ufc_elo"]
DEBUT_DIFF = "diff_ufc_debut"
_RATES = ("sig_str_landed_pm", "sig_str_absorbed_pm", "sig_str_acc", "sig_str_def", "td_landed_p15", "td_acc", "td_def",
          "sub_att_p15", "kd_p15", "ctrl_share")
FULL_DIFFS = (
    *(f"diff_ufc_{c}" for c in ("fights", "wins", "losses", "draws", "no_contests", "win_rate", "win_streak",
                                "finish_rate", "days_since_last_fight")),
    *(f"diff_ufc_{r}" for r in _RATES),
    *(f"diff_ufc_{r}_l3" for r in _RATES),
    "diff_ufc_elo", "diff_age", "diff_height_cm", "diff_reach_cm",
)
EXPERIENCE_GROUPS = ("debutant", "1-2 fights", "3+ fights")

Model = Callable[[pd.DataFrame], np.ndarray]


def load_features(path: Path) -> pd.DataFrame:
    ids = {c: "string" for c in ("fight_id", "event_id", "a_fighter_id", "b_fighter_id")}
    return pd.read_csv(path, dtype=ids, keep_default_na=False, na_values=[""])


def split(features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split by event date into train (to 2021), validation (2022-23) and test (2024 on)."""
    dates = features.event_date
    return {
        "train": features[dates <= TRAIN_END],
        "valid": features[(dates >= VALID_START) & (dates <= VALID_END)],
        "test": features[dates >= TEST_START],
    }


def time_folds(dates: pd.Series, n_folds: int = N_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds over whole dates: fold k trains on date blocks 0..k and validates on block k+1.

    Returns positional indices. Fights on the same date always land in the same block.
    """
    blocks = np.array_split(np.sort(dates.unique()), n_folds + 1)
    position = dates.to_numpy()
    folds = []
    for k in range(n_folds):
        train_until = blocks[k][-1]
        valid_dates = blocks[k + 1]
        folds.append(
            (np.flatnonzero(position <= train_until), np.flatnonzero(np.isin(position, valid_dates)))
        )
    return folds


def design(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Model inputs with nulls filled as 0, meaning no known advantage either way."""
    X = features.reindex(columns=[c for c in columns if c != DEBUT_DIFF])
    if DEBUT_DIFF in columns:
        X[DEBUT_DIFF] = features.a_ufc_debut.astype(int) - features.b_ufc_debut.astype(int)
    return X[columns].astype(float).fillna(0.0)


def diff_columns(features: pd.DataFrame) -> list[str]:
    """The fixed full_lr inputs, so newly added features never enter the existing models silently."""
    return [c for c in FULL_DIFFS if c in features.columns] + [DEBUT_DIFF]


def logistic(C: float) -> Pipeline:
    """Scaled by the training standard deviation without centring, and no intercept, so swapping sides gives 1 - p."""
    regression = LogisticRegression(alpha=1 / C, fit_intercept=False, max_iter=5000)
    return make_pipeline(StandardScaler(with_mean=False), regression)


def choose_c(train: pd.DataFrame, columns: list[str]) -> tuple[float, pd.Series]:
    """Pick C by mean log loss over time-ordered folds within the training set."""
    X, y = design(train, columns), train.a_win.to_numpy()
    losses = {}
    for C in C_GRID:
        fold_losses = []
        for fit_idx, eval_idx in time_folds(train.event_date):
            model = logistic(C).fit(X.iloc[fit_idx], y[fit_idx])
            fold_losses.append(log_loss(y[eval_idx], model.predict_proba(X.iloc[eval_idx])[:, 1], labels=[0, 1]))
        losses[C] = float(np.mean(fold_losses))
    scores = pd.Series(losses, name="cv_log_loss")
    return float(scores.idxmin()), scores


def fit_logistic(train: pd.DataFrame, columns: list[str]) -> tuple[Pipeline, float, pd.Series]:
    C, scores = choose_c(train, columns)
    return logistic(C).fit(design(train, columns), train.a_win), C, scores


def elo_probability(features: pd.DataFrame) -> np.ndarray:
    return 1 / (1 + 10 ** (-features.diff_ufc_elo.fillna(0).to_numpy() / 400))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Log loss, Brier score and accuracy, where a prediction of exactly 0.5 counts as half correct."""
    correct = np.where(p == 0.5, 0.5, (p > 0.5) == (y == 1))
    return {
        "fights": len(y),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "accuracy": float(correct.mean()),
    }


def metrics_table(frame: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    y = frame.a_win.to_numpy()
    table = pd.DataFrame({name: metrics(y, p) for name, p in predictions.items()}).T
    return table.astype({"fights": int})


def bootstrap_log_loss_diff(
    frame: pd.DataFrame, p_new: np.ndarray, p_old: np.ndarray, n: int = N_BOOTSTRAP, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean per-fight log loss of p_new minus p_old, with a 95% interval from resampling whole events."""
    y = frame.a_win.to_numpy()
    eps = 1e-15
    loss = lambda p: -(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1)))  # noqa: E731
    per_fight = pd.DataFrame({"event_id": frame.event_id.to_numpy(), "diff": loss(p_new) - loss(p_old)})
    events = per_fight.groupby("event_id", sort=True)["diff"].agg(["sum", "count"])
    sums, counts = events["sum"].to_numpy(), events["count"].to_numpy()
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(events), size=(n, len(events)))
    estimates = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = CALIBRATION_BINS) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = index == b
        rows.append({
            "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
            "fights": int(mask.sum()),
            "mean_pred": p[mask].mean() if mask.any() else np.nan,
            "win_rate": y[mask].mean() if mask.any() else np.nan,
        })
    return pd.DataFrame(rows).set_index("bin")


def experience_group(features: pd.DataFrame) -> pd.Series:
    fewest = np.minimum(features.a_ufc_fights, features.b_ufc_fights)
    return pd.Series(
        np.select([fewest == 0, fewest <= 2], EXPERIENCE_GROUPS[:2], EXPERIENCE_GROUPS[2]), index=features.index
    )


def missing_profile_check(features: pd.DataFrame) -> pd.DataFrame:
    """For fights where exactly one fighter lacks a profile value, how often that fighter wins."""
    rows = []
    for column in PROFILE_COLUMNS:
        a_missing, b_missing = features[f"a_{column}"].isna(), features[f"b_{column}"].isna()
        one = features[a_missing ^ b_missing]
        missing_won = np.where(a_missing[one.index], one.a_win == 1, one.a_win == 0)
        missing_debut = np.where(a_missing[one.index], one.a_ufc_debut, one.b_ufc_debut).astype(bool)
        for group, mask in (("all", np.ones(len(one), bool)), ("debutants", missing_debut)):
            rows.append({
                "column": column,
                "group": group,
                "fights": int(mask.sum()),
                "missing_fighter_win_rate": missing_won[mask].mean() if mask.any() else np.nan,
            })
    return pd.DataFrame(rows).set_index(["column", "group"])


def section(title: str, body: str) -> str:
    return f"\n== {title} ==\n{body}\n"


def table(frame: pd.DataFrame) -> str:
    return frame.to_string(float_format=lambda v: f"{v:.4f}")


def evaluate(frame: pd.DataFrame, models: dict[str, Model], label: str) -> tuple[str, dict[str, np.ndarray]]:
    predictions = {name: model(frame) for name, model in models.items()}
    report = section(f"{label} metrics", table(metrics_table(frame, predictions)))
    groups = experience_group(frame)
    for group in EXPERIENCE_GROUPS:
        mask = (groups == group).to_numpy()
        if mask.any():
            subset = {name: p[mask] for name, p in predictions.items()}
            report += section(f"{label} metrics: {group}", table(metrics_table(frame[mask], subset)))
    return report, predictions


def run(features: pd.DataFrame, final_test: bool = False) -> str:
    """Fit the baselines on train, report on validation, and only touch test when `final_test` is set."""
    splits = split(features)
    train, valid = splits["train"], splits["valid"]
    report = section(
        "Splits",
        "\n".join(
            f"{name:5s} {len(frame):5d} fights  {frame.event_date.min()} to {frame.event_date.max()}"
            for name, frame in splits.items()
            if name != "test" or final_test
        ),
    )
    report += section(
        "Missing-profile check (train + validation, exactly one fighter missing)",
        table(missing_profile_check(pd.concat([train, valid])))
        + "\nWell below 0.5 means a missing profile value predicts losing. Missingness is never used as a feature."
        + "\nFilling null differences with 0 is safe for the logistic regressions, which can't tell which side was"
        + "\nmissing. It isn't safe for tree models: a reach difference of exactly 0 combined with the debut"
        + "\ndifference can hint at which fighter was missing.",
    )

    all_columns = diff_columns(features)
    elo_lr, elo_c, elo_scores = fit_logistic(train, ELO_COLUMNS)
    full_lr, full_c, full_scores = fit_logistic(train, all_columns)
    report += section(
        "C chosen by time-ordered folds within train",
        table(pd.DataFrame({"elo_lr": elo_scores, "full_lr": full_scores}).rename_axis("C"))
        + f"\nelo_lr C={elo_c:g}, full_lr C={full_c:g}",
    )

    models: dict[str, Model] = {
        "constant": lambda f: np.full(len(f), 0.5),
        "elo_formula": elo_probability,
        "elo_lr": lambda f: elo_lr.predict_proba(design(f, ELO_COLUMNS))[:, 1],
        "full_lr": lambda f: full_lr.predict_proba(design(f, all_columns))[:, 1],
    }
    body, predictions = evaluate(valid, models, "Validation")
    report += body

    diff, low, high = bootstrap_log_loss_diff(valid, predictions["full_lr"], predictions["elo_lr"])
    report += section(
        "Validation log loss, full_lr minus elo_lr (95% bootstrap over events)",
        f"{diff:+.4f}  [{low:+.4f}, {high:+.4f}]  ({N_BOOTSTRAP} resamples, seed {SEED})",
    )
    report += section(
        "Validation calibration: full_lr", table(calibration_table(valid.a_win.to_numpy(), predictions["full_lr"]))
    )

    coefs = pd.Series(full_lr[-1].coef_[0], index=all_columns, name="coef")
    report += section(
        "full_lr coefficients (per training SD, sorted by size)",
        table(coefs.reindex(coefs.abs().sort_values(ascending=False).index).to_frame())
        + "\nMany features are strongly correlated, so individual coefficients are unreliable.",
    )

    if final_test:
        body, _ = evaluate(splits["test"], models, "Test")
        report += body
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.ml.baseline", description="Fit and evaluate baseline models")
    parser.add_argument("--features", type=Path, default=FEATURES_PATH, help="feature table CSV")
    parser.add_argument("--final-test", action="store_true", help="also score the held-out test set (2024 onwards)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    features = load_features(args.features)
    log.info("Loaded %d fights from %s", len(features), args.features)
    print(run(features, final_test=args.final_test))
    return 0


if __name__ == "__main__":
    sys.exit(main())
