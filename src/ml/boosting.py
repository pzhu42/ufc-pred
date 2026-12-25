import argparse
import logging
import sys
from collections import defaultdict
from collections.abc import Iterator
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from .baseline import (
    DEBUT_DIFF,
    ELO_COLUMNS,
    FEATURES_PATH,
    N_BOOTSTRAP,
    SEED,
    Model,
    bootstrap_log_loss_diff,
    calibration_table,
    design,
    diff_columns,
    evaluate,
    fit_logistic,
    load_features,
    section,
    split,
    table,
    time_folds,
)

log = logging.getLogger(__name__)

EXCLUDED_DIFFS = ("diff_reach_cm",)
ZERO_FILL = ("diff_age", "diff_height_cm")
CONTEXT_COLUMNS = ("min_ufc_fights", "scheduled_rounds", "title_fight")
CATEGORICAL_COLUMNS = ("gender", "weight_class")
GRID = {
    "learning_rate": (0.03, 0.1),
    "max_leaf_nodes": (7, 15),
    "min_samples_leaf": (50, 200),
    "l2_regularization": (0.0, 1.0),
}
MAX_ITER_GRID = (50, 100, 200, 400)
PERMUTATION_REPEATS = 5
TOP_IMPORTANCES = 15
TOP_GRID_ROWS = 10


def boosting_diffs(features: pd.DataFrame) -> list[str]:
    return [c for c in diff_columns(features) if c not in EXCLUDED_DIFFS]


def categories(train: pd.DataFrame) -> dict[str, list[str]]:
    """Category levels from the training set only. Unseen levels become missing."""
    return {c: sorted(train[c].dropna().unique()) for c in CATEGORICAL_COLUMNS}


def boosting_design(features: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    """Boosting inputs: side differences, which mirror by negation, plus context that is the same from both sides.

    Null history differences stay null. Profile differences are filled with 0 so a missing profile isn't visible.
    """
    diffs = [c for c in boosting_diffs(features) if c != DEBUT_DIFF]
    X = features[diffs].astype(float)
    X[list(ZERO_FILL)] = X[list(ZERO_FILL)].fillna(0.0)
    X[DEBUT_DIFF] = features.a_ufc_debut.astype(int) - features.b_ufc_debut.astype(int)
    X["min_ufc_fights"] = np.minimum(features.a_ufc_fights, features.b_ufc_fights).astype(float)
    X["scheduled_rounds"] = features.scheduled_rounds.astype(float)
    X["title_fight"] = features.title_fight.astype(int)
    for column, values in levels.items():
        X[column] = pd.Categorical(features[column], categories=values)
    return X


def mirror(X: pd.DataFrame) -> pd.DataFrame:
    """The same fights seen from the other side: differences negated, context unchanged."""
    mirrored = X.copy()
    diffs = [c for c in X.columns if c.startswith("diff_")]
    mirrored[diffs] = -X[diffs]
    return mirrored


def doubled(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Each fight as is, then mirrored with the label flipped. Row i's mirror is row i + len(X)."""
    return pd.concat([X, mirror(X)], ignore_index=True), np.concatenate([y, 1 - y])


def paired_folds(folds: list[tuple[np.ndarray, np.ndarray]], n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Map fold indices onto doubled data so each fight and its mirror always land on the same side."""
    return [(np.concatenate([fit, fit + n]), np.concatenate([held, held + n])) for fit, held in folds]


def classifier(params: dict, max_iter: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        **params, max_iter=max_iter, early_stopping=False, categorical_features="from_dtype", random_state=SEED
    )


def symmetric_proba(model: HistGradientBoostingClassifier, X: pd.DataFrame) -> np.ndarray:
    """Average of p(x) and 1 - p(mirrored x), so swapping sides gives exactly 1 - p."""
    return (model.predict_proba(X)[:, 1] + 1 - model.predict_proba(mirror(X))[:, 1]) / 2


def staged_symmetric_proba(model: HistGradientBoostingClassifier, X: pd.DataFrame) -> Iterator[tuple[int, np.ndarray]]:
    stages = zip(model.staged_predict_proba(X), model.staged_predict_proba(mirror(X)))
    for i, (p, p_mirror) in enumerate(stages, 1):
        if i in MAX_ITER_GRID:
            yield i, (p[:, 1] + 1 - p_mirror[:, 1]) / 2


def tune(train: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    """Mean log loss for every grid point over time-ordered folds within train, best first.

    max_iter is scored from staged predictions of one fit per fold, which matches refitting with fewer iterations.
    """
    X, y = doubled(boosting_design(train, levels), train.a_win.to_numpy())
    folds = paired_folds(time_folds(train.event_date), len(train))
    rows = []
    for values in product(*GRID.values()):
        params = dict(zip(GRID, values))
        losses = defaultdict(list)
        for fit_idx, held_idx in folds:
            model = classifier(params, max(MAX_ITER_GRID)).fit(X.iloc[fit_idx], y[fit_idx])
            for n_iter, p in staged_symmetric_proba(model, X.iloc[held_idx]):
                losses[n_iter].append(log_loss(y[held_idx], p, labels=[0, 1]))
        rows += [{**params, "max_iter": n, "cv_log_loss": float(np.mean(v))} for n, v in losses.items()]
    return pd.DataFrame(rows).sort_values(["cv_log_loss", *GRID, "max_iter"], kind="stable").reset_index(drop=True)


class SymmetricBoosting:
    """Gradient boosting trained on every fight and its mirror, predicting symmetrically."""

    def __init__(self, params: dict, max_iter: int, levels: dict[str, list[str]]):
        self.levels = levels
        self.model = classifier(params, max_iter)

    def fit(self, train: pd.DataFrame) -> "SymmetricBoosting":
        self.model.fit(*doubled(boosting_design(train, self.levels), train.a_win.to_numpy()))
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return symmetric_proba(self.model, boosting_design(features, self.levels))


def fit_boosting(train: pd.DataFrame) -> tuple[SymmetricBoosting, pd.DataFrame]:
    levels = categories(train)
    grid = tune(train, levels)
    best = grid.iloc[0]
    params = {k: type(values[0])(best[k]) for k, values in GRID.items()}
    return SymmetricBoosting(params, int(best.max_iter), levels).fit(train), grid


def permutation_importance(
    model: SymmetricBoosting, frame: pd.DataFrame, repeats: int = PERMUTATION_REPEATS, seed: int = SEED
) -> pd.DataFrame:
    """Mean and SD of the increase in validation log loss when one input is shuffled across fights."""
    X, y = boosting_design(frame, model.levels), frame.a_win.to_numpy()
    base = log_loss(y, symmetric_proba(model.model, X), labels=[0, 1])
    rng = np.random.default_rng(seed)
    rows = []
    for column in X.columns:
        increases = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[column] = X[column].to_numpy()[rng.permutation(len(X))]
            if isinstance(X[column].dtype, pd.CategoricalDtype):
                shuffled[column] = pd.Categorical(shuffled[column], categories=X[column].cat.categories)
            increases.append(log_loss(y, symmetric_proba(model.model, shuffled), labels=[0, 1]) - base)
        rows.append({"feature": column, "log_loss_increase": np.mean(increases), "sd": np.std(increases)})
    return pd.DataFrame(rows).set_index("feature").sort_values("log_loss_increase", ascending=False)


def run(features: pd.DataFrame) -> str:
    """Fit on train, report on validation. The 2024+ test set is never scored."""
    splits = split(features)
    train, valid = splits["train"], splits["valid"]
    report = section(
        "Splits",
        "\n".join(
            f"{name:5s} {len(frame):5d} fights  {frame.event_date.min()} to {frame.event_date.max()}"
            for name, frame in (("train", train), ("valid", valid))
        ),
    )

    boosting, grid = fit_boosting(train)
    X_columns = list(boosting_design(train.head(1), boosting.levels).columns)
    report += section("Boosting inputs", ", ".join(X_columns))
    report += section(
        f"Boosting grid, top {TOP_GRID_ROWS} by time-ordered CV log loss within train ({len(grid)} points)",
        table(grid.head(TOP_GRID_ROWS)),
    )

    all_diffs = diff_columns(features)
    no_reach = [c for c in all_diffs if c not in EXCLUDED_DIFFS]
    elo_lr, _, _ = fit_logistic(train, ELO_COLUMNS)
    full_lr, _, _ = fit_logistic(train, all_diffs)
    full_lr_no_reach, _, _ = fit_logistic(train, no_reach)
    full = lambda f: full_lr.predict_proba(design(f, all_diffs))[:, 1]  # noqa: E731
    models: dict[str, Model] = {
        "elo_lr": lambda f: elo_lr.predict_proba(design(f, ELO_COLUMNS))[:, 1],
        "full_lr": full,
        "full_lr_no_reach": lambda f: full_lr_no_reach.predict_proba(design(f, no_reach))[:, 1],
        "boosting": boosting.predict,
        "average": lambda f: (full(f) + boosting.predict(f)) / 2,
    }
    body, predictions = evaluate(valid, models, "Validation")
    report += body

    lines = []
    for name in ("boosting", "average"):
        diff, low, high = bootstrap_log_loss_diff(valid, predictions[name], predictions["full_lr"])
        lines.append(f"{name:8s} {diff:+.4f}  [{low:+.4f}, {high:+.4f}]")
    report += section(
        f"Validation log loss minus full_lr (95% bootstrap over events, {N_BOOTSTRAP} resamples, seed {SEED})",
        "\n".join(lines),
    )
    for name in ("boosting", "average"):
        report += section(
            f"Validation calibration: {name}", table(calibration_table(valid.a_win.to_numpy(), predictions[name]))
        )

    importance = permutation_importance(boosting, valid)
    report += section(
        f"Boosting permutation importance on validation, top {TOP_IMPORTANCES} ({PERMUTATION_REPEATS} shuffles each)",
        table(importance.head(TOP_IMPORTANCES))
        + "\nCorrelated inputs share credit, so a low score doesn't mean a feature is useless.",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.ml.boosting", description="Fit and evaluate gradient boosting")
    parser.add_argument("--features", type=Path, default=FEATURES_PATH, help="feature table CSV")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    features = load_features(args.features)
    log.info("Loaded %d fights from %s", len(features), args.features)
    print(run(features))
    return 0


if __name__ == "__main__":
    sys.exit(main())
