import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..odds.load import (
    ALIASES_PATH,
    CLEANED_PATH,
    DOWNLOADED,
    SOURCE_DOI,
    SOURCE_FILE,
    SOURCE_NAME,
    SOURCE_PATH,
    SOURCE_URL,
    clean_odds,
    file_sha256,
    load_aliases,
    load_source,
    write_cleaned,
)
from ..odds.match import attach_odds
from ..scraper.load import OUTPUT_DIR as RAW_DIR
from . import model as v1
from .baseline import (
    ELO_COLUMNS,
    FEATURES_PATH,
    N_BOOTSTRAP,
    SEED,
    bootstrap_log_loss_diff,
    calibration_table,
    design,
    experience_group,
    fit_logistic,
    load_features,
    metrics,
    metrics_table,
    section,
    table,
)
from .final_test import by_year, final_split

log = logging.getLogger(__name__)

REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "odds_v1.txt"
EXPECTED_TEST_LOG_LOSS = 0.6386
MOVE_THRESHOLD = 0.15
RANGE_FLAG = 0.10
MARGIN_LOW, MARGIN_HIGH = 0.0, 0.15
STACK_FIT_YEAR = "2024"
EPS = 1e-15


def add_names(features: pd.DataFrame, fighters: pd.DataFrame) -> pd.DataFrame:
    names = fighters.set_index("fighter_id").name
    out = features.copy()
    out["a_name"] = out.a_fighter_id.map(names)
    out["b_name"] = out.b_fighter_id.map(names)
    if out.a_name.isna().any() or out.b_name.isna().any():
        raise ValueError("every fight needs both fighter names")
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _fit_stack(frame: pd.DataFrame, columns: list[str]) -> LogisticRegression:
    X = np.column_stack([_logit(frame[c].to_numpy(dtype=float)) for c in columns])
    model = LogisticRegression(alpha=0.0, fit_intercept=False, max_iter=5000)
    return model.fit(X, frame.a_win.to_numpy())


def _predict_stack(model: LogisticRegression, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    X = np.column_stack([_logit(frame[c].to_numpy(dtype=float)) for c in columns])
    return model.predict_proba(X)[:, 1]


def _fmt_metrics(frame: pd.DataFrame, predictions: dict[str, np.ndarray]) -> str:
    return table(metrics_table(frame, predictions))


def _list_fights(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "(none)"
    return frame.loc[:, columns].to_string(index=False)


def run(
    features: pd.DataFrame,
    odds: pd.DataFrame,
    aliases: pd.DataFrame | None = None,
    expected_log_loss: float | None = EXPECTED_TEST_LOG_LOSS,
    source_hash: str | None = None,
    rejected_ids: set[str] | None = None,
) -> str:
    if "a_name" not in features.columns or "b_name" not in features.columns:
        raise ValueError("features need a_name and b_name to match odds by fighter")

    fit, test = final_split(features)
    test = test.reset_index(drop=True)
    elo_lr, elo_c, _ = fit_logistic(fit, ELO_COLUMNS)
    model = v1.fit(fit)
    test_pred = {
        "constant": np.full(len(test), 0.5),
        "elo_lr": elo_lr.predict_proba(design(test, ELO_COLUMNS))[:, 1],
        v1.VERSION: v1.predict(model, test),
    }
    overall = metrics(test.a_win.to_numpy(), test_pred[v1.VERSION])["log_loss"]
    if expected_log_loss is not None and f"{overall:.4f}" != f"{expected_log_loss:.4f}":
        raise SystemExit(
            f"Stopping: overall test log loss {overall:.4f} does not match {expected_log_loss:.4f} "
            f"from reports/final_test_v1.txt"
        )

    attached = attach_odds(test, odds, aliases=aliases, rejected_ids=rejected_ids)
    matched = attached[attached.matched].copy()
    unmatched = attached[~attached.matched].copy()
    if matched.empty:
        raise SystemExit("Stopping: no test fights have valid matched odds")

    matched["market"] = matched.market.astype(float)
    matched["market_open"] = matched.market_open.astype(float)
    idx = matched.index.to_numpy()
    pred = {
        "constant": test_pred["constant"][idx],
        "elo_lr": test_pred["elo_lr"][idx],
        v1.VERSION: test_pred[v1.VERSION][idx],
        "market": matched.market.to_numpy(),
        "market_open": matched.market_open.to_numpy(),
    }

    hash_line = source_hash or "(hash not provided)"
    report = section(
        "Source",
        f"{SOURCE_NAME} {SOURCE_FILE}\n"
        f"{SOURCE_URL}  DOI {SOURCE_DOI}\n"
        f"downloaded {DOWNLOADED}  sha256 {hash_line}\n"
        "Odds are approximate closing odds: BestFightOdds ranges across books, bookmakers and timing unknown.\n"
        "Result columns from the source file were not loaded. Matching never uses fight results.",
    )
    report += section(
        "v1 refit",
        f"fit   {len(fit):5d} fights  {fit.event_date.min()} to {fit.event_date.max()}\n"
        f"test  {len(test):5d} fights  {test.event_date.min()} to {test.event_date.max()}\n"
        f"v1 fitted in memory on fights up to 2023-12-31, C={v1.C:g}, {len(v1.INPUTS)} inputs\n"
        f"elo_lr C={elo_c:g}, chosen by time-ordered folds within the fit data\n"
        f"overall test log loss {overall:.4f}"
        + (f" (matches {expected_log_loss:.4f})" if expected_log_loss is not None else ""),
    )

    years = test.event_date.str[:4]
    rate_rows = []
    for year, group in test.groupby(years):
        n_matched = int(attached.loc[group.index, "matched"].sum())
        rate_rows.append(f"{year}  {n_matched:4d} / {len(group):4d}  {n_matched / len(group):.1%}")
    report += section(
        "Match rate",
        f"matched {len(matched)} / {len(test)}  {len(matched) / len(test):.1%}\n"
        + "\n".join(rate_rows)
        + "\nUnmatched fights:\n"
        + _list_fights(
            unmatched.assign(year=unmatched.event_date.str[:4]),
            ["fight_id", "event_date", "a_name", "b_name", "reject_reason"],
        ),
    )

    name_misses = unmatched[unmatched.reject_reason == "names"]
    report += section(
        "Name disagreements after fight ID match",
        _list_fights(name_misses, ["fight_id", "event_date", "a_name", "b_name", "odds_f1_name", "odds_f2_name"])
        + "\nLikely aliases are listed in src/odds/aliases.csv and are not applied unless confirmed.",
    )

    close_margin = matched.close_margin.astype(float)
    open_margin = matched.open_margin.astype(float)
    flagged_margin = matched[(close_margin < MARGIN_LOW) | (close_margin > MARGIN_HIGH)]
    report += section(
        "Margin on approximate closing odds",
        f"average margin {close_margin.mean():.4f}  (open {open_margin.mean():.4f})\n"
        f"flagged below {MARGIN_LOW:.0%} or above {MARGIN_HIGH:.0%}: {len(flagged_margin)}\n"
        + _list_fights(flagged_margin, ["fight_id", "event_date", "a_name", "b_name", "close_margin"]),
    )

    close_range = matched.close_range.astype(float)
    wide = matched[close_range > RANGE_FLAG]
    report += section(
        "Closing range of approximate closing odds",
        f"average width {close_range.mean():.4f} probability points (max of the two fighters)\n"
        f"flagged over {RANGE_FLAG:.0%}: {len(wide)}\n"
        + _list_fights(wide.sort_values("close_range", ascending=False),
                       ["fight_id", "event_date", "a_name", "b_name", "close_range"]),
    )

    report += section("Matched metrics, approximate closing odds", _fmt_metrics(matched, pred))
    groups = experience_group(matched)
    for group in ("debutant", "1-2 fights", "3+ fights"):
        mask = (groups == group).to_numpy()
        if mask.any():
            report += section(
                f"Matched metrics: {group}",
                _fmt_metrics(matched[mask], {name: p[mask] for name, p in pred.items()}),
            )
    report += section("Matched metrics by year, approximate closing odds", table(by_year(matched, pred)))

    diff, low, high = bootstrap_log_loss_diff(matched, pred[v1.VERSION], pred["market"])
    report += section(
        f"Matched log loss, {v1.VERSION} minus market (95% bootstrap over events, {N_BOOTSTRAP} resamples, seed {SEED})",
        f"{diff:+.4f}  [{low:+.4f}, {high:+.4f}]\nNegative means v1 has lower log loss than the approximate closing odds.",
    )
    report += section(
        "Matched calibration: v1", table(calibration_table(matched.a_win.to_numpy(), pred[v1.VERSION]))
    )
    report += section(
        "Matched calibration: market (approximate closing odds)",
        table(calibration_table(matched.a_win.to_numpy(), pred["market"])),
    )

    matched_mask = attached.matched.to_numpy()
    v1_matched = metrics(test.a_win.to_numpy()[matched_mask], test_pred[v1.VERSION][matched_mask])
    v1_unmatched = (
        metrics(test.a_win.to_numpy()[~matched_mask], test_pred[v1.VERSION][~matched_mask])
        if (~matched_mask).any() else None
    )
    unmatched_line = (
        f"unmatched  {v1_unmatched['fights']:4d} fights  log loss {v1_unmatched['log_loss']:.4f}"
        if v1_unmatched else "unmatched     0 fights"
    )
    report += section(
        "v1 log loss on matched against unmatched fights",
        f"matched    {v1_matched['fights']:4d} fights  log loss {v1_matched['log_loss']:.4f}\n{unmatched_line}",
    )

    matched = matched.copy()
    matched["v1"] = pred[v1.VERSION]
    fit_stack = matched[matched.event_date.str[:4] == STACK_FIT_YEAR]
    eval_stack = matched[matched.event_date.str[:4] > STACK_FIT_YEAR]
    if len(fit_stack) and len(eval_stack):
        market_only = _fit_stack(fit_stack, ["market"])
        both = _fit_stack(fit_stack, ["market", "v1"])
        p_market = _predict_stack(market_only, eval_stack, ["market"])
        p_both = _predict_stack(both, eval_stack, ["market", "v1"])
        stack_diff, stack_low, stack_high = bootstrap_log_loss_diff(eval_stack, p_both, p_market)
        report += section(
            "Does v1 add anything? No-intercept logistic regression on 2024, scored on 2025-2026",
            f"fit {len(fit_stack)} fights in {STACK_FIT_YEAR}, score {len(eval_stack)} fights after {STACK_FIT_YEAR}\n"
            f"market log-odds only     log loss {metrics(eval_stack.a_win.to_numpy(), p_market)['log_loss']:.4f}  "
            f"coef {market_only.coef_[0][0]:+.4f}\n"
            f"market + v1 log-odds     log loss {metrics(eval_stack.a_win.to_numpy(), p_both)['log_loss']:.4f}  "
            f"coefs market {both.coef_[0][0]:+.4f}, v1 {both.coef_[0][1]:+.4f}\n"
            f"log loss, market+v1 minus market only  {stack_diff:+.4f}  [{stack_low:+.4f}, {stack_high:+.4f}]\n"
            f"({N_BOOTSTRAP} event bootstrap resamples, seed {SEED})",
        )
    else:
        report += section(
            "Does v1 add anything? No-intercept logistic regression on 2024, scored on 2025-2026",
            "not enough matched fights in 2024 and later years",
        )

    moved = matched[matched.open_close_move.astype(float) > MOVE_THRESHOLD]
    report += section(
        f"Approximate closing odds moved more than 15 points from the open: {len(moved)} fights",
        _list_fights(
            moved.sort_values("open_close_move", ascending=False),
            ["fight_id", "event_date", "a_name", "b_name", "market_open", "market", "open_close_move"],
        ),
    )
    stable = matched[matched.open_close_move.astype(float) <= MOVE_THRESHOLD]
    if len(stable):
        stable_pred = {
            v1.VERSION: stable.v1.to_numpy(),
            "market": stable.market.to_numpy(),
        }
        sdiff, slow, shigh = bootstrap_log_loss_diff(stable, stable_pred[v1.VERSION], stable_pred["market"])
        report += section(
            "Check only: v1 against approximate closing odds, excluding fights that moved more than 15 points",
            _fmt_metrics(stable, {
                "constant": np.full(len(stable), 0.5),
                v1.VERSION: stable_pred[v1.VERSION],
                "market": stable_pred["market"],
                "market_open": stable.market_open.to_numpy(),
            })
            + f"\nv1 minus market  {sdiff:+.4f}  [{slow:+.4f}, {shigh:+.4f}]\n"
            "This is a timing check, not a replacement for the main result.",
        )

    gap = np.abs(matched.v1.to_numpy() - matched.market.to_numpy())
    top = matched.assign(disagreement=gap).nlargest(20, "disagreement")
    report += section(
        "20 biggest disagreements between v1 and approximate closing odds",
        _list_fights(top, ["fight_id", "event_date", "a_name", "b_name", "v1", "market", "disagreement"]),
    )
    return report


def _read_raw(path: Path, id_columns: tuple[str, ...]) -> pd.DataFrame:
    dtypes = {c: "string" for c in id_columns}
    return pd.read_csv(path, dtype=dtypes, keep_default_na=False, na_values=[""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ml.compare_odds",
        description="Compare refitted v1 with approximate closing odds on the 2024+ test fights",
    )
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--odds", type=Path, default=SOURCE_PATH)
    parser.add_argument("--fights", type=Path, default=RAW_DIR / "fights.csv")
    parser.add_argument("--events", type=Path, default=RAW_DIR / "events.csv")
    parser.add_argument("--fighters", type=Path, default=RAW_DIR / "fighters.csv")
    parser.add_argument("--aliases", type=Path, default=ALIASES_PATH)
    parser.add_argument("--cleaned", type=Path, default=CLEANED_PATH)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    parser.add_argument("--skip-log-loss-check", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    features = load_features(args.features)
    fighters = _read_raw(args.fighters, ("fighter_id",))
    features = add_names(features, fighters)
    digest = file_sha256(args.odds)
    cleaned, rejected = clean_odds(load_source(args.odds))
    write_cleaned(cleaned, args.cleaned)
    log.info("Loaded %d fights, %d cleaned odds rows, %d rejected, sha256 %s",
             len(features), len(cleaned), len(rejected), digest)
    expected = None if args.skip_log_loss_check else EXPECTED_TEST_LOG_LOSS
    report = run(
        features, cleaned, aliases=load_aliases(args.aliases), expected_log_loss=expected,
        source_hash=digest, rejected_ids=set(rejected.fight_id.astype(str)),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(report)
    log.info("Saved %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
