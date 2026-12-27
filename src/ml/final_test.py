import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import model as v1
from .baseline import (
    ELO_COLUMNS,
    FEATURES_PATH,
    N_BOOTSTRAP,
    SEED,
    TEST_START,
    VALID_END,
    Model,
    bootstrap_log_loss_diff,
    calibration_table,
    design,
    evaluate,
    fit_logistic,
    load_features,
    metrics_table,
    section,
    table,
)

log = logging.getLogger(__name__)

REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / f"final_test_{v1.VERSION}.txt"


def final_split(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Everything up to 2023-12-31 for fitting, and 2024 onwards for the one-off test."""
    return features[features.event_date <= VALID_END], features[features.event_date >= TEST_START]


def by_year(frame: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    years = frame.event_date.str[:4].to_numpy()
    tables = {
        year: metrics_table(frame[years == year], {name: p[years == year] for name, p in predictions.items()})
        for year in sorted(set(years))
    }
    return pd.concat(tables, names=["year", "model"])


def run(features: pd.DataFrame) -> str:
    """Fit on all fights to 2023 and score the 2024+ test set once."""
    fit, test = final_split(features)
    report = section(
        "Splits",
        f"fit   {len(fit):5d} fights  {fit.event_date.min()} to {fit.event_date.max()}\n"
        f"test  {len(test):5d} fights  {test.event_date.min()} to {test.event_date.max()}",
    )

    elo_lr, elo_c, _ = fit_logistic(fit, ELO_COLUMNS)
    model = v1.fit(fit)
    report += section(
        f"Model {v1.VERSION}",
        f"logistic regression, C={v1.C:g}, {len(v1.INPUTS)} inputs: {', '.join(v1.INPUTS)}\n"
        f"elo_lr C={elo_c:g}, chosen by time-ordered folds within the fit data",
    )

    models: dict[str, Model] = {
        "constant": lambda f: np.full(len(f), 0.5),
        "elo_lr": lambda f: elo_lr.predict_proba(design(f, ELO_COLUMNS))[:, 1],
        v1.VERSION: lambda f: v1.predict(model, f),
    }
    body, predictions = evaluate(test, models, "Test")
    report += body
    report += section("Test metrics by year", table(by_year(test, predictions)))

    diff, low, high = bootstrap_log_loss_diff(test, predictions[v1.VERSION], predictions["elo_lr"])
    report += section(
        f"Test log loss, {v1.VERSION} minus elo_lr (95% bootstrap over events, {N_BOOTSTRAP} resamples, seed {SEED})",
        f"{diff:+.4f}  [{low:+.4f}, {high:+.4f}]",
    )
    report += section(
        f"Test calibration: {v1.VERSION}", table(calibration_table(test.a_win.to_numpy(), predictions[v1.VERSION]))
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ml.final_test", description=f"Score model {v1.VERSION} on the held-out 2024+ test set, once"
    )
    parser.add_argument("--features", type=Path, default=FEATURES_PATH, help="feature table CSV")
    parser.add_argument("--out", type=Path, default=REPORT_PATH, help="report file, never overwritten")
    parser.add_argument("--confirm", action="store_true", help="actually score the test set")
    args = parser.parse_args(argv)

    if not args.confirm:
        print("Refusing to run: the test set is scored once. Pass --confirm when the model is final.", file=sys.stderr)
        return 2
    if args.out.exists():
        print(f"Refusing to run: {args.out} already exists and won't be overwritten.", file=sys.stderr)
        return 1

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    features = load_features(args.features)
    log.info("Loaded %d fights from %s", len(features), args.features)
    report = run(features)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(report)
    print(report)
    log.info("Saved %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
