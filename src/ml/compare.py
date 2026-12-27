import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from .baseline import (
    FEATURES_PATH,
    N_BOOTSTRAP,
    SEED,
    Model,
    bootstrap_log_loss_diff,
    design,
    diff_columns,
    evaluate,
    fit_logistic,
    load_features,
    section,
    split,
    table,
)
from .boosting import EXCLUDED_DIFFS

log = logging.getLogger(__name__)

ELO_OPPONENT_DIFFS = (
    "diff_ufc_opp_elo_avg", "diff_ufc_opp_elo_avg_l3", "diff_ufc_best_win_elo", "diff_ufc_elo_change_l3",
)
ALL_OPPONENT_DIFFS = (*ELO_OPPONENT_DIFFS, "diff_ufc_adj_sig_str_pm")
BASE = "current"


def feature_sets(features: pd.DataFrame) -> dict[str, list[str]]:
    missing = [c for c in ALL_OPPONENT_DIFFS if c not in features.columns]
    if missing:
        raise ValueError(f"feature table lacks {', '.join(missing)}; rebuild it with python -m src.ml.features")
    current = [c for c in diff_columns(features) if c not in EXCLUDED_DIFFS]
    return {
        BASE: current,
        "current+opp_elo": current + list(ELO_OPPONENT_DIFFS),
        "current+opp_all": current + list(ALL_OPPONENT_DIFFS),
    }


def run(features: pd.DataFrame) -> str:
    """Compare full_lr_no_reach with and without opponent-quality features. The 2024+ test set is never scored."""
    sets = feature_sets(features)
    splits = split(features)
    train, valid = splits["train"], splits["valid"]
    report = section(
        "Splits",
        "\n".join(
            f"{name:5s} {len(frame):5d} fights  {frame.event_date.min()} to {frame.event_date.max()}"
            for name, frame in (("train", train), ("valid", valid))
        ),
    )
    report += section(
        "Feature sets (reach excluded from all)",
        "\n".join(f"{name:16s} {len(columns):2d} inputs" for name, columns in sets.items())
        + f"\nadded: {', '.join(ALL_OPPONENT_DIFFS)}",
    )
    report += section(
        "Share of fights with a known difference",
        table(pd.DataFrame({
            name: frame[list(ALL_OPPONENT_DIFFS)].notna().mean() for name, frame in (("train", train), ("valid", valid))
        })),
    )

    fitted, scores = {}, {}
    for name, columns in sets.items():
        model, C, scores[name] = fit_logistic(train, columns)
        fitted[name] = (model, columns, C)
    report += section(
        "CV log loss by C, time-ordered folds within train",
        table(pd.DataFrame(scores).rename_axis("C"))
        + "\n" + ", ".join(f"{name} C={C:g}" for name, (_, _, C) in fitted.items()),
    )

    models: dict[str, Model] = {
        name: (lambda f, m=model, cols=columns: m.predict_proba(design(f, cols))[:, 1])
        for name, (model, columns, _) in fitted.items()
    }
    body, predictions = evaluate(valid, models, "Validation")
    report += body

    lines = []
    for name in list(sets)[1:]:
        diff, low, high = bootstrap_log_loss_diff(valid, predictions[name], predictions[BASE])
        lines.append(f"{name:16s} {diff:+.4f}  [{low:+.4f}, {high:+.4f}]")
    report += section(
        f"Validation log loss minus {BASE} (95% bootstrap over events, {N_BOOTSTRAP} resamples, seed {SEED})",
        "\n".join(lines) + "\nNegative is better. An interval spanning 0 means no clear difference.",
    )

    model, columns, _ = fitted["current+opp_all"]
    coefs = pd.Series(model[-1].coef_[0], index=columns, name="coef")
    report += section(
        "current+opp_all coefficients on opponent features (per training SD)",
        table(coefs.reindex(list(ALL_OPPONENT_DIFFS)).to_frame()),
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ml.compare", description="Test opponent-quality features against full_lr_no_reach"
    )
    parser.add_argument("--features", type=Path, default=FEATURES_PATH, help="feature table CSV")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    features = load_features(args.features)
    log.info("Loaded %d fights from %s", len(features), args.features)
    print(run(features))
    return 0


if __name__ == "__main__":
    sys.exit(main())
