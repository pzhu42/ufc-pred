import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..scraper.load import OUTPUT_DIR as RAW_DIR
from ..scraper.models import EVENTS, FIGHTS
from ..scraper.validate import load_tables
from .baseline import metrics_table, section, table
from .predict import LOG_COLUMNS, LOG_PATH

LEFT_OUT = ("draw", "no_contest", "dq", "cancelled")
PROBABILITIES = {"v1": "v1_fighter_1", "elo_lr": "elo_fighter_1"}


def load_log(path: Path) -> pd.DataFrame:
    ids = {c: "string" for c in LOG_COLUMNS if c.endswith("_id") or c in ("model_hash", "event_date")}
    return pd.read_csv(path, dtype=ids, keep_default_na=False, na_values=[""])


def match(predictions: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each prediction's status, and whether fighter_1 won for those that can be scored.

    A prediction only matches a stored fight with the same fight ID and the same two fighters. If its event is stored
    but no such fight is, the bout was cancelled or the fighters changed. If the event isn't stored yet, it's pending.
    """
    fights = tables[FIGHTS.name].set_index("fight_id")
    stored_events = set(tables[EVENTS.name].event_id)
    status, fighter_1_won = [], []
    for p in predictions.itertuples(index=False):
        fight = fights.loc[p.fight_id] if p.fight_id in fights.index else None
        same = fight is not None and {fight.fighter_1_id, fight.fighter_2_id} == {p.fighter_1_id, p.fighter_2_id}
        won = None
        if not same:
            state = "cancelled" if p.event_id in stored_events else "pending"
        elif fight.result in ("draw", "no_contest"):
            state = fight.result
        elif fight.method == "DQ":
            state = "dq"
        elif fight.result in ("fighter_1", "fighter_2"):
            state = "scored"
            winner = fight.fighter_1_id if fight.result == "fighter_1" else fight.fighter_2_id
            won = int(winner == p.fighter_1_id)
        else:
            state = "pending"
        status.append(state)
        fighter_1_won.append(won)
    return predictions.assign(status=status, a_win=fighter_1_won)


def scored_metrics(scored: pd.DataFrame) -> pd.DataFrame:
    probabilities = {name: scored[column].to_numpy() for name, column in PROBABILITIES.items()}
    return metrics_table(scored, probabilities | {"constant": np.full(len(scored), 0.5)})


def favourites(scored: pd.DataFrame) -> pd.DataFrame:
    """How often each model's favourite won, against the average probability it gave them. Even picks are left out."""
    rows = {}
    for name, column in PROBABILITIES.items():
        p, y = scored[column].to_numpy(), scored.a_win.to_numpy()
        picked = p != 0.5
        favourite_p = np.maximum(p, 1 - p)[picked]
        favourite_won = np.where(p > 0.5, y == 1, y == 0)[picked]
        rows[name] = {
            "fights": int(picked.sum()),
            "predicted": favourite_p.mean() if picked.any() else np.nan,
            "won": favourite_won.mean() if picked.any() else np.nan,
        }
    return pd.DataFrame(rows).T.astype({"fights": int})


def report(predictions: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> str:
    matched = match(predictions, tables)
    counts = matched.status.value_counts()
    out = section(
        "Prediction log",
        f"{len(matched)} predictions from {matched.model_hash.nunique()} model file(s), "
        f"{counts.get('pending', 0)} still pending",
    )
    out += section(
        "Left out",
        "\n".join(f"{state:10s} {counts.get(state, 0)}" for state in LEFT_OUT)
        + "\ncancelled includes bouts whose fighters changed after the prediction.",
    )
    scored = matched[matched.status == "scored"].astype({"a_win": int})
    if scored.empty:
        return out + section("Scored", "No completed predictions to score yet.")
    out += section(f"Scored ({len(scored)} fights)", table(scored_metrics(scored)))
    out += section("Favourites: average predicted probability against how often they won", table(favourites(scored)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ml.score_predictions", description="Score logged predictions against completed fights"
    )
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR, help="scraped table CSVs")
    parser.add_argument("--log", type=Path, default=LOG_PATH, help="prediction log")
    args = parser.parse_args(argv)

    if not args.log.exists():
        print(f"No prediction log at {args.log}; run python -m src.ml.predict first.", file=sys.stderr)
        return 1
    print(report(load_log(args.log), load_tables(args.data_dir)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
