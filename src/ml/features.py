import argparse
import hashlib
import logging
import sys
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from ..scraper.load import OUTPUT_DIR as RAW_DIR
from ..scraper.models import EVENTS, FIGHT_STATS, FIGHTERS, FIGHTS
from ..scraper.validate import load_tables

log = logging.getLogger(__name__)

START_DATE = "2001-01-01"
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "features.csv"
STATS_EXPECTED_FROM = "2015-01-01"
ELO_START = 1500.0
ELO_K = 32.0
ELO_SCORES = {"fighter_1": 1.0, "fighter_2": 0.0, "draw": 0.5}
RECENT = 3
FINISHES = {"KO/TKO", "SUB"}
DECIMALS = 6
EXAMPLES = 5
STAT_COLUMNS = ("kd", "sig_str_landed", "sig_str_attempted", "td_landed", "td_attempted", "sub_att", "ctrl_seconds")


class Rate(NamedTuple):
    numerator: str
    denominator: str
    scale: float = 1.0
    complement: bool = False


RATES = {
    "sig_str_landed_pm": Rate("sig_str_landed", "minutes"),
    "sig_str_absorbed_pm": Rate("opp_sig_str_landed", "minutes"),
    "sig_str_acc": Rate("sig_str_landed", "sig_str_attempted"),
    "sig_str_def": Rate("opp_sig_str_landed", "opp_sig_str_attempted", complement=True),
    "td_landed_p15": Rate("td_landed", "minutes", 15),
    "td_acc": Rate("td_landed", "td_attempted"),
    "td_def": Rate("opp_td_landed", "opp_td_attempted", complement=True),
    "sub_att_p15": Rate("sub_att", "minutes", 15),
    "kd_p15": Rate("kd", "minutes", 15),
    "ctrl_share": Rate("ctrl_seconds", "seconds"),
}
RECORD_FEATURES = [
    "ufc_debut", "ufc_fights", "ufc_wins", "ufc_losses", "ufc_draws", "ufc_no_contests",
    "ufc_win_rate", "ufc_win_streak", "ufc_finish_rate", "ufc_days_since_last_fight",
]
RATE_FEATURES = [f"ufc_{name}{suffix}" for suffix in ("", f"_l{RECENT}") for name in RATES]
STATIC_FEATURES = ["age", "height_cm", "reach_cm", "stance"]
OPPONENT_FEATURES = [
    "ufc_opp_elo_avg", f"ufc_opp_elo_avg_l{RECENT}", "ufc_best_win_elo", f"ufc_elo_change_l{RECENT}", "ufc_adj_sig_str_pm",
]
FIGHTER_FEATURES = [*RECORD_FEATURES, *RATE_FEATURES, "ufc_elo", *OPPONENT_FEATURES, *STATIC_FEATURES]
NUMERIC_FEATURES = [f for f in FIGHTER_FEATURES if f not in ("ufc_debut", "stance")]
FIGHT_COLUMNS = [
    "fight_id", "event_id", "event_date", "a_fighter_id", "b_fighter_id",
    "weight_class", "gender", "title_fight", "catchweight", "scheduled_rounds",
]
COLUMNS = [
    *FIGHT_COLUMNS,
    *(f"{side}_{f}" for side in ("a", "b") for f in FIGHTER_FEATURES),
    *(f"diff_{f}" for f in NUMERIC_FEATURES),
    "a_win",
]


@dataclass(frozen=True)
class Appearance:
    """One fighter's side of a fight, as seen from that fighter's history."""

    fight_id: str
    event_date: str
    outcome: str | None
    method: str | None
    values: dict[str, float | None]
    opponent_id: str
    elo: float
    opp_elo: float
    opp_absorbed_pm: float | None = None


def _value(raw) -> float | None:
    return None if pd.isna(raw) else float(raw)


def _str(raw) -> str | None:
    return raw if isinstance(raw, str) and raw else None


def assign_sides(fight_id: str, fighter_1_id: str, fighter_2_id: str) -> tuple[str, str]:
    """Order the fighters by a hash of the fight and fighter IDs, independent of corner order and result."""
    a, b = sorted((fighter_1_id, fighter_2_id), key=lambda f: hashlib.sha256(f"{fight_id}:{f}".encode()).hexdigest())
    return a, b


def _outcome(result: str | None, corner: str) -> str | None:
    if result == corner:
        return "win"
    if result in ("fighter_1", "fighter_2"):
        return "loss"
    return result if result in ("draw", "no_contest") else None


def _fights_with_dates(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    events = tables[EVENTS.name][["event_id", "event_date"]]
    fights = tables[FIGHTS.name].merge(events, on="event_id", how="left")
    undated = fights.event_date.isna()
    if undated.any():
        log.warning("Ignoring %d fights with no event date", undated.sum())
    fights = fights[~undated].copy()
    fights["result"] = fights.result.map(_str)
    return fights.sort_values(["event_date", "fight_id"]).reset_index(drop=True)


def check_missing_stats(fights: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Log fights with a result since STATS_EXPECTED_FROM that have no fight_stats rows. Returns those fights."""
    expected = (fights.event_date >= STATS_EXPECTED_FROM) & fights.result.notna()
    missing = fights[expected & ~fights.fight_id.isin(stats.fight_id)]
    if missing.empty:
        log.info("All fights since %s have fight_stats rows", STATS_EXPECTED_FROM)
    else:
        log.warning(
            "%d fights since %s have no fight_stats rows (e.g. %s)",
            len(missing), STATS_EXPECTED_FROM, ", ".join(missing.fight_id.head(EXAMPLES)),
        )
    return missing


def corrected_genders(fights: pd.DataFrame) -> pd.Series:
    """Gender per fight, with catchweight fights marked male corrected to female if either fighter has a female fight."""
    female_fights = fights[fights.gender == "female"]
    female = set(female_fights.fighter_1_id) | set(female_fights.fighter_2_id)
    suspect = (
        fights.catchweight.astype(bool)
        & (fights.gender == "male")
        & (fights.fighter_1_id.isin(female) | fights.fighter_2_id.isin(female))
    )
    if suspect.any():
        log.warning(
            "%d catchweight fights marked male involve a fighter with a female fight, using female (e.g. %s)",
            suspect.sum(), ", ".join(fights.fight_id[suspect].head(EXAMPLES)),
        )
    else:
        log.info("No catchweight fights marked male involve a fighter with a female fight")
    return fights.gender.mask(suspect, "female")


def build_histories(
    fights: pd.DataFrame, stats: pd.DataFrame, elo: dict[tuple[str, str], float]
) -> dict[str, list[Appearance]]:
    """Every fighter's appearances in date order, with round-0 stats and pre-fight Elo for both sides.

    Each appearance also records what the opponent had absorbed per minute in their own fights on earlier dates.
    """
    totals = {
        (row["fight_id"], row["fighter_id"]): {c: _value(row[c]) for c in STAT_COLUMNS}
        for row in stats[stats["round"] == 0].to_dict("records")
    }
    empty = dict.fromkeys(STAT_COLUMNS)
    histories = defaultdict(list)
    for fight in fights.itertuples(index=False):
        seconds = _value(fight.total_fight_seconds)
        corners = (("fighter_1", fight.fighter_1_id, fight.fighter_2_id), ("fighter_2", fight.fighter_2_id, fight.fighter_1_id))
        for corner, fighter, opponent in corners:
            own = totals.get((fight.fight_id, fighter), empty)
            opp = totals.get((fight.fight_id, opponent), empty)
            values = {
                "seconds": seconds,
                "minutes": seconds / 60 if seconds is not None else None,
                **own,
                **{f"opp_{c}": v for c, v in opp.items()},
            }
            histories[fighter].append(
                Appearance(
                    fight.fight_id, fight.event_date, _outcome(fight.result, corner), _str(fight.method), values,
                    opponent_id=opponent,
                    elo=elo[(fight.fight_id, fighter)],
                    opp_elo=elo[(fight.fight_id, opponent)],
                )
            )
    for appearances in histories.values():
        appearances.sort(key=lambda a: (a.event_date, a.fight_id))

    absorbed = RATES["sig_str_absorbed_pm"]
    for appearances in histories.values():
        for i, a in enumerate(appearances):
            earlier = [o for o in histories[a.opponent_id] if o.event_date < a.event_date]
            appearances[i] = replace(a, opp_absorbed_pm=_rate(earlier, absorbed))
    return histories


def elo_ratings(fights: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Each fighter's Elo before each fight, keyed by (fight_id, fighter_id).

    All fights on a date are rated from the ratings before that date and their updates are applied together,
    so one-night tournament bouts don't feed into each other. No contests and missing results are skipped.
    """
    ratings: dict[str, float] = {}
    before = {}
    for _, day in fights.groupby("event_date", sort=True):
        deltas = defaultdict(float)
        for fight in day.itertuples(index=False):
            r1, r2 = ratings.get(fight.fighter_1_id, ELO_START), ratings.get(fight.fighter_2_id, ELO_START)
            before[(fight.fight_id, fight.fighter_1_id)] = r1
            before[(fight.fight_id, fight.fighter_2_id)] = r2
            score = ELO_SCORES.get(fight.result)
            if score is None:
                continue
            change = ELO_K * (score - 1 / (1 + 10 ** ((r2 - r1) / 400)))
            deltas[fight.fighter_1_id] += change
            deltas[fight.fighter_2_id] -= change
        for fighter, change in deltas.items():
            ratings[fighter] = ratings.get(fighter, ELO_START) + change
    return before


def _rate(prior: list[Appearance], rate: Rate) -> float | None:
    """Sum of numerators over sum of denominators, skipping fights where either is missing."""
    pairs = [
        (a.values[rate.numerator], a.values[rate.denominator])
        for a in prior
        if a.values[rate.numerator] is not None and a.values[rate.denominator] is not None
    ]
    denominator = sum(d for _, d in pairs)
    if not denominator:
        return None
    value = rate.scale * sum(n for n, _ in pairs) / denominator
    return 1 - value if rate.complement else value


def _record(prior: list[Appearance], fight_date: date) -> dict:
    outcomes = [a.outcome for a in prior]
    wins, losses = outcomes.count("win"), outcomes.count("loss")
    streak = 0
    for outcome in reversed(outcomes):
        if outcome == "win":
            streak += 1
        elif outcome in ("loss", "draw"):
            break
    finishes = sum(a.outcome == "win" and a.method in FINISHES for a in prior)
    return {
        "ufc_debut": not prior,
        "ufc_fights": len(prior),
        "ufc_wins": wins,
        "ufc_losses": losses,
        "ufc_draws": outcomes.count("draw"),
        "ufc_no_contests": outcomes.count("no_contest"),
        "ufc_win_rate": wins / (wins + losses) if wins + losses else None,
        "ufc_win_streak": streak,
        "ufc_finish_rate": finishes / wins if wins else None,
        "ufc_days_since_last_fight": (fight_date - date.fromisoformat(prior[-1].event_date)).days if prior else None,
    }


def _static(fighter: dict | None, fight_date: date) -> dict:
    fighter = fighter or {}
    dob = _str(fighter.get("dob"))
    return {
        "age": (fight_date - date.fromisoformat(dob)).days / 365.25 if dob else None,
        "height_cm": _value(fighter.get("height_cm")),
        "reach_cm": _value(fighter.get("reach_cm")),
        "stance": _str(fighter.get("stance")),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _opponent_quality(prior: list[Appearance], elo: float) -> dict:
    """Opponent strength, using each opponent's Elo and stats as they stood before that past fight."""
    recent = prior[-RECENT:]
    adjusted = [
        a.values["sig_str_landed"] / a.values["minutes"] - a.opp_absorbed_pm
        for a in prior
        if a.values["sig_str_landed"] is not None and a.values["minutes"] and a.opp_absorbed_pm is not None
    ]
    wins = [a.opp_elo for a in prior if a.outcome == "win"]
    return {
        "ufc_opp_elo_avg": _mean([a.opp_elo for a in prior]),
        f"ufc_opp_elo_avg_l{RECENT}": _mean([a.opp_elo for a in recent]),
        "ufc_best_win_elo": max(wins) if wins else None,
        f"ufc_elo_change_l{RECENT}": elo - recent[0].elo if recent else None,
        "ufc_adj_sig_str_pm": _mean(adjusted),
    }


def fighter_features(history: list[Appearance], fight_date: str, fighter: dict | None, elo: float) -> dict:
    """Pre-fight features for one fighter, using only fights on dates strictly before `fight_date`."""
    prior = [a for a in history if a.event_date < fight_date]
    recent = prior[-RECENT:]
    day = date.fromisoformat(fight_date)
    return {
        **_record(prior, day),
        **{f"ufc_{name}": _rate(prior, rate) for name, rate in RATES.items()},
        **{f"ufc_{name}_l{RECENT}": _rate(recent, rate) for name, rate in RATES.items()},
        "ufc_elo": elo,
        **_opponent_quality(prior, elo),
        **_static(fighter, day),
    }


def build_features(
    tables: dict[str, pd.DataFrame], start: str = START_DATE, upcoming: Collection[str] = ()
) -> pd.DataFrame:
    """One row per decided, non-DQ fight on or after `start`, with fighters assigned to sides A and B.

    Histories and Elo use every fight, including draws, no contests, DQs and fights before `start`. Fights in
    `upcoming` are output too, with a null `a_win`. Each row only uses fights on earlier dates, so an upcoming
    fight's own missing result never affects it.
    """
    fights = _fights_with_dates(tables)
    stats = tables[FIGHT_STATS.name]
    check_missing_stats(fights, stats)
    genders = corrected_genders(fights)
    elo = elo_ratings(fights)
    histories = build_histories(fights, stats, elo)
    fighters = {row["fighter_id"]: row for row in tables[FIGHTERS.name].to_dict("records")}

    decided = fights.result.isin(["fighter_1", "fighter_2"]) & (fights.method != "DQ")
    output = (decided | fights.fight_id.isin(upcoming)) & (fights.event_date >= start)
    rows = []
    for i, fight in fights[output].iterrows():
        a, b = assign_sides(fight.fight_id, fight.fighter_1_id, fight.fighter_2_id)
        winner = {"fighter_1": fight.fighter_1_id, "fighter_2": fight.fighter_2_id}.get(fight.result)
        row = {c: fight[c] for c in FIGHT_COLUMNS if c in fight}
        row |= {"a_fighter_id": a, "b_fighter_id": b, "gender": genders[i]}
        sides = {
            side: fighter_features(histories[fid], fight.event_date, fighters.get(fid), elo[(fight.fight_id, fid)])
            for side, fid in (("a", a), ("b", b))
        }
        for side, features in sides.items():
            row |= {f"{side}_{name}": value for name, value in features.items()}
        for name in NUMERIC_FEATURES:
            a_value, b_value = sides["a"][name], sides["b"][name]
            row[f"diff_{name}"] = a_value - b_value if a_value is not None and b_value is not None else None
        row["a_win"] = int(winner == a) if winner else None
        rows.append(row)

    features = pd.DataFrame(rows, columns=COLUMNS)
    numeric = [c for c in COLUMNS if c.removeprefix("a_").removeprefix("b_").removeprefix("diff_") in NUMERIC_FEATURES]
    features[numeric] = features[numeric].apply(pd.to_numeric)
    return features.sort_values(["event_date", "fight_id"]).round(DECIMALS).reset_index(drop=True)


def write_features(features: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    features.to_csv(tmp, index=False)
    tmp.replace(path)


def _iso_date(raw: str) -> str:
    return date.fromisoformat(raw).isoformat()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.ml.features", description="Build the pre-fight feature table")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR, help="directory with the scraped table CSVs")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH, help="output CSV path")
    parser.add_argument("--start", type=_iso_date, default=START_DATE, help="first fight date to output (YYYY-MM-DD)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    features = build_features(load_tables(args.data_dir), start=args.start)
    write_features(features, args.out)
    log.info("Wrote %d fights to %s", len(features), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
