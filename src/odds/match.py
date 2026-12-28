from datetime import date

import pandas as pd

from .names import normalize_name

DATE_SLACK_DAYS = 1


def _alias_map(aliases: pd.DataFrame | None) -> dict[str, str]:
    if aliases is None or aliases.empty:
        return {}
    confirmed = aliases[aliases.confirmed.astype(bool)]
    return {normalize_name(row.odds_name): normalize_name(row.canonical_name) for row in confirmed.itertuples(index=False)}


def _canonical(name: str, mapping: dict[str, str]) -> str:
    normalised = normalize_name(name)
    return mapping.get(normalised, normalised)


def _days_apart(left: str, right: str) -> int:
    return abs((date.fromisoformat(str(left)) - date.fromisoformat(str(right))).days)


def attach_odds(
    fights: pd.DataFrame,
    odds: pd.DataFrame,
    aliases: pd.DataFrame | None = None,
    rejected_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Match on fight ID, then require the date and both names. Attach probabilities by fighter, never by position."""
    mapping = _alias_map(aliases)
    odds_by_id = odds.drop_duplicates("fight_id").set_index("fight_id")
    rows = []
    index = []
    for fight in fights.itertuples(index=True):
        index.append(fight.Index)
        record = {column: getattr(fight, column) for column in fights.columns}
        record.update({
            "matched": False,
            "reject_reason": "unmatched",
            "market": pd.NA,
            "market_open": pd.NA,
            "close_margin": pd.NA,
            "open_margin": pd.NA,
            "close_range": pd.NA,
            "open_close_move": pd.NA,
            "odds_date": pd.NA,
            "odds_f1_name": pd.NA,
            "odds_f2_name": pd.NA,
        })
        if fight.fight_id not in odds_by_id.index:
            if rejected_ids and fight.fight_id in rejected_ids:
                record["reject_reason"] = "odds"
            rows.append(record)
            continue
        line = odds_by_id.loc[fight.fight_id]
        record["odds_date"] = line.event_date
        record["odds_f1_name"] = line.f1_name
        record["odds_f2_name"] = line.f2_name
        if _days_apart(fight.event_date, line.event_date) > DATE_SLACK_DAYS:
            record["reject_reason"] = "date"
            rows.append(record)
            continue
        odds_names = (_canonical(line.f1_name, mapping), _canonical(line.f2_name, mapping))
        fight_names = (normalize_name(fight.a_name), normalize_name(fight.b_name))
        if set(fight_names) != set(odds_names):
            record["reject_reason"] = "names"
            rows.append(record)
            continue
        if fight_names[0] == odds_names[0] and fight_names[1] == odds_names[1]:
            side = "f1"
        elif fight_names[0] == odds_names[1] and fight_names[1] == odds_names[0]:
            side = "f2"
        else:
            record["reject_reason"] = "names"
            rows.append(record)
            continue
        other = "f2" if side == "f1" else "f1"
        record.update({
            "matched": True,
            "reject_reason": "",
            "market": float(line[f"{side}_close_prob"]),
            "market_open": float(line[f"{side}_open_prob"]),
            "close_margin": float(line.close_margin),
            "open_margin": float(line.open_margin),
            "close_range": float(line.close_range),
            "open_close_move": float(line.open_close_move),
            "market_other": float(line[f"{other}_close_prob"]),
        })
        rows.append(record)
    return pd.DataFrame(rows, index=index)
