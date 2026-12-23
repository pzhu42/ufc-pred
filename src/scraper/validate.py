import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import pandas as pd

from .models import EVENTS, FIGHT_STATS, FIGHTERS, FIGHTS, FightStats
from .parse_fight import parse_round_lengths

log = logging.getLogger(__name__)

TABLES = (EVENTS, FIGHTS, FIGHT_STATS, FIGHTERS)
ID_COLUMNS = ("event_id", "fight_id", "fighter_id", "fighter_1_id", "fighter_2_id")
STAT_COLUMNS = [f.name for f in fields(FightStats) if f.name not in ("fight_id", "fighter_id", "round")]
STAT_PAIRS = [(c, c.replace("_landed", "_attempted")) for c in STAT_COLUMNS if c.endswith("_landed")]
DECISIVE_METHODS = {"KO/TKO", "SUB"}
NO_CONTEST_METHODS = {"Overturned", "CNC"}
EXAMPLES = 5


@dataclass(frozen=True)
class Issue:
    check: str
    severity: Literal["error", "warning"]
    message: str
    count: int


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read every table CSV from `data_dir`, keeping IDs as strings. Missing files become empty tables."""
    tables = {}
    for table in TABLES:
        path = data_dir / f"{table.name}.csv"
        if path.exists():
            dtypes = {c: "string" for c in table.columns if c in ID_COLUMNS or c == "scraped_at"}
            tables[table.name] = pd.read_csv(path, dtype=dtypes, keep_default_na=False, na_values=[""])
        else:
            tables[table.name] = pd.DataFrame(columns=table.columns)
    return tables


def _issue(check: str, severity: str, bad: pd.DataFrame, key: str, message: str) -> list[Issue]:
    if bad.empty:
        return []
    examples = ", ".join(map(str, bad[key].head(EXAMPLES)))
    return [Issue(check, severity, f"{message} (e.g. {examples})", len(bad))]


def check_two_fighters(fights: pd.DataFrame) -> list[Issue]:
    bad = fights[
        fights.fighter_1_id.isna() | fights.fighter_2_id.isna() | (fights.fighter_1_id == fights.fighter_2_id)
    ]
    return _issue("two_fighters", "error", bad, "fight_id", "fights without two distinct fighters")


def check_events(events: pd.DataFrame) -> list[Issue]:
    bad = events[events.event_name.isna() | events.event_date.isna()]
    return _issue("events", "error", bad, "event_id", "events with a missing event_name or event_date")


def check_primary_keys(tables: dict[str, pd.DataFrame]) -> list[Issue]:
    issues = []
    for table in TABLES:
        df = tables[table.name]
        dupes = df[df.duplicated(list(table.primary_key), keep=False)]
        issues += _issue(
            "primary_key", "error", dupes, table.primary_key[0], f"duplicate primary keys in {table.name}"
        )
    return issues


def check_references(tables: dict[str, pd.DataFrame]) -> list[Issue]:
    events, fights, stats, fighters = (tables[t.name] for t in TABLES)
    fighter_ids = set(fighters.fighter_id)
    issues = _issue(
        "references", "error", fights[~fights.event_id.isin(events.event_id)], "fight_id", "fights with unknown event_id"
    )
    issues += _issue(
        "references", "error", stats[~stats.fight_id.isin(fights.fight_id)], "fight_id", "fight_stats with unknown fight_id"
    )
    for column in ("fighter_1_id", "fighter_2_id"):
        missing = fights[~fights[column].isin(fighter_ids)]
        issues += _issue("references", "error", missing, column, f"fights whose {column} is not in fighters")

    corners = fights.melt(id_vars="fight_id", value_vars=["fighter_1_id", "fighter_2_id"], value_name="fighter_id")
    joined = stats.merge(corners[["fight_id", "fighter_id"]], on=["fight_id", "fighter_id"], how="left", indicator=True)
    stray = joined[(joined._merge == "left_only") & joined.fight_id.isin(fights.fight_id)]
    issues += _issue("references", "error", stray, "fight_id", "fight_stats rows for a fighter not in that fight")
    return issues


def check_stat_values(stats: pd.DataFrame) -> list[Issue]:
    issues = []
    for landed, attempted in STAT_PAIRS:
        bad = stats[stats[landed] > stats[attempted]]
        issues += _issue("landed_le_attempted", "error", bad, "fight_id", f"{landed} > {attempted}")
    negative = stats[(stats[STAT_COLUMNS] < 0).any(axis=1)]
    issues += _issue("non_negative", "error", negative, "fight_id", "negative stat values")
    return issues


def check_round_sums(stats: pd.DataFrame) -> list[Issue]:
    """Per-round stats should add up to the round-0 totals. Mismatches are warnings, not failures."""
    rounds = stats[stats["round"] > 0]
    if rounds.empty:
        return []
    sums = rounds.groupby(["fight_id", "fighter_id"])[STAT_COLUMNS].sum(min_count=1)
    totals = stats[stats["round"] == 0].set_index(["fight_id", "fighter_id"])[STAT_COLUMNS]
    sums, totals = sums.align(totals, join="inner")
    mismatched = ((sums != totals) & sums.notna() & totals.notna()).any(axis=1)
    bad = sums[mismatched].reset_index()
    for row in bad.head(EXAMPLES).itertuples():
        diff = [c for c in STAT_COLUMNS if sums.loc[(row.fight_id, row.fighter_id), c] != totals.loc[(row.fight_id, row.fighter_id), c]]
        log.warning("Round sums differ from totals for fight %s fighter %s: %s", row.fight_id, row.fighter_id, diff)
    return _issue("round_sums", "warning", bad, "fight_id", "per-round stats that don't sum to round-0 totals")


def check_timing(fights: pd.DataFrame) -> list[Issue]:
    over = fights[fights["round"] > fights.scheduled_rounds]
    issues = _issue("timing", "error", over, "fight_id", "round greater than scheduled_rounds")

    def outside_round(row) -> bool:
        if pd.isna(row["round"]) or pd.isna(row.time_seconds):
            return False
        lengths = parse_round_lengths(row.time_format if isinstance(row.time_format, str) else "")
        if not lengths or row["round"] > len(lengths):
            return row.time_seconds < 0
        return not 0 <= row.time_seconds <= lengths[int(row["round"]) - 1]

    bad = fights[fights.apply(outside_round, axis=1)] if not fights.empty else fights
    return issues + _issue("timing", "error", bad, "fight_id", "time_seconds outside the round length")


def check_result_method(fights: pd.DataFrame) -> list[Issue]:
    winners = fights.result.isin(["fighter_1", "fighter_2"])
    issues = _issue(
        "result_method", "error",
        fights[(fights.method == "CNC") & (fights.result != "no_contest")],
        "fight_id", "CNC fights that aren't no_contest",
    )
    issues += _issue(
        "result_method", "error",
        fights[(fights.method == "Overturned") & ~fights.result.isin(["no_contest", "draw"])],
        "fight_id", "Overturned fights that aren't no_contest or draw",
    )
    issues += _issue(
        "result_method", "error",
        fights[fights.method.isin(DECISIVE_METHODS) & ~winners],
        "fight_id", "KO/TKO or SUB fights without a winner",
    )
    issues += _issue(
        "result_method", "warning",
        fights[(fights.result == "no_contest") & ~fights.method.isin(NO_CONTEST_METHODS)],
        "fight_id", "no_contest fights with a method other than Overturned/CNC",
    )
    issues += _issue("result_method", "warning", fights[fights.result.isna()], "fight_id", "fights with no result")
    return issues


def validate(tables: dict[str, pd.DataFrame]) -> list[Issue]:
    """Run every data quality check and return the issues found."""
    fights, stats = tables[FIGHTS.name], tables[FIGHT_STATS.name]
    return [
        *check_events(tables[EVENTS.name]),
        *check_two_fighters(fights),
        *check_primary_keys(tables),
        *check_references(tables),
        *check_stat_values(stats),
        *check_round_sums(stats),
        *check_timing(fights),
        *check_result_method(fights),
    ]


def report(issues: list[Issue], tables: dict[str, pd.DataFrame]) -> bool:
    """Log a summary of `issues`. Returns True if there are no errors."""
    log.info("Validated %s", ", ".join(f"{len(df)} {name}" for name, df in tables.items()))
    for issue in issues:
        level = logging.ERROR if issue.severity == "error" else logging.WARNING
        log.log(level, "[%s] %d %s", issue.check, issue.count, issue.message)
    errors = sum(issue.severity == "error" for issue in issues)
    log.info("Validation finished: %d errors, %d warnings", errors, len(issues) - errors)
    return errors == 0
