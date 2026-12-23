import logging
import re
from dataclasses import replace

from bs4 import Tag

from .models import Fight, FightDetail, FightStats, Result
from .parse import _soup, _text, extract_id, parse_int, parse_time

log = logging.getLogger(__name__)

ROUND_HEADER_RE = re.compile(r"^Round (\d+)$")
ROUND_LENGTHS_RE = re.compile(r"\(([\d-]+)\)")
STATUS_RESULTS: dict[tuple[str, str], Result] = {
    ("W", "L"): "fighter_1",
    ("L", "W"): "fighter_2",
    ("D", "D"): "draw",
    ("NC", "NC"): "no_contest",
}
TOTALS_COLUMNS = ("kd", "sig_str", None, "total_str", "td", None, "sub_att", "reversals", "ctrl_seconds")
SIG_COLUMNS = ("sig_str", None, "head", "body", "leg", "distance", "clinch", "ground")
COUNT_FIELDS = {"kd", "sub_att", "reversals"}


def parse_round_lengths(time_format: str) -> list[int] | None:
    """Return each round's length in seconds, e.g. '1 Rnd + 2OT (15-3-3)' -> [900, 180, 180]."""
    match = ROUND_LENGTHS_RE.search(time_format or "")
    if not match:
        return None
    return [int(minutes) * 60 for minutes in match.group(1).split("-") if minutes]


def parse_scheduled_rounds(time_format: str) -> int | None:
    """Scheduled periods including overtimes, since ufcstats numbers overtime as extra rounds."""
    lengths = parse_round_lengths(time_format)
    if lengths:
        return len(lengths)
    if (time_format or "").strip().lower() == "no time limit":
        return 1
    if time_format:
        log.warning("Unknown time format: %r", time_format)
    return None


def total_fight_seconds(time_format: str, round: int | None, time_seconds: int | None) -> int | None:
    """Elapsed fight time: full length of every completed round plus time into the final round."""
    if round is None or time_seconds is None:
        return None
    if round == 1:
        return time_seconds
    lengths = parse_round_lengths(time_format)
    if not lengths or round > len(lengths):
        log.warning("Cannot compute total time for round %d with format %r", round, time_format)
        return None
    return sum(lengths[: round - 1]) + time_seconds


def _parse_of(raw: str) -> tuple[int | None, int | None]:
    parts = raw.split(" of ")
    if len(parts) != 2:
        return None, None
    return parse_int(parts[0]), parse_int(parts[1])


def _parse_ctrl(raw: str) -> int | None:
    return None if not raw.strip("- ") else parse_time(raw)


def _labelled_fields(content: Tag) -> dict[str, str]:
    fields = {}
    for item in content.select("i.b-fight-details__text-item, i.b-fight-details__text-item_first"):
        label = item.select_one("i.b-fight-details__label")
        if label:
            key = _text(label).rstrip(":").lower()
            fields[key] = _text(item).removeprefix(_text(label)).strip()
    return fields


def _details_text(content: Tag) -> str | None:
    for paragraph in content.select("p.b-fight-details__text"):
        label = paragraph.select_one("i.b-fight-details__label")
        if label and _text(label) == "Details:":
            text = " ".join(paragraph.find_all(string=True, recursive=False))
            return " ".join(text.split()) or None
    return None


def has_fight_details(html: str) -> bool:
    """True if the page contains the fighter header blocks of a fight-details page."""
    return _soup(html).select_one("div.b-fight-details__person") is not None


def parse_fight_detail(html: str, fight_id: str) -> FightDetail | None:
    """Parse the header of a fight-details page: corner order, result, timing, referee and finish detail."""
    soup = _soup(html)
    people = soup.select("div.b-fight-details__person")
    fighter_ids = [extract_id(p.select_one("a").get("href", ""), "fighter") if p.select_one("a") else None for p in people]
    if len(fighter_ids) != 2 or not all(fighter_ids):
        log.warning("Fight %s does not have two fighter links", fight_id)
        return None

    statuses = tuple(_text(p.select_one("i.b-fight-details__person-status")).upper() for p in people)
    result = STATUS_RESULTS.get(statuses)
    if result is None:
        log.warning("Unknown result statuses %s for fight %s", statuses, fight_id)

    content = soup.select_one("div.b-fight-details__content")
    fields = _labelled_fields(content) if content else {}
    method = fields.get("method", "")
    time_format = fields.get("time format") or None
    round = parse_int(fields.get("round", ""))
    time_seconds = parse_time(fields.get("time", ""))

    return FightDetail(
        fight_id=fight_id,
        fighter_1_id=fighter_ids[0],
        fighter_2_id=fighter_ids[1],
        result=result,
        method_detail=None if method.startswith("Decision") or not content else _details_text(content),
        round=round,
        time_seconds=time_seconds,
        total_fight_seconds=total_fight_seconds(time_format or "", round, time_seconds),
        time_format=time_format,
        scheduled_rounds=parse_scheduled_rounds(time_format or ""),
        referee=fields.get("referee") or None,
    )


def merge_fight_detail(fight: Fight, detail: FightDetail) -> Fight | None:
    """Overlay fight-page data onto an event-page Fight, switching to the fight page's corner order.

    Returns None if the pages disagree on the fighters, since the event page's winner-first order can't be trusted alone.
    """
    if {fight.fighter_1_id, fight.fighter_2_id} != {detail.fighter_1_id, detail.fighter_2_id}:
        log.warning("Fighter mismatch between event and fight page for %s", fight.fight_id)
        return None

    return replace(
        fight,
        fighter_1_id=detail.fighter_1_id,
        fighter_2_id=detail.fighter_2_id,
        result=detail.result,
        method_detail=detail.method_detail or fight.method_detail,
        round=detail.round if detail.round is not None else fight.round,
        time_seconds=detail.time_seconds if detail.time_seconds is not None else fight.time_seconds,
        total_fight_seconds=detail.total_fight_seconds,
        time_format=detail.time_format,
        scheduled_rounds=detail.scheduled_rounds,
        referee=detail.referee,
    )


def _stat_values(cell: Tag) -> list[str]:
    return [_text(p) for p in cell.select("p")]


def _parse_stats_row(row: Tag, columns: tuple[str | None, ...]) -> dict[str, dict[str, int | None]]:
    cells = row.select("td")
    if len(cells) != len(columns) + 1:
        log.warning("Unexpected stats row with %d columns", len(cells))
        return {}

    fighter_ids = [extract_id(a.get("href", ""), "fighter") for a in cells[0].select("a")]
    stats: dict[str, dict[str, int | None]] = {fid: {} for fid in fighter_ids if fid}
    for column, cell in zip(columns, cells[1:]):
        if column is None:
            continue
        for fid, raw in zip(fighter_ids, _stat_values(cell)):
            if not fid:
                continue
            if column == "ctrl_seconds":
                stats[fid][column] = _parse_ctrl(raw)
            elif column in COUNT_FIELDS:
                stats[fid][column] = parse_int(raw)
            else:
                stats[fid][f"{column}_landed"], stats[fid][f"{column}_attempted"] = _parse_of(raw)
    return stats


def _parse_stats_table(table: Tag, columns: tuple[str | None, ...]) -> dict[tuple[str, int], dict]:
    """Return {(fighter_id, round): stats}; round 0 for totals tables, 1..n for per-round tables."""
    rows: dict[tuple[str, int], dict] = {}
    current_round = 0
    for tr in table.select("tr"):
        header = ROUND_HEADER_RE.match(_text(tr.select_one("th"))) if tr.select_one("th") else None
        if header:
            current_round = int(header.group(1))
            continue
        if not tr.select("td"):
            continue
        for fighter_id, values in _parse_stats_row(tr, columns).items():
            rows.setdefault((fighter_id, current_round), {}).update(values)
    return rows


def parse_fight_stats(html: str, fight_id: str) -> list[FightStats]:
    """Parse totals (round 0) and per-round stats for both fighters from the totals and significant-strike tables."""
    merged: dict[tuple[str, int], dict] = {}
    for table in _soup(html).select("table"):
        headers = [_text(th) for th in table.select("thead th")]
        if "KD" in headers:
            columns = TOTALS_COLUMNS
        elif "Head" in headers:
            columns = SIG_COLUMNS
        else:
            continue
        for key, values in _parse_stats_table(table, columns).items():
            merged.setdefault(key, {}).update(values)

    if not merged:
        log.info("No stats available for fight %s", fight_id)
    return [
        FightStats(fight_id=fight_id, fighter_id=fighter_id, round=round, **values)
        for (fighter_id, round), values in sorted(merged.items(), key=lambda item: (item[0][1], item[0][0]))
    ]
