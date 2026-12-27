import logging
import re
from dataclasses import dataclass
from datetime import datetime

from bs4 import BeautifulSoup, Tag

from .models import METHODS, Event, EventListing, Fight, Gender, Result
from .urls import canonical_url

log = logging.getLogger(__name__)

ID_RE = re.compile(r"/(event|fight|fighter)-details/([0-9a-f]+)")
TIME_RE = re.compile(r"^(\d+):([0-5]\d)$")
DIVISIONS = (
    "Light Heavyweight",
    "Super Heavyweight",
    "Heavyweight",
    "Middleweight",
    "Welterweight",
    "Lightweight",
    "Featherweight",
    "Bantamweight",
    "Flyweight",
    "Strawweight",
    "Open Weight",
)
DIVISION_RE = re.compile(r"\b(" + "|".join(DIVISIONS) + r")\b", re.IGNORECASE)
CATCHWEIGHT_RE = re.compile(r"\bcatch\s?weight\b", re.IGNORECASE)
METHOD_LOOKUP = {m.upper(): m for m in METHODS}
FLAG_RESULTS: dict[tuple[str, ...], Result] = {
    ("win",): "fighter_1",
    ("draw", "draw"): "draw",
    ("nc", "nc"): "no_contest",
}


@dataclass(frozen=True)
class WeightClass:
    weight_class: str | None
    gender: Gender
    title_fight: bool
    catchweight: bool


def _text(el: Tag | None) -> str:
    return " ".join(el.get_text(" ", strip=True).split()) if el else ""


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def extract_id(url: str, kind: str) -> str | None:
    """Return the hex ID from a ufcstats `/{kind}-details/<id>` URL, or None if it doesn't match."""
    match = ID_RE.search(url or "")
    return match.group(2) if match and match.group(1) == kind else None


def parse_date(raw: str) -> str | None:
    """Convert e.g. 'December 12, 2026' to an ISO date string."""
    try:
        return datetime.strptime(raw.strip(), "%B %d, %Y").date().isoformat()
    except ValueError:
        log.warning("Unparseable date: %r", raw)
        return None


def parse_time(raw: str) -> int | None:
    """Convert 'M:SS' (minutes may exceed 59 in early events) to seconds."""
    match = TIME_RE.match(raw.strip())
    if not match:
        if raw.strip():
            log.warning("Unparseable time: %r", raw)
        return None
    return int(match.group(1)) * 60 + int(match.group(2))


def parse_int(raw: str) -> int | None:
    raw = raw.strip()
    return int(raw) if raw.isdigit() else None


def normalize_method(raw: str) -> str | None:
    """Map a raw method string to one of METHODS; unknown values become 'Other'."""
    raw = raw.strip()
    if not raw:
        return None
    method = METHOD_LOOKUP.get(raw.upper())
    if method is None:
        log.warning("Unknown method %r, mapping to Other", raw)
        return "Other"
    return method


def normalize_weight_class(raw: str) -> WeightClass:
    """Parse labels like 'Lightweight', "Women's Strawweight" or 'UFC Lightweight Title Bout'."""
    gender: Gender = "female" if re.search(r"\bwomen'?s\b", raw, re.IGNORECASE) else "male"
    title_fight = bool(re.search(r"\btitle\b", raw, re.IGNORECASE))

    if CATCHWEIGHT_RE.search(raw):
        return WeightClass("Catch Weight", gender, title_fight, True)

    match = DIVISION_RE.search(raw)
    if not match:
        if raw.strip():
            log.warning("Unknown weight class: %r", raw)
        return WeightClass(None, gender, title_fight, False)

    division = next(d for d in DIVISIONS if d.lower() == match.group(1).lower())
    return WeightClass(division, gender, title_fight, False)


def parse_event_list(html: str) -> list[EventListing]:
    """Parse the completed-events listing, newest first."""
    listings = []
    for row in _soup(html).select("tr.b-statistics__table-row"):
        link = row.select_one("a.b-link")
        event_id = extract_id(link.get("href", ""), "event") if link else None
        if not event_id:
            continue
        listings.append(
            EventListing(
                event_id=event_id,
                url=canonical_url(link["href"]),
                event_name=_text(link),
                event_date=parse_date(_text(row.select_one("span.b-statistics__date"))),
            )
        )
    return listings


def parse_event(html: str, event_id: str, scraped_at: str) -> Event:
    """Parse event metadata (name, date, location) from an event-details page."""
    soup = _soup(html)
    info = {}
    for item in soup.select("li.b-list__box-list-item"):
        label = item.select_one("i.b-list__box-item-title")
        if not label:
            continue
        key = _text(label).rstrip(":").lower()
        label.extract()
        info[key] = _text(item)

    return Event(
        event_id=event_id,
        event_name=_text(soup.select_one("span.b-content__title-highlight")),
        event_date=parse_date(info["date"]) if info.get("date") else None,
        location=info.get("location") or None,
        scraped_at=scraped_at,
    )


def count_bout_rows(html: str) -> int:
    return len(_soup(html).select("tbody tr.b-fight-details__table-row"))


def is_event_complete(html: str) -> bool:
    """True only if the event page lists at least one bout and every bout has a result flag."""
    rows = _soup(html).select("tbody tr.b-fight-details__table-row")
    return bool(rows) and all(row.select_one("i.b-flag__text") for row in rows)


def parse_fights(html: str, event_id: str, scraped_at: str, upcoming: bool = False) -> list[Fight]:
    """Parse every bout on an event-details page in card order (bout_order 1 = main event).

    By default only bouts with a result are kept. With `upcoming`, only bouts without one are kept, with no result.
    """
    rows = _soup(html).select("tbody tr.b-fight-details__table-row")
    fights = []
    for bout_order, row in enumerate(rows, 1):
        fight = _parse_fight_row(row, event_id, bout_order, scraped_at, upcoming)
        if fight:
            fights.append(fight)
    return fights


def fighter_names(html: str) -> dict[str, str]:
    """Fighter ID to name for every fighter linked from an event page's bouts."""
    links = _soup(html).select("tbody tr.b-fight-details__table-row td:nth-of-type(2) a")
    return {fid: _text(a) for a in links if (fid := extract_id(a.get("href", ""), "fighter"))}


def _parse_fight_row(row: Tag, event_id: str, bout_order: int, scraped_at: str, upcoming: bool) -> Fight | None:
    cols = row.select("td")
    fight_id = extract_id(row.get("data-href", ""), "fight")
    if len(cols) < 10 or not fight_id:
        log.warning("Skipping malformed bout row %d on event %s", bout_order, event_id)
        return None

    flags = tuple(_text(f).lower() for f in cols[0].select("i.b-flag__text"))
    if bool(flags) == upcoming:
        log.info("Skipping bout %s: %s", fight_id, "already has a result" if upcoming else "no result yet")
        return None
    result = FLAG_RESULTS.get(flags)
    if result is None and not upcoming:
        log.warning("Unknown result flags %s for bout %s", flags, fight_id)

    fighter_ids = [extract_id(a.get("href", ""), "fighter") for a in cols[1].select("a")]
    if len(fighter_ids) != 2 or not all(fighter_ids):
        log.warning("Bout %s does not have two fighter links", fight_id)
        return None

    weight_cell = cols[6].select_one("p")
    weight = normalize_weight_class(next(weight_cell.stripped_strings, "") if weight_cell else "")
    method_cells = cols[7].select("p")

    return Fight(
        fight_id=fight_id,
        event_id=event_id,
        bout_order=bout_order,
        fighter_1_id=fighter_ids[0],
        fighter_2_id=fighter_ids[1],
        result=result,
        method=normalize_method(_text(method_cells[0])) if method_cells else None,
        method_detail=(_text(method_cells[1]) or None) if len(method_cells) > 1 else None,
        round=parse_int(_text(cols[8])),
        time_seconds=parse_time(_text(cols[9])),
        weight_class=weight.weight_class,
        gender=weight.gender,
        title_fight=weight.title_fight or bool(cols[6].select('img[alt="Title fight"]')),
        catchweight=weight.catchweight,
        scraped_at=scraped_at,
    )
