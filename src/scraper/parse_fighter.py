import logging
import re
from datetime import datetime

from .models import Fighter
from .parse import _soup, _text

log = logging.getLogger(__name__)

HEIGHT_RE = re.compile(r"^(\d+)'\s*(\d+)\"$")
INCHES_RE = re.compile(r"^(\d+(?:\.\d+)?)\"$")
CM_PER_INCH = 2.54


def _missing(raw: str) -> bool:
    return not raw.strip("- ")


def parse_height_cm(raw: str) -> float | None:
    """Convert e.g. 6' 4\" to centimetres."""
    if _missing(raw):
        return None
    match = HEIGHT_RE.match(raw.strip())
    if not match:
        log.warning("Unparseable height: %r", raw)
        return None
    return round((int(match.group(1)) * 12 + int(match.group(2))) * CM_PER_INCH, 1)


def parse_reach_cm(raw: str) -> float | None:
    """Convert e.g. 80\" to centimetres."""
    if _missing(raw):
        return None
    match = INCHES_RE.match(raw.strip())
    if not match:
        log.warning("Unparseable reach: %r", raw)
        return None
    return round(float(match.group(1)) * CM_PER_INCH, 1)


def parse_dob(raw: str) -> str | None:
    """Convert e.g. 'Jul 22, 1989' to an ISO date string."""
    if _missing(raw):
        return None
    try:
        return datetime.strptime(raw.strip(), "%b %d, %Y").date().isoformat()
    except ValueError:
        log.warning("Unparseable DOB: %r", raw)
        return None


def has_fighter_profile(html: str) -> bool:
    return bool(_text(_soup(html).select_one("span.b-content__title-highlight")))


def parse_fighter(html: str, fighter_id: str, scraped_at: str) -> Fighter | None:
    """Parse static attributes from a fighter profile. Career record and averages are deliberately ignored."""
    soup = _soup(html)
    name = _text(soup.select_one("span.b-content__title-highlight"))
    if not name:
        log.warning("Fighter %s has no name", fighter_id)
        return None

    attrs = {}
    for item in soup.select("div.b-list__info-box_style_small-width li.b-list__box-list-item"):
        label = item.select_one("i.b-list__box-item-title")
        if not label:
            continue
        key = _text(label).rstrip(":").lower()
        label.extract()
        attrs[key] = _text(item)

    stance = attrs.get("stance", "")
    return Fighter(
        fighter_id=fighter_id,
        name=name,
        nickname=_text(soup.select_one("p.b-content__Nickname")) or None,
        height_cm=parse_height_cm(attrs.get("height", "")),
        reach_cm=parse_reach_cm(attrs.get("reach", "")),
        stance=None if _missing(stance) else stance,
        dob=parse_dob(attrs.get("dob", "")),
        scraped_at=scraped_at,
    )
