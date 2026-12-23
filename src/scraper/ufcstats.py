import logging
from datetime import date, datetime, timedelta, timezone

from .fetch import UFCStatsClient
from .load import Loader
from .models import EVENTS, FIGHT_STATS, FIGHTERS, FIGHTS, Event, EventListing, Fight, Fighter, FightStats
from .parse import is_event_complete, parse_event, parse_event_list, parse_fights
from .parse_fight import has_fight_details, merge_fight_detail, parse_fight_detail, parse_fight_stats
from .parse_fighter import has_fighter_profile, parse_fighter
from .urls import EVENTS_URL

COMPLETED_EVENT_LAG_DAYS = 2

log = logging.getLogger(__name__)


def get_completed_events(
    client: UFCStatsClient, since: str | None = None, limit: int | None = None, today: date | None = None
) -> list[EventListing]:
    """Return completed events on or after `since`, newest first. The listing itself is never cached.

    An event counts as completed once its date is at least COMPLETED_EVENT_LAG_DAYS before today's UTC date,
    so events still running in US time zones are never picked up early.
    """
    today = today or datetime.now(timezone.utc).date()
    cutoff = (today - timedelta(days=COMPLETED_EVENT_LAG_DAYS)).isoformat()
    listings = parse_event_list(client.get(EVENTS_URL, use_cache=False).html)
    completed = [e for e in listings if e.event_date and e.event_date <= cutoff and (not since or e.event_date >= since)]
    return completed[:limit] if limit is not None else completed


def scrape_events(client: UFCStatsClient, listings: list[EventListing]) -> tuple[list[Event], list[Fight]]:
    """Scrape events and their bouts from the event pages."""
    events, fights = [], []
    for listing in listings:
        try:
            page = client.get(listing.url, is_final=is_event_complete)
            event = parse_event(page.html, listing.event_id, page.fetched_at)
            bouts = parse_fights(page.html, listing.event_id, page.fetched_at)
        except Exception:
            log.exception("Failed to scrape %s", listing.url)
            continue
        events.append(event)
        fights.extend(bouts)
        log.info("%s (%s): %d bouts", event.event_name, event.event_date, len(bouts))
    return events, fights


def scrape_fight_details(client: UFCStatsClient, fights: list[Fight]) -> tuple[list[Fight], list[FightStats]]:
    """Enrich each fight from its fight-details page and collect its per-fighter stats.

    Fights that can't be merged with their details page are dropped along with their stats: the event page lists
    the winner first, so saving them unmerged would leak the result and could overwrite a good row.
    """
    enriched, stats = [], []
    skipped = 0
    for fight in fights:
        try:
            page = client.get(f"/fight-details/{fight.fight_id}", is_final=has_fight_details)
            detail = parse_fight_detail(page.html, fight.fight_id)
            merged = merge_fight_detail(fight, detail) if detail else None
            fight_stats = parse_fight_stats(page.html, fight.fight_id) if merged else []
        except Exception:
            log.exception("Failed to scrape fight %s", fight.fight_id)
            merged = None
        if merged is None:
            skipped += 1
        else:
            enriched.append(merged)
            stats.extend(fight_stats)
    if skipped:
        log.warning("Skipped %d of %d fights that could not be merged with their details page", skipped, len(fights))
    return enriched, stats


def scrape_fighters(client: UFCStatsClient, fighter_ids: list[str]) -> list[Fighter]:
    """Scrape static profile attributes for each fighter."""
    fighters = []
    for i, fighter_id in enumerate(fighter_ids, 1):
        try:
            page = client.get(f"/fighter-details/{fighter_id}", is_final=has_fighter_profile)
            fighter = parse_fighter(page.html, fighter_id, page.fetched_at)
        except Exception:
            log.exception("Failed to scrape fighter %s", fighter_id)
            continue
        if fighter:
            fighters.append(fighter)
        if i % 100 == 0 or i == len(fighter_ids):
            log.info("Fighters [%d/%d]", i, len(fighter_ids))
    return fighters


def backfill(
    client: UFCStatsClient,
    loader: Loader,
    since: str | None = None,
    limit: int | None = None,
    batch_size: int = 10,
) -> None:
    """Scrape events -> fight details -> fighters, upserting after every batch of events.

    Interrupted runs resume cheaply: pages already fetched come from the cache and upserts are idempotent.
    """
    listings = get_completed_events(client, since, limit)
    log.info("Backfilling %d completed events%s", len(listings), f" since {since}" if since else "")

    for start in range(0, len(listings), batch_size):
        batch = listings[start : start + batch_size]
        events, fights = scrape_events(client, batch)
        fights, stats = scrape_fight_details(client, fights)
        loader.upsert(EVENTS, events)
        loader.upsert(FIGHTS, fights)
        loader.upsert(FIGHT_STATS, stats)
        log.info("Events [%d/%d] done", start + len(batch), len(listings))

    stored = loader.read(FIGHTS)
    fighter_ids = sorted({row[col] for row in stored for col in ("fighter_1_id", "fighter_2_id") if row[col]})
    loader.upsert(FIGHTERS, scrape_fighters(client, fighter_ids))
