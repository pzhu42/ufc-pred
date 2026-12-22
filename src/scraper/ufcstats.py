import argparse
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .fetch import CACHE_DIR, MIN_DELAY, UFCStatsClient
from .load import OUTPUT_DIR, CsvLoader, Loader
from .models import EVENTS, FIGHT_STATS, FIGHTERS, FIGHTS, Event, EventListing, Fight, Fighter, FightStats
from .parse import is_event_complete, parse_event, parse_event_list, parse_fights
from .parse_fight import has_fight_details, merge_fight_detail, parse_fight_detail, parse_fight_stats
from .parse_fighter import parse_fighter
from .urls import EVENTS_URL

COMPLETED_EVENT_LAG_DAYS = 2

log = logging.getLogger(__name__)


def get_completed_events(
    client: UFCStatsClient, limit: int | None = None, today: date | None = None
) -> list[EventListing]:
    """Return completed events, newest first. The listing itself is never cached.

    An event counts as completed once its date is at least COMPLETED_EVENT_LAG_DAYS before today's UTC date,
    so events still running in US time zones are never picked up early.
    """
    today = today or datetime.now(timezone.utc).date()
    cutoff = (today - timedelta(days=COMPLETED_EVENT_LAG_DAYS)).isoformat()
    listings = parse_event_list(client.get(EVENTS_URL, use_cache=False).html)
    completed = [e for e in listings if e.event_date and e.event_date <= cutoff]
    return completed[:limit] if limit else completed


def scrape_events(client: UFCStatsClient, limit: int | None = None) -> tuple[list[Event], list[Fight]]:
    """Scrape events and their bouts from the event pages."""
    listings = get_completed_events(client, limit)
    log.info("Found %d completed events", len(listings))

    events, fights = [], []
    for i, listing in enumerate(listings, 1):
        try:
            page = client.get(listing.url, is_final=is_event_complete)
            event = parse_event(page.html, listing.event_id, page.fetched_at)
            bouts = parse_fights(page.html, listing.event_id, page.fetched_at)
        except Exception:
            log.exception("Failed to scrape %s", listing.url)
            continue
        events.append(event)
        fights.extend(bouts)
        log.info("[%d/%d] %s: %d bouts", i, len(listings), event.event_name, len(bouts))
    return events, fights


def scrape_fight_details(client: UFCStatsClient, fights: list[Fight]) -> tuple[list[Fight], list[FightStats]]:
    """Enrich each fight from its fight-details page and collect its per-fighter stats.

    Fights that can't be merged with their details page are dropped along with their stats: the event page lists
    the winner first, so saving them unmerged would leak the result and could overwrite a good row.
    """
    enriched, stats = [], []
    skipped = 0
    for i, fight in enumerate(fights, 1):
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
        if i % 25 == 0 or i == len(fights):
            log.info("Fight details [%d/%d]", i, len(fights))
    if skipped:
        log.warning("Skipped %d of %d fights that could not be merged with their details page", skipped, len(fights))
    return enriched, stats


def scrape_fighters(client: UFCStatsClient, fights: list[Fight]) -> list[Fighter]:
    """Scrape static profile attributes for every fighter appearing in `fights`."""
    fighter_ids = sorted({fid for f in fights for fid in (f.fighter_1_id, f.fighter_2_id)})
    fighters = []
    for i, fighter_id in enumerate(fighter_ids, 1):
        try:
            page = client.get(f"/fighter-details/{fighter_id}")
            fighter = parse_fighter(page.html, fighter_id, page.fetched_at)
        except Exception:
            log.exception("Failed to scrape fighter %s", fighter_id)
            continue
        if fighter:
            fighters.append(fighter)
        if i % 25 == 0 or i == len(fighter_ids):
            log.info("Fighters [%d/%d]", i, len(fighter_ids))
    return fighters


def run(client: UFCStatsClient, loader: Loader, limit: int | None = None) -> None:
    """Scrape events, bouts, fight details and fighters, then upsert all four tables."""
    events, fights = scrape_events(client, limit)
    fights, stats = scrape_fight_details(client, fights)
    fighters = scrape_fighters(client, fights)
    loader.upsert(EVENTS, events)
    loader.upsert(FIGHTS, fights)
    loader.upsert(FIGHT_STATS, stats)
    loader.upsert(FIGHTERS, fighters)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape completed UFC events, bouts, fight stats and fighters from ufcstats.com")
    parser.add_argument("--limit", type=int, default=None, help="only scrape the N most recent events")
    parser.add_argument("--delay", type=float, default=MIN_DELAY, help="seconds between requests (min 1.0)")
    parser.add_argument("--refresh", action="store_true", help="ignore the HTML cache and refetch every page")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    client = UFCStatsClient(delay=args.delay, cache_dir=args.cache_dir, refresh=args.refresh)
    run(client, CsvLoader(args.out_dir), args.limit)


if __name__ == "__main__":
    main()
