import argparse
import logging
from datetime import date
from pathlib import Path

from .fetch import CACHE_DIR, MIN_DELAY, UFCStatsClient
from .load import OUTPUT_DIR, CsvLoader, Loader
from .models import EVENTS, FIGHT_STATS, FIGHTS, Event, EventListing, Fight, FightStats
from .parse import parse_event, parse_event_list, parse_fights
from .parse_fight import merge_fight_detail, parse_fight_detail, parse_fight_stats
from .urls import EVENTS_URL

log = logging.getLogger(__name__)


def get_completed_events(client: UFCStatsClient, limit: int | None = None) -> list[EventListing]:
    """Return completed events (dated before today), newest first. The listing itself is never cached."""
    today = date.today().isoformat()
    listings = parse_event_list(client.get(EVENTS_URL, use_cache=False).html)
    completed = [e for e in listings if e.event_date and e.event_date < today]
    return completed[:limit] if limit else completed


def scrape_events(client: UFCStatsClient, limit: int | None = None) -> tuple[list[Event], list[Fight]]:
    """Scrape events and their bouts from the event pages."""
    listings = get_completed_events(client, limit)
    log.info("Found %d completed events", len(listings))

    events, fights = [], []
    for i, listing in enumerate(listings, 1):
        try:
            page = client.get(listing.url)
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
    """Enrich each fight from its fight-details page and collect its per-fighter stats."""
    enriched, stats = [], []
    for i, fight in enumerate(fights, 1):
        try:
            page = client.get(f"/fight-details/{fight.fight_id}")
            detail = parse_fight_detail(page.html, fight.fight_id)
            fight_stats = parse_fight_stats(page.html, fight.fight_id)
        except Exception:
            log.exception("Failed to scrape fight %s", fight.fight_id)
            enriched.append(fight)
            continue
        enriched.append(merge_fight_detail(fight, detail) if detail else fight)
        stats.extend(fight_stats)
        if i % 25 == 0 or i == len(fights):
            log.info("Fight details [%d/%d]", i, len(fights))
    return enriched, stats


def run(client: UFCStatsClient, loader: Loader, limit: int | None = None) -> None:
    """Scrape events, bouts and fight details, then upsert all three tables."""
    events, fights = scrape_events(client, limit)
    fights, stats = scrape_fight_details(client, fights)
    loader.upsert(EVENTS, events)
    loader.upsert(FIGHTS, fights)
    loader.upsert(FIGHT_STATS, stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape completed UFC events, bouts and fight stats from ufcstats.com")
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
