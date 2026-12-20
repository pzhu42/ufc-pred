import argparse
import logging
from datetime import date
from pathlib import Path

from .fetch import CACHE_DIR, MIN_DELAY, UFCStatsClient
from .load import OUTPUT_DIR, CsvLoader, Loader
from .models import EVENTS, FIGHTS, EventListing
from .parse import parse_event, parse_event_list, parse_fights
from .urls import EVENTS_URL

log = logging.getLogger(__name__)


def get_completed_events(client: UFCStatsClient, limit: int | None = None) -> list[EventListing]:
    """Return completed events (dated before today), newest first. The listing itself is never cached."""
    today = date.today().isoformat()
    listings = parse_event_list(client.get(EVENTS_URL, use_cache=False).html)
    completed = [e for e in listings if e.event_date and e.event_date < today]
    return completed[:limit] if limit else completed


def scrape_events(client: UFCStatsClient, loader: Loader, limit: int | None = None) -> None:
    """Scrape events and their bouts from the event pages and upsert them via `loader`."""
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

    loader.upsert(EVENTS, events)
    loader.upsert(FIGHTS, fights)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape completed UFC events and bouts from ufcstats.com")
    parser.add_argument("--limit", type=int, default=None, help="only scrape the N most recent events")
    parser.add_argument("--delay", type=float, default=MIN_DELAY, help="seconds between requests (min 1.0)")
    parser.add_argument("--refresh", action="store_true", help="ignore the HTML cache and refetch every page")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    client = UFCStatsClient(delay=args.delay, cache_dir=args.cache_dir, refresh=args.refresh)
    scrape_events(client, CsvLoader(args.out_dir), args.limit)


if __name__ == "__main__":
    main()
