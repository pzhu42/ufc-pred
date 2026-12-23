import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from .fetch import CACHE_DIR, MIN_DELAY, UFCStatsClient
from .load import OUTPUT_DIR, CsvLoader
from .ufcstats import EmptyListingError, backfill
from .validate import load_tables, report, validate

log = logging.getLogger("src.scraper")


def _iso_date(raw: str) -> str:
    return date.fromisoformat(raw).isoformat()


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.scraper", description="UFCStats scraping pipeline")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="directory for table CSVs")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("backfill", help="scrape events, fight details and fighters, then validate")
    run.add_argument("--since", type=_iso_date, default=None, help="only events on or after this date (YYYY-MM-DD)")
    run.add_argument("--limit", type=_positive_int, default=None, help="only the N most recent matching events")
    run.add_argument("--batch-size", type=_positive_int, default=10, help="events per upsert batch")
    run.add_argument("--delay", type=float, default=MIN_DELAY, help="seconds between requests (min 1.0)")
    run.add_argument("--refresh", action="store_true", help="ignore the HTML cache and refetch every page")
    run.add_argument("--cache-dir", type=Path, default=CACHE_DIR)

    commands.add_parser("validate", help="run data quality checks on the stored tables")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    complete = True
    if args.command == "backfill":
        client = UFCStatsClient(delay=args.delay, cache_dir=args.cache_dir, refresh=args.refresh)
        try:
            summary = backfill(
                client, CsvLoader(args.out_dir), since=args.since, limit=args.limit, batch_size=args.batch_size
            )
            complete = not summary.has_skips
        except EmptyListingError as e:
            log.error("%s", e)
            complete = False

    tables = load_tables(args.out_dir)
    valid = report(validate(tables), tables)
    return 0 if complete and valid else 1


if __name__ == "__main__":
    sys.exit(main())
