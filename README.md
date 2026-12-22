# ufc-pred

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Scraping

Scrape completed UFC events, bouts, per-round fight stats and fighter profiles from [UFCStats](http://ufcstats.com) into `data/raw/events.csv`, `data/raw/fights.csv`, `data/raw/fight_stats.csv` and `data/raw/fighters.csv`:

```bash
python -m src.scraper.ufcstats --limit 5   # 5 most recent events
python -m src.scraper.ufcstats             # full history
```

Pages are cached in `data/cache/html/`, so re-runs only fetch what's new. Writes are upserts keyed on IDs, so running twice produces identical output.

- An event only counts as completed once its date is at least 2 days before today's UTC date, so a card still running in US time is never scraped early.
- Incomplete pages are never cached: an event page with a bout that has no result yet, or a fight page with no fighter details. A partial copy already in the cache is refetched.
- A fight is only saved once it has been merged with its fight-details page, because the event page always lists the winner first. If that page fails to load, is empty, or lists different fighters, the fight and its stats are skipped (with a warning) and picked up on a later run.

| Flag | Default | Description |
| --- | --- | --- |
| `--limit` | all | Only scrape the N most recent events |
| `--delay` | `1.0` | Seconds between requests (minimum 1.0) |
| `--refresh` | off | Ignore the cache and refetch every page |
| `--out-dir` | `data/raw` | Directory for output CSVs |
| `--cache-dir` | `data/cache/html` | Directory for cached HTML |

## Tests

```bash
pytest
```

Parser tests run against saved pages in `tests/fixtures/` and never hit the network.
