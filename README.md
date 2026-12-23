# ufc-pred

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data pipeline

The scraper pulls completed UFC events from [UFCStats](http://ufcstats.com) and writes four tables to `data/raw/`:

```bash
python -m src.scraper backfill --limit 5              # 5 most recent events
python -m src.scraper backfill --since 2001-01-01     # everything from 2001 onwards
python -m src.scraper backfill                        # full history (~12k requests, a few hours)
python -m src.scraper validate                        # re-run data quality checks only
```

`backfill` runs events → fight details → fighters → validation, and exits non-zero if validation finds errors.

It's resumable. Every page is cached in `data/cache/html/`, results are upserted after each batch of events, and all writes are keyed on primary keys. An interrupted run can simply be restarted, and running twice produces identical output. The completed-events listing is the only page that's always refetched.

- An event only counts as completed once its date is at least 2 days before today's UTC date, so a card still running in US time is never scraped early.
- Incomplete pages are never cached: an event page with a bout that has no result yet, or a fight page with no fighter details. A partial copy already in the cache is refetched.
- A fight is only saved once it has been merged with its fight-details page, because the event page always lists the winner first. If that page fails to load, is empty, or lists different fighters, the fight and its stats are skipped (with a warning) and picked up on a later run.

| Flag | Default | Description |
| --- | --- | --- |
| `--since` | all | Only events on or after this date (`YYYY-MM-DD`) |
| `--limit` | all | Only the N most recent matching events |
| `--batch-size` | `10` | Events per upsert batch |
| `--delay` | `1.0` | Seconds between requests (minimum 1.0) |
| `--refresh` | off | Ignore the cache and refetch every page |
| `--cache-dir` | `data/cache/html` | Directory for cached HTML |
| `--out-dir` | `data/raw` | Directory for table CSVs (goes before the subcommand) |

The code in `src/scraper/` is split into three layers: `fetch.py` (rate-limited HTTP with retries and the cache), `parse*.py` (pure HTML → dataclass functions), and `load.py` (idempotent CSV upserts behind a `Loader` interface, so a database loader can be swapped in without touching the parsers).

## Data model

All joins use the stable hex IDs from UFCStats URLs. Names are for display only.

**events** (PK `event_id`): `event_name`, `event_date`, `location`, `scraped_at`

**fights** (PK `fight_id`, FK `event_id`)

| Column | Notes |
| --- | --- |
| `bout_order` | Position on the card, 1 = main event |
| `fighter_1_id`, `fighter_2_id` | Order as listed on the fight page (see below) |
| `result` | `fighter_1`, `fighter_2`, `draw` or `no_contest` |
| `method` | `KO/TKO`, `SUB`, `U-DEC`, `S-DEC`, `M-DEC`, `DQ`, `Overturned`, `CNC` or `Other` |
| `method_detail` | Raw finish detail, e.g. `Punches to Head On Ground`. Null for decisions |
| `round`, `time_seconds` | Round the fight ended in and time into that round |
| `total_fight_seconds` | Elapsed time, using the actual round lengths from `time_format` |
| `time_format`, `scheduled_rounds` | Raw format, e.g. `1 Rnd + 2OT (15-3-3)`. Overtime periods count as rounds |
| `weight_class`, `gender` | e.g. `Bantamweight` + `female`. Early events are `Open Weight` |
| `title_fight`, `catchweight` | Booleans |
| `referee`, `scraped_at` | |

**fight_stats** (PK `fight_id`, `fighter_id`, `round`): `round` 0 is fight totals, 1..n are per round. Columns are knockdowns, significant/total strikes, takedowns, submission attempts, reversals, control time in seconds, and significant strikes by target (head/body/leg) and position (distance/clinch/ground). Every "X of Y" stat is split into `_landed` and `_attempted`. Stats UFCStats doesn't have are null, and some early fights have no rows at all.

**fighters** (PK `fighter_id`): `name`, `nickname`, `height_cm`, `reach_cm`, `stance`, `dob`, `scraped_at`

### Validation

`validate` checks that every fight has two distinct fighters, primary keys are unique, foreign keys resolve, landed ≤ attempted with no negative stats, the round is within `scheduled_rounds`, time is within the round length, and the result is consistent with the method. Per-round stats not summing to the round-0 totals is logged as a warning rather than an error.

### Leakage rules

- **Fighter profiles only contribute static attributes.** UFCStats profile pages also show career records and averages (wins/losses, strikes per minute, takedown accuracy), but those are snapshots as of the scrape date. They include fights that happened after any given historical bout, so they are deliberately never scraped. Pre-fight form has to be rebuilt from `fights` and `fight_stats` using only bouts before the fight date.
- **Fighter order is not random.** UFCStats lists the winner first on event pages, and also on fight pages for older bouts (every 1993–2002 fight checked). `fighter_1` therefore wins almost every early fight. Models must not learn from position, so randomise or mirror the fighter order when building features.
- Train/test splits must be temporal, by `event_date`.

## Tests

```bash
pytest
```

All tests run against saved pages in `tests/fixtures/` and never hit the network.
