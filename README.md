# ufc-pred

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Scraping

Scrape completed UFC events from [UFCStats](http://ufcstats.com) into `data/raw/fights.csv`:

```bash
python -m src.scraper.ufcstats --limit 5   # 5 most recent events
python -m src.scraper.ufcstats             # full history
```

| Flag | Default | Description |
| --- | --- | --- |
| `--limit` | all | Only scrape the N most recent events |
| `--delay` | `1.0` | Seconds between requests |
| `--output` | `data/raw/fights.csv` | Output CSV path |
