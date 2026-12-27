import argparse
import csv
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from ..scraper.fetch import MIN_DELAY, UFCStatsClient
from ..scraper.load import OUTPUT_DIR as RAW_DIR
from ..scraper.models import EVENTS, FIGHTERS, FIGHTS, Event, EventListing, Fight, Table
from ..scraper.parse import fighter_names, parse_event, parse_event_list, parse_fights
from ..scraper.ufcstats import scrape_fighters
from ..scraper.urls import BASE_URL, EVENTS_URL
from ..scraper.validate import load_tables
from .features import build_features
from .freeze import MODEL_PATH, Frozen, load

log = logging.getLogger(__name__)

UPCOMING_URL = f"{BASE_URL}/statistics/events/upcoming?page=all"
LOG_PATH = Path(__file__).resolve().parents[2] / "predictions" / "v1.csv"
LOG_COLUMNS = [
    "predicted_at", "model_hash", "event_id", "fight_id", "event_date",
    "fighter_1_id", "fighter_1_name", "fighter_2_id", "fighter_2_name",
    "v1_fighter_1", "elo_fighter_1", "fighter_1_debut", "fighter_2_debut",
]


class OutOfDateError(RuntimeError):
    pass


@dataclass(frozen=True)
class Card:
    event: Event
    fights: list[Fight]
    names: dict[str, str]


def check_up_to_date(completed: list[EventListing], stored_event_ids: set[str], today: date) -> None:
    """Stop if UFCStats lists an event before today that isn't stored yet, since histories would be out of date."""
    missing = [
        e for e in completed if e.event_date and e.event_date < today.isoformat() and e.event_id not in stored_event_ids
    ]
    if missing:
        names = ", ".join(f"{e.event_name} ({e.event_date})" for e in missing[:5])
        raise OutOfDateError(
            f"{len(missing)} completed events aren't in events.csv yet: {names}. Run python -m src.scraper backfill "
            "and rebuild the features first (backfill picks events up two days after they happen)."
        )


def upcoming_listings(listings: list[EventListing], today: date) -> list[EventListing]:
    """Events dated after today's UTC date, soonest first."""
    later = [e for e in listings if e.event_date and e.event_date > today.isoformat()]
    return sorted(later, key=lambda e: e.event_date)


def scrape_cards(client: UFCStatsClient, listings: list[EventListing]) -> list[Card]:
    """Upcoming events and their bouts, fetched fresh and never cached."""
    cards = []
    for listing in listings:
        try:
            page = client.get(listing.url, use_cache=False)
            event = parse_event(page.html, listing.event_id, page.fetched_at)
            fights = parse_fights(page.html, listing.event_id, page.fetched_at, upcoming=True)
        except Exception:
            log.exception("Skipping %s: failed to scrape", listing.url)
            continue
        if not event.event_date or not fights:
            log.warning("Skipping %s: page has no date or upcoming bouts", listing.url)
            continue
        cards.append(Card(event, fights, fighter_names(page.html)))
    return cards


def with_card(tables: dict[str, pd.DataFrame], card: Card) -> dict[str, pd.DataFrame]:
    """A copy of the tables with one upcoming card added in memory. Nothing is written to disk."""
    stored = set(tables[EVENTS.name].event_id)
    return tables | {
        EVENTS.name: _append(tables, EVENTS, [card.event] if card.event.event_id not in stored else []),
        FIGHTS.name: _append(tables, FIGHTS, card.fights),
    }


def _append(tables: dict[str, pd.DataFrame], table: Table, rows: list) -> pd.DataFrame:
    new = pd.DataFrame([asdict(r) for r in rows], columns=table.columns)
    return pd.concat([tables[table.name], new], ignore_index=True)


def card_features(tables: dict[str, pd.DataFrame], card: Card) -> pd.DataFrame:
    """Feature rows for one upcoming card, built by the normal feature code with the card's results unknown."""
    ids = {f.fight_id for f in card.fights}
    features = build_features(with_card(tables, card), start=card.event.event_date, upcoming=ids)
    return features[features.fight_id.isin(ids)].reset_index(drop=True)


def predict_card(frozen: Frozen, tables: dict[str, pd.DataFrame], card: Card, predicted_at: str) -> pd.DataFrame:
    """One log row per bout, with probabilities for fighter_1 (the first fighter listed on UFCStats)."""
    features = card_features(tables, card).set_index("fight_id")
    p_v1 = pd.Series(frozen.models[frozen.version].predict(features), index=features.index)
    p_elo = pd.Series(frozen.models["elo_lr"].predict(features), index=features.index)
    rows = []
    for fight in card.fights:
        row = features.loc[fight.fight_id]
        first = "a" if row.a_fighter_id == fight.fighter_1_id else "b"
        second = "b" if first == "a" else "a"
        to_first = (lambda p: p) if first == "a" else (lambda p: 1 - p)
        rows.append({
            "predicted_at": predicted_at,
            "model_hash": frozen.hash,
            "event_id": card.event.event_id,
            "fight_id": fight.fight_id,
            "event_date": card.event.event_date,
            "fighter_1_id": fight.fighter_1_id,
            "fighter_1_name": card.names.get(fight.fighter_1_id, ""),
            "fighter_2_id": fight.fighter_2_id,
            "fighter_2_name": card.names.get(fight.fighter_2_id, ""),
            "v1_fighter_1": round(float(to_first(p_v1[fight.fight_id])), 6),
            "elo_fighter_1": round(float(to_first(p_elo[fight.fight_id])), 6),
            "fighter_1_debut": bool(row[f"{first}_ufc_debut"]),
            "fighter_2_debut": bool(row[f"{second}_ufc_debut"]),
        })
    return pd.DataFrame(rows, columns=LOG_COLUMNS)


def format_card(card: Card, predictions: pd.DataFrame) -> str:
    lines = [f"{card.event.event_name} ({card.event.event_date})"]
    for p in predictions.itertuples(index=False):
        debut = [n for n, d in ((p.fighter_1_name, p.fighter_1_debut), (p.fighter_2_name, p.fighter_2_debut)) if d]
        lines.append(
            f"  {p.fighter_1_name:>26s} {p.v1_fighter_1:6.1%} vs {1 - p.v1_fighter_1:6.1%} {p.fighter_2_name:<26s}"
            f"  elo {p.elo_fighter_1:6.1%} / {1 - p.elo_fighter_1:6.1%}"
            + (f"  debut: {', '.join(debut)}" if debut else "")
        )
    return "\n".join(lines)


def append_log(predictions: pd.DataFrame, path: Path) -> int:
    """Append new predictions without touching existing rows, skipping fights already logged with the same fighters."""
    seen = set()
    if path.exists():
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != LOG_COLUMNS:
                raise ValueError(f"{path} has columns {reader.fieldnames}, expected {LOG_COLUMNS}")
            seen = {(r["fight_id"], frozenset((r["fighter_1_id"], r["fighter_2_id"]))) for r in reader}
    new = [
        row for row in predictions.to_dict("records")
        if (row["fight_id"], frozenset((row["fighter_1_id"], row["fighter_2_id"]))) not in seen
    ]
    if not new:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(new)
    return len(new)


def run(client, tables: dict[str, pd.DataFrame], frozen: Frozen, log_path: Path, now: datetime) -> str:
    today = now.date()
    completed = parse_event_list(client.get(EVENTS_URL, use_cache=False).html)
    if not completed:
        raise OutOfDateError(f"No events found on {EVENTS_URL}; the listing page may have failed to load")
    check_up_to_date(completed, set(tables[EVENTS.name].event_id), today)

    upcoming = parse_event_list(client.get(UPCOMING_URL, use_cache=False).html)
    cards = scrape_cards(client, upcoming_listings(upcoming, today))
    known = set(tables[FIGHTERS.name].fighter_id)
    missing = sorted({fid for card in cards for f in card.fights for fid in (f.fighter_1_id, f.fighter_2_id)} - known)
    if missing:
        log.info("Fetching %d missing fighter profiles", len(missing))
        tables = tables | {FIGHTERS.name: _append(tables, FIGHTERS, scrape_fighters(client, missing))}

    predicted_at = now.isoformat(timespec="seconds")
    output, added = [], 0
    for card in cards:
        predictions = predict_card(frozen, tables, card, predicted_at)
        output.append(format_card(card, predictions))
        added += append_log(predictions, log_path)
    output.append(
        f"Model {frozen.version} ({frozen.hash[:12]}): {len(cards)} events, {added} new predictions logged to {log_path}"
    )
    return "\n\n".join(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ml.predict", description="Predict upcoming UFC events with the frozen v1 model"
    )
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR, help="scraped table CSVs, never written to")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="frozen model file")
    parser.add_argument("--log", type=Path, default=LOG_PATH, help="append-only prediction log")
    parser.add_argument("--delay", type=float, default=MIN_DELAY, help="seconds between requests (min 1.0)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        frozen = load(args.model)
        client = UFCStatsClient(delay=args.delay)
        print(run(client, load_tables(args.data_dir), frozen, args.log, datetime.now(timezone.utc)))
    except (FileNotFoundError, ValueError, OutOfDateError) as e:
        print(f"Stopped: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
