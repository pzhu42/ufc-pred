import argparse
import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd

from .convert import (
    american_to_decimal,
    american_to_implied,
    closing_midpoint,
    implied_to_decimal,
    remove_margin,
    valid_american,
)

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "data" / "odds" / "ufc_all_fights_wide.csv"
CLEANED_PATH = ROOT / "data" / "odds" / "cleaned.csv"
ALIASES_PATH = Path(__file__).resolve().parent / "aliases.csv"
SOURCE_NAME = "nlbair/ufc-data"
SOURCE_URL = "https://github.com/nlbair/ufc-data"
SOURCE_DOI = "10.5281/zenodo.23458636"
SOURCE_FILE = "ufc_all_fights_wide.csv"
DOWNLOADED = "2026-12-28"
BOOKMAKER = "unknown"

ALLOWED_COLUMNS = (
    "fight_id",
    "event_date",
    "f1_id",
    "f2_id",
    "f1_name",
    "f2_name",
    "f1_open",
    "f1_close_low",
    "f1_close_high",
    "f2_open",
    "f2_close_low",
    "f2_close_high",
)
ODDS_COLUMNS = (
    "f1_open",
    "f1_close_low",
    "f1_close_high",
    "f2_open",
    "f2_close_low",
    "f2_close_high",
)
RESULT_COLUMNS = (
    "winner",
    "result_f1",
    "result_f2",
    "favorite_won",
    "favorite_open",
    "method",
    "is_draw",
    "finish_type",
)
ID_COLUMNS = {"fight_id": "string", "f1_id": "string", "f2_id": "string", "event_date": "string"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(path: Path) -> pd.DataFrame:
    """Read only ID, date, name and odds columns. Result columns are never loaded."""
    header = pd.read_csv(path, nrows=0)
    missing = [c for c in ALLOWED_COLUMNS if c not in header.columns]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}")
    frame = pd.read_csv(path, usecols=list(ALLOWED_COLUMNS), dtype=ID_COLUMNS)
    leaked = [c for c in frame.columns if c in RESULT_COLUMNS or c not in ALLOWED_COLUMNS]
    if leaked:
        raise RuntimeError(f"refusing to keep non-odds columns: {', '.join(leaked)}")
    return frame.loc[:, list(ALLOWED_COLUMNS)]


def load_aliases(path: Path = ALIASES_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["odds_name", "canonical_name", "confirmed"])
    aliases = pd.read_csv(path)
    aliases["confirmed"] = aliases.confirmed.astype(str).str.lower().isin(["true", "1", "yes"])
    return aliases


def _reject_reason(row: pd.Series, duplicate_ids: set[str]) -> str | None:
    if row.fight_id in duplicate_ids:
        return "duplicate"
    if any(pd.isna(row[c]) or row[c] == "" for c in ("fight_id", "event_date", "f1_name", "f2_name")):
        return "missing"
    if any(pd.isna(row[c]) for c in ODDS_COLUMNS):
        return "missing"
    if any(not valid_american(row[c]) for c in ODDS_COLUMNS):
        return "impossible"
    return None


def clean_odds(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    duplicate_ids = set(raw.fight_id[raw.fight_id.duplicated(keep=False)])
    reasons = raw.apply(lambda row: _reject_reason(row, duplicate_ids), axis=1)
    rejected = raw.loc[reasons.notna(), ["fight_id", "event_date", "f1_name", "f2_name"]].copy()
    rejected["reason"] = reasons[reasons.notna()].to_numpy()
    kept = raw.loc[reasons.isna()].copy()

    rows = []
    extra_rejects = []
    for row in kept.itertuples(index=False):
        try:
            f1_open = american_to_implied(row.f1_open)
            f2_open = american_to_implied(row.f2_open)
            f1_close = closing_midpoint(row.f1_close_low, row.f1_close_high)
            f2_close = closing_midpoint(row.f2_close_low, row.f2_close_high)
            f1_open_p, f2_open_p, open_margin = remove_margin(f1_open, f2_open)
            f1_close_p, f2_close_p, close_margin = remove_margin(f1_close, f2_close)
        except ValueError:
            extra_rejects.append({
                "fight_id": row.fight_id, "event_date": row.event_date,
                "f1_name": row.f1_name, "f2_name": row.f2_name, "reason": "impossible",
            })
            continue
        rows.append({
            "fight_id": row.fight_id,
            "event_date": row.event_date,
            "f1_id": row.f1_id,
            "f2_id": row.f2_id,
            "f1_name": row.f1_name,
            "f2_name": row.f2_name,
            "f1_open": float(row.f1_open),
            "f2_open": float(row.f2_open),
            "f1_close_low": float(row.f1_close_low),
            "f1_close_high": float(row.f1_close_high),
            "f2_close_low": float(row.f2_close_low),
            "f2_close_high": float(row.f2_close_high),
            "f1_open_implied": f1_open,
            "f2_open_implied": f2_open,
            "f1_close_implied": f1_close,
            "f2_close_implied": f2_close,
            "f1_open_prob": f1_open_p,
            "f2_open_prob": f2_open_p,
            "f1_close_prob": f1_close_p,
            "f2_close_prob": f2_close_p,
            "open_margin": open_margin,
            "close_margin": close_margin,
            "f1_close_range": abs(american_to_implied(row.f1_close_low) - american_to_implied(row.f1_close_high)),
            "f2_close_range": abs(american_to_implied(row.f2_close_low) - american_to_implied(row.f2_close_high)),
            "open_close_move": abs(f1_close_p - f1_open_p),
        })
    cleaned = pd.DataFrame(rows)
    if extra_rejects:
        rejected = pd.concat([rejected, pd.DataFrame(extra_rejects)], ignore_index=True)
    if not cleaned.empty:
        cleaned["close_range"] = cleaned[["f1_close_range", "f2_close_range"]].max(axis=1)
    return cleaned, rejected.reset_index(drop=True)


def cleaned_long(cleaned: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in cleaned.itertuples(index=False):
        rows.append({
            "fight_id": row.fight_id,
            "event_date": row.event_date,
            "fighter_1": row.f1_name,
            "fighter_2": row.f2_name,
            "odds_1": american_to_decimal(row.f1_open),
            "odds_2": american_to_decimal(row.f2_open),
            "bookmaker": BOOKMAKER,
            "line": "open",
        })
        rows.append({
            "fight_id": row.fight_id,
            "event_date": row.event_date,
            "fighter_1": row.f1_name,
            "fighter_2": row.f2_name,
            "odds_1": implied_to_decimal(row.f1_close_implied),
            "odds_2": implied_to_decimal(row.f2_close_implied),
            "bookmaker": BOOKMAKER,
            "line": "close",
        })
    return pd.DataFrame(rows)


def write_cleaned(cleaned: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_long(cleaned).to_csv(path, index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.odds.load", description="Clean the local nlbair odds CSV")
    parser.add_argument("--odds", type=Path, default=SOURCE_PATH, help="local odds CSV, never downloaded")
    parser.add_argument("--out", type=Path, default=CLEANED_PATH, help="cleaned odds CSV")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    digest = file_sha256(args.odds)
    cleaned, rejected = clean_odds(load_source(args.odds))
    write_cleaned(cleaned, args.out)
    log.info("Source %s sha256 %s downloaded %s", SOURCE_NAME, digest, DOWNLOADED)
    log.info("Wrote %d cleaned fights to %s (%d rejected)", len(cleaned), args.out, len(rejected))
    return 0


if __name__ == "__main__":
    sys.exit(main())
