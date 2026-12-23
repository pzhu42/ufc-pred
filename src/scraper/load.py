import csv
import logging
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from .models import Table

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

log = logging.getLogger(__name__)


class Loader(Protocol):
    def upsert(self, table: Table, rows: Iterable[Any]) -> int:
        """Insert or replace `rows` keyed on the table's primary key. Returns the number of rows written."""
        ...

    def read(self, table: Table) -> list[dict[str, str]]:
        """Return every stored row of `table` as strings."""
        ...


def _serialize(value: Any) -> str:
    return "" if value is None else str(value)


class CsvLoader:
    """Stores each table as `<out_dir>/<table>.csv`, sorted by primary key so output is deterministic."""

    def __init__(self, out_dir: Path = OUTPUT_DIR):
        self.out_dir = out_dir

    def path(self, table: Table) -> Path:
        return self.out_dir / f"{table.name}.csv"

    def upsert(self, table: Table, rows: Iterable[Any]) -> int:
        existing = self._read(table)
        incoming = [{k: _serialize(v) for k, v in asdict(row).items()} for row in rows]
        for row in incoming:
            existing[tuple(row[k] for k in table.primary_key)] = row

        path = self.path(table)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=table.columns)
            writer.writeheader()
            writer.writerows(existing[key] for key in sorted(existing))
        tmp.replace(path)

        log.info("Upserted %d rows into %s (%d total)", len(incoming), path, len(existing))
        return len(incoming)

    def read(self, table: Table) -> list[dict[str, str]]:
        return list(self._read(table).values())

    def _read(self, table: Table) -> dict[tuple[str, ...], dict[str, str]]:
        path = self.path(table)
        if not path.exists():
            return {}
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != table.columns:
                raise ValueError(
                    f"{path} has columns {reader.fieldnames}, expected {table.columns}. "
                    "Delete it or migrate it before loading."
                )
            return {tuple(row[k] for k in table.primary_key): row for row in reader}
