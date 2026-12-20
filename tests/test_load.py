from dataclasses import replace

import pytest

from src.scraper.load import CsvLoader
from src.scraper.models import EVENTS, FIGHT_STATS, FIGHTS
from src.scraper.parse import parse_event, parse_fights
from src.scraper.parse_fight import parse_fight_stats

SCRAPED_AT = "2026-12-17T08:00:00+00:00"


@pytest.fixture
def parsed(fixture_html):
    html = fixture_html("event_ufc_335.html")
    return parse_event(html, "fa2fca260beeb9c0", SCRAPED_AT), parse_fights(html, "fa2fca260beeb9c0", SCRAPED_AT)


def test_upsert_is_idempotent(tmp_path, parsed):
    event, fights = parsed
    loader = CsvLoader(tmp_path)

    loader.upsert(EVENTS, [event])
    loader.upsert(FIGHTS, fights)
    first = (loader.path(EVENTS).read_text(), loader.path(FIGHTS).read_text())

    loader.upsert(EVENTS, [event])
    loader.upsert(FIGHTS, fights)
    second = (loader.path(EVENTS).read_text(), loader.path(FIGHTS).read_text())

    assert first == second
    assert len(first[1].strip().splitlines()) == 1 + len(fights)


def test_upsert_replaces_on_primary_key(tmp_path, parsed):
    _, fights = parsed
    loader = CsvLoader(tmp_path)
    loader.upsert(FIGHTS, fights)
    loader.upsert(FIGHTS, [replace(fights[0], referee="Herb Dean")])

    rows = loader.path(FIGHTS).read_text().strip().splitlines()
    assert len(rows) == 1 + len(fights)
    assert sum("Herb Dean" in row for row in rows) == 1


def test_upsert_output_is_order_independent(tmp_path, parsed):
    _, fights = parsed
    a, b = CsvLoader(tmp_path / "a"), CsvLoader(tmp_path / "b")
    a.upsert(FIGHTS, fights)
    b.upsert(FIGHTS, list(reversed(fights)))
    assert a.path(FIGHTS).read_text() == b.path(FIGHTS).read_text()


def test_serializes_nulls_and_bools(tmp_path, parsed):
    _, fights = parsed
    loader = CsvLoader(tmp_path)
    loader.upsert(FIGHTS, fights[:1])
    header, row = loader.path(FIGHTS).read_text().strip().splitlines()
    values = dict(zip(header.split(","), row.split(",")))
    assert values["referee"] == ""
    assert values["title_fight"] == "True"
    assert values["round"] == "1"


def test_fight_stats_composite_key_is_idempotent(tmp_path, fixture_html):
    stats = parse_fight_stats(fixture_html("fight_ufc_259_dq.html"), "15c9cb5f9320c555")
    loader = CsvLoader(tmp_path)
    loader.upsert(FIGHT_STATS, stats)
    first = loader.path(FIGHT_STATS).read_text()
    loader.upsert(FIGHT_STATS, stats[:3])
    assert loader.path(FIGHT_STATS).read_text() == first
    assert len(first.strip().splitlines()) == 1 + len(stats)


def test_rejects_file_with_old_schema(tmp_path, parsed):
    _, fights = parsed
    (tmp_path / "fights.csv").write_text("event_name,fighter_1,winner\nx,y,z\n")
    with pytest.raises(ValueError, match="expected"):
        CsvLoader(tmp_path).upsert(FIGHTS, fights)
