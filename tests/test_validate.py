import logging
from dataclasses import replace

import pandas as pd
import pytest

from src.scraper.load import CsvLoader
from src.scraper.models import EVENTS, FIGHT_STATS, FIGHTERS, FIGHTS
from src.scraper.parse import parse_event, parse_fights
from src.scraper.parse_fight import merge_fight_detail, parse_fight_detail, parse_fight_stats
from src.scraper.parse_fighter import parse_fighter
from src.scraper.validate import load_tables, report, validate

UFC_5 = "ufc5-event"
SCRAPED_AT = "2026-12-21T00:00:00+00:00"
FIGHT_PAGES = {1: "fight_ufc_5_final.html", 2: "fight_ufc_5_superfight_draw.html"}
FIGHTER_PAGES = {
    "c670aa48827d6be6": "fighter_dan_severn.html",
    "9fd1f08dd4aec14a": "fighter_dave_beneteau.html",
    "63b65af1c5cb02cb": "fighter_ken_shamrock.html",
    "429e7d3725852ce9": "fighter_royce_gracie.html",
}


@pytest.fixture
def data_dir(tmp_path, fixture_html):
    """UFC 5's final and superfight, built end to end from saved pages and written through the CSV loader."""
    event_html = fixture_html("event_ufc_5.html")
    fights, stats = [], []
    for fight in parse_fights(event_html, UFC_5, SCRAPED_AT):
        if fight.bout_order in FIGHT_PAGES:
            html = fixture_html(FIGHT_PAGES[fight.bout_order])
            fights.append(merge_fight_detail(fight, parse_fight_detail(html, fight.fight_id)))
            stats += parse_fight_stats(html, fight.fight_id)
    fighters = [parse_fighter(fixture_html(page), fid, SCRAPED_AT) for fid, page in FIGHTER_PAGES.items()]

    loader = CsvLoader(tmp_path)
    loader.upsert(EVENTS, [parse_event(event_html, UFC_5, SCRAPED_AT)])
    loader.upsert(FIGHTS, fights)
    loader.upsert(FIGHT_STATS, stats)
    loader.upsert(FIGHTERS, fighters)
    return tmp_path


@pytest.fixture
def tables(data_dir):
    return load_tables(data_dir)


def checks(issues, severity="error"):
    return {i.check for i in issues if i.severity == severity}


def test_fixture_data_passes_validation(tables):
    assert len(tables["fights"]) == 2
    assert len(tables["fight_stats"]) == 10
    assert validate(tables) == []
    assert report([], tables)


def test_ids_stay_strings(tables):
    assert tables["fights"].fight_id.dtype == "string"
    assert tables["fighters"].fighter_id.dtype == "string"


def test_detects_same_fighter_twice(tables):
    tables["fights"].loc[0, "fighter_2_id"] = tables["fights"].loc[0, "fighter_1_id"]
    assert "two_fighters" in checks(validate(tables))


def test_detects_duplicate_primary_keys(tables):
    tables["fighters"] = pd.concat([tables["fighters"], tables["fighters"].head(1)])
    assert "primary_key" in checks(validate(tables))


def test_detects_missing_fighter(tables):
    tables["fighters"] = tables["fighters"].iloc[1:]
    issues = validate(tables)
    assert "references" in checks(issues)
    assert any("not in fighters" in i.message for i in issues)


def test_detects_orphan_fight_stats(tables):
    tables["fight_stats"].loc[0, "fight_id"] = "deadbeefdeadbeef"
    assert any("unknown fight_id" in i.message for i in validate(tables))


def test_detects_stats_for_fighter_not_in_fight(tables):
    tables["fight_stats"].loc[0, "fighter_id"] = "0123456789abcdef"
    assert any("not in that fight" in i.message for i in validate(tables))


def test_detects_landed_above_attempted_and_negatives(tables):
    tables["fight_stats"].loc[0, "head_landed"] = 99
    tables["fight_stats"].loc[1, "kd"] = -1
    assert {"landed_le_attempted", "non_negative"} <= checks(validate(tables))


def test_round_sum_mismatch_is_a_warning(tables, caplog):
    stats = tables["fight_stats"]
    stats.loc[(stats["round"] == 1).idxmax(), "total_str_attempted"] += 5
    with caplog.at_level(logging.WARNING):
        issues = validate(tables)
    assert checks(issues) == set()
    assert "round_sums" in checks(issues, "warning")
    assert "Round sums differ" in caplog.text


def test_detects_round_over_scheduled(tables):
    tables["fights"].loc[0, "round"] = 9
    assert "timing" in checks(validate(tables))


def test_detects_time_beyond_round_length(tables):
    fights = tables["fights"]
    superfight = fights.index[fights.time_format == "1 Rnd + OT (31-5)"][0]
    fights.loc[superfight, "time_seconds"] = 301
    assert "timing" in checks(validate(tables))


def test_detects_result_inconsistent_with_method(tables):
    fights = tables["fights"]
    fights.loc[0, ["method", "result"]] = ["Overturned", "fighter_1"]
    fights.loc[1, ["method", "result"]] = ["SUB", "draw"]
    issues = [i for i in validate(tables) if i.check == "result_method" and i.severity == "error"]
    assert len(issues) == 2


def test_overturned_to_draw_is_valid(tables):
    tables["fights"].loc[0, ["method", "result"]] = ["Overturned", "draw"]
    assert not [i for i in validate(tables) if i.check == "result_method" and i.severity == "error"]


@pytest.mark.parametrize("blank", [{"event_name": ""}, {"event_date": None}])
def test_detects_event_missing_name_or_date(data_dir, fixture_html, blank):
    event = parse_event(fixture_html("event_ufc_5.html"), UFC_5, SCRAPED_AT)
    CsvLoader(data_dir).upsert(EVENTS, [replace(event, **blank)])
    assert "events" in checks(validate(load_tables(data_dir)))


def test_report_fails_on_errors(tables):
    tables["fights"].loc[0, "round"] = 9
    assert not report(validate(tables), tables)


def test_missing_tables_load_empty(tmp_path):
    tables = load_tables(tmp_path)
    assert all(df.empty for df in tables.values())
    assert validate(tables) == []
