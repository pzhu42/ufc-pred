from dataclasses import replace
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.ml import model as v1
from src.ml.freeze import Frozen, FrozenLogistic
from src.ml.predict import (
    LOG_COLUMNS,
    Card,
    OutOfDateError,
    append_log,
    card_features,
    check_up_to_date,
    predict_card,
    run,
    upcoming_listings,
)
from src.scraper.fetch import Page
from src.scraper.load import CsvLoader
from src.scraper.models import EVENTS, FIGHT_STATS, FIGHTERS, FIGHTS, Event, Fighter
from src.scraper.parse import parse_event_list
from src.scraper.urls import BASE_URL
from src.scraper.validate import load_tables
from tests.test_features import FIGHTS_OPP, STATS_OPP, B, build, fight

RODRIGUEZ, GARCIA = "cbf5e6f231b55443", "97cf1a2c7c5e7889"
UPCOMING_EVENT = "6bbb8dc6e128779e"
NOW = datetime(2027, 1, 10, tzinfo=timezone.utc)


def write_tables(directory, fights, fight_stats=(), fighters=(), events=()):
    loader = CsvLoader(directory)
    days = sorted({f.event_id for f in fights})
    loader.upsert(EVENTS, [Event(event_id=d, event_name=d, event_date=d, location=None, scraped_at="t") for d in days])
    loader.upsert(EVENTS, list(events))
    loader.upsert(FIGHTS, list(fights))
    loader.upsert(FIGHT_STATS, list(fight_stats))
    loader.upsert(FIGHTERS, list(fighters))
    return load_tables(directory)


def frozen_model(seed: int = 0) -> Frozen:
    coefs = tuple(np.random.default_rng(seed).normal(0, 0.3, size=len(v1.INPUTS)))
    return Frozen(
        "v1",
        "2026-12-12",
        {
            "v1": FrozenLogistic(v1.INPUTS, tuple(np.linspace(1, 50, len(v1.INPUTS))), coefs),
            "elo_lr": FrozenLogistic(("diff_ufc_elo",), (60.0,), (0.4,)),
        },
        "f" * 64,
    )


def card_for(fights, day) -> Card:
    hidden = [replace(f, result=None, method=None, total_fight_seconds=None) for f in fights]
    return Card(Event(event_id=day, event_name=day, event_date=day, location=None, scraped_at="t"), hidden, {})


@pytest.mark.parametrize("fight_id", ["g2", "g3", "g4"])
def test_past_fight_matches_feature_table_with_result_hidden(tmp_path, fight_id):
    full = build(tmp_path, FIGHTS_OPP, STATS_OPP).set_index("fight_id").loc[fight_id]
    target = next(f for f in FIGHTS_OPP if f.fight_id == fight_id)
    tables = write_tables(
        tmp_path / "hidden",
        [f for f in FIGHTS_OPP if f.fight_id != fight_id],
        [s for s in STATS_OPP if s.fight_id != fight_id],
    )
    got = card_features(tables, card_for([target], target.event_id)).set_index("fight_id").loc[fight_id]
    assert pd.isna(got.a_win)
    pd.testing.assert_series_equal(got.drop("a_win"), full.drop("a_win"), check_names=False, check_dtype=False)


def test_upcoming_fights_never_count_as_history(tmp_path):
    tables = write_tables(tmp_path, FIGHTS_OPP, STATS_OPP)
    first = card_for([fight("u1", "2021-06-01", "aaaa", "zzzz")], "2021-06-01")
    second = card_for([fight("u2", "2021-07-01", "aaaa", "yyyy")], "2021-07-01")
    one = card_features(tables, first)
    two = card_features(tables, second)
    side = lambda f: "a" if f.a_fighter_id.iloc[0] == "aaaa" else "b"  # noqa: E731
    assert one[f"{side(one)}_ufc_fights"].iloc[0] == two[f"{side(two)}_ufc_fights"].iloc[0] == 3


def test_swapping_corners_swaps_probabilities(tmp_path):
    tables = write_tables(tmp_path, FIGHTS_OPP, STATS_OPP)
    bouts = [fight("u1", "2021-06-01", "aaaa", "cccc"), fight("u2", "2021-06-01", "bbbb", "newbie")]
    swapped = [replace(f, fighter_1_id=f.fighter_2_id, fighter_2_id=f.fighter_1_id) for f in bouts]
    frozen = frozen_model()
    one = predict_card(frozen, tables, card_for(bouts, "2021-06-01"), "t")
    two = predict_card(frozen, tables, card_for(swapped, "2021-06-01"), "t")
    np.testing.assert_allclose(two.v1_fighter_1, 1 - one.v1_fighter_1, atol=1e-6)
    np.testing.assert_allclose(two.elo_fighter_1, 1 - one.elo_fighter_1, atol=1e-6)
    assert list(two.fighter_1_debut) == list(one.fighter_2_debut) == [False, True]
    assert not np.allclose(one.v1_fighter_1, 0.5)


def test_date_rule_only_keeps_events_after_today(fixture_html):
    listings = parse_event_list(fixture_html("events_upcoming.html"))
    assert len(upcoming_listings(listings, date(2027, 1, 15))) == 6
    kept = upcoming_listings(listings, date(2027, 1, 16))
    assert len(kept) == 5 and kept[0].event_date == "2027-01-23"
    assert upcoming_listings(listings, date(2027, 3, 1)) == []


def test_out_of_date_check(fixture_html):
    completed = parse_event_list(fixture_html("events_completed.html"))
    stored = {e.event_id for e in completed}
    latest = completed[0]
    assert latest.event_date == "2026-12-12"
    with pytest.raises(OutOfDateError, match=r"1 completed events.*UFC 335.*backfill"):
        check_up_to_date(completed, stored - {latest.event_id}, date(2026, 12, 13))
    check_up_to_date(completed, stored - {latest.event_id}, date(2026, 12, 12))
    check_up_to_date(completed, stored, date(2027, 1, 10))


def log_rows(fight_id, f1, f2, p=0.6):
    return pd.DataFrame([{
        "predicted_at": "t", "model_hash": "h", "event_id": "e", "fight_id": fight_id, "event_date": "2027-01-16",
        "fighter_1_id": f1, "fighter_1_name": f1.upper(), "fighter_2_id": f2, "fighter_2_name": f2.upper(),
        "v1_fighter_1": p, "elo_fighter_1": 0.5, "fighter_1_debut": False, "fighter_2_debut": True,
    }], columns=LOG_COLUMNS)


def test_log_is_append_only(tmp_path):
    path = tmp_path / "predictions" / "v1.csv"
    assert append_log(pd.concat([log_rows("x", "a", "b"), log_rows("y", "c", "d")]), path) == 2
    before = path.read_bytes()

    assert append_log(log_rows("x", "b", "a", p=0.1), path) == 0
    assert path.read_bytes() == before
    assert append_log(pd.concat([log_rows("x", "a", "e", p=0.3), log_rows("z", "f", "g")]), path) == 2
    after = path.read_bytes()
    assert after.startswith(before)
    logged = pd.read_csv(path)
    assert list(logged.columns) == LOG_COLUMNS
    assert list(zip(logged.fight_id, logged.fighter_2_id)) == [("x", "b"), ("y", "d"), ("x", "e"), ("z", "g")]

    path.write_text("fight_id,other\n")
    with pytest.raises(ValueError, match="expected"):
        append_log(log_rows("q", "a", "b"), path)


class FakeClient:
    def __init__(self, pages: dict, fighter_html: str):
        self.pages, self.fighter_html = pages, fighter_html
        self.calls: list[tuple[str, bool]] = []

    def get(self, url: str, use_cache: bool = True, is_final=None) -> Page:
        path = url.removeprefix(BASE_URL)
        self.calls.append((path, use_cache))
        page = self.fighter_html if path.startswith("/fighter-details/") else self.pages.get(path, RuntimeError(path))
        if isinstance(page, Exception):
            raise page
        return Page(url, page, "2027-01-10T00:00:00+00:00")


@pytest.fixture
def end_to_end(tmp_path, fixture_html):
    completed = parse_event_list(fixture_html("events_completed.html"))
    events = [Event(event_id=e.event_id, event_name=e.event_name, event_date=e.event_date, location=None,
                    scraped_at="t") for e in completed]
    history = [fight("h1", "2020-01-01", RODRIGUEZ, B, seconds=600)]
    profile = Fighter(fighter_id=RODRIGUEZ, name="Yair Rodriguez", nickname=None, height_cm=180.0, reach_cm=180.0,
                      stance="Orthodox", dob="1992-10-06", scraped_at="t")
    data_dir = tmp_path / "raw"
    write_tables(data_dir, history, fighters=[profile], events=events)
    client = FakeClient(
        {
            "/statistics/events/completed?page=all": fixture_html("events_completed.html"),
            "/statistics/events/upcoming?page=all": fixture_html("events_upcoming.html"),
            f"/event-details/{UPCOMING_EVENT}": fixture_html("event_upcoming_rodriguez_garcia.html"),
        },
        fixture_html("fighter_adesanya.html"),
    )
    return data_dir, client


def snapshot(directory):
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def test_end_to_end_predicts_logs_and_never_writes_raw_tables(tmp_path, end_to_end):
    data_dir, client = end_to_end
    before = snapshot(data_dir)
    log_path = tmp_path / "predictions" / "v1.csv"
    out = run(client, load_tables(data_dir), frozen_model(), log_path, NOW)

    assert snapshot(data_dir) == before
    assert "UFC Fight Night: Rodriguez vs. Garcia (2027-01-16)" in out
    assert "13 new predictions" in out and "1 events" in out
    line = next(l for l in out.splitlines() if "Yair Rodriguez" in l)
    assert "Steve Garcia" in line and "debut: Steve Garcia" in line and "debut: Yair" not in line

    logged = pd.read_csv(log_path, dtype=str)
    assert len(logged) == 13 and set(logged.predicted_at) == {"2027-01-10T00:00:00+00:00"}
    main = logged.iloc[0]
    assert (main.fight_id, main.fighter_1_id, main.fighter_2_id) == ("f2c9950b9e47f04f", RODRIGUEZ, GARCIA)
    assert (main.fighter_1_debut, main.fighter_2_debut, main.model_hash) == ("False", "True", "f" * 64)

    no_cache = {p for p, use_cache in client.calls if not use_cache}
    assert {"/statistics/events/completed?page=all", "/statistics/events/upcoming?page=all",
            f"/event-details/{UPCOMING_EVENT}"} <= no_cache
    fetched = {p for p, _ in client.calls if p.startswith("/fighter-details/")}
    assert len(fetched) == 25 and f"/fighter-details/{RODRIGUEZ}" not in fetched

    logged_bytes = log_path.read_bytes()
    again = run(client, load_tables(data_dir), frozen_model(), log_path, NOW)
    assert "0 new predictions" in again and log_path.read_bytes() == logged_bytes


def test_end_to_end_stops_when_out_of_date(tmp_path, end_to_end):
    data_dir, client = end_to_end
    tables = load_tables(data_dir)
    tables[EVENTS.name] = tables[EVENTS.name][tables[EVENTS.name].event_date != "2026-12-12"]
    log_path = tmp_path / "v1.csv"
    with pytest.raises(OutOfDateError, match="UFC 335"):
        run(client, tables, frozen_model(), log_path, NOW)
    assert not log_path.exists()
    assert all("upcoming" not in p for p, _ in client.calls)
