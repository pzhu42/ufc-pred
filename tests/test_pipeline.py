import logging
from datetime import date

import pytest

from src.scraper.fetch import Page
from src.scraper.parse import parse_fights
from src.scraper.ufcstats import get_completed_events, scrape_fight_details
from src.scraper.urls import BASE_URL

UFC_259 = "6e2b1d631832921d"
DQ_FIGHT = "15c9cb5f9320c555"


class FakeClient:
    """Maps URL paths to HTML strings or exceptions. Records the is_final callback used for each request."""

    def __init__(self, pages: dict):
        self.pages = pages
        self.is_final: dict[str, object] = {}

    def get(self, url: str, use_cache: bool = True, is_final=None) -> Page:
        url = url.removeprefix(BASE_URL)
        self.is_final[url] = is_final
        page = self.pages[url]
        if isinstance(page, Exception):
            raise page
        return Page(url=url, html=page, fetched_at="2026-12-22T00:00:00+00:00")


@pytest.fixture
def dq_fight(fixture_html):
    return next(f for f in parse_fights(fixture_html("event_ufc_259.html"), UFC_259, "t") if f.fight_id == DQ_FIGHT)


def test_merged_fight_uses_details_page_result(fixture_html, dq_fight):
    assert dq_fight.result == "fighter_1"
    client = FakeClient({f"/fight-details/{DQ_FIGHT}": fixture_html("fight_ufc_259_dq.html")})

    fights, stats = scrape_fight_details(client, [dq_fight])

    assert [f.result for f in fights] == ["fighter_2"]
    assert len(stats) == 10
    assert client.is_final[f"/fight-details/{DQ_FIGHT}"](fixture_html("fight_ufc_259_dq.html"))


@pytest.mark.parametrize(
    "page",
    [
        RuntimeError("connection reset"),
        "<html><body></body></html>",
        "fight_ufc_334_draw.html",
    ],
    ids=["fetch_error", "empty_page", "different_fighters"],
)
def test_unmerged_fight_is_dropped_with_its_stats(fixture_html, dq_fight, page, caplog):
    if isinstance(page, str) and page.endswith(".html"):
        page = fixture_html(page)
    client = FakeClient({f"/fight-details/{DQ_FIGHT}": page})

    with caplog.at_level(logging.WARNING):
        fights, stats = scrape_fight_details(client, [dq_fight])

    assert fights == []
    assert stats == []
    assert "Skipped 1 of 1 fights" in caplog.text


def test_only_unmerged_fights_are_dropped(fixture_html, dq_fight):
    other = next(f for f in parse_fights(fixture_html("event_ufc_259.html"), UFC_259, "t") if f.bout_order == 1)
    client = FakeClient(
        {
            f"/fight-details/{DQ_FIGHT}": fixture_html("fight_ufc_259_dq.html"),
            f"/fight-details/{other.fight_id}": RuntimeError("timeout"),
        }
    )
    fights, stats = scrape_fight_details(client, [other, dq_fight])
    assert [f.fight_id for f in fights] == [DQ_FIGHT]
    assert {s.fight_id for s in stats} == {DQ_FIGHT}


@pytest.mark.parametrize(
    ("today", "included"),
    [(date(2026, 12, 13), False), (date(2026, 12, 14), True), (date(2026, 12, 15), True)],
)
def test_completed_cutoff_is_two_days_before_today(fixture_html, today, included):
    client = FakeClient({"/statistics/events/completed?page=all": fixture_html("events_completed.html")})
    events = get_completed_events(client, today=today)
    assert ("2026-12-12" in [e.event_date for e in events]) is included
    assert "2026-12-05" in [e.event_date for e in events]


def test_completed_cutoff_defaults_to_utc_date(fixture_html, monkeypatch):
    class FrozenDatetime:
        @staticmethod
        def now(tz=None):
            from datetime import datetime, timezone

            assert tz is timezone.utc
            return datetime(2026, 12, 13, 23, 0, tzinfo=timezone.utc)

    monkeypatch.setattr("src.scraper.ufcstats.datetime", FrozenDatetime)
    client = FakeClient({"/statistics/events/completed?page=all": fixture_html("events_completed.html")})
    assert [e.event_date for e in get_completed_events(client)][0] == "2026-12-05"
