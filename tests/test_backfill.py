from pathlib import Path

import pytest

from src.scraper.fetch import Page
from src.scraper.load import CsvLoader
from src.scraper.models import EVENTS, FIGHTERS, FIGHTS
from src.scraper.__main__ import main
from src.scraper.ufcstats import backfill, get_completed_events
from src.scraper.urls import canonical_url

FIXTURES = Path(__file__).parent / "fixtures"
PAGES = {
    "/statistics/events/completed?page=all": "events_completed.html",
    "/event-details/fa2fca260beeb9c0": "event_ufc_335.html",
    "/fight-details/63022bcd62a4239d": "fight_ufc_335_cnc.html",
    "/fighter-details/1338e2c7480bdf9e": "fighter_adesanya.html",
}


class FixtureClient:
    """Serves saved pages; anything else gets an empty page, as if UFCStats returned an error page."""

    def __init__(self):
        self.requests: list[str] = []

    def get(self, url: str, use_cache: bool = True, is_final=None) -> Page:
        url = canonical_url(url)
        self.requests.append(url)
        path = url.removeprefix("https://www.ufcstats.com")
        html = (FIXTURES / PAGES[path]).read_text() if path in PAGES else "<html></html>"
        return Page(url=url, html=html, fetched_at="2026-12-21T00:00:00+00:00")


@pytest.fixture
def client():
    return FixtureClient()


def test_get_completed_events_filters_by_since_and_limit(client):
    assert len(get_completed_events(client)) == 9
    since = get_completed_events(client, since="2026-11-14")
    assert [e.event_date for e in since] == ["2026-12-12", "2026-12-05", "2026-11-21", "2026-11-14"]
    assert len(get_completed_events(client, since="2026-11-14", limit=2)) == 2


def test_limit_zero_means_no_events():
    assert get_completed_events(FixtureClient(), limit=0) == []


def test_backfill_runs_events_then_details_then_fighters(tmp_path, client):
    loader = CsvLoader(tmp_path)
    backfill(client, loader, limit=1)

    assert len(loader.read(EVENTS)) == 1
    fights = loader.read(FIGHTS)
    assert [f["fight_id"] for f in fights] == ["63022bcd62a4239d"]
    cnc = fights[0]
    assert (cnc["result"], cnc["referee"], cnc["total_fight_seconds"]) == ("no_contest", "Marc Goddard", "388")

    assert len([u for u in client.requests if "/fight-details/" in u]) == 13
    fighter_requests = [u for u in client.requests if "/fighter-details/" in u]
    assert len(fighter_requests) == 2
    assert client.requests.index(fighter_requests[0]) > max(
        i for i, u in enumerate(client.requests) if "/fight-details/" in u
    )


def test_backfill_twice_is_identical(tmp_path, client):
    loader = CsvLoader(tmp_path)
    backfill(client, loader, limit=1, batch_size=1)
    first = {p.name: p.read_text() for p in tmp_path.glob("*.csv")}
    backfill(client, loader, limit=1, batch_size=1)
    assert {p.name: p.read_text() for p in tmp_path.glob("*.csv")} == first
    assert set(first) == {"events.csv", "fights.csv", "fight_stats.csv", "fighters.csv"}


def test_backfill_scrapes_fighters_from_all_stored_fights(tmp_path, client):
    loader = CsvLoader(tmp_path)
    loader.upsert(FIGHTS, [])
    with (tmp_path / "fights.csv").open("a") as f:
        f.write("oldfight,oldevent,1,1338e2c7480bdf9e,aaaaaaaaaaaaaaaa,fighter_1,,,,,,,,,male,False,False,,t\n")

    backfill(client, loader, limit=1)
    fighter_ids = {row["fighter_id"] for row in loader.read(FIGHTERS)}
    assert "1338e2c7480bdf9e" in fighter_ids


@pytest.mark.parametrize("flag", ["--limit", "--batch-size"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_cli_rejects_non_positive_counts(tmp_path, capsys, flag, value):
    with pytest.raises(SystemExit) as exit_info:
        main(["--out-dir", str(tmp_path), "backfill", flag, value])
    assert exit_info.value.code == 2
    assert f"argument {flag}: must be at least 1, got {value}" in capsys.readouterr().err
