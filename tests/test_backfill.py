import logging
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from src.scraper.fetch import Page
from src.scraper.load import CsvLoader
from src.scraper.models import EVENTS, FIGHTERS, FIGHTS
from src.scraper.parse_fighter import has_fighter_profile
from src.scraper.__main__ import main
from src.scraper.ufcstats import BackfillSummary, EmptyListingError, backfill, get_completed_events, scrape_events
from src.scraper.urls import canonical_url

FIXTURES = Path(__file__).parent / "fixtures"
PAGES = {
    "/statistics/events/completed?page=all": "events_completed.html",
    "/event-details/fa2fca260beeb9c0": "event_ufc_335.html",
    "/fight-details/63022bcd62a4239d": "fight_ufc_335_cnc.html",
    "/fighter-details/1338e2c7480bdf9e": "fighter_adesanya.html",
}
LISTING = "/statistics/events/completed?page=all"
UFC_335 = "/event-details/fa2fca260beeb9c0"
CNC_FIGHT = "63022bcd62a4239d"
BLANK = "<html></html>"


class FixtureClient:
    """Serves saved pages; anything else gets an empty page, as if UFCStats returned an error page."""

    def __init__(self, overrides: dict[str, str] | None = None):
        self.requests: list[str] = []
        self.overrides = overrides or {}
        self.is_final: dict[str, object] = {}

    def get(self, url: str, use_cache: bool = True, is_final=None) -> Page:
        url = canonical_url(url)
        self.requests.append(url)
        self.is_final[url] = is_final
        path = url.removeprefix("https://www.ufcstats.com")
        if path in self.overrides:
            html = self.overrides[path]
        else:
            html = (FIXTURES / PAGES[path]).read_text() if path in PAGES else BLANK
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


def _csvs(path: Path) -> dict[str, str]:
    return {p.name: p.read_text() for p in path.glob("*.csv")}


def _no_bouts(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for row in soup.select("tbody tr.b-fight-details__table-row"):
        row.decompose()
    return str(soup)


@pytest.mark.parametrize("bad_page", [lambda html: BLANK, _no_bouts], ids=["blank", "no_bouts"])
def test_bad_event_page_leaves_existing_rows_unchanged(tmp_path, bad_page):
    loader = CsvLoader(tmp_path)
    backfill(FixtureClient(), loader, limit=1)
    good = _csvs(tmp_path)
    assert len(loader.read(EVENTS)) == 1

    bad = FixtureClient({UFC_335: bad_page((FIXTURES / PAGES[UFC_335]).read_text())})
    summary = backfill(bad, loader, limit=1)

    assert summary.events_skipped == 1
    assert not any("/fight-details/" in u for u in bad.requests)
    assert _csvs(tmp_path) == good


def test_partial_event_page_saves_finished_bouts(tmp_path, partial_event_html):
    client = FixtureClient({UFC_335: partial_event_html})
    summary = BackfillSummary()
    events, fights = scrape_events(client, get_completed_events(client, limit=1), summary)
    assert [e.event_id for e in events] == ["fa2fca260beeb9c0"]
    assert events[0].event_name and events[0].event_date == "2026-12-12"
    assert len(fights) == 12
    assert summary == BackfillSummary(fights_skipped=1)

    loader = CsvLoader(tmp_path)
    summary = backfill(FixtureClient({UFC_335: partial_event_html}), loader, limit=1)
    assert len(loader.read(EVENTS)) == 1
    assert [f["fight_id"] for f in loader.read(FIGHTS)] == [CNC_FIGHT]
    assert summary.fights_skipped == 12


def test_backfill_summary_counts_skips(tmp_path, client, caplog):
    with caplog.at_level(logging.WARNING):
        summary = backfill(client, CsvLoader(tmp_path), limit=1)
    assert summary == BackfillSummary(events_skipped=0, fights_skipped=12, fighters_skipped=2)
    assert summary.has_skips
    assert "skipped 0 events, 12 fights, 2 fighters" in caplog.text
    fighter_checks = {v for u, v in client.is_final.items() if "/fighter-details/" in u}
    assert fighter_checks == {has_fighter_profile}


def test_empty_listing_raises():
    with pytest.raises(EmptyListingError):
        get_completed_events(FixtureClient({LISTING: BLANK}))


def test_since_matching_nothing_is_a_clean_run(tmp_path, client):
    assert backfill(client, CsvLoader(tmp_path), since="2030-01-01") == BackfillSummary()


def run_cli(tmp_path, monkeypatch, client, *args) -> int:
    monkeypatch.setattr("src.scraper.__main__.UFCStatsClient", lambda **_: client)
    return main(["--out-dir", str(tmp_path), "backfill", "--cache-dir", str(tmp_path / "cache"), *args])


@pytest.mark.parametrize(
    ("summary", "code"),
    [
        (BackfillSummary(), 0),
        (BackfillSummary(events_skipped=1), 1),
        (BackfillSummary(fights_skipped=1), 1),
        (BackfillSummary(fighters_skipped=1), 1),
    ],
)
def test_cli_exits_non_zero_on_skips_and_still_validates(tmp_path, monkeypatch, caplog, summary, code):
    monkeypatch.setattr("src.scraper.__main__.backfill", lambda *a, **kw: summary)
    with caplog.at_level(logging.INFO):
        assert run_cli(tmp_path, monkeypatch, FixtureClient()) == code
    assert "Validation finished" in caplog.text


def test_cli_fails_on_skipped_data_from_a_real_run(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        assert run_cli(tmp_path, monkeypatch, FixtureClient(), "--limit", "1") == 1
    assert "skipped 0 events, 12 fights, 2 fighters" in caplog.text
    assert "Validation finished" in caplog.text


def test_cli_empty_listing_fails_and_still_validates(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        assert run_cli(tmp_path, monkeypatch, FixtureClient({LISTING: BLANK})) == 1
    assert "No events found" in caplog.text
    assert "Validation finished" in caplog.text


def test_cli_since_matching_nothing_exits_zero(tmp_path, monkeypatch):
    assert run_cli(tmp_path, monkeypatch, FixtureClient(), "--since", "2030-01-01") == 0


@pytest.mark.parametrize("flag", ["--limit", "--batch-size"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_cli_rejects_non_positive_counts(tmp_path, capsys, flag, value):
    with pytest.raises(SystemExit) as exit_info:
        main(["--out-dir", str(tmp_path), "backfill", flag, value])
    assert exit_info.value.code == 2
    assert f"argument {flag}: must be at least 1, got {value}" in capsys.readouterr().err
