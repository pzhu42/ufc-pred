import pytest
import requests

from src.scraper.fetch import UFCStatsClient
from src.scraper.parse import is_event_complete
from src.scraper.parse_fighter import has_fighter_profile
from src.scraper.urls import canonical_url


class FakeResponse:
    def __init__(self, text: str = "", status_code: int = 200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []
        self.headers: dict = {}

    def request(self, method: str, url: str, **kwargs):
        self.calls.append((method, url))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("src.scraper.fetch.time.sleep", lambda _: None)


def make_client(tmp_path, responses, **kwargs) -> tuple[UFCStatsClient, FakeSession]:
    client = UFCStatsClient(cache_dir=tmp_path, **kwargs)
    client.session = FakeSession(responses)
    return client, client.session


@pytest.mark.parametrize(
    "url",
    [
        "/event-details/abc",
        "http://ufcstats.com/event-details/abc",
        "http://www.ufcstats.com/event-details/abc",
        "https://www.ufcstats.com/event-details/abc",
    ],
)
def test_canonical_url(url):
    assert canonical_url(url) == "https://www.ufcstats.com/event-details/abc"


def test_rejects_delay_below_one_second(tmp_path):
    with pytest.raises(ValueError):
        UFCStatsClient(delay=0.5, cache_dir=tmp_path)


def test_cache_hit_skips_network(tmp_path):
    client, session = make_client(tmp_path, [FakeResponse("<html>event</html>")])
    first = client.get("/event-details/abc")
    second = client.get("http://ufcstats.com/event-details/abc")
    assert len(session.calls) == 1
    assert first == second


def test_refresh_bypasses_cache(tmp_path):
    client, _ = make_client(tmp_path, [FakeResponse("old")])
    client.get("/event-details/abc")

    refreshing, session = make_client(tmp_path, [FakeResponse("new")], refresh=True)
    assert refreshing.get("/event-details/abc").html == "new"
    assert len(session.calls) == 1


def test_use_cache_false_does_not_store(tmp_path):
    client, session = make_client(tmp_path, [FakeResponse("a"), FakeResponse("b")])
    client.get("/statistics/events/completed", use_cache=False)
    assert client.get("/statistics/events/completed").html == "b"
    assert len(session.calls) == 2


def test_incomplete_event_is_refetched_then_cached_once_complete(tmp_path, fixture_html, partial_event_html):
    complete = fixture_html("event_ufc_335.html")
    client, session = make_client(tmp_path, [FakeResponse(partial_event_html), FakeResponse(complete)])

    first = client.get("/event-details/fa2fca260beeb9c0", is_final=is_event_complete)
    assert first.html == partial_event_html
    assert not list(tmp_path.iterdir())

    second = client.get("/event-details/fa2fca260beeb9c0", is_final=is_event_complete)
    assert second.html == complete
    assert len(session.calls) == 2

    third = client.get("/event-details/fa2fca260beeb9c0", is_final=is_event_complete)
    assert third == second
    assert len(session.calls) == 2


def test_partial_page_already_in_cache_is_replaced(tmp_path, fixture_html, partial_event_html):
    stale, _ = make_client(tmp_path, [FakeResponse(partial_event_html)])
    stale.get("/event-details/fa2fca260beeb9c0")

    complete = fixture_html("event_ufc_335.html")
    client, session = make_client(tmp_path, [FakeResponse(complete)])
    assert client.get("/event-details/fa2fca260beeb9c0", is_final=is_event_complete).html == complete
    assert len(session.calls) == 1

    offline, offline_session = make_client(tmp_path, [])
    assert offline.get("/event-details/fa2fca260beeb9c0", is_final=is_event_complete).html == complete
    assert offline_session.calls == []


def test_retries_on_server_error_and_connection_error(tmp_path):
    responses = [FakeResponse(status_code=503), requests.ConnectionError("boom"), FakeResponse("ok")]
    client, session = make_client(tmp_path, responses)
    assert client.get("/event-details/abc").html == "ok"
    assert len(session.calls) == 3


def test_gives_up_after_max_retries(tmp_path):
    client, _ = make_client(tmp_path, [FakeResponse(status_code=500)] * 2, max_retries=1)
    with pytest.raises(requests.HTTPError):
        client.get("/event-details/abc")


def test_does_not_retry_client_errors(tmp_path):
    client, session = make_client(tmp_path, [FakeResponse(status_code=404)])
    with pytest.raises(requests.HTTPError):
        client.get("/event-details/missing")
    assert len(session.calls) == 1


def test_solves_bot_challenge_and_does_not_cache_it(tmp_path):
    challenge = '<p>Checking your browser…</p><script>var nonce="abc",\n target="0";</script>'
    responses = [FakeResponse(challenge), FakeResponse(status_code=204), FakeResponse("real page")]
    client, session = make_client(tmp_path, responses)

    assert client.get("/event-details/abc").html == "real page"
    assert [m for m, _ in session.calls] == ["GET", "POST", "GET"]
    assert session.calls[1][1] == "https://www.ufcstats.com/__c"


def test_bad_fighter_page_is_not_cached(tmp_path, fixture_html):
    profile = fixture_html("fighter_adesanya.html")
    client, session = make_client(tmp_path, [FakeResponse("<html></html>"), FakeResponse(profile)])

    assert client.get("/fighter-details/1338e2c7480bdf9e", is_final=has_fighter_profile).html == "<html></html>"
    assert not list(tmp_path.iterdir())
    assert client.get("/fighter-details/1338e2c7480bdf9e", is_final=has_fighter_profile).html == profile
    assert client.get("/fighter-details/1338e2c7480bdf9e", is_final=has_fighter_profile).html == profile
    assert len(session.calls) == 2


def test_bad_fighter_page_already_in_cache_is_refetched(tmp_path, fixture_html):
    stale, _ = make_client(tmp_path, [FakeResponse("<html></html>")])
    stale.get("/fighter-details/1338e2c7480bdf9e")

    profile = fixture_html("fighter_adesanya.html")
    client, session = make_client(tmp_path, [FakeResponse(profile)])
    assert client.get("/fighter-details/1338e2c7480bdf9e", is_final=has_fighter_profile).html == profile
    assert len(session.calls) == 1

    offline, offline_session = make_client(tmp_path, [])
    assert offline.get("/fighter-details/1338e2c7480bdf9e", is_final=has_fighter_profile).html == profile
    assert offline_session.calls == []
