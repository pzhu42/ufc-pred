from pathlib import Path

import pytest
from bs4 import BeautifulSoup

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_html():
    def load(name: str) -> str:
        return (FIXTURES / name).read_text(encoding="utf-8")

    return load


@pytest.fixture
def partial_event_html(fixture_html):
    """UFC 335 as it would look mid-event: the last bout on the card has no result flag yet."""
    soup = BeautifulSoup(fixture_html("event_ufc_335.html"), "lxml")
    last_bout = soup.select("tbody tr.b-fight-details__table-row")[-1]
    for flag in last_bout.select("td")[0].find_all(True):
        flag.decompose()
    return str(soup)
