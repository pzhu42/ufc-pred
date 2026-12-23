import logging
from dataclasses import fields

import pytest

from src.scraper.models import Fighter
from src.scraper.parse_fighter import has_fighter_profile, parse_dob, parse_fighter, parse_height_cm, parse_reach_cm

SCRAPED_AT = "2026-12-21T00:00:00+00:00"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("6' 4\"", 193.0), ("5' 11\"", 180.3), ("6' 0\"", 182.9), ("--", None), ("", None)],
)
def test_parse_height_cm(raw, expected):
    assert parse_height_cm(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), [('80"', 203.2), ('75"', 190.5), ('70.5"', 179.1), ("--", None)])
def test_parse_reach_cm(raw, expected):
    assert parse_reach_cm(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), [("Jul 22, 1989", "1989-07-22"), ("--", None), ("", None)])
def test_parse_dob(raw, expected):
    assert parse_dob(raw) == expected


def test_unparseable_values_log_warnings(caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_height_cm("tall") is None
        assert parse_reach_cm("long") is None
        assert parse_dob("1989-07-22") is None
    assert {"Unparseable height", "Unparseable reach", "Unparseable DOB"} <= {
        r.getMessage().split(":")[0] for r in caplog.records
    }


def test_parse_fighter_full_profile(fixture_html):
    fighter = parse_fighter(fixture_html("fighter_adesanya.html"), "1338e2c7480bdf9e", SCRAPED_AT)
    assert fighter == Fighter(
        fighter_id="1338e2c7480bdf9e",
        name="Israel Adesanya",
        nickname="The Last Stylebender",
        height_cm=193.0,
        reach_cm=203.2,
        stance="Switch",
        dob="1989-07-22",
        scraped_at=SCRAPED_AT,
    )


def test_parse_fighter_without_nickname(fixture_html):
    fighter = parse_fighter(fixture_html("fighter_kopylov.html"), "9d83f6da776ff7d6", SCRAPED_AT)
    assert (fighter.name, fighter.nickname, fighter.stance) == ("Roman Kopylov", None, "Southpaw")


@pytest.mark.parametrize(
    ("fixture", "missing"),
    [
        ("fighter_royce_gracie.html", {"nickname", "reach_cm"}),
        ("fighter_dave_beneteau.html", {"reach_cm", "dob"}),
        ("fighter_ufc_4_ee5df903.html", {"nickname", "reach_cm", "stance"}),
    ],
)
def test_parse_fighter_missing_values_are_null(fixture_html, fixture, missing):
    fighter = parse_fighter(fixture_html(fixture), "fighter", SCRAPED_AT)
    nulls = {f.name for f in fields(fighter) if getattr(fighter, f.name) is None}
    assert nulls == missing


def test_parse_fighter_ignores_career_snapshot(fixture_html):
    fighter = parse_fighter(fixture_html("fighter_adesanya.html"), "1338e2c7480bdf9e", SCRAPED_AT)
    assert {f.name for f in fields(fighter)} == {
        "fighter_id", "name", "nickname", "height_cm", "reach_cm", "stance", "dob", "scraped_at"
    }
    assert "24-7-0" not in str(fighter)


def test_parse_fighter_without_name_returns_none(caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_fighter("<html></html>", "abc", SCRAPED_AT) is None


def test_has_fighter_profile(fixture_html):
    assert has_fighter_profile(fixture_html("fighter_adesanya.html"))
    assert not has_fighter_profile("<html></html>")
    assert not has_fighter_profile('<span class="b-content__title-highlight">  </span>')
