import logging

import pytest

from src.scraper.parse import (
    WeightClass,
    extract_id,
    fighter_names,
    is_event_complete,
    normalize_method,
    normalize_weight_class,
    parse_date,
    parse_event,
    parse_event_list,
    parse_fights,
    parse_time,
)

SCRAPED_AT = "2026-12-17T08:00:00+00:00"


def fights_by_order(html: str) -> dict:
    return {f.bout_order: f for f in parse_fights(html, "evt", SCRAPED_AT)}


@pytest.mark.parametrize(
    ("url", "kind", "expected"),
    [
        ("https://www.ufcstats.com/event-details/fa2fca260beeb9c0", "event", "fa2fca260beeb9c0"),
        ("/fight-details/fc11508eb5ae83b0", "fight", "fc11508eb5ae83b0"),
        ("http://ufcstats.com/fighter-details/f166e93d04a8c274", "fighter", "f166e93d04a8c274"),
        ("/fight-details/fc11508eb5ae83b0", "event", None),
        ("", "event", None),
    ],
)
def test_extract_id(url, kind, expected):
    assert extract_id(url, kind) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("5:00", 300), ("0:58", 58), ("18:00", 1080), ("", None), ("--", None), ("1:7", None)],
)
def test_parse_time(raw, expected):
    assert parse_time(raw) == expected


def test_parse_date():
    assert parse_date("December 05, 2026") == "2026-12-05"
    assert parse_date("not a date") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("KO/TKO", "KO/TKO"),
        ("SUB", "SUB"),
        ("U-DEC", "U-DEC"),
        ("S-DEC", "S-DEC"),
        ("M-DEC", "M-DEC"),
        ("DQ", "DQ"),
        ("Overturned", "Overturned"),
        ("CNC", "CNC"),
        ("Other", "Other"),
        ("", None),
    ],
)
def test_normalize_method(raw, expected):
    assert normalize_method(raw) == expected


def test_normalize_method_unknown_logs_warning(caplog):
    with caplog.at_level(logging.WARNING):
        assert normalize_method("Spinning Back Fist Of Doom") == "Other"
    assert "Unknown method" in caplog.text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Lightweight", WeightClass("Lightweight", "male", False, False)),
        ("Light Heavyweight", WeightClass("Light Heavyweight", "male", False, False)),
        ("Women's Strawweight", WeightClass("Strawweight", "female", False, False)),
        ("Catch Weight", WeightClass("Catch Weight", "male", False, True)),
        ("Open Weight", WeightClass("Open Weight", "male", False, False)),
        ("UFC Lightweight Title Bout", WeightClass("Lightweight", "male", True, False)),
        ("UFC Women's Bantamweight Title Bout", WeightClass("Bantamweight", "female", True, False)),
        ("UFC 2 Tournament Title Bout", WeightClass(None, "male", True, False)),
        ("", WeightClass(None, "male", False, False)),
    ],
)
def test_normalize_weight_class(raw, expected):
    assert normalize_weight_class(raw) == expected


def test_parse_event_list(fixture_html):
    listings = parse_event_list(fixture_html("events_completed.html"))
    assert len(listings) == 9
    assert listings[0].event_id == "fa2fca260beeb9c0"
    assert listings[0].event_name == "UFC 335: Oliveira vs. Lopes"
    assert listings[0].event_date == "2026-12-12"
    assert listings[0].url == "https://www.ufcstats.com/event-details/fa2fca260beeb9c0"
    assert listings[-1].event_name == "UFC 1: The Beginning"
    assert listings[-1].event_date == "1993-11-12"


def test_parse_event(fixture_html):
    event = parse_event(fixture_html("event_ufc_335.html"), "fa2fca260beeb9c0", SCRAPED_AT)
    assert event.event_id == "fa2fca260beeb9c0"
    assert event.event_name == "UFC 335: Oliveira vs. Lopes"
    assert event.event_date == "2026-12-12"
    assert event.location == "Las Vegas, Nevada, USA"
    assert event.scraped_at == SCRAPED_AT


def test_parse_fights_main_event_title_fight(fixture_html):
    fights = parse_fights(fixture_html("event_ufc_335.html"), "fa2fca260beeb9c0", SCRAPED_AT)
    assert [f.bout_order for f in fights] == list(range(1, 14))
    assert len({f.fight_id for f in fights}) == 13

    main = fights[0]
    assert main.fight_id == "fc11508eb5ae83b0"
    assert main.event_id == "fa2fca260beeb9c0"
    assert main.fighter_1_id == "f166e93d04a8c274"
    assert main.fighter_2_id == "07225ba28ae309b6"
    assert main.result == "fighter_1"
    assert (main.method, main.method_detail) == ("KO/TKO", "Punch")
    assert (main.round, main.time_seconds) == (1, 58)
    assert (main.weight_class, main.gender, main.title_fight, main.catchweight) == (
        "Lightweight",
        "male",
        True,
        False,
    )
    assert main.time_format is None and main.referee is None and main.total_fight_seconds is None


def test_parse_fights_could_not_continue_is_no_contest(fixture_html):
    cnc = fights_by_order(fixture_html("event_ufc_335.html"))[7]
    assert (cnc.result, cnc.method, cnc.method_detail) == ("no_contest", "CNC", None)
    assert (cnc.round, cnc.time_seconds) == (2, 88)


def test_parse_fights_overturned_is_no_contest(fixture_html):
    fight = fights_by_order(fixture_html("event_fight_for_the_troops_3.html"))[11]
    assert (fight.result, fight.method) == ("no_contest", "Overturned")


def test_parse_fights_dq(fixture_html):
    fight = fights_by_order(fixture_html("event_ufc_259.html"))[3]
    assert (fight.result, fight.method, fight.method_detail) == ("fighter_1", "DQ", None)
    assert (fight.round, fight.time_seconds, fight.title_fight) == (4, 269, True)


def test_parse_fights_draw_women_and_catchweight(fixture_html):
    fights = fights_by_order(fixture_html("event_ufc_334.html"))

    draw = fights[4]
    assert (draw.result, draw.method) == ("draw", "M-DEC")

    women = fights[2]
    assert (women.weight_class, women.gender, women.title_fight) == ("Bantamweight", "female", True)

    catch = fights[9]
    assert (catch.weight_class, catch.catchweight, catch.title_fight) == ("Catch Weight", True, False)


def test_parse_fights_early_ufc(fixture_html):
    fights = fights_by_order(fixture_html("event_ufc_5.html"))
    assert len(fights) == 10
    assert all(f.weight_class == "Open Weight" and f.gender == "male" for f in fights.values())

    superfight = fights[2]
    assert (superfight.result, superfight.method, superfight.title_fight) == ("draw", "Other", True)

    no_detail = fights[3]
    assert (no_detail.method, no_detail.method_detail) == ("KO/TKO", None)


def test_parse_fights_preserves_page_order(fixture_html):
    fight = fights_by_order(fixture_html("event_ufc_5.html"))[1]
    assert (fight.fighter_1_id, fight.fighter_2_id) == ("c670aa48827d6be6", "9fd1f08dd4aec14a")


def test_is_event_complete(fixture_html, partial_event_html):
    assert is_event_complete(fixture_html("event_ufc_335.html"))
    assert is_event_complete(fixture_html("event_ufc_5.html"))
    assert not is_event_complete(partial_event_html)
    assert len(parse_fights(partial_event_html, "evt", SCRAPED_AT)) == 12
    assert not is_event_complete("<html><table><tbody></tbody></table></html>")


def test_parse_fights_skips_bouts_without_result():
    html = """
    <table><tbody>
      <tr class="b-fight-details__table-row" data-href="/fight-details/abc123">
        <td></td>
        <td><a href="/fighter-details/aaa111">A</a><a href="/fighter-details/bbb222">B</a></td>
        <td></td><td></td><td></td><td></td>
        <td><p>Lightweight</p></td><td><p></p></td><td></td><td></td>
      </tr>
    </tbody></table>
    """
    assert parse_fights(html, "evt", SCRAPED_AT) == []


def test_parse_fights_unknown_flag_stores_null_result(caplog):
    html = """
    <table><tbody>
      <tr class="b-fight-details__table-row" data-href="/fight-details/abc123">
        <td><i class="b-flag__text">loss</i></td>
        <td><a href="/fighter-details/aaa111">A</a><a href="/fighter-details/bbb222">B</a></td>
        <td></td><td></td><td></td><td></td>
        <td><p>Lightweight</p></td><td><p>U-DEC</p></td><td>3</td><td>5:00</td>
      </tr>
    </tbody></table>
    """
    with caplog.at_level(logging.WARNING):
        [fight] = parse_fights(html, "evt", SCRAPED_AT)
    assert fight.result is None
    assert "Unknown result flags" in caplog.text


UPCOMING_EVENT = "6bbb8dc6e128779e"


def test_upcoming_event_bouts_have_no_result(fixture_html):
    html = fixture_html("event_upcoming_rodriguez_garcia.html")
    fights = parse_fights(html, UPCOMING_EVENT, SCRAPED_AT, upcoming=True)
    assert len(fights) == 13 and [f.bout_order for f in fights] == list(range(1, 14))
    assert all(f.result is None and f.method is None and f.round is None and f.time_seconds is None for f in fights)
    main = fights[0]
    assert (main.fight_id, main.fighter_1_id, main.fighter_2_id) == ("f2c9950b9e47f04f", "cbf5e6f231b55443", "97cf1a2c7c5e7889")
    assert (main.weight_class, main.gender) == ("Featherweight", "male")
    names = fighter_names(html)
    assert (names["cbf5e6f231b55443"], names["97cf1a2c7c5e7889"]) == ("Yair Rodriguez", "Steve Garcia")
    assert len(names) == 26

    assert parse_fights(html, UPCOMING_EVENT, SCRAPED_AT) == []
    assert parse_fights(fixture_html("event_ufc_335.html"), "fa2fca260beeb9c0", SCRAPED_AT, upcoming=True) == []


def test_upcoming_listing(fixture_html):
    listings = parse_event_list(fixture_html("events_upcoming.html"))
    assert listings[0].event_id == UPCOMING_EVENT and listings[0].event_date == "2027-01-16"
    assert len(listings) == 6 and all(e.event_date > "2026-12-27" for e in listings)
