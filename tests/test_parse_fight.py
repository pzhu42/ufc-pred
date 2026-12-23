import logging
from collections import defaultdict
from dataclasses import fields

import pytest

from src.scraper.models import FightStats
from src.scraper.parse import parse_fights
from src.scraper.parse_fight import (
    has_fight_details,
    merge_fight_detail,
    parse_fight_detail,
    parse_fight_stats,
    parse_round_lengths,
    parse_scheduled_rounds,
    total_fight_seconds,
)

STAT_FIELDS = [f.name for f in fields(FightStats) if f.name not in ("fight_id", "fighter_id", "round")]


@pytest.mark.parametrize(
    ("time_format", "lengths", "scheduled"),
    [
        ("3 Rnd (5-5-5)", [300, 300, 300], 3),
        ("5 Rnd (5-5-5-5-5)", [300] * 5, 5),
        ("1 Rnd (30)", [1800], 1),
        ("1 Rnd + OT (31-5)", [1860, 300], 2),
        ("1 Rnd + 2OT (15-3-3)", [900, 180, 180], 3),
        ("No Time Limit", None, 1),
        ("", None, None),
    ],
)
def test_round_lengths_and_scheduled_rounds(time_format, lengths, scheduled):
    assert parse_round_lengths(time_format) == lengths
    assert parse_scheduled_rounds(time_format) == scheduled


@pytest.mark.parametrize(
    ("time_format", "round", "time_seconds", "expected"),
    [
        ("3 Rnd (5-5-5)", 1, 58, 58),
        ("3 Rnd (5-5-5)", 3, 300, 900),
        ("1 Rnd + 2OT (15-3-3)", 3, 180, 1260),
        ("1 Rnd + OT (31-5)", 2, 300, 2160),
        ("No Time Limit", 1, 949, 949),
        ("No Time Limit", 2, 60, None),
        ("3 Rnd (5-5-5)", 4, 60, None),
        ("3 Rnd (5-5-5)", None, 60, None),
    ],
)
def test_total_fight_seconds(time_format, round, time_seconds, expected):
    assert total_fight_seconds(time_format, round, time_seconds) == expected


def test_unknown_time_format_logs_warning(caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_scheduled_rounds("Best of three falls") is None
    assert "Unknown time format" in caplog.text


def test_detail_uses_corner_order_and_status_result(fixture_html):
    detail = parse_fight_detail(fixture_html("fight_adesanya_kopylov_corner_order.html"), "87d213d3fe0bfe05")
    assert (detail.fighter_1_id, detail.fighter_2_id) == ("1338e2c7480bdf9e", "9d83f6da776ff7d6")
    assert detail.result == "fighter_2"
    assert detail.time_format == "5 Rnd (5-5-5-5-5)"
    assert (detail.scheduled_rounds, detail.round, detail.total_fight_seconds) == (5, 5, 1500)
    assert detail.referee == "Marc Goddard"


def test_detail_decision_ignores_scorecards(fixture_html):
    detail = parse_fight_detail(fixture_html("fight_ufc_334_main_5rd_dec.html"), "30dbf1eceb2e1f8d")
    assert detail.method_detail is None
    assert detail.result == "fighter_1"


@pytest.mark.parametrize(
    ("fixture", "result", "method_detail", "total"),
    [
        ("fight_ufc_259_dq.html", "fighter_2", "Illegal Knee to Grounded Opponent", 1169),
        ("fight_troops_3_overturned.html", "no_contest", "Failed Drug Test by Medeiros", 167),
        ("fight_ufc_335_cnc.html", "no_contest", "Low Blows by Hooper", 388),
        ("fight_ufc_atlanta_overturned_draw.html", "draw", "Technical Decision after Headbutt by Abdul-Malik", 636),
        ("fight_ufc_334_draw.html", "draw", None, 900),
        ("fight_ufc_334_women_title.html", "fighter_1", "Rear Naked Choke", 989),
        ("fight_ufc_334_catchweight.html", "fighter_2", "Punch to Head At Distance", 200),
        ("fight_ufc_5_superfight_draw.html", "draw", "Time Expired", 2160),
        ("fight_ufc_5_final.html", "fighter_1", "Keylock From Side Control", 181),
        ("fight_ufc_20_two_overtimes.html", "fighter_1", None, 1260),
        ("fight_ufc_4_no_time_limit.html", "fighter_1", "Triangle Choke From Bottom Guard", 949),
    ],
)
def test_detail_edge_cases(fixture_html, fixture, result, method_detail, total):
    detail = parse_fight_detail(fixture_html(fixture), "fight")
    assert detail.result == result
    assert detail.method_detail == method_detail
    assert detail.total_fight_seconds == total


def test_detail_unknown_status_stores_null_result(caplog):
    html = """
    <div class="b-fight-details__person"><i class="b-fight-details__person-status">?</i>
      <a href="/fighter-details/aaa111">A</a></div>
    <div class="b-fight-details__person"><i class="b-fight-details__person-status">?</i>
      <a href="/fighter-details/bbb222">B</a></div>
    """
    with caplog.at_level(logging.WARNING):
        detail = parse_fight_detail(html, "fight")
    assert detail.result is None
    assert detail.time_format is None and detail.total_fight_seconds is None


def test_merge_switches_to_corner_order(fixture_html):
    event_html = fixture_html("event_ufc_259.html")
    fight = next(f for f in parse_fights(event_html, "6e2b1d631832921d", "t") if f.bout_order == 3)
    assert (fight.fighter_1_id, fight.result) == ("cb696ebfb6598724", "fighter_1")

    merged = merge_fight_detail(fight, parse_fight_detail(fixture_html("fight_ufc_259_dq.html"), fight.fight_id))
    assert (merged.fighter_1_id, merged.fighter_2_id) == ("d661ce4da776fc20", "cb696ebfb6598724")
    assert merged.result == "fighter_2"
    assert (merged.method, merged.method_detail) == ("DQ", "Illegal Knee to Grounded Opponent")
    assert (merged.bout_order, merged.weight_class, merged.title_fight) == (3, "Bantamweight", True)
    assert (merged.scheduled_rounds, merged.total_fight_seconds, merged.referee) == (5, 1169, "Mark Smith")


def test_merge_returns_none_on_fighter_mismatch(fixture_html, caplog):
    fight = parse_fights(fixture_html("event_ufc_335.html"), "evt", "t")[0]
    detail = parse_fight_detail(fixture_html("fight_ufc_259_dq.html"), fight.fight_id)
    with caplog.at_level(logging.WARNING):
        assert merge_fight_detail(fight, detail) is None
    assert "Fighter mismatch" in caplog.text


def test_has_fight_details(fixture_html):
    assert has_fight_details(fixture_html("fight_ufc_259_dq.html"))
    assert has_fight_details(fixture_html("fight_ufc_4_no_stats.html"))
    assert not has_fight_details("<html><body>Not found</body></html>")
    assert not has_fight_details(fixture_html("event_ufc_259.html"))


def test_stats_totals_and_rounds(fixture_html):
    stats = parse_fight_stats(fixture_html("fight_ufc_259_dq.html"), "15c9cb5f9320c555")
    assert len(stats) == 10
    assert sorted({s.round for s in stats}) == [0, 1, 2, 3, 4]

    yan = next(s for s in stats if s.fighter_id == "d661ce4da776fc20" and s.round == 0)
    assert (yan.kd, yan.sig_str_landed, yan.sig_str_attempted) == (1, 86, 137)
    assert (yan.total_str_landed, yan.total_str_attempted) == (103, 157)
    assert (yan.td_landed, yan.td_attempted, yan.sub_att, yan.reversals) == (7, 7, 0, 0)
    assert yan.ctrl_seconds == 252
    assert (yan.head_landed, yan.head_attempted, yan.body_landed, yan.leg_landed) == (48, 96, 21, 17)
    assert (yan.distance_landed, yan.clinch_landed, yan.ground_landed) == (64, 12, 10)


@pytest.mark.parametrize(
    "fixture",
    ["fight_ufc_259_dq.html", "fight_ufc_334_main_5rd_dec.html", "fight_ufc_20_two_overtimes.html"],
)
def test_stats_rounds_sum_to_totals(fixture_html, fixture):
    stats = parse_fight_stats(fixture_html(fixture), "fight")
    totals = {s.fighter_id: s for s in stats if s.round == 0}
    rounds: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for s in stats:
        if s.round > 0:
            for name in STAT_FIELDS:
                rounds[s.fighter_id][name].append(getattr(s, name))
    for fighter_id, total in totals.items():
        for name in STAT_FIELDS:
            values = rounds[fighter_id][name]
            expected = None if all(v is None for v in values) else sum(v or 0 for v in values)
            assert expected == getattr(total, name), (fighter_id, name)


def test_stats_missing_values_are_null(fixture_html):
    stats = parse_fight_stats(fixture_html("fight_ufc_5_final.html"), "6ca94b35719eb300")
    assert len(stats) == 4
    assert all(s.ctrl_seconds is None for s in stats)
    severn = next(s for s in stats if s.fighter_id == "c670aa48827d6be6" and s.round == 0)
    assert (severn.td_landed, severn.td_attempted, severn.sub_att) == (1, 1, 1)


def test_stats_overtime_round(fixture_html):
    stats = parse_fight_stats(fixture_html("fight_ufc_5_superfight_draw.html"), "db8df615610f3632")
    assert sorted({s.round for s in stats}) == [0, 1, 2]


def test_stats_unavailable_returns_empty(fixture_html):
    assert parse_fight_stats(fixture_html("fight_ufc_4_no_stats.html"), "b80e6a799c95d499") == []
