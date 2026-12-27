import logging
from dataclasses import replace
from itertools import count

import pandas as pd
import pytest

from src.ml.features import assign_sides, build_features, write_features
from src.scraper.load import CsvLoader
from src.scraper.models import EVENTS, FIGHT_STATS, FIGHTERS, FIGHTS, Event, Fight, Fighter, FightStats
from src.scraper.validate import load_tables

A, B, C, D, E = "aaaa", "bbbb", "cccc", "dddd", "eeee"
_dirs = count()


def fight(fight_id, day, f1, f2, result="fighter_1", method="U-DEC", seconds=900, **kw) -> Fight:
    return Fight(
        fight_id=fight_id, event_id=day, bout_order=1, fighter_1_id=f1, fighter_2_id=f2, result=result,
        method=method, method_detail=None, round=1, time_seconds=None, total_fight_seconds=seconds,
        time_format=None, scheduled_rounds=3, weight_class="Lightweight", gender=kw.pop("gender", "male"),
        title_fight=False, catchweight=kw.pop("catchweight", False), scraped_at="t", **kw,
    )


def stats(fight_id, fighter_id, kd=0, sig=(0, 0), td=(0, 0), sub_att=0, ctrl=0) -> FightStats:
    return FightStats(
        fight_id=fight_id, fighter_id=fighter_id, round=0, kd=kd, sig_str_landed=sig[0], sig_str_attempted=sig[1],
        td_landed=td[0], td_attempted=td[1], sub_att=sub_att, ctrl_seconds=ctrl,
    )


def build(tmp_path, fights, fight_stats=(), fighters=(), start="1990-01-01") -> pd.DataFrame:
    """Write hand-built tables through the real CSV loader and build features from them."""
    out = tmp_path / str(next(_dirs))
    loader = CsvLoader(out)
    days = sorted({f.event_id for f in fights})
    loader.upsert(EVENTS, [Event(event_id=d, event_name=d, event_date=d, location=None, scraped_at="t") for d in days])
    loader.upsert(FIGHTS, list(fights))
    loader.upsert(FIGHT_STATS, list(fight_stats))
    loader.upsert(FIGHTERS, list(fighters))
    return build_features(load_tables(out), start=start)


def side(features: pd.DataFrame, fight_id: str, fighter_id: str) -> dict:
    """One fighter's features in one fight, without the a_/b_ prefix."""
    row = features.set_index("fight_id").loc[fight_id]
    prefix = "a_" if row.a_fighter_id == fighter_id else "b_"
    return {k.removeprefix(prefix): v for k, v in row.items() if k.startswith(prefix)}


# A beats B by KO in 5 minutes, then beats C on points over 15, then fights debutant D.
FIGHTS_ABC = [
    fight("f1", "2020-01-01", A, B, method="KO/TKO", seconds=300),
    fight("f2", "2020-06-01", A, C),
    fight("f3", "2021-01-01", A, D),
]
STATS_ABC = [
    stats("f1", A, kd=1, sig=(20, 40), td=(1, 2), ctrl=60),
    stats("f1", B, sig=(10, 20), td=(0, 3), sub_att=1, ctrl=30),
    stats("f2", A, sig=(40, 60), td=(2, 4), ctrl=300),
    stats("f2", C, sig=(30, 90), td=(1, 1)),
    stats("f3", A, kd=2, sig=(50, 70), td=(3, 3), ctrl=400),
    stats("f3", D, sig=(5, 50)),
]
FIGHTER_A = Fighter(
    fighter_id=A, name="A", nickname=None, height_cm=180.0, reach_cm=185.0, stance="Orthodox", dob="1990-01-01",
    scraped_at="t",
)


@pytest.fixture
def abc(tmp_path):
    return build(tmp_path, FIGHTS_ABC, STATS_ABC, [FIGHTER_A])


def test_record_rates_and_elo_are_hand_calculated(abc):
    a = side(abc, "f3", A)
    assert a["ufc_debut"] == False  # noqa: E712
    assert (a["ufc_fights"], a["ufc_wins"], a["ufc_losses"], a["ufc_draws"], a["ufc_no_contests"]) == (2, 2, 0, 0, 0)
    assert (a["ufc_win_rate"], a["ufc_win_streak"], a["ufc_finish_rate"]) == (1.0, 2, 0.5)
    assert a["ufc_days_since_last_fight"] == 214
    expected = {
        "sig_str_landed_pm": 60 / 20,
        "sig_str_absorbed_pm": 40 / 20,
        "sig_str_acc": 60 / 100,
        "sig_str_def": 1 - 40 / 110,
        "td_landed_p15": 3 / 20 * 15,
        "td_acc": 3 / 6,
        "td_def": 1 - 1 / 4,
        "sub_att_p15": 0.0,
        "kd_p15": 1 / 20 * 15,
        "ctrl_share": 360 / 1200,
    }
    for name, value in expected.items():
        assert a[f"ufc_{name}"] == pytest.approx(value, abs=1e-6), name
        assert a[f"ufc_{name}_l3"] == pytest.approx(value, abs=1e-6), name
    assert a["ufc_elo"] == pytest.approx(1531.263693, abs=1e-6)
    assert a["age"] == pytest.approx(31.000684, abs=1e-6)
    assert (a["height_cm"], a["reach_cm"], a["stance"]) == (180.0, 185.0, "Orthodox")
    assert side(abc, "f2", A)["ufc_elo"] == 1516.0


def test_debutant_has_null_rates_not_zero(abc):
    d = side(abc, "f3", D)
    assert d["ufc_debut"] == True  # noqa: E712
    assert (d["ufc_fights"], d["ufc_wins"], d["ufc_win_streak"], d["ufc_elo"]) == (0, 0, 0, 1500.0)
    nulls = ["ufc_win_rate", "ufc_finish_rate", "ufc_days_since_last_fight", "age", "height_cm", "reach_cm", "stance"]
    nulls += [k for k in d if k.startswith("ufc_") and ("_pm" in k or "_p15" in k or "_acc" in k or "_def" in k or "ctrl" in k)]
    assert all(pd.isna(d[k]) for k in nulls), [k for k in nulls if not pd.isna(d[k])]


def test_diffs_are_a_minus_b(abc):
    row = abc.set_index("fight_id").loc["f3"]
    assert row.diff_ufc_elo == pytest.approx(row.a_ufc_elo - row.b_ufc_elo)
    assert row.diff_ufc_fights == row.a_ufc_fights - row.b_ufc_fights
    assert pd.isna(row.diff_ufc_sig_str_acc)
    assert "diff_stance" not in row and "diff_ufc_debut" not in row


def test_own_result_and_stats_do_not_change_features(tmp_path, abc):
    flipped = [*FIGHTS_ABC[:2], replace(FIGHTS_ABC[2], result="fighter_2", method="SUB", total_fight_seconds=42)]
    new_stats = [*STATS_ABC[:4], stats("f3", A, sig=(1, 99)), stats("f3", D, kd=5, sig=(99, 99), ctrl=999)]
    changed = build(tmp_path, flipped, new_stats, [FIGHTER_A])
    before, after = abc.set_index("fight_id").loc["f3"], changed.set_index("fight_id").loc["f3"]
    assert before.drop("a_win").equals(after.drop("a_win"))
    assert before.a_win != after.a_win


def test_later_fights_do_not_change_earlier_rows(tmp_path, abc):
    later = [
        replace(FIGHTS_ABC[2], result="fighter_2"),
        fight("f4", "2021-06-01", A, B, result="fighter_2", method="KO/TKO", seconds=10),
    ]
    extra_stats = [stats("f4", A, sig=(0, 100)), stats("f4", B, kd=3, sig=(100, 100))]
    changed = build(tmp_path, [*FIGHTS_ABC[:2], *later], STATS_ABC + extra_stats, [FIGHTER_A])
    pd.testing.assert_frame_equal(abc[abc.fight_id.isin(["f1", "f2"])], changed[changed.fight_id.isin(["f1", "f2"])])


def test_swapping_corners_gives_identical_rows(tmp_path, abc):
    swapped = [
        replace(f, fighter_1_id=f.fighter_2_id, fighter_2_id=f.fighter_1_id, result="fighter_2") for f in FIGHTS_ABC
    ]
    pd.testing.assert_frame_equal(abc, build(tmp_path, swapped, STATS_ABC, [FIGHTER_A]))


def test_sides_ignore_corner_order():
    assert assign_sides("f1", A, B) == assign_sides("f1", B, A)
    assert {assign_sides(f"f{i}", A, B)[0] for i in range(20)} == {A, B}


def test_same_day_fights_do_not_count_including_elo(tmp_path):
    tournament = [
        fight("q1", "1994-03-11", A, B, method="SUB"),
        fight("q2", "1994-03-11", C, D, method="SUB"),
        fight("final", "1994-03-11", A, C, method="SUB"),
        fight("next", "1994-09-09", A, E),
    ]
    features = build(tmp_path, tournament)
    final = side(features, "final", A)
    assert (final["ufc_fights"], final["ufc_debut"], final["ufc_elo"]) == (0, True, 1500.0)
    assert side(features, "final", C)["ufc_elo"] == 1500.0

    after = side(features, "next", A)
    assert (after["ufc_fights"], after["ufc_wins"], after["ufc_win_streak"]) == (2, 2, 2)
    assert after["ufc_days_since_last_fight"] == 182
    assert after["ufc_elo"] == 1532.0


def test_null_stats_are_left_out_of_that_rate_only(tmp_path):
    no_time = [replace(FIGHTS_ABC[0], total_fight_seconds=None), *FIGHTS_ABC[1:]]
    no_attempts = [*STATS_ABC[:3], replace(STATS_ABC[3], sig_str_attempted=None), *STATS_ABC[4:]]
    a = side(build(tmp_path, no_time, no_attempts), "f3", A)
    assert a["ufc_sig_str_landed_pm"] == pytest.approx(40 / 15)
    assert a["ufc_kd_p15"] == 0.0
    assert a["ufc_ctrl_share"] == pytest.approx(300 / 900)
    assert a["ufc_sig_str_acc"] == pytest.approx(60 / 100)
    assert a["ufc_sig_str_def"] == pytest.approx(1 - 10 / 20)
    assert a["ufc_sig_str_absorbed_pm"] == pytest.approx(30 / 15)


def test_fight_without_stats_rows_leaves_rates_null(tmp_path):
    a = side(build(tmp_path, FIGHTS_ABC), "f3", A)
    assert a["ufc_fights"] == 2
    assert pd.isna(a["ufc_sig_str_acc"]) and pd.isna(a["ufc_kd_p15"])


def test_last_three_uses_most_recent_fights(tmp_path):
    days = ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01"]
    fights = [fight(f"g{i}", d, A, f"opp{i}", seconds=300) for i, d in enumerate(days)]
    fight_stats = [stats(f"g{i}", A, sig=(10 * (i + 1), 100)) for i in range(4)]
    a = side(build(tmp_path, fights, fight_stats), "g4", A)
    assert a["ufc_sig_str_landed_pm"] == pytest.approx(100 / 20)
    assert a["ufc_sig_str_landed_pm_l3"] == pytest.approx(90 / 15)


def test_draws_no_contests_and_dqs(tmp_path):
    fights = [
        fight("e1", "2020-01-01", E, "x", method="DQ"),
        fight("e2", "2020-02-01", E, "y", result="draw", method="M-DEC"),
        fight("e3", "2020-03-01", E, "z", result="no_contest", method="CNC"),
        fight("e4", "2020-04-01", "w", E, method="KO/TKO"),
        fight("e5", "2020-05-01", E, "v"),
        fight("e6", "2020-06-01", E, "u", result=None, method=None),
    ]
    features = build(tmp_path, fights)
    assert list(features.fight_id) == ["e4", "e5"]

    e = side(features, "e5", E)
    assert (e["ufc_fights"], e["ufc_wins"], e["ufc_losses"], e["ufc_draws"], e["ufc_no_contests"]) == (4, 1, 1, 1, 1)
    assert (e["ufc_win_rate"], e["ufc_win_streak"], e["ufc_finish_rate"]) == (0.5, 0, 0.0)
    assert e["ufc_elo"] == pytest.approx(1498.561226, abs=1e-6)


@pytest.mark.parametrize(
    ("results", "streak"),
    [(["loss", "win", "nc", "win"], 2), (["win", "win", "draw"], 0), (["win", "loss"], 0)],
)
def test_win_streak_skips_no_contests_and_resets_on_draws(tmp_path, results, streak):
    codes = {"win": ("fighter_1", "U-DEC"), "loss": ("fighter_2", "U-DEC"), "draw": ("draw", "M-DEC"), "nc": ("no_contest", "CNC")}
    fights = [
        fight(f"s{i}", f"2020-0{i + 1}-01", A, f"opp{i}", result=codes[r][0], method=codes[r][1])
        for i, r in enumerate(results)
    ]
    fights.append(fight("last", "2021-01-01", A, B))
    assert side(build(tmp_path, fights), "last", A)["ufc_win_streak"] == streak


def test_start_date_filters_rows_but_not_history(tmp_path):
    features = build(tmp_path, FIGHTS_ABC, STATS_ABC, start="2020-06-01")
    assert list(features.fight_id) == ["f2", "f3"]
    assert side(features, "f2", A)["ufc_fights"] == 1


def test_target_is_a_win(abc):
    for row in abc.itertuples():
        assert row.a_win == int(row.a_fighter_id == A)


def test_leaky_columns_are_not_output(abc):
    leaky = {"result", "method", "method_detail", "round", "time_seconds", "total_fight_seconds", "bout_order", "scraped_at"}
    assert not leaky & set(abc.columns)
    assert not {c for c in abc.columns if c.startswith(("fighter_1", "fighter_2"))}


def test_data_checks_are_logged_and_gender_corrected(tmp_path, caplog):
    fights = [
        fight("w1", "2016-01-01", A, B, gender="female"),
        fight("w2", "2016-06-01", A, C, catchweight=True),
        fight("w3", "2016-07-01", D, E, catchweight=True),
    ]
    with caplog.at_level(logging.INFO):
        features = build(tmp_path, fights, [stats("w1", A), stats("w1", B)])
    genders = features.set_index("fight_id").gender
    assert (genders["w2"], genders["w3"]) == ("female", "male")
    assert "1 catchweight fights marked male" in caplog.text
    assert "2 fights since 2015-01-01 have no fight_stats rows (e.g. w2, w3)" in caplog.text


def test_running_twice_is_identical(tmp_path):
    first, second = (build(tmp_path, FIGHTS_ABC, STATS_ABC, [FIGHTER_A]) for _ in range(2))
    write_features(first, tmp_path / "one.csv")
    write_features(second, tmp_path / "two.csv")
    assert (tmp_path / "one.csv").read_bytes() == (tmp_path / "two.csv").read_bytes()
    assert list(first.event_date) == sorted(first.event_date)


# B beats C, then A beats B (B rated 1516 going in) and loses to C (C rated 1484 going in), then A fights D.
FIGHTS_OPP = [
    fight("g1", "2020-01-01", B, C, seconds=600),
    fight("g2", "2020-03-01", A, B, seconds=300),
    fight("g3", "2020-06-01", C, A, seconds=600),
    fight("g4", "2021-01-01", A, D),
]
STATS_OPP = [
    stats("g1", B, sig=(30, 60)),
    stats("g1", C, sig=(20, 50)),
    stats("g2", A, sig=(25, 50)),
    stats("g2", B, sig=(5, 20)),
    stats("g3", A, sig=(40, 80)),
    stats("g3", C, sig=(50, 90)),
]
OPP_FEATURES = ["ufc_opp_elo_avg", "ufc_opp_elo_avg_l3", "ufc_best_win_elo", "ufc_elo_change_l3", "ufc_adj_sig_str_pm"]


@pytest.fixture
def opp(tmp_path):
    return build(tmp_path, FIGHTS_OPP, STATS_OPP)


def test_opponent_quality_is_hand_calculated(opp):
    a = side(opp, "g4", A)
    assert a["ufc_opp_elo_avg"] == pytest.approx((1516 + 1484) / 2)
    assert a["ufc_opp_elo_avg_l3"] == pytest.approx(1500.0)
    assert a["ufc_best_win_elo"] == pytest.approx(1516.0)
    assert a["ufc_elo"] == pytest.approx(1499.233190, abs=1e-6)
    assert a["ufc_elo_change_l3"] == pytest.approx(1499.233190 - 1500, abs=1e-6)
    # g2: A lands 25 in 5 min = 5.0 against B, who had absorbed 20 in 10 min = 2.0 before. g3: 40 in 10 min = 4.0
    # against C, who had absorbed 30 in 10 min = 3.0 before. Mean of 3.0 and 1.0.
    assert a["ufc_adj_sig_str_pm"] == pytest.approx(2.0)

    g3 = opp.set_index("fight_id").loc["g3"]
    sign = 1 if g3.a_fighter_id == A else -1
    assert g3.diff_ufc_opp_elo_avg == pytest.approx(sign * (1516 - 1500))
    assert pd.isna(opp.set_index("fight_id").loc["g4"].diff_ufc_best_win_elo)


def test_opponent_quality_is_null_without_usable_history(opp):
    assert all(pd.isna(side(opp, "g4", D)[f]) for f in OPP_FEATURES)
    b = side(opp, "g2", B)
    assert b["ufc_opp_elo_avg"] == 1500.0 and b["ufc_best_win_elo"] == 1500.0
    # C had no fights before g1, so B's only fight can't be adjusted.
    assert pd.isna(b["ufc_adj_sig_str_pm"])
    c = side(opp, "g3", C)
    assert pd.isna(c["ufc_best_win_elo"]) and c["ufc_elo_change_l3"] == pytest.approx(-16.0)


def test_best_win_ignores_draws_and_no_contests(tmp_path):
    fights = [
        fight("d0", "2019-06-01", B, "x"),
        fight("d1", "2020-01-01", A, B, result="draw"),
        fight("d2", "2020-02-01", A, C, result="no_contest", method="Overturned"),
        fight("d3", "2020-03-01", A, D),
    ]
    a = side(build(tmp_path, fights), "d3", A)
    assert pd.isna(a["ufc_best_win_elo"])
    assert a["ufc_opp_elo_avg"] == pytest.approx((1516 + 1500) / 2)


def test_last_three_opponent_features(tmp_path):
    fights = [
        fight("h0", "2019-06-01", B, "x"),
        fight("h1", "2020-01-01", A, B),
        *(fight(f"h{i}", f"2020-0{i}-01", A, f"o{i}") for i in (2, 3, 4)),
        fight("h5", "2020-05-01", A, "o5"),
    ]
    a = side(build(tmp_path, fights), "h5", A)
    assert a["ufc_opp_elo_avg"] == pytest.approx((1516 + 3 * 1500) / 4)
    assert a["ufc_opp_elo_avg_l3"] == pytest.approx(1500.0)
    assert a["ufc_best_win_elo"] == pytest.approx(1516.0)
    assert a["ufc_elo"] == pytest.approx(1560.369582, abs=1e-6)
    assert a["ufc_elo_change_l3"] == pytest.approx(1560.369582 - 1516.736307, abs=1e-6)


def test_opponents_later_results_do_not_change_a_row(tmp_path, opp):
    later = [
        fight("c_later", "2020-09-01", "zzzz", C, method="KO/TKO", seconds=60),
        fight("b_later", "2020-12-31", B, "yyyy", seconds=900),
    ]
    later_stats = [stats("c_later", "zzzz", sig=(99, 99)), stats("b_later", "yyyy", sig=(200, 200))]
    changed = build(tmp_path, FIGHTS_OPP + later, STATS_OPP + later_stats)
    pd.testing.assert_series_equal(opp.set_index("fight_id").loc["g4"], changed.set_index("fight_id").loc["g4"])


def test_later_and_same_day_fights_do_not_change_opponent_features(tmp_path, opp):
    after = build(tmp_path, FIGHTS_OPP + [fight("g5", "2021-06-01", D, C, seconds=100)], STATS_OPP + [stats("g5", D, sig=(80, 80))])
    keep = ["g1", "g2", "g3", "g4"]
    pd.testing.assert_frame_equal(opp[opp.fight_id.isin(keep)], after[after.fight_id.isin(keep)])

    tournament = [
        fight("q1", "1994-03-11", C, D, seconds=600),
        fight("final", "1994-03-11", A, C, seconds=600),
        fight("next", "1994-09-09", A, E),
    ]
    tournament_stats = [stats("q1", C, sig=(10, 20)), stats("q1", D, sig=(30, 40)), stats("final", A, sig=(60, 60))]
    features = build(tmp_path, tournament, tournament_stats)
    assert all(pd.isna(side(features, "final", A)[f]) for f in OPP_FEATURES)
    nxt = side(features, "next", A)
    # C's same-day semi-final doesn't count as earlier history: C was 1500 going into the final and had absorbed nothing yet.
    assert (nxt["ufc_opp_elo_avg"], nxt["ufc_best_win_elo"]) == (1500.0, 1500.0)
    assert pd.isna(nxt["ufc_adj_sig_str_pm"])


def test_swapping_corners_keeps_opponent_features_identical(tmp_path, opp):
    swapped = [
        replace(f, fighter_1_id=f.fighter_2_id, fighter_2_id=f.fighter_1_id, result="fighter_2") for f in FIGHTS_OPP
    ]
    pd.testing.assert_frame_equal(opp, build(tmp_path, swapped, STATS_OPP))
