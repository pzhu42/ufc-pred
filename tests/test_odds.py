import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.odds.convert import (
    american_to_decimal,
    american_to_implied,
    closing_midpoint,
    remove_margin,
)
from src.odds.load import ALLOWED_COLUMNS, RESULT_COLUMNS, clean_odds, load_source, write_cleaned
from src.odds.match import attach_odds
from src.odds.names import names_agree, normalize_name


def test_american_odds_convert_to_implied_probability_and_decimal():
    assert american_to_implied(-150) == pytest.approx(0.6)
    assert american_to_implied(150) == pytest.approx(0.4)
    assert american_to_implied(-100) == pytest.approx(0.5)
    assert american_to_implied(100) == pytest.approx(0.5)
    assert american_to_decimal(-150) == pytest.approx(1 + 100 / 150)
    assert american_to_decimal(150) == pytest.approx(2.5)
    assert american_to_decimal(-200) == pytest.approx(1.5)


def test_closing_range_midpoint_is_the_mean_of_the_two_implied_probabilities():
    low, high = -200, 150
    expected = (american_to_implied(low) + american_to_implied(high)) / 2
    assert closing_midpoint(low, high) == pytest.approx(expected)
    assert closing_midpoint(high, low) == pytest.approx(expected)


def test_margin_removal_divides_each_implied_probability_by_their_sum():
    p1, p2, margin = remove_margin(0.6, 0.5)
    assert p1 == pytest.approx(0.6 / 1.1)
    assert p2 == pytest.approx(0.5 / 1.1)
    assert p1 + p2 == pytest.approx(1.0)
    assert margin == pytest.approx(0.1)


def test_name_normalisation_ignores_case_accents_punctuation_and_order():
    assert normalize_name("José  Aldo!") == normalize_name("jose aldo")
    assert normalize_name("Sean O'Malley") == normalize_name("sean o malley")
    assert names_agree("José Aldo", "Conor McGregor", "conor mcgregor", "JOSE ALDO")
    assert not names_agree("José Aldo", "Conor McGregor", "Jose Aldo", "Nate Diaz")


def _source_row(**overrides):
    row = {
        "fight_id": "fight-a",
        "event_date": "2024-06-01",
        "f1_id": "id-1",
        "f2_id": "id-2",
        "f1_name": "Alpha Fighter",
        "f2_name": "Beta Fighter",
        "f1_open": -150,
        "f1_close_low": -160,
        "f1_close_high": -140,
        "f2_open": 130,
        "f2_close_low": 120,
        "f2_close_high": 140,
        "winner": "Alpha Fighter",
        "result_f1": "W",
        "favorite_won": True,
    }
    row.update(overrides)
    return row


def write_source(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_loader_reads_only_id_date_name_and_odds_columns(tmp_path):
    path = write_source(tmp_path / "odds.csv", [_source_row()])
    loaded = load_source(path)
    assert list(loaded.columns) == list(ALLOWED_COLUMNS)
    assert set(RESULT_COLUMNS).isdisjoint(loaded.columns)
    assert "winner" not in loaded.columns
    assert "favorite_won" not in loaded.columns


def test_cleaned_odds_are_saved_with_decimal_prices(tmp_path):
    raw = load_source(write_source(tmp_path / "odds.csv", [_source_row()]))
    cleaned, rejected = clean_odds(raw)
    assert rejected.empty
    out = tmp_path / "cleaned.csv"
    write_cleaned(cleaned, out)
    saved = pd.read_csv(out)
    assert set(saved.line) == {"open", "close"}
    assert set(saved.bookmaker) == {"unknown"}
    close = saved[saved.line == "close"].iloc[0]
    assert close.event_date == "2024-06-01"
    assert {close.fighter_1, close.fighter_2} == {"Alpha Fighter", "Beta Fighter"}
    assert close.odds_1 > 1 and close.odds_2 > 1


def test_bad_odds_rows_are_rejected(tmp_path):
    rows = [
        _source_row(fight_id="ok"),
        _source_row(fight_id="missing", f1_open=None),
        _source_row(fight_id="impossible", f2_close_high=50),
        _source_row(fight_id="dup"),
        _source_row(fight_id="dup", f1_name="Other"),
        _source_row(fight_id="zero", f1_open=0),
    ]
    cleaned, rejected = clean_odds(load_source(write_source(tmp_path / "odds.csv", rows)))
    assert set(cleaned.fight_id) == {"ok"}
    assert set(rejected.fight_id) == {"missing", "impossible", "dup", "zero"}


def _fight(**overrides):
    row = {
        "fight_id": "fight-a",
        "event_id": "event-a",
        "event_date": "2024-06-01",
        "a_fighter_id": "id-a",
        "b_fighter_id": "id-b",
        "a_name": "Alpha Fighter",
        "b_name": "Beta Fighter",
        "a_win": 1,
        "a_ufc_fights": 4,
        "b_ufc_fights": 5,
    }
    row.update(overrides)
    return row


def _cleaned_from(rows, tmp_path):
    cleaned, _ = clean_odds(load_source(write_source(tmp_path / "odds.csv", rows)))
    return cleaned


def test_odds_are_attached_by_fighter_not_position(tmp_path):
    fights = pd.DataFrame([_fight()])
    cleaned = _cleaned_from([_source_row()], tmp_path)
    matched = attach_odds(fights, cleaned)
    row = matched.iloc[0]
    close_a = closing_midpoint(-160, -140)
    close_b = closing_midpoint(120, 140)
    p_a, _, _ = remove_margin(close_a, close_b)
    assert row.matched
    assert row.market == pytest.approx(p_a)


def test_swapped_fighter_order_gives_the_same_side_a_probability(tmp_path):
    fights = pd.DataFrame([_fight()])
    original = attach_odds(fights, _cleaned_from([_source_row()], tmp_path)).iloc[0]
    swapped = attach_odds(
        fights,
        _cleaned_from([_source_row(
            f1_id="id-2", f2_id="id-1", f1_name="Beta Fighter", f2_name="Alpha Fighter",
            f1_open=130, f2_open=-150,
            f1_close_low=120, f1_close_high=140, f2_close_low=-160, f2_close_high=-140,
        )], tmp_path),
    ).iloc[0]
    assert original.market == pytest.approx(swapped.market)
    assert original.market_open == pytest.approx(swapped.market_open)


def test_match_requires_fight_id_then_date_and_both_names(tmp_path):
    fights = pd.DataFrame([
        _fight(fight_id="ok"),
        _fight(fight_id="date-off", event_date="2024-06-01"),
        _fight(fight_id="name-off", a_name="Alpha Fighter", b_name="Gamma Fighter"),
        _fight(fight_id="missing-id"),
    ])
    cleaned = _cleaned_from([
        _source_row(fight_id="ok"),
        _source_row(fight_id="date-off", event_date="2024-06-03"),
        _source_row(fight_id="name-off"),
        _source_row(fight_id="other-id"),
    ], tmp_path)
    matched = attach_odds(fights, cleaned).set_index("fight_id")
    assert bool(matched.loc["ok", "matched"])
    assert not bool(matched.loc["date-off", "matched"])
    assert not bool(matched.loc["name-off", "matched"])
    assert not bool(matched.loc["missing-id", "matched"])
    assert matched.loc["date-off", "reject_reason"] == "date"
    assert matched.loc["name-off", "reject_reason"] == "names"


def test_date_within_one_day_still_matches(tmp_path):
    fights = pd.DataFrame([_fight(event_date="2024-06-01")])
    cleaned = _cleaned_from([_source_row(event_date="2024-06-02")], tmp_path)
    assert bool(attach_odds(fights, cleaned).iloc[0].matched)


def test_unconfirmed_aliases_are_listed_and_not_applied(tmp_path):
    fights = pd.DataFrame([_fight(b_name="Matthieu Letho-Duclos")])
    cleaned = _cleaned_from([_source_row(f2_name="Matthieu Duclos")], tmp_path)
    aliases = pd.DataFrame([{
        "odds_name": "Matthieu Duclos",
        "canonical_name": "Matthieu Letho-Duclos",
        "confirmed": False,
    }])
    matched = attach_odds(fights, cleaned, aliases=aliases)
    assert not bool(matched.iloc[0].matched)
    assert matched.iloc[0].reject_reason == "names"
    confirmed = aliases.assign(confirmed=True)
    assert bool(attach_odds(fights, cleaned, aliases=confirmed).iloc[0].matched)


def test_matching_does_not_use_results(tmp_path):
    fights = pd.DataFrame([_fight(a_win=1)])
    cleaned = _cleaned_from([_source_row()], tmp_path)
    first = attach_odds(fights, cleaned).iloc[0].market
    fights = fights.assign(a_win=0)
    second = attach_odds(fights, cleaned).iloc[0].market
    assert first == pytest.approx(second)


def test_source_hash_is_sha256_of_the_file_bytes(tmp_path):
    path = write_source(tmp_path / "odds.csv", [_source_row()])
    from src.odds.load import file_sha256
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
