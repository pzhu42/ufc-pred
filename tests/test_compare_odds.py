import numpy as np
import pandas as pd
import pytest

import src.ml.compare_odds as compare_odds
from src.ml import model as v1
from src.ml.baseline import metrics
from src.ml.compare_odds import EXPECTED_TEST_LOG_LOSS, main, run
from src.ml.final_test import final_split
from src.odds.convert import american_to_implied, closing_midpoint, remove_margin
from src.odds.load import clean_odds, load_source
from tests.test_compare import compare_features
from tests.test_odds import _source_row, write_source


def named_features(seed: int = 0) -> pd.DataFrame:
    features = compare_features(seed)
    features["a_name"] = "A " + features.fight_id
    features["b_name"] = "B " + features.fight_id
    features["a_fighter_id"] = "ida-" + features.fight_id
    features["b_fighter_id"] = "idb-" + features.fight_id
    return features


def odds_for(features: pd.DataFrame, tmp_path, skip: set[str] | None = None) -> pd.DataFrame:
    skip = skip or set()
    rows = []
    for fight in features.itertuples(index=False):
        if fight.fight_id in skip or fight.event_date < "2024-01-01":
            continue
        rows.append(_source_row(
            fight_id=fight.fight_id,
            event_date=fight.event_date,
            f1_id=fight.a_fighter_id,
            f2_id=fight.b_fighter_id,
            f1_name=fight.a_name,
            f2_name=fight.b_name,
            f1_open=-120,
            f1_close_low=-130,
            f1_close_high=-110,
            f2_open=100,
            f2_close_low=-110,
            f2_close_high=110,
        ))
    cleaned, _ = clean_odds(load_source(write_source(tmp_path / "odds.csv", rows)))
    return cleaned


@pytest.fixture
def features():
    return named_features()


def test_refit_uses_no_2024_fights(monkeypatch, features, tmp_path):
    seen = []
    real_fit, real_logistic = v1.fit, compare_odds.fit_logistic
    monkeypatch.setattr(v1, "fit", lambda frame: seen.append(frame) or real_fit(frame))
    monkeypatch.setattr(
        compare_odds, "fit_logistic", lambda frame, cols: seen.append(frame) or real_logistic(frame, cols)
    )
    odds = odds_for(features, tmp_path)
    run(features, odds, expected_log_loss=None)
    assert seen and all(frame.event_date.max() <= "2023-12-31" for frame in seen)

    fit, _ = final_split(features)
    changed = features.copy()
    later = changed.event_date >= "2024-01-01"
    changed.loc[later, "a_win"] = 1 - changed.a_win
    changed.loc[later, [c for c in v1.INPUTS if c in changed]] *= -50
    np.testing.assert_array_equal(v1.fit(final_split(changed)[0])[-1].coef_, v1.fit(fit)[-1].coef_)


def test_stops_when_overall_test_log_loss_does_not_match(features, tmp_path):
    odds = odds_for(features, tmp_path)
    with pytest.raises(SystemExit, match="0.6386"):
        run(features, odds, expected_log_loss=EXPECTED_TEST_LOG_LOSS)


def test_report_uses_only_fights_with_valid_odds(features, tmp_path):
    test = features[features.event_date >= "2024-01-01"]
    skipped = set(test.fight_id.iloc[:3])
    odds = odds_for(features, tmp_path, skip=skipped)
    report = run(features, odds, expected_log_loss=None)
    matched = len(test) - len(skipped)
    assert f"matched {matched}" in report or f"{matched} fights" in report
    for heading in (
        "approximate closing odds",
        "market_open",
        "Match rate",
        "v1 minus market",
        "calibration: v1",
        "calibration: market",
        "matched against unmatched",
        "Does v1 add anything",
        "biggest disagreements",
        "moved more than 15",
        "Closing range",
    ):
        assert heading in report
    assert "profit" not in report.lower() and "roi" not in report.lower() and "kelly" not in report.lower()
    for fight_id in skipped:
        assert fight_id in report


def test_market_probability_matches_manual_closing_conversion(features, tmp_path):
    odds = odds_for(features, tmp_path)
    report = run(features, odds, expected_log_loss=None)
    close_a = closing_midpoint(-130, -110)
    close_b = closing_midpoint(-110, 110)
    p_a, _, margin = remove_margin(close_a, close_b)
    assert "average margin" in report.lower()
    test = features[features.event_date >= "2024-01-01"]
    y = test.a_win.to_numpy()
    loss = metrics(y, np.full(len(test), p_a))["log_loss"]
    assert f"{loss:.4f}" in report
    assert f"{margin:.4f}" in report or f"{100 * margin:.2f}" in report


def test_cli_writes_the_report(tmp_path, capsys, features):
    features_path = tmp_path / "features.csv"
    features.drop(columns=["a_name", "b_name"]).to_csv(features_path, index=False)
    odds_path = tmp_path / "odds.csv"
    test = features[features.event_date >= "2024-01-01"]
    rows = [
        _source_row(
            fight_id=fight.fight_id, event_date=fight.event_date,
            f1_name=fight.a_name, f2_name=fight.b_name,
            f1_id=fight.a_fighter_id, f2_id=fight.b_fighter_id,
        )
        for fight in test.itertuples(index=False)
    ]
    write_source(odds_path, rows)
    fights_path = tmp_path / "fights.csv"
    events_path = tmp_path / "events.csv"
    fighters_path = tmp_path / "fighters.csv"
    pd.DataFrame({
        "fight_id": features.fight_id,
        "event_id": features.event_id,
        "fighter_1_id": features.a_fighter_id,
        "fighter_2_id": features.b_fighter_id,
    }).to_csv(fights_path, index=False)
    pd.DataFrame({"event_id": features.event_id, "event_date": features.event_date}).drop_duplicates().to_csv(
        events_path, index=False
    )
    pd.DataFrame({
        "fighter_id": pd.concat([features.a_fighter_id, features.b_fighter_id], ignore_index=True),
        "name": pd.concat([features.a_name, features.b_name], ignore_index=True),
    }).drop_duplicates().to_csv(fighters_path, index=False)
    out = tmp_path / "odds_v1.txt"
    code = main([
        "--features", str(features_path),
        "--odds", str(odds_path),
        "--fights", str(fights_path),
        "--events", str(events_path),
        "--fighters", str(fighters_path),
        "--out", str(out),
        "--cleaned", str(tmp_path / "cleaned.csv"),
        "--aliases", str(tmp_path / "aliases.csv"),
        "--skip-log-loss-check",
    ])
    assert code == 0
    report = out.read_text()
    assert capsys.readouterr().out.strip() == report.strip()
    assert "approximate closing odds" in report
    assert american_to_implied(-150) == pytest.approx(0.6)
