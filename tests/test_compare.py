import numpy as np
import pandas as pd
import pytest

from src.ml.baseline import DEBUT_DIFF, FULL_DIFFS
from src.ml.compare import ALL_OPPONENT_DIFFS, ELO_OPPONENT_DIFFS, feature_sets, main
from tests.test_baseline import synthetic


def compare_features(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    features = synthetic(seed)
    n = len(features)
    for column in (*FULL_DIFFS, *ALL_OPPONENT_DIFFS):
        if column not in features:
            features[column] = np.where(rng.random(n) < 0.2, np.nan, rng.normal(0, 1, size=n))
    return features


@pytest.fixture
def features():
    return compare_features()


def test_feature_sets_keep_current_fixed_and_drop_reach(features):
    sets = feature_sets(features)
    current = [c for c in FULL_DIFFS if c != "diff_reach_cm"] + [DEBUT_DIFF]
    assert sets["current"] == current
    assert sets["current+opp_elo"] == current + list(ELO_OPPONENT_DIFFS)
    assert sets["current+opp_all"] == current + list(ALL_OPPONENT_DIFFS)
    assert all("diff_reach_cm" not in columns for columns in sets.values())

    features["diff_ufc_something_new"] = 1.0
    assert feature_sets(features)["current"] == current


def test_old_feature_table_is_rejected(features):
    with pytest.raises(ValueError, match="rebuild"):
        feature_sets(features.drop(columns="diff_ufc_adj_sig_str_pm"))


def run_cli(tmp_path, capsys, features) -> str:
    path = tmp_path / "features.csv"
    features.to_csv(path, index=False)
    assert main(["--features", str(path)]) == 0
    return capsys.readouterr().out


def test_no_test_metrics_are_printed(tmp_path, capsys, features):
    out = run_cli(tmp_path, capsys, features)
    assert "CV log loss" in out and "Validation metrics: debutant" in out and "minus current" in out
    assert "test" not in out.lower() and "2024" not in out

    later = features.event_date >= "2024-01-01"
    changed = features.copy()
    changed.loc[later, "a_win"] = 1 - changed.a_win
    changed.loc[later, list(ALL_OPPONENT_DIFFS)] *= -50
    assert run_cli(tmp_path, capsys, changed) == out


def test_fixed_seeds_give_identical_output(tmp_path, capsys, features):
    assert run_cli(tmp_path, capsys, features) == run_cli(tmp_path, capsys, features)
