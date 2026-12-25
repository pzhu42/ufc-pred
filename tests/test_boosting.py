import numpy as np
import pandas as pd
import pytest

import src.ml.boosting as boosting
from src.ml.baseline import split, time_folds
from src.ml.boosting import (
    SymmetricBoosting,
    boosting_design,
    categories,
    doubled,
    main,
    paired_folds,
    tune,
)
from tests.test_baseline import swapped, synthetic

PARAMS = {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 20, "l2_regularization": 0.0}
PROFILE = ["a_reach_cm", "b_reach_cm", "diff_reach_cm", "a_stance", "b_stance"]


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(boosting, "GRID", {k: (v,) for k, v in PARAMS.items()} | {"learning_rate": (0.05, 0.1)})
    monkeypatch.setattr(boosting, "MAX_ITER_GRID", (10, 30))
    monkeypatch.setattr(boosting, "PERMUTATION_REPEATS", 2)


def boosting_features(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    features = synthetic(seed)
    n = len(features)
    features["scheduled_rounds"] = rng.choice([3, 5], size=n)
    features["title_fight"] = features.scheduled_rounds == 5
    features["gender"] = rng.choice(["male", "female"], size=n)
    features["weight_class"] = rng.choice(["Lightweight", "Welterweight", "Flyweight"], size=n)
    features["diff_age"] = np.where(rng.random(n) < 0.1, np.nan, rng.normal(0, 4, size=n))
    features["diff_height_cm"] = np.where(rng.random(n) < 0.1, np.nan, rng.normal(0, 5, size=n))
    features["diff_reach_cm"] = features.a_reach_cm - features.b_reach_cm
    return features


@pytest.fixture
def features():
    return boosting_features()


def fitted(train: pd.DataFrame) -> SymmetricBoosting:
    return SymmetricBoosting(PARAMS, 30, categories(train)).fit(train)


def test_swapping_sides_gives_exactly_one_minus_p(features):
    parts = split(features)
    model = fitted(parts["train"])
    p = model.predict(parts["valid"])
    np.testing.assert_allclose(model.predict(swapped(parts["valid"])), 1 - p, rtol=0, atol=1e-12)
    assert not np.allclose(p, 0.5)


def test_mirrored_copies_stay_in_one_fold(features):
    train = split(features)["train"]
    n = len(train)
    X, y = doubled(boosting_design(train, categories(train)), train.a_win.to_numpy())
    diffs = [c for c in X.columns if c.startswith("diff_")]
    pd.testing.assert_frame_equal(X[diffs].iloc[n:].reset_index(drop=True), -X[diffs].iloc[:n].reset_index(drop=True))
    np.testing.assert_array_equal(y[n:], 1 - y[:n])

    for fit, held in paired_folds(time_folds(train.event_date), n):
        fit_set, held_set = set(fit), set(held)
        assert not fit_set & held_set
        for i in range(n):
            assert (i in fit_set) == (i + n in fit_set)
            assert (i in held_set) == (i + n in held_set)


def test_reach_and_stance_are_never_used(features):
    train = split(features)["train"]
    columns = list(boosting_design(train, categories(train)).columns)
    assert not [c for c in columns if "reach" in c or "stance" in c or c.startswith(("a_", "b_"))]

    rng = np.random.default_rng(1)
    scrambled = features.copy()
    scrambled["a_reach_cm"] = np.where(scrambled.a_win == 1, 200.0, np.nan)
    scrambled["b_reach_cm"] = rng.normal(180, 10, size=len(features))
    scrambled["diff_reach_cm"] = scrambled.a_reach_cm - scrambled.b_reach_cm
    scrambled["a_stance"] = np.where(scrambled.a_win == 1, "Southpaw", None)
    scrambled["b_stance"] = "Switch"
    p = fitted(train).predict(features)
    np.testing.assert_array_equal(fitted(split(scrambled)["train"]).predict(scrambled), p)


def test_profile_differences_fill_with_zero_and_history_stays_null(features):
    X = boosting_design(features, categories(features))
    assert not X[["diff_age", "diff_height_cm"]].isna().any().any()
    assert X.diff_ufc_sig_str_acc.isna().any()


def test_grid_covers_every_point_and_max_iter(features):
    grid = tune(split(features)["train"], categories(features))
    assert len(grid) == 2 * 2
    assert set(grid.max_iter) == {10, 30}
    assert grid.cv_log_loss.is_monotonic_increasing


def run_cli(tmp_path, capsys, features) -> str:
    path = tmp_path / "features.csv"
    features.to_csv(path, index=False)
    assert main(["--features", str(path)]) == 0
    return capsys.readouterr().out


def test_no_test_metrics_are_printed(tmp_path, capsys, features):
    out = run_cli(tmp_path, capsys, features)
    assert "Validation metrics" in out and "permutation importance" in out
    assert "test" not in out.lower().replace("ufc_", "") and "2024" not in out

    later = features.event_date >= "2024-01-01"
    changed = features.copy()
    changed.loc[later, "a_win"] = 1 - changed.a_win
    changed.loc[later, "diff_ufc_elo"] *= -50
    assert run_cli(tmp_path, capsys, changed) == out


def test_fixed_seeds_give_identical_output(tmp_path, capsys, features):
    assert run_cli(tmp_path, capsys, features) == run_cli(tmp_path, capsys, features)
