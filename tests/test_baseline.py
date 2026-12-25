import numpy as np
import pandas as pd
import pytest

from src.ml.baseline import (
    DEBUT_DIFF,
    bootstrap_log_loss_diff,
    calibration_table,
    design,
    diff_columns,
    elo_probability,
    experience_group,
    fit_logistic,
    main,
    metrics,
    missing_profile_check,
    split,
    time_folds,
)

BOUNDARIES = ["2021-12-31", "2022-01-01", "2023-12-31", "2024-01-01"]


def synthetic(seed: int = 0) -> pd.DataFrame:
    """Four fights per fortnightly event from 2016 to 2025, plus events on each split boundary."""
    rng = np.random.default_rng(seed)
    dates = sorted({*pd.date_range("2016-01-02", "2025-06-28", freq="14D").strftime("%Y-%m-%d"), *BOUNDARIES})
    rows = []
    for date in dates:
        for i in range(4):
            a_fights, b_fights = rng.integers(0, 8, size=2)
            elo = rng.normal(0, 80)
            rows.append({
                "fight_id": f"{date}-{i}",
                "event_id": date,
                "event_date": date,
                "a_ufc_debut": a_fights == 0,
                "b_ufc_debut": b_fights == 0,
                "a_ufc_fights": a_fights,
                "b_ufc_fights": b_fights,
                "a_reach_cm": np.nan if rng.random() < 0.1 else 180.0,
                "b_reach_cm": 182.0,
                "a_age": 30.0,
                "b_age": 28.0,
                "a_stance": "Orthodox",
                "b_stance": "Southpaw",
                "a_height_cm": 180.0,
                "b_height_cm": 180.0,
                "diff_ufc_elo": elo,
                "diff_ufc_wins": float(a_fights - b_fights),
                "diff_ufc_sig_str_acc": np.nan if rng.random() < 0.2 else rng.normal(0, 0.1),
                "a_win": int(rng.random() < 1 / (1 + 10 ** (-3 * elo / 400))),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def features():
    return synthetic()


def swapped(features: pd.DataFrame) -> pd.DataFrame:
    out = features.copy()
    for column in [c for c in features.columns if c.startswith("diff_")]:
        out[column] = -features[column]
    out["a_ufc_debut"], out["b_ufc_debut"] = features.b_ufc_debut, features.a_ufc_debut
    out["a_ufc_fights"], out["b_ufc_fights"] = features.b_ufc_fights, features.a_ufc_fights
    out["a_win"] = 1 - features.a_win
    return out


def test_split_boundaries(features):
    parts = split(features)
    dates = {name: set(frame.event_date) for name, frame in parts.items()}
    assert max(dates["train"]) == "2021-12-31"
    assert (min(dates["valid"]), max(dates["valid"])) == ("2022-01-01", "2023-12-31")
    assert min(dates["test"]) == "2024-01-01"
    assert not (dates["train"] & dates["valid"] or dates["valid"] & dates["test"] or dates["train"] & dates["test"])
    assert sum(len(frame) for frame in parts.values()) == len(features)


def test_folds_never_split_a_date_and_only_look_forward(features):
    train = split(features)["train"]
    folds = time_folds(train.event_date)
    assert len(folds) == 5
    eval_dates = []
    for fit_idx, eval_idx in folds:
        fit, held = set(train.event_date.iloc[fit_idx]), set(train.event_date.iloc[eval_idx])
        assert fit and held and not fit & held
        assert max(fit) < min(held)
        assert len(eval_idx) == train.event_date.isin(held).sum()
        eval_dates.append(held)
    assert all(not a & b for i, a in enumerate(eval_dates) for b in eval_dates[i + 1 :])


def test_swapping_sides_gives_one_minus_p(features):
    train = split(features)["train"]
    columns = diff_columns(features)
    model, _, _ = fit_logistic(train, columns)
    p = model.predict_proba(design(features, columns))[:, 1]
    p_swapped = model.predict_proba(design(swapped(features), columns))[:, 1]
    np.testing.assert_allclose(p_swapped, 1 - p, atol=1e-12)
    np.testing.assert_allclose(elo_probability(swapped(features)), 1 - elo_probability(features), atol=1e-12)


def test_swapped_training_data_gives_the_same_model(features):
    train = split(features)["train"]
    columns = diff_columns(features)
    a, _, _ = fit_logistic(train, columns)
    b, _, _ = fit_logistic(swapped(train), columns)
    np.testing.assert_allclose(a[-1].coef_, b[-1].coef_, atol=1e-8)


def test_scaling_uses_training_data_only(features):
    parts = split(features)
    columns = diff_columns(features)
    model, _, _ = fit_logistic(parts["train"], columns)
    np.testing.assert_allclose(model[0].scale_, design(parts["train"], columns).std(ddof=0).to_numpy())
    assert model[0].mean_ is None or not model[0].with_mean

    shifted = features.copy()
    later = shifted.event_date > "2021-12-31"
    shifted.loc[later, "diff_ufc_elo"] *= 100
    shifted.loc[later, "a_win"] = 1 - shifted.loc[later, "a_win"]
    other, _, _ = fit_logistic(split(shifted)["train"], columns)
    np.testing.assert_array_equal(model[0].scale_, other[0].scale_)
    np.testing.assert_array_equal(model[-1].coef_, other[-1].coef_)


def test_design_fills_nulls_and_adds_debut_difference(features):
    X = design(features, diff_columns(features))
    assert not X.isna().any().any()
    assert set(X[DEBUT_DIFF]) <= {-1.0, 0.0, 1.0}
    row = features.iloc[0]
    assert X[DEBUT_DIFF].iloc[0] == int(row.a_ufc_debut) - int(row.b_ufc_debut)


def test_metrics_count_exact_half_as_half_correct():
    y = np.array([1, 1, 1, 0])
    result = metrics(y, np.array([0.5, 0.5, 0.9, 0.6]))
    assert result["accuracy"] == pytest.approx((0.5 + 0.5 + 1 + 0) / 4)
    assert metrics(np.array([0, 0]), np.array([0.5, 0.5]))["accuracy"] == 0.5
    assert metrics(y, np.full(4, 0.5))["log_loss"] == pytest.approx(np.log(2))
    assert metrics(y, np.full(4, 0.5))["brier"] == pytest.approx(0.25)


def test_bootstrap_is_seeded_and_brackets_the_estimate(features):
    valid = split(features)["valid"]
    p_old = np.full(len(valid), 0.5)
    p_new = elo_probability(valid)
    first = bootstrap_log_loss_diff(valid, p_new, p_old, n=200, seed=1)
    assert first == bootstrap_log_loss_diff(valid, p_new, p_old, n=200, seed=1)
    estimate, low, high = first
    assert low <= estimate <= high
    assert bootstrap_log_loss_diff(valid, p_old, p_old, n=50) == (0.0, 0.0, 0.0)


def test_calibration_table_bins():
    y = np.array([0, 1, 1, 0, 1])
    table = calibration_table(y, np.array([0.05, 0.15, 0.95, 0.5, 1.0]))
    assert table.fights.tolist() == [1, 1, 0, 0, 0, 1, 0, 0, 0, 2]
    assert table.loc["0.9-1.0", "win_rate"] == 1.0
    assert table.loc["0.5-0.6", "mean_pred"] == 0.5


def test_experience_groups():
    frame = pd.DataFrame({"a_ufc_fights": [0, 2, 3, 5], "b_ufc_fights": [4, 7, 3, 1]})
    assert experience_group(frame).tolist() == ["debutant", "1-2 fights", "3+ fights", "1-2 fights"]


def test_missing_profile_check_hand_counts():
    frame = pd.DataFrame({
        "a_win": [1, 0, 0, 1, 1],
        "a_ufc_debut": [True, False, True, False, False],
        "b_ufc_debut": [False, True, False, False, False],
        **{f"{s}_{c}": [1.0] * 5 for s in "ab" for c in ("age", "height_cm")},
        "a_stance": ["x"] * 5,
        "b_stance": ["x"] * 5,
        "a_reach_cm": [np.nan, 180, np.nan, 180, np.nan],
        "b_reach_cm": [180, np.nan, 180, 180, np.nan],
    })
    check = missing_profile_check(frame)
    # Fight 0: A missing and wins. Fight 1: B missing, A loses so B wins. Fight 2: A missing and loses.
    assert check.loc[("reach_cm", "all")].tolist() == [3, pytest.approx(2 / 3)]
    assert check.loc[("reach_cm", "debutants")].tolist() == [3, pytest.approx(2 / 3)]
    assert check.loc[("age", "all"), "fights"] == 0


def run_cli(tmp_path, capsys, features, *args) -> str:
    path = tmp_path / "features.csv"
    features.to_csv(path, index=False)
    assert main(["--features", str(path), *args]) == 0
    return capsys.readouterr().out


def test_test_metrics_only_with_final_test(tmp_path, capsys, features):
    default = run_cli(tmp_path, capsys, features)
    assert "Validation metrics" in default
    assert "Test" not in default and "test " not in default

    flipped = features.copy()
    flipped.loc[flipped.event_date >= "2024-01-01", "a_win"] = 1 - flipped.a_win
    assert run_cli(tmp_path, capsys, flipped) == default

    final = run_cli(tmp_path, capsys, features, "--final-test")
    assert "Test metrics" in final and "test " in final


def test_fixed_seeds_give_identical_output(tmp_path, capsys, features):
    assert run_cli(tmp_path, capsys, features) == run_cli(tmp_path, capsys, features)
