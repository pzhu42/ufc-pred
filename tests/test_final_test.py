import numpy as np
import pytest

import src.ml.final_test as final_test
from src.ml import model as v1
from src.ml.baseline import DEBUT_DIFF, FULL_DIFFS
from src.ml.compare import ELO_OPPONENT_DIFFS, feature_sets
from src.ml.final_test import final_split, main
from tests.test_baseline import swapped
from tests.test_compare import compare_features


@pytest.fixture
def features():
    return compare_features()


def test_v1_inputs_are_exact(features):
    expected = [c for c in FULL_DIFFS if c != "diff_reach_cm"] + [DEBUT_DIFF] + list(ELO_OPPONENT_DIFFS)
    assert list(v1.INPUTS) == expected
    assert len(v1.INPUTS) == 37 == len(set(v1.INPUTS))
    assert "diff_reach_cm" not in v1.INPUTS and "diff_ufc_adj_sig_str_pm" not in v1.INPUTS
    assert list(v1.INPUTS) == feature_sets(features)["current+opp_elo"]

    model = v1.fit(final_split(features)[0])
    assert model[-1].coef_.shape == (1, 37)
    assert model[-1].alpha == pytest.approx(1 / 0.01) and not model[-1].fit_intercept
    assert not model[0].with_mean


def test_v1_rejects_an_old_feature_table(features):
    with pytest.raises(ValueError, match="rebuild"):
        v1.fit(features.drop(columns="diff_ufc_best_win_elo"))


def test_swapping_sides_gives_one_minus_p(features):
    model = v1.fit(final_split(features)[0])
    np.testing.assert_allclose(v1.predict(model, swapped(features)), 1 - v1.predict(model, features), atol=1e-12)


def test_split_and_fitting_use_no_2024_fights(monkeypatch, features):
    fit, test = final_split(features)
    assert fit.event_date.max() == "2023-12-31" and test.event_date.min() == "2024-01-01"
    assert len(fit) + len(test) == len(features)

    seen = []
    real_fit, real_logistic = v1.fit, final_test.fit_logistic
    monkeypatch.setattr(v1, "fit", lambda frame: seen.append(frame) or real_fit(frame))
    monkeypatch.setattr(final_test, "fit_logistic", lambda frame, cols: seen.append(frame) or real_logistic(frame, cols))
    final_test.run(features)
    assert len(seen) == 2 and all(frame.event_date.max() <= "2023-12-31" for frame in seen)

    changed = features.copy()
    later = changed.event_date >= "2024-01-01"
    changed.loc[later, "a_win"] = 1 - changed.a_win
    changed.loc[later, [c for c in v1.INPUTS if c in changed]] *= -50
    np.testing.assert_array_equal(v1.fit(final_split(changed)[0])[-1].coef_, v1.fit(fit)[-1].coef_)


def write(tmp_path, features):
    path = tmp_path / "features.csv"
    features.to_csv(path, index=False)
    return path


def test_refuses_without_confirm(tmp_path, capsys, features):
    out = tmp_path / "reports" / "final.txt"
    assert main(["--features", str(write(tmp_path, features)), "--out", str(out)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "--confirm" in captured.err and "fights" not in captured.err
    assert not out.exists() and not out.parent.exists()


def test_report_is_saved_once_and_never_overwritten(tmp_path, capsys, features):
    path, out = write(tmp_path, features), tmp_path / "reports" / "final.txt"
    assert main(["--features", str(path), "--out", str(out), "--confirm"]) == 0
    report = out.read_text()
    assert capsys.readouterr().out.strip() == report.strip()
    for heading in ("Test metrics ==", "Test metrics: debutant", "Test metrics by year", "v1 minus elo_lr",
                    "Test calibration: v1"):
        assert heading in report
    assert "2024" in report and "2025" in report

    assert main(["--features", str(path), "--out", str(out), "--confirm"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "already exists" in captured.err
    assert out.read_text() == report
