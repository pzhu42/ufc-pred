import json

import numpy as np
import pytest

from src.ml import model as v1
from src.ml.baseline import ELO_COLUMNS, design, logistic
from src.ml.freeze import FrozenLogistic, content_hash, freeze, load, main, save
from tests.test_baseline import swapped
from tests.test_compare import compare_features

FIT_END = "2023-12-31"


@pytest.fixture
def features():
    return compare_features()


@pytest.fixture
def payload(features):
    return freeze(features, fit_end=FIT_END)


def saved(tmp_path, payload):
    path = tmp_path / "models" / "v1.json"
    save(payload, path)
    return path


def test_frozen_models_match_the_fitted_pipelines(tmp_path, features, payload):
    frozen = load(saved(tmp_path, payload))
    fit = features[features.event_date <= FIT_END]
    assert (frozen.version, frozen.fit_end, payload["fit_fights"]) == ("v1", FIT_END, len(fit))
    assert frozen.models["v1"].inputs == v1.INPUTS and payload["C"] == {"v1": 0.01, "elo_lr": 0.01}
    np.testing.assert_allclose(frozen.models["v1"].predict(features), v1.predict(v1.fit(fit), features), atol=1e-12)
    elo = logistic(0.01).fit(design(fit, ELO_COLUMNS), fit.a_win)
    np.testing.assert_allclose(
        frozen.models["elo_lr"].predict(features), elo.predict_proba(design(features, ELO_COLUMNS))[:, 1], atol=1e-12
    )


def test_swapping_sides_gives_one_minus_p(tmp_path, features, payload):
    for model in load(saved(tmp_path, payload)).models.values():
        np.testing.assert_allclose(model.predict(swapped(features)), 1 - model.predict(features), atol=1e-12)


def test_only_fights_up_to_the_cutoff_are_used(features, payload):
    changed = features.copy()
    later = changed.event_date > FIT_END
    changed.loc[later, "a_win"] = 1 - changed.a_win
    changed.loc[later, list(ELO_COLUMNS)] *= -50
    assert freeze(changed, fit_end=FIT_END) == payload


def test_refuses_a_feature_table_that_stops_before_the_cutoff(features):
    with pytest.raises(ValueError, match=f"reaches {features.event_date.max()}, not 2026-12-12"):
        freeze(features, fit_end="2026-12-12")
    with pytest.raises(ValueError, match="not 2023-12-20"):
        freeze(features, fit_end="2023-12-20")


def test_missing_model_input_raises(features, payload):
    model = FrozenLogistic(tuple(payload["models"]["v1"]["inputs"]), (1.0,) * 37, (0.0,) * 37)
    with pytest.raises(ValueError, match="diff_ufc_best_win_elo"):
        model.predict(features.drop(columns="diff_ufc_best_win_elo"))


def test_load_rejects_edited_or_mismatched_files(tmp_path, payload):
    path = saved(tmp_path, payload)
    edited = json.loads(path.read_text())
    edited["models"]["v1"]["coefs"][0] += 1e-9
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="content hash"):
        load(path)

    other = {k: v for k, v in payload.items() if k != "sha256"}
    other["models"] = other["models"] | {"v1": other["models"]["v1"] | {"inputs": ["diff_ufc_elo"]}}
    path.write_text(json.dumps(other | {"sha256": content_hash(other)}))
    with pytest.raises(ValueError, match="isn't model v1"):
        load(path)
    with pytest.raises(FileNotFoundError, match="run python -m src.ml.freeze"):
        load(tmp_path / "missing.json")


def test_cli_never_overwrites(tmp_path, capsys, features, payload):
    path = saved(tmp_path, payload)
    before = path.read_bytes()
    csv = tmp_path / "features.csv"
    features.to_csv(csv, index=False)
    assert main(["--features", str(csv), "--out", str(path)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert path.read_bytes() == before
    with pytest.raises(FileExistsError):
        save(payload, path)


def test_cli_refuses_stale_features(tmp_path, capsys, features):
    csv, out = tmp_path / "features.csv", tmp_path / "v1.json"
    features.to_csv(csv, index=False)
    assert main(["--features", str(csv), "--out", str(out)]) == 1
    assert "not 2026-12-12" in capsys.readouterr().err and not out.exists()
