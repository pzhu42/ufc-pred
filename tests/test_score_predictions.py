import numpy as np
import pandas as pd
import pytest

from src.ml.predict import LOG_COLUMNS
from src.ml.score_predictions import favourites, load_log, main, match, report, scored_metrics
from tests.test_features import fight
from tests.test_predict import write_tables

DAY, LATER = "2027-01-16", "2027-01-23"


def prediction(fight_id, f1, f2, v1, elo, event=DAY):
    return {
        "predicted_at": "t", "model_hash": "h", "event_id": event, "fight_id": fight_id, "event_date": event,
        "fighter_1_id": f1, "fighter_1_name": f1, "fighter_2_id": f2, "fighter_2_name": f2,
        "v1_fighter_1": v1, "elo_fighter_1": elo, "fighter_1_debut": False, "fighter_2_debut": False,
    }


PREDICTIONS = pd.DataFrame([
    prediction("won", "a", "b", 0.8, 0.6),
    prediction("lost", "c", "d", 0.3, 0.5),
    prediction("draw", "e", "f", 0.6, 0.6),
    prediction("nc", "g", "h", 0.6, 0.6),
    prediction("dq", "i", "j", 0.6, 0.6),
    prediction("cancelled", "k", "l", 0.6, 0.6),
    prediction("changed", "m", "n", 0.6, 0.6),
    prediction("pending", "o", "p", 0.6, 0.6, event=LATER),
], columns=LOG_COLUMNS)

STORED = [
    fight("won", DAY, "a", "b"),
    # Stored in the opposite corner order to the prediction, and d (the prediction's fighter_2) won.
    fight("lost", DAY, "d", "c"),
    fight("draw", DAY, "e", "f", result="draw"),
    fight("nc", DAY, "g", "h", result="no_contest", method="CNC"),
    fight("dq", DAY, "i", "j", method="DQ"),
    fight("changed", DAY, "m", "replacement"),
]


@pytest.fixture
def tables(tmp_path):
    return write_tables(tmp_path, STORED)


def test_matching_needs_fight_id_and_both_fighters(tables):
    matched = match(PREDICTIONS, tables).set_index("fight_id")
    assert matched.status.to_dict() == {
        "won": "scored", "lost": "scored", "draw": "draw", "nc": "no_contest", "dq": "dq",
        "cancelled": "cancelled", "changed": "cancelled", "pending": "pending",
    }
    assert (matched.a_win["won"], matched.a_win["lost"]) == (1, 0)


def test_report_is_hand_calculated(tables):
    out = report(PREDICTIONS, tables)
    assert "8 predictions from 1 model file(s), 1 still pending" in out
    for line in ("draw       1", "no_contest 1", "dq         1", "cancelled  2"):
        assert line in out
    assert "Scored (2 fights)" in out and "Favourites" in out

    scored = match(PREDICTIONS, tables)
    table = scored_metrics(scored[scored.status == "scored"].astype({"a_win": int}))
    assert table.loc["v1"].tolist() == [
        2, pytest.approx(-(np.log(0.8) + np.log(0.7)) / 2), pytest.approx((0.2**2 + 0.3**2) / 2), 1.0
    ]
    # elo_lr's exact 0.5 counts as half correct.
    assert table.loc["elo_lr", "accuracy"] == 0.75
    assert table.loc["constant", "log_loss"] == pytest.approx(np.log(2))


def test_favourites_compare_predicted_with_actual(tables):
    scored = match(PREDICTIONS, tables)
    fav = favourites(scored[scored.status == "scored"].astype({"a_win": int}))
    assert fav.loc["v1"].tolist() == [2, pytest.approx(0.75), 1.0]
    # elo_lr's 0.5 pick has no favourite.
    assert fav.loc["elo_lr"].tolist() == [1, pytest.approx(0.6), 1.0]


def test_nothing_to_score_yet(tables):
    assert "No completed predictions to score yet" in report(PREDICTIONS[PREDICTIONS.fight_id == "pending"], tables)


def test_cli(tmp_path, capsys, tables):
    data_dir, log = tmp_path, tmp_path / "v1.csv"
    assert main(["--data-dir", str(data_dir), "--log", str(log)]) == 1
    assert "run python -m src.ml.predict" in capsys.readouterr().err
    PREDICTIONS.to_csv(log, index=False)
    assert load_log(log).fighter_1_id.tolist() == PREDICTIONS.fighter_1_id.tolist()
    assert main(["--data-dir", str(data_dir), "--log", str(log)]) == 0
    assert "Scored (2 fights)" in capsys.readouterr().out
