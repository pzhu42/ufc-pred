import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .baseline import DEBUT_DIFF, design, logistic

VERSION = "v1"
C = 0.01
INPUTS = (
    "diff_ufc_fights",
    "diff_ufc_wins",
    "diff_ufc_losses",
    "diff_ufc_draws",
    "diff_ufc_no_contests",
    "diff_ufc_win_rate",
    "diff_ufc_win_streak",
    "diff_ufc_finish_rate",
    "diff_ufc_days_since_last_fight",
    "diff_ufc_sig_str_landed_pm",
    "diff_ufc_sig_str_absorbed_pm",
    "diff_ufc_sig_str_acc",
    "diff_ufc_sig_str_def",
    "diff_ufc_td_landed_p15",
    "diff_ufc_td_acc",
    "diff_ufc_td_def",
    "diff_ufc_sub_att_p15",
    "diff_ufc_kd_p15",
    "diff_ufc_ctrl_share",
    "diff_ufc_sig_str_landed_pm_l3",
    "diff_ufc_sig_str_absorbed_pm_l3",
    "diff_ufc_sig_str_acc_l3",
    "diff_ufc_sig_str_def_l3",
    "diff_ufc_td_landed_p15_l3",
    "diff_ufc_td_acc_l3",
    "diff_ufc_td_def_l3",
    "diff_ufc_sub_att_p15_l3",
    "diff_ufc_kd_p15_l3",
    "diff_ufc_ctrl_share_l3",
    "diff_ufc_elo",
    "diff_age",
    "diff_height_cm",
    "diff_ufc_debut",
    "diff_ufc_opp_elo_avg",
    "diff_ufc_opp_elo_avg_l3",
    "diff_ufc_best_win_elo",
    "diff_ufc_elo_change_l3",
)


def fit(train: pd.DataFrame) -> Pipeline:
    """The v1 model: logistic regression on INPUTS, nulls filled with 0, scaled without centring, no intercept."""
    missing = [c for c in INPUTS if c not in train.columns and c != DEBUT_DIFF]
    if missing:
        raise ValueError(f"feature table lacks {', '.join(missing)}; rebuild it with python -m src.ml.features")
    return logistic(C).fit(design(train, list(INPUTS)), train.a_win)


def predict(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(design(features, list(INPUTS)))[:, 1]
