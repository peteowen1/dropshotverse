"""Editable candidate model for Dropshotverse (Tennis) autoresearch.

Contract:
  fit_candidate(train_df) -> returns an arbitrary fitted model object.
    - train_df contains ONLY strictly pre-holdout matches (2019-2024).
    - ZERO market/odds columns and ZERO winner/loser-oriented columns exist
      (all features are strictly oriented to randomized Side A vs Side B).
    - Target column: y (1.0 if Player A won, 0.0 if Player B won).

  predict_candidate(model, test_x) -> returns pandas DataFrame with columns:
    match_key, pred_win (probability Player A wins, strictly in (0, 1)).
    - test_x has target y and all odds columns stripped.
    - MUST be strictly row-independent (slice invariance verified to 1e-8)
      and antisymmetric under Side A <-> Side B swap.

Baseline v0: Champion R1_v7_Lean antisymmetric L2 logistic offset on
[L_v6, L_m3, ridge_bt_tot_diff, log_rank_pts_diff, min_3d_diff, tmin_diff,
 surf30_diff, first_surf_diff] with lam=40.0 fitted strictly on 2019-2024.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

AUX_LEAN = [
    "ridge_bt_tot_diff",
    "log_rank_pts_diff",
    "min_3d_diff",
    "tmin_diff",
    "surf30_diff",
    "first_surf_diff",
]


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def fit_candidate(train_df: pd.DataFrame) -> dict[str, Any]:
    Xtr_a = train_df[AUX_LEAN].fillna(0.0).to_numpy(dtype=np.float64)
    sd = np.maximum(Xtr_a.std(axis=0), 1e-6)
    Xtr = np.column_stack([
        train_df["L_v6"].to_numpy(dtype=np.float64),
        train_df["L_m3"].to_numpy(dtype=np.float64),
        Xtr_a / sd,
    ])
    yt = train_df["y"].to_numpy(dtype=np.float64)

    w0 = np.zeros(Xtr.shape[1], dtype=np.float64)
    w0[0] = 0.75
    w0[1] = 0.25
    pen_mask = np.ones(Xtr.shape[1], dtype=np.float64)
    pen_mask[:2] = 0.05
    lam = 40.0

    def obj(w: np.ndarray) -> float:
        eta = Xtr @ w
        nll = _ll(yt, _sig(eta)).mean()
        reg = 0.5 * lam / len(yt) * float(np.sum(pen_mask * (w - w0) ** 2))
        return float(nll + reg)

    res = minimize(obj, w0, method="BFGS")
    return {
        "name": "baseline_v0_r1_v7_lean",
        "aux_cols": list(AUX_LEAN),
        "sd": sd,
        "weights": res.x.astype(np.float64),
    }


def predict_candidate(model: dict[str, Any], test_x: pd.DataFrame) -> pd.DataFrame:
    aux_cols = model["aux_cols"]
    Xte_a = test_x[aux_cols].fillna(0.0).to_numpy(dtype=np.float64)
    Xte = np.column_stack([
        test_x["L_v6"].to_numpy(dtype=np.float64),
        test_x["L_m3"].to_numpy(dtype=np.float64),
        Xte_a / model["sd"],
    ])
    p = _clip(_sig(Xte @ model["weights"]))
    return pd.DataFrame({
        "match_key": test_x["match_key"].to_numpy(),
        "pred_win": p,
    })
