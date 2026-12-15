"""Editable candidate model for Dropshotverse (Tennis) autoresearch.

Base-Layer Hypothesis B5: Combined Base-Layer Orthogonal Head (Exact 2x P1/P2 Mirrored
L2 Logistic Offset combining all strictly causal B1-B4 signals: injury/retirement-return
layoff, all-tier intra-tournament & short-window fatigue, coupled serve/return Kalman &
all-tier game Kalman + official ranking momentum/career-peak, and venue environment
altitude/indoor/CPI style interactions).

All hyperparameter selection occurs strictly inside `fit_candidate(train_df)` via
2019-2024 leave-one-year-out CV, with zero peeking at 2025-2026. Strictly row-independent
and antisymmetric under Side A <-> Side B swap.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BASE_FEAT_PATH = REPO_ROOT / "dropshotdata" / "tune_scratch" / "base_layer_causal_features_2019_2026.parquet"

AUX_LEAN = [
    "ridge_bt_tot_diff",
    "log_rank_pts_diff",
    "min_3d_diff",
    "tmin_diff",
    "surf30_diff",
    "first_surf_diff",
]

B1_COLS = [
    "b1_first_back_ret_diff",
    "b1_ret_decay_10d_diff",
    "b1_ret_decay_21d_diff",
    "b1_ret_decay_60d_diff",
    "b1_log_days_off_diff",
    "b1_layoff_60d_diff",
    "b1_layoff_120d_diff",
    "b1_layoff_excess_diff",
    "b1_layoff60_x_age_diff",
    "b1_layoff120_x_age_diff",
    "b1_log_days_off_x_age_diff",
    "b1_age_diff",
    "b1_entry_pr_diff",
    "b1_entry_wc_diff",
    "b1_entry_ll_diff",
]

B2_COLS = [
    "b2_fatigue_min_3d_diff",
    "b2_fatigue_min_7d_diff",
    "b2_fatigue_sets_3d_diff",
    "b2_fatigue_sets_7d_diff",
    "b2_fatigue_games_7d_diff",
    "b2_prior_5set_tb_diff",
    "b2_prior_heavy_min_diff",
    "b2_qualifier_rounds_diff",
    "b2_st_sets_diff",
    "b2_st_min_diff",
    "b2_prev_wk_deep_diff",
]

B3_COLS = [
    "b3_s1_in_diff",
    "b3_s1_won_diff",
    "b3_s2_won_diff",
    "b3_ace_rate_diff",
    "b3_df_rate_diff",
    "b3_bp_saved_diff",
    "b3_rpw_diff",
    "b3_r1_won_diff",
    "b3_r2_won_diff",
    "b3_bp_conv_diff",
    "b3_hold_prob_skill_diff",
    "b3_break_prob_skill_diff",
    "b3_serve_dominance_diff",
    "b3_second_serve_vuln_diff",
    "b3_sec_matchup_diff",
    "b3_matchup_spw_diff",
    "b3_matchup_logit",
    "b3_alltier_game_kalman_diff",
    "b3_rank_mom_90d_diff",
    "b3_rank_mom_180d_diff",
    "b3_career_best_lpts_diff",
    "b3_off_career_peak_diff",
]

B4_COLS = [
    "b4_height_diff",
    "b4_sdom_x_indoor_diff",
    "b4_ace_x_indoor_diff",
    "b4_hold_x_indoor_diff",
    "b4_sdom_x_alt_diff",
    "b4_ace_x_alt_km_diff",
    "b4_sdom_x_cpi_diff",
    "b4_ace_x_cpi_diff",
    "b4_rpw_x_cpi_diff",
    "b4_ht_x_indoor_diff",
    "b4_ht_x_alt_diff",
    "b4_ht_x_cpi_diff",
    "b4_indoor_perf_diff",
    "b4_alt_perf_diff",
]

ALL_RAW_DIFF_COLS = B1_COLS + B2_COLS + B3_COLS + B4_COLS

_BASE_FEAT_CACHE: pd.DataFrame | None = None


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def _load_base_feat_table() -> pd.DataFrame:
    global _BASE_FEAT_CACHE
    if _BASE_FEAT_CACHE is None:
        _BASE_FEAT_CACHE = pd.read_parquet(BASE_FEAT_PATH).set_index("pair_key")
    return _BASE_FEAT_CACHE


def _extract_b5_features(df: pd.DataFrame) -> np.ndarray:
    tbl = _load_base_feat_table()
    parts = df["match_key"].str.split("|", expand=True)
    d_str = parts[0].to_numpy()
    t_str = parts[1].to_numpy()
    u1 = parts[2].to_numpy()
    u2 = parts[3].to_numpy()
    u_lo = np.minimum(u1, u2)
    u_hi = np.maximum(u1, u2)
    orient = np.where(u1 < u2, 1.0, -1.0)[:, None]
    pair_keys = pd.Index(d_str + "|" + t_str + "|" + u_lo + "|" + u_hi)
    sub = tbl.reindex(pair_keys)[ALL_RAW_DIFF_COLS].fillna(0.0).to_numpy(dtype=np.float64) * orient
    is_wta = df["is_wta"].to_numpy(dtype=np.float64)[:, None]
    idx_brk = ALL_RAW_DIFF_COLS.index("b3_break_prob_skill_diff")
    idx_gkal = ALL_RAW_DIFF_COLS.index("b3_alltier_game_kalman_diff")
    wta_inter = np.hstack([is_wta * sub[:, idx_brk : idx_brk + 1], is_wta * sub[:, idx_gkal : idx_gkal + 1]])
    return np.hstack([sub, wta_inter])


def _fit_mirrored_ridge(
    X_base: np.ndarray,
    X_ext: np.ndarray,
    y: np.ndarray,
    lam_ext: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sd_b = np.maximum(X_base[:, 2:].std(axis=0), 1e-6)
    sd_e = np.maximum(X_ext.std(axis=0), 1e-6)
    X = np.column_stack([X_base[:, :2], X_base[:, 2:] / sd_b, X_ext / sd_e])
    # Exact 2x P1/P2 mirrored training set
    Xm = np.vstack([X, -X])
    ym = np.concatenate([y, 1.0 - y])

    w0 = np.zeros(X.shape[1], dtype=np.float64)
    w0[0], w0[1] = 0.75, 0.25
    pen = np.empty(X.shape[1], dtype=np.float64)
    pen[:2] = 2.0
    pen[2 : X_base.shape[1]] = 40.0
    pen[X_base.shape[1] :] = lam_ext
    n_eff = float(len(y))
    n_m = float(len(ym))

    def obj(w: np.ndarray) -> float:
        p = _sig(Xm @ w)
        return float(_ll(ym, p).mean() + 0.5 / n_eff * np.sum(pen * (w - w0) ** 2))

    def grad(w: np.ndarray) -> np.ndarray:
        p = _sig(Xm @ w)
        return (Xm.T @ (p - ym)) / n_m + (pen * (w - w0)) / n_eff

    res = minimize(obj, w0, jac=grad, method="BFGS")
    return res.x.astype(np.float64), sd_b, sd_e


def fit_candidate(train_df: pd.DataFrame) -> dict[str, Any]:
    X_base = np.column_stack([
        train_df["L_v6"].to_numpy(dtype=np.float64),
        train_df["L_m3"].to_numpy(dtype=np.float64),
        train_df[AUX_LEAN].fillna(0.0).to_numpy(dtype=np.float64),
    ])
    X_ext = _extract_b5_features(train_df)
    y = train_df["y"].to_numpy(dtype=np.float64)
    years = train_df["year"].to_numpy(dtype=np.int32)
    uniq_yrs = sorted(np.unique(years))

    lam_grid = (1000.0, 2000.0, 3000.0, 5000.0, 8000.0)
    best_lam = 3000.0
    best_ll = float("inf")
    for lam in lam_grid:
        oof_p = np.empty(len(y), dtype=np.float64)
        for yr in uniq_yrs:
            tr_m = years != yr
            te_m = ~tr_m
            w_f, sdb_f, sde_f = _fit_mirrored_ridge(X_base[tr_m], X_ext[tr_m], y[tr_m], lam)
            Xte = np.column_stack([X_base[te_m, :2], X_base[te_m, 2:] / sdb_f, X_ext[te_m] / sde_f])
            oof_p[te_m] = _clip(_sig(Xte @ w_f))
        cv_ll = float(_ll(y, oof_p).mean())
        if cv_ll < best_ll:
            best_ll = cv_ll
            best_lam = lam

    weights, sd_b, sd_e = _fit_mirrored_ridge(X_base, X_ext, y, best_lam)
    return {
        "name": "base_b5_combined_ridge_all64",
        "aux_cols": list(AUX_LEAN),
        "sd_b": sd_b,
        "sd_e": sd_e,
        "lam_ext": best_lam,
        "cv_ll": best_ll,
        "weights": weights,
    }


def predict_candidate(model: dict[str, Any], test_x: pd.DataFrame) -> pd.DataFrame:
    Xte_a = test_x[model["aux_cols"]].fillna(0.0).to_numpy(dtype=np.float64)
    Xte_e = _extract_b5_features(test_x)
    Xte = np.column_stack([
        test_x["L_v6"].to_numpy(dtype=np.float64),
        test_x["L_m3"].to_numpy(dtype=np.float64),
        Xte_a / model["sd_b"],
        Xte_e / model["sd_e"],
    ])
    p = _clip(_sig(Xte @ model["weights"]))
    return pd.DataFrame({
        "match_key": test_x["match_key"].to_numpy(),
        "pred_win": p,
    })
