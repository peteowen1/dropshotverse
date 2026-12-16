"""Editable candidate model for Dropshotverse Derivatives (Set Betting & Total Games) autoresearch.

Current version: `h4_b1_b2_fatigue_layoff_dispersion`
Builds on running champion `h1_b5_base_layer_win_anchor` by calibrating format/tour-specific
2D-GH match-level form-shock dispersion (`sigma_diff`, `sigma_sum` separately for ATP Bo3,
ATP Bo5, WTA Bo3) and modulating `(log_sigma_diff, log_sigma_sum)` with strictly causal B1
layoff/retirement and B2 fatigue/hangover signals via second-order Newton-Ridge tuned
strictly on 2019-2024 LOYO CV.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erf

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
AR_MATCH_DIR = REPO_ROOT / "scripts" / "autoresearch"
for p in (THIS_DIR, AR_MATCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import candidate as b5_cand  # noqa: E402
import gh_joint  # noqa: E402

DERIV_FEAT_PATH = REPO_ROOT / "dropshotdata" / "tune_scratch" / "base_layer_deriv_features_2019_2026.parquet"

B1_B2_DISP_COLS = [
    "b1_first_back_ret_sum",
    "b1_ret_decay_21d_sum",
    "b1_log_days_off_sum",
    "b1_layoff_60d_sum",
    "b1_layoff_120d_sum",
    "b1_entry_wc_sum",
    "b1_entry_pr_sum",
    "b2_fatigue_min_3d_sum",
    "b2_fatigue_sets_3d_sum",
    "b2_fatigue_games_7d_sum",
    "b2_prior_5set_tb_sum",
    "b2_prior_heavy_min_sum",
    "b2_prev_wk_deep_sum",
    "b2_st_sets_sum",
    "b3_kal_unc_sum",
    "b3_kal_w_unc_sum",
]

_DERIV_FEAT_CACHE: pd.DataFrame | None = None


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _load_deriv_feat_table() -> pd.DataFrame:
    global _DERIV_FEAT_CACHE
    if _DERIV_FEAT_CACHE is None:
        _DERIV_FEAT_CACHE = pd.read_parquet(DERIV_FEAT_PATH).set_index("pair_key")
    return _DERIV_FEAT_CACHE


def _pair_keys_from_df(df: pd.DataFrame) -> pd.Index:
    parts = df["match_key"].str.split("|", expand=True)
    u1 = parts[2].to_numpy()
    u2 = parts[3].to_numpy()
    return pd.Index(parts[0].to_numpy() + "|" + parts[1].to_numpy() + "|" + np.minimum(u1, u2) + "|" + np.maximum(u1, u2))


def _extract_disp_features(df: pd.DataFrame) -> np.ndarray:
    tbl = _load_deriv_feat_table()
    sub = tbl.reindex(_pair_keys_from_df(df))
    return sub[B1_B2_DISP_COLS].fillna(0.0).to_numpy(dtype=np.float64)


def _group_ids(df: pd.DataFrame) -> np.ndarray:
    """0 = ATP Bo3, 1 = ATP Bo5, 2 = WTA Bo3."""
    is_wta = df["is_wta"].to_numpy(dtype=np.float64) >= 0.5
    is_bo5 = df["best_of"].to_numpy(dtype=np.int32) == 5
    return np.where(is_wta, 2, np.where(is_bo5, 1, 0)).astype(np.int32)


def _per_match_joint_loss(df: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    is5 = df["best_of"].to_numpy(dtype=np.int32) == 5
    yc = df["y_set_code"].astype(str).to_numpy()
    b3_map = {"2-0": 0, "2-1": 1, "1-2": 2, "0-2": 3}
    b5_map = {"3-0": 0, "3-1": 1, "3-2": 2, "2-3": 3, "1-3": 4, "0-3": 5}
    b3 = np.column_stack([pred[c].to_numpy(dtype=np.float64) for c in ("p_2_0", "p_2_1", "p_1_2", "p_0_2")])
    b5 = np.column_stack([pred[c].to_numpy(dtype=np.float64) for c in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")])
    pt = np.array([b5[i, b5_map[yc[i]]] if is5[i] else b3[i, b3_map[yc[i]]] for i in range(len(df))], dtype=np.float64)
    sb_mll = -np.log(_clip(pt))

    y_tg = df["total_games"].to_numpy(dtype=np.float64)
    mu = pred["exp_total_games"].to_numpy(dtype=np.float64)
    sd = np.maximum(pred["sd_total_games"].to_numpy(dtype=np.float64), 0.25)
    z = (y_tg - mu) / sd
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    crps = sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))

    y_o = df["over_22_5"].to_numpy(dtype=np.float64)
    po = _clip(pred["p_over_22_5"].to_numpy(dtype=np.float64))
    ou_ll = -(y_o * np.log(po) + (1.0 - y_o) * np.log(1.0 - po))
    return 0.5 * sb_mll + 0.25 * (crps / 5.0) + 0.25 * ou_ll


def _fit_group_sigmas(
    df: pd.DataFrame,
    p_win: np.ndarray,
    base_spw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize baseline (log_sig_sum, log_sig_diff) separately for ATP Bo3, ATP Bo5, WTA Bo3."""
    ss0, sd0 = gh_joint.sigma_form_to_sum_diff(0.22, 0.85, 0.04)
    init_u = float(np.log(ss0))
    init_v = float(np.log(sd0))
    gids = _group_ids(df)
    log_ss_grp = np.full(3, init_u, dtype=np.float64)
    log_sd_grp = np.full(3, init_v, dtype=np.float64)

    for g in (0, 1, 2):
        m = gids == g
        if not np.any(m):
            continue
        sub_df = df.loc[m].reset_index(drop=True)
        pw_g = p_win[m]
        spw_g = base_spw[m]
        bo_g = sub_df["best_of"].to_numpy(dtype=np.int32)

        def obj(theta: np.ndarray) -> float:
            u = float(np.clip(theta[0], np.log(0.02), np.log(0.60)))
            v = float(np.clip(theta[1], np.log(0.02), np.log(0.60)))
            pr = gh_joint.price_joint_derivatives(
                pw_g,
                base_spw=spw_g,
                best_of=bo_g,
                sigma_sum_override=np.full(len(pw_g), np.exp(u)),
                sigma_diff_override=np.full(len(pw_g), np.exp(v)),
                n_quad=3,
                n_iter=14,
            )
            # Mild prior toward production defaults prevents overfitting small Bo5 slice
            prior_pen = 0.0005 * ((u - init_u) ** 2 + (v - init_v) ** 2)
            return float(_per_match_joint_loss(sub_df, pr).mean() + prior_pen)

        res = minimize(
            obj,
            np.array([init_u, init_v], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 28, "xatol": 0.03, "fatol": 2e-5},
        )
        log_ss_grp[g] = float(np.clip(res.x[0], np.log(0.02), np.log(0.60)))
        log_sd_grp[g] = float(np.clip(res.x[1], np.log(0.02), np.log(0.60)))

    return log_ss_grp, log_sd_grp


def _newton_ridge_step(X: np.ndarray, grad: np.ndarray, hess: np.ndarray, lam: float) -> np.ndarray:
    h_pos = np.maximum(hess, 1e-4)
    A = X.T @ (h_pos[:, None] * X) + lam * np.eye(X.shape[1])
    b = -(X.T @ grad)
    return np.linalg.solve(A, b).astype(np.float64)


def fit_candidate(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit B5 win-prob anchor + Bo3/Bo5/tour sigma calibration + B1/B2 dispersion Ridge on 2019-2024."""
    b5_model = b5_cand.fit_candidate(train_df)
    p_win_tr = b5_cand.predict_candidate(b5_model, train_df)["pred_win"].to_numpy(dtype=np.float64)
    base_spw_tr = gh_joint.default_base_spw(train_df["tour"], train_df["surface"])
    bo_tr = train_df["best_of"].to_numpy(dtype=np.int32)

    # Stage 1: Format/tour baseline (log_sig_sum, log_sig_diff) calibrated strictly on 2019-2024
    log_ss_grp, log_sd_grp = _fit_group_sigmas(train_df, p_win_tr, base_spw_tr)
    gids = _group_ids(train_df)
    u0 = log_ss_grp[gids]
    v0 = log_sd_grp[gids]

    # Stage 2: Exact finite-difference gradient & curvature wrt (log_sig_sum, log_sig_diff)
    eps = 0.08
    def _loss_at(u_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
        pr = gh_joint.price_joint_derivatives(
            p_win_tr,
            base_spw=base_spw_tr,
            best_of=bo_tr,
            sigma_sum_override=np.exp(np.clip(u_vec, np.log(0.02), np.log(0.65))),
            sigma_diff_override=np.exp(np.clip(v_vec, np.log(0.02), np.log(0.65))),
            n_quad=3,
            n_iter=14,
        )
        return _per_match_joint_loss(train_df, pr)

    L0 = _loss_at(u0, v0)
    Lu_p = _loss_at(u0 + eps, v0)
    Lu_m = _loss_at(u0 - eps, v0)
    Lv_p = _loss_at(u0, v0 + eps)
    Lv_m = _loss_at(u0, v0 - eps)

    g_u = (Lu_p - Lu_m) / (2.0 * eps)
    h_u = np.clip((Lu_p - 2.0 * L0 + Lu_m) / (eps * eps), 1e-4, 2.0)
    g_v = (Lv_p - Lv_m) / (2.0 * eps)
    h_v = np.clip((Lv_p - 2.0 * L0 + Lv_m) / (eps * eps), 1e-4, 2.0)

    X_raw = _extract_disp_features(train_df)
    mu_x = X_raw.mean(axis=0)
    sd_x = np.maximum(X_raw.std(axis=0), 1e-6)
    Xs = (X_raw - mu_x) / sd_x

    # 2019-2024 LOYO CV over B1/B2 dispersion regularization (including pure group-sigma baseline lam=1e9)
    years = train_df["year"].to_numpy(dtype=np.int32)
    uniq_yrs = sorted(np.unique(years))
    best_lam = 1e9
    best_cv = float(L0.mean())
    for lam in (100.0, 500.0, 2500.0, 10000.0, 1e9):
        if lam >= 1e8:
            cv_l = float(L0.mean())
        else:
            du_oof = np.zeros(len(train_df), dtype=np.float64)
            dv_oof = np.zeros(len(train_df), dtype=np.float64)
            for yr in uniq_yrs:
                tr_m = years != yr
                te_m = ~tr_m
                mx_f = X_raw[tr_m].mean(axis=0)
                sx_f = np.maximum(X_raw[tr_m].std(axis=0), 1e-6)
                Xtr_f = (X_raw[tr_m] - mx_f) / sx_f
                Xte_f = (X_raw[te_m] - mx_f) / sx_f
                wu_f = _newton_ridge_step(Xtr_f, g_u[tr_m], h_u[tr_m], lam)
                wv_f = _newton_ridge_step(Xtr_f, g_v[tr_m], h_v[tr_m], lam)
                du_oof[te_m] = np.clip(Xte_f @ wu_f, -0.35, 0.35)
                dv_oof[te_m] = np.clip(Xte_f @ wv_f, -0.35, 0.35)
            cv_l = float(_loss_at(u0 + du_oof, v0 + dv_oof).mean())
        if cv_l < best_cv - 1e-6:
            best_cv = cv_l
            best_lam = lam

    if best_lam >= 1e8:
        w_u = np.zeros(Xs.shape[1], dtype=np.float64)
        w_v = np.zeros(Xs.shape[1], dtype=np.float64)
    else:
        w_u = _newton_ridge_step(Xs, g_u, h_u, best_lam)
        w_v = _newton_ridge_step(Xs, g_v, h_v, best_lam)

    return {
        "name": "h4_b1_b2_fatigue_layoff_dispersion",
        "b5_model": b5_model,
        "log_ss_grp": log_ss_grp,
        "log_sd_grp": log_sd_grp,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "w_u": w_u,
        "w_v": w_v,
        "lam_disp": best_lam,
    }


def predict_candidate(model: dict[str, Any], test_x: pd.DataFrame) -> pd.DataFrame:
    """Predict coherent Set Betting & Total Games with Bo3/Bo5/tour + B1/B2 form-shock dispersion."""
    p_win = b5_cand.predict_candidate(model["b5_model"], test_x)["pred_win"].to_numpy(dtype=np.float64)
    base_spw = gh_joint.default_base_spw(test_x["tour"], test_x["surface"])
    gids = _group_ids(test_x)
    X_raw = _extract_disp_features(test_x)
    Xs = (X_raw - model["mu_x"]) / model["sd_x"]

    log_ss = model["log_ss_grp"][gids] + np.clip(Xs @ model["w_u"], -0.35, 0.35)
    log_sd = model["log_sd_grp"][gids] + np.clip(Xs @ model["w_v"], -0.35, 0.35)
    sig_sum = np.exp(np.clip(log_ss, np.log(0.02), np.log(0.65)))
    sig_diff = np.exp(np.clip(log_sd, np.log(0.02), np.log(0.65)))

    out = gh_joint.price_joint_derivatives(
        p_match_target=p_win,
        base_spw=base_spw,
        best_of=test_x["best_of"].to_numpy(dtype=np.int32),
        sigma_sum_override=sig_sum,
        sigma_diff_override=sig_diff,
        n_quad=5,
        n_iter=24,
    )
    out.insert(0, "match_key", test_x["match_key"].to_numpy())
    return out
