"""Editable candidate model for Dropshotverse Derivatives (Set Betting & Total Games) autoresearch.

Current version: `h8_sparse_enet_mu0_plus_h4_sigma`
Builds on running champion `h6_clean_b3_b4_hold_rate_mu0` by applying exact second-order
proximal Elastic-Net (L1 + L2 coordinate descent) to symmetric B3/B4 physical serve/return/speed
and format/surface `mu0` features, stacked with `h4`'s `(sigma_sum, sigma_diff)` dispersion.
L1 pruning zeroes noisy/collinear features to cut week-to-week cluster SE while preserving
full magnitude on high-SNR hold-rate physics; tuned strictly on 2019-2024 LOYO CV via
`(-mean_d) * (0.5 * t_all + 0.5 * t_worst_yr)`.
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

MU0_ENET_NAMES = [
    "kal_s_minus_r",
    "b3_kal_s_mean",
    "b3_kal_r_mean",
    "b3_spw_excess",
    "b3_hold_minus_break",
    "b3_ewm_ace_rate_mean",
    "b3_ewm_s1_won_mean",
    "b3_ewm_s2_won_mean",
    "b4_ht_mean_c",
    "b4_is_indoor",
    "b4_elevation_km",
    "b4_tourney_cpi",
    "b4_cpi_spw_excess",
    "is_clay",
    "is_grass",
    "is_wta",
    "is_bo5",
    "is_bo5_x_clay",
    "is_bo5_x_grass",
]

_DERIV_FEAT_CACHE: pd.DataFrame | None = None


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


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


def _extract_mu0_features(df: pd.DataFrame) -> np.ndarray:
    tbl = _load_deriv_feat_table()
    sub = tbl.reindex(_pair_keys_from_df(df))
    kal_s = sub["b3_kal_s_mean"].fillna(0.0).to_numpy(dtype=np.float64)
    kal_r = sub["b3_kal_r_mean"].fillna(0.0).to_numpy(dtype=np.float64)
    spw_base = sub["b3_spw_base_sf"].fillna(0.0).to_numpy(dtype=np.float64)
    spw_ex = sub["b3_spw_mean"].fillna(0.0).to_numpy(dtype=np.float64) - spw_base
    hold_m_brk = (sub["b3_hold_prob_mean"] - sub["b3_break_prob_mean"]).fillna(0.0).to_numpy(dtype=np.float64)
    cpi_ex = sub["b4_prior_cpi_spw"].fillna(0.0).to_numpy(dtype=np.float64) - spw_base
    is_clay = df["is_clay"].to_numpy(dtype=np.float64)
    is_grass = df["is_grass"].to_numpy(dtype=np.float64)
    is_wta = df["is_wta"].to_numpy(dtype=np.float64)
    is_bo5 = df["is_bo5"].to_numpy(dtype=np.float64)
    return np.column_stack([
        kal_s - kal_r,
        kal_s,
        kal_r,
        spw_ex,
        hold_m_brk,
        sub["b3_ewm_ace_rate_mean"].fillna(0.0).to_numpy(dtype=np.float64),
        sub["b3_ewm_s1_won_mean"].fillna(0.0).to_numpy(dtype=np.float64),
        sub["b3_ewm_s2_won_mean"].fillna(0.0).to_numpy(dtype=np.float64),
        sub["b4_ht_mean_c"].fillna(0.0).to_numpy(dtype=np.float64),
        sub["b4_is_indoor"].fillna(0.0).to_numpy(dtype=np.float64),
        sub["b4_elevation_km"].fillna(0.0).to_numpy(dtype=np.float64),
        sub["b4_tourney_cpi"].fillna(0.0).to_numpy(dtype=np.float64),
        cpi_ex,
        is_clay,
        is_grass,
        is_wta,
        is_bo5,
        is_bo5 * is_clay,
        is_bo5 * is_grass,
    ])


def _newton_enet_cd(
    X_aug: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    l1_frac: float,
    lam_l2: float,
    max_iter: int = 100,
) -> np.ndarray:
    """Exact proximal coordinate descent on weighted quadratic Newton objective with L1 + L2.

    Column 0 is the intercept (no L1 penalty, mild 0.1 * lam_l2 shrinkage toward default base_spw).
    """
    h_pos = np.maximum(h, 1e-4)
    H = X_aug.T @ (h_pos[:, None] * X_aug)
    b = X_aug.T @ g
    p = X_aug.shape[1]
    scale_g = float(np.max(np.abs(b[1:]))) if p > 1 else 0.0
    alpha_l1 = float(l1_frac) * scale_g

    w = np.zeros(p, dtype=np.float64)
    Hw = np.zeros(p, dtype=np.float64)
    for _ in range(max_iter):
        max_dw = 0.0
        for j in range(p):
            wj_old = w[j]
            rj = b[j] + Hw[j] - H[j, j] * wj_old
            if j == 0:
                wj_new = -rj / (H[0, 0] + 0.1 * lam_l2)
            else:
                if rj > alpha_l1:
                    wj_new = -(rj - alpha_l1) / (H[j, j] + lam_l2)
                elif rj < -alpha_l1:
                    wj_new = -(rj + alpha_l1) / (H[j, j] + lam_l2)
                else:
                    wj_new = 0.0
            dw = wj_new - wj_old
            if dw != 0.0:
                w[j] = wj_new
                Hw += H[:, j] * dw
                if abs(dw) > max_dw:
                    max_dw = abs(dw)
        if max_dw < 1e-7:
            break
    return w


def _cluster_t_stat(diff_vec: np.ndarray, cluster_id: np.ndarray) -> tuple[float, float]:
    """Return `(mean_diff, t_improve)` clustered by `tour_week` (positive `t_improve` = lower loss)."""
    cl = np.asarray(cluster_id, dtype=str)
    uniq, inv = np.unique(cl, return_inverse=True)
    G = len(uniq)
    if G < 3 or len(diff_vec) < 10:
        return float(np.mean(diff_vec)), 0.0
    cl_sum = np.bincount(inv, weights=diff_vec, minlength=G)
    cl_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    n_tot = float(cl_cnt.sum())
    mean_d = float(cl_sum.sum() / n_tot)
    resid = cl_sum - mean_d * cl_cnt
    var_d = (G / max(G - 1, 1)) * float(np.sum(resid * resid)) / (n_tot * n_tot)
    se = float(np.sqrt(max(var_d, 1e-18)))
    return mean_d, float(-mean_d / se)


def _snr_gain_loyo_score(
    diff_oof: np.ndarray,
    years: np.ndarray,
    tour_week: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return `(score, mean_d, t_all, t_worst_yr)` balancing magnitude & cluster-t consistency."""
    mean_d, t_all = _cluster_t_stat(diff_oof, tour_week)
    yr_ts = []
    for yr in sorted(np.unique(years)):
        m = years == yr
        _, t_yr = _cluster_t_stat(diff_oof[m], tour_week[m])
        yr_ts.append(t_yr)
    t_worst = float(min(yr_ts)) if yr_ts else 0.0
    score = (-mean_d) * (0.5 * t_all + 0.5 * t_worst)
    return float(score), float(mean_d), float(t_all), float(t_worst)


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

    # Stage 3: Sparse Elastic-Net (L1+L2) on symmetric B3/B4 mu0 features stacked with H4 sigma
    sig_sum_tr = np.exp(np.clip(u0 + np.clip(Xs @ w_u, -0.35, 0.35), np.log(0.02), np.log(0.65)))
    sig_diff_tr = np.exp(np.clip(v0 + np.clip(Xs @ w_v, -0.35, 0.35), np.log(0.02), np.log(0.65)))
    mu0_base_tr = np.log(np.clip(base_spw_tr, 0.42, 0.78) / (1.0 - np.clip(base_spw_tr, 0.42, 0.78)))

    def _loss_at_mu0(mu0_vec: np.ndarray) -> np.ndarray:
        spw_vec = np.clip(_sig(mu0_vec), 0.42, 0.78)
        pr = gh_joint.price_joint_derivatives(
            p_win_tr,
            base_spw=spw_vec,
            best_of=bo_tr,
            sigma_sum_override=sig_sum_tr,
            sigma_diff_override=sig_diff_tr,
            n_quad=3,
            n_iter=14,
        )
        return _per_match_joint_loss(train_df, pr)

    eps_m = 0.05
    Lm0 = _loss_at_mu0(mu0_base_tr)
    Lm_p = _loss_at_mu0(mu0_base_tr + eps_m)
    Lm_m = _loss_at_mu0(mu0_base_tr - eps_m)
    g_m = (Lm_p - Lm_m) / (2.0 * eps_m)
    h_m = np.clip((Lm_p - 2.0 * Lm0 + Lm_m) / (eps_m * eps_m), 1e-4, 4.0)

    Xm_raw = _extract_mu0_features(train_df)
    mu_xm = Xm_raw.mean(axis=0)
    sd_xm = np.maximum(Xm_raw.std(axis=0), 1e-6)
    Xms_aug = np.column_stack([np.ones(len(train_df), dtype=np.float64), (Xm_raw - mu_xm) / sd_xm])

    # Precompute fold-standardized design matrices for fast LOYO Elastic-Net sweeps
    fold_cache = []
    for yr in uniq_yrs:
        tr_m = years != yr
        te_m = ~tr_m
        mx_f = Xm_raw[tr_m].mean(axis=0)
        sx_f = np.maximum(Xm_raw[tr_m].std(axis=0), 1e-6)
        Xtr_f = np.column_stack([np.ones(int(tr_m.sum()), dtype=np.float64), (Xm_raw[tr_m] - mx_f) / sx_f])
        Xte_f = np.column_stack([np.ones(int(te_m.sum()), dtype=np.float64), (Xm_raw[te_m] - mx_f) / sx_f])
        fold_cache.append((tr_m, te_m, Xtr_f, Xte_f))

    tour_week = train_df["tour_week"].to_numpy()
    best_cfg = (0.0, 1e9)
    best_score_m = -1e9
    for l1_frac in (0.05, 0.15, 0.30, 0.45):
        for lam_l2 in (600.0, 2000.0, 6000.0, 15000.0):
            dm_oof = np.zeros(len(train_df), dtype=np.float64)
            nnz_folds = []
            for tr_m, te_m, Xtr_f, Xte_f in fold_cache:
                wm_f = _newton_enet_cd(Xtr_f, g_m[tr_m], h_m[tr_m], l1_frac=l1_frac, lam_l2=lam_l2)
                nnz_folds.append(int(np.sum(np.abs(wm_f[1:]) > 1e-7)))
                dm_oof[te_m] = np.clip(Xte_f @ wm_f, -0.45, 0.45)
            L_cand_oof = _loss_at_mu0(mu0_base_tr + dm_oof)
            score_m, mean_d, t_all, t_worst = _snr_gain_loyo_score(L_cand_oof - Lm0, years, tour_week)
            avg_nnz = float(np.mean(nnz_folds))
            print(
                f"  [H8 LOYO] l1={l1_frac:.2f} l2={lam_l2:7.1f} nnz={avg_nnz:4.1f} | "
                f"dLoss={mean_d:+.6f} | t_all={t_all:+.2f} | t_worst={t_worst:+.2f} | score={score_m:+.6f}"
            )
            if mean_d < -1e-5 and t_all > 2.5 and t_worst > 1.0 and avg_nnz >= 2.0 and score_m > best_score_m:
                best_score_m = score_m
                best_cfg = (l1_frac, lam_l2)

    l1_opt, l2_opt = best_cfg
    if l2_opt >= 1e8:
        w_mu0 = np.zeros(Xms_aug.shape[1], dtype=np.float64)
    else:
        w_mu0 = _newton_enet_cd(Xms_aug, g_m, h_m, l1_frac=l1_opt, lam_l2=l2_opt)
        kept = [(MU0_ENET_NAMES[j], round(float(w_mu0[j + 1]), 5)) for j in range(len(MU0_ENET_NAMES)) if abs(w_mu0[j + 1]) > 1e-7]
        print(f"  [H8 FULL] l1={l1_opt:.2f} l2={l2_opt:.1f} intercept={w_mu0[0]:+.5f} kept({len(kept)}): {kept}")

    return {
        "name": "h8_sparse_enet_mu0_plus_h4_sigma",
        "b5_model": b5_model,
        "log_ss_grp": log_ss_grp,
        "log_sd_grp": log_sd_grp,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "w_u": w_u,
        "w_v": w_v,
        "lam_disp": best_lam,
        "mu_xm": mu_xm,
        "sd_xm": sd_xm,
        "w_mu0": w_mu0,
        "l1_frac": l1_opt,
        "lam_l2": l2_opt,
    }


def predict_candidate(model: dict[str, Any], test_x: pd.DataFrame) -> pd.DataFrame:
    """Predict coherent Set Betting & Total Games with H4 dispersion + sparse Elastic-Net B3/B4 mu0."""
    p_win = b5_cand.predict_candidate(model["b5_model"], test_x)["pred_win"].to_numpy(dtype=np.float64)
    base_spw0 = gh_joint.default_base_spw(test_x["tour"], test_x["surface"])
    mu0_base = np.log(np.clip(base_spw0, 0.42, 0.78) / (1.0 - np.clip(base_spw0, 0.42, 0.78)))

    Xm_raw = _extract_mu0_features(test_x)
    Xms_aug = np.column_stack([np.ones(len(test_x), dtype=np.float64), (Xm_raw - model["mu_xm"]) / model["sd_xm"]])
    d_mu0 = np.clip(Xms_aug @ model["w_mu0"], -0.45, 0.45)
    base_spw = np.clip(_sig(mu0_base + d_mu0), 0.42, 0.78)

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
