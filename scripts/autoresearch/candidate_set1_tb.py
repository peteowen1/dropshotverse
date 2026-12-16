"""Candidate models for Locked-OOS Autoresearch on Tennis First-Set Winner & Tiebreak Props.

Implements 8 principled, strictly leak-free hypotheses (4 Target A: First-Set Winner,
4 Target B: Tiebreak in Match & First-Set Tiebreak) + Wave 4 analytic Markov baseline.

All hyperparameters (L2, Elastic-Net L1/L2) are tuned STRICTLY on 2019-2024
leave-one-year-out (LOYO) CV inside `fit_candidate(train_df, hypothesis_id)` with
ZERO peeking at 2025-2026.

Mathematical Invariance Guarantees:
  - Target A (`p_set1`): exact Side A <-> Side B antisymmetry (`p_set1(A,B) + p_set1(B,A) == 1.0`)
    via zero-intercept mirrored logistic regression on strictly odd features standardized by
    root-mean-square (`sqrt(mean(x^2))`).
  - Target B (`p_tb_match`, `p_tb_set1`): exact Side A <-> Side B symmetry (`p(A,B) == p(B,A)`)
    via strictly even match features and physical coherence `p_tb_match >= p_tb_set1`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _clip_p(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    return np.log(pc / (1.0 - pc))


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll_bin(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


# ---------------------------------------------------------------------------
# Fast Logistic Ridge & Sparse Elastic-Net Solvers (Exact Antisymmetric & Symmetric)
# ---------------------------------------------------------------------------

def _fit_logistic_ridge_offset(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    lam_l2: float,
    fit_intercept: bool = False,
) -> tuple[np.ndarray, float]:
    """Exact L-BFGS logistic regression with fixed logit offset and L2 penalty on weights."""
    n, p = X.shape
    if p == 0 and not fit_intercept:
        return np.zeros(0, dtype=np.float64), 0.0

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        if fit_intercept:
            b = theta[0]
            w = theta[1:]
        else:
            b = 0.0
            w = theta
        eta = offset + b + (X @ w if p > 0 else 0.0)
        pr = _sig(eta)
        loss = float(np.mean(_ll_bin(y, pr))) + 0.5 * (lam_l2 / n) * float(np.dot(w, w))
        diff = (pr - y) / n
        if fit_intercept:
            gb = float(np.sum(diff))
            gw = (X.T @ diff) + (lam_l2 / n) * w if p > 0 else np.zeros(0, dtype=np.float64)
            return loss, np.concatenate([[gb], gw])
        gw = (X.T @ diff) + (lam_l2 / n) * w
        return loss, gw

    init = np.zeros(p + (1 if fit_intercept else 0), dtype=np.float64)
    res = minimize(obj_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-11})
    if fit_intercept:
        return res.x[1:].astype(np.float64), float(res.x[0])
    return res.x.astype(np.float64), 0.0


def _fit_logistic_enet_offset(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    lam_l1: float,
    lam_l2: float,
    fit_intercept: bool = False,
    n_irls: int = 8,
) -> tuple[np.ndarray, float]:
    """Proximal Newton (IRLS + coordinate descent) logistic Elastic-Net with fixed offset."""
    n, p = X.shape
    w = np.zeros(p, dtype=np.float64)
    b = 0.0
    if p == 0 and not fit_intercept:
        return w, b

    for _ in range(n_irls):
        eta = offset + b + (X @ w if p > 0 else 0.0)
        pr = _sig(eta)
        wt = np.maximum(pr * (1.0 - pr), 1e-4)
        # Gradient of sum log-loss = X.T @ (pr - y)
        g_vec = pr - y

        # Update intercept (unpenalized)
        if fit_intercept:
            db = -float(np.sum(g_vec)) / float(np.sum(wt) + 1e-6)
            b += db
            eta = offset + b + (X @ w if p > 0 else 0.0)
            pr = _sig(eta)
            wt = np.maximum(pr * (1.0 - pr), 1e-4)
            g_vec = pr - y

        if p == 0:
            break

        # Quadratic approximation around current w: minimize 0.5*sum wt*(X*dw + (pr-y)/wt)^2 + 0.5*lam2*||w+dw||^2 + lam1*||w+dw||_1
        z_work = (X @ w) - g_vec / wt
        H = X.T @ (wt[:, None] * X)
        rhs = X.T @ (wt * z_work)
        w_new = w.copy()
        Hw = H @ w_new
        for _cd in range(60):
            max_chg = 0.0
            for j in range(p):
                old = w_new[j]
                rj = rhs[j] - (Hw[j] - H[j, j] * old)
                if rj > lam_l1:
                    val = (rj - lam_l1) / (H[j, j] + lam_l2)
                elif rj < -lam_l1:
                    val = (rj + lam_l1) / (H[j, j] + lam_l2)
                else:
                    val = 0.0
                diff = val - old
                if diff != 0.0:
                    w_new[j] = val
                    Hw += H[:, j] * diff
                    if abs(diff) > max_chg:
                        max_chg = abs(diff)
            if max_chg < 1e-7:
                break
        if float(np.max(np.abs(w_new - w))) < 1e-6:
            w = w_new
            break
        w = w_new

    return w, float(b)


def _loyo_select_odd_model(
    X_raw: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    years: np.ndarray,
    use_enet: bool = False,
    relative_l1: bool = False,
) -> dict[str, Any]:
    """LOYO-CV tuned strictly odd (zero-intercept, RMS-scaled, 2x mirrored) logistic residual model."""
    uniq_yrs = sorted(np.unique(years))
    if use_enet and relative_l1:
        grid = [
            (l1f, l2)
            for l1f in (0.0, 0.10, 0.20, 0.35, 0.50)
            for l2 in (300.0, 1200.0, 4000.0, 12000.0, 30000.0)
        ]
    elif use_enet:
        grid = [
            (l1, l2)
            for l1 in (0.0, 2.0, 6.0, 14.0, 25.0)
            for l2 in (30.0, 120.0, 400.0, 1200.0, 4000.0, 15000.0)
        ]
    else:
        grid = [(0.0, l2) for l2 in (15.0, 50.0, 150.0, 500.0, 1500.0, 5000.0, 20000.0, 1e6)]

    # Precompute fold scalings (RMS scaling preserves oddness: x=0 -> 0)
    folds = []
    for yr in uniq_yrs:
        val_m = years == yr
        tr_m = ~val_m
        Xtr_r = X_raw[tr_m]
        rms = np.maximum(np.sqrt(np.mean(Xtr_r * Xtr_r, axis=0)), 1e-6)
        Xtr_s = np.clip(Xtr_r / rms, -6.0, 6.0)
        Xva_s = np.clip(X_raw[val_m] / rms, -6.0, 6.0)
        Xtr_m = np.vstack([Xtr_s, -Xtr_s])
        ytr_m = np.concatenate([y[tr_m], 1.0 - y[tr_m]])
        off_m = np.concatenate([offset[tr_m], -offset[tr_m]])
        g0_scale = float(np.max(np.abs(Xtr_m.T @ (_sig(off_m) - ytr_m)))) if Xtr_m.shape[1] > 0 else 0.0
        folds.append((Xtr_m, ytr_m, off_m, Xva_s, y[val_m], offset[val_m], g0_scale))

    best_ll = float("inf")
    best_cfg = (0.0, 1e6)
    for l1_p, l2 in grid:
        tot_ll = 0.0
        tot_n = 0
        for Xtr_m, ytr_m, off_m, Xva_s, yva, off_va, g0_scale in folds:
            eff_l1 = (l1_p * g0_scale) if relative_l1 else (2.0 * l1_p)
            if eff_l1 > 0.0:
                w, _ = _fit_logistic_enet_offset(Xtr_m, ytr_m, off_m, lam_l1=eff_l1, lam_l2=2.0 * l2, fit_intercept=False)
            else:
                w, _ = _fit_logistic_ridge_offset(Xtr_m, ytr_m, off_m, lam_l2=2.0 * l2, fit_intercept=False)
            p_va = _sig(off_va + Xva_s @ w)
            tot_ll += float(np.sum(_ll_bin(yva, p_va)))
            tot_n += len(yva)
        mean_ll = tot_ll / max(tot_n, 1)
        if mean_ll < best_ll:
            best_ll = mean_ll
            best_cfg = (l1_p, l2)

    rms_full = np.maximum(np.sqrt(np.mean(X_raw * X_raw, axis=0)), 1e-6)
    X_s = np.clip(X_raw / rms_full, -6.0, 6.0)
    X_m = np.vstack([X_s, -X_s])
    y_m = np.concatenate([y, 1.0 - y])
    off_m = np.concatenate([offset, -offset])
    g0_full = float(np.max(np.abs(X_m.T @ (_sig(off_m) - y_m)))) if X_m.shape[1] > 0 else 0.0
    l1_b, l2_b = best_cfg
    eff_l1_full = (l1_b * g0_full) if relative_l1 else (2.0 * l1_b)
    if eff_l1_full > 0.0:
        w_full, _ = _fit_logistic_enet_offset(X_m, y_m, off_m, lam_l1=eff_l1_full, lam_l2=2.0 * l2_b, fit_intercept=False)
    else:
        w_full, _ = _fit_logistic_ridge_offset(X_m, y_m, off_m, lam_l2=2.0 * l2_b, fit_intercept=False)

    return {
        "rms": rms_full,
        "w": w_full,
        "l1": l1_b,
        "l2": l2_b,
        "loyo_ll": best_ll,
    }


def _loyo_select_even_model(
    X_raw: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    years: np.ndarray,
    use_enet: bool = False,
    relative_l1: bool = False,
) -> dict[str, Any]:
    """LOYO-CV tuned strictly symmetric (with intercept, z-scored) logistic residual model."""
    uniq_yrs = sorted(np.unique(years))
    if use_enet and relative_l1:
        grid = [
            (l1f, l2)
            for l1f in (0.0, 0.08, 0.16, 0.28, 0.40)
            for l2 in (150.0, 600.0, 2000.0, 6000.0, 15000.0)
        ]
    elif use_enet:
        grid = [
            (l1, l2)
            for l1 in (0.0, 2.0, 6.0, 12.0, 24.0)
            for l2 in (30.0, 120.0, 400.0, 1200.0, 4000.0, 15000.0)
        ]
    else:
        grid = [(0.0, l2) for l2 in (15.0, 50.0, 150.0, 500.0, 1500.0, 5000.0, 20000.0, 1e6)]

    folds = []
    for yr in uniq_yrs:
        val_m = years == yr
        tr_m = ~val_m
        Xtr_r = X_raw[tr_m]
        mu = np.mean(Xtr_r, axis=0)
        sd = np.maximum(np.std(Xtr_r, axis=0), 1e-6)
        Xtr_s = np.clip((Xtr_r - mu) / sd, -6.0, 6.0)
        Xva_s = np.clip((X_raw[val_m] - mu) / sd, -6.0, 6.0)
        # Intercept-centered initial gradient scale
        pr0 = _sig(offset[tr_m])
        g0_scale = float(np.max(np.abs(Xtr_s.T @ (pr0 - y[tr_m])))) if Xtr_s.shape[1] > 0 else 0.0
        folds.append((Xtr_s, y[tr_m], offset[tr_m], Xva_s, y[val_m], offset[val_m], g0_scale))

    best_ll = float("inf")
    best_cfg = (0.0, 1e6)
    for l1_p, l2 in grid:
        tot_ll = 0.0
        tot_n = 0
        for Xtr_s, ytr, off_tr, Xva_s, yva, off_va, g0_scale in folds:
            eff_l1 = (l1_p * g0_scale) if relative_l1 else l1_p
            if eff_l1 > 0.0:
                w, b = _fit_logistic_enet_offset(Xtr_s, ytr, off_tr, lam_l1=eff_l1, lam_l2=l2, fit_intercept=True)
            else:
                w, b = _fit_logistic_ridge_offset(Xtr_s, ytr, off_tr, lam_l2=l2, fit_intercept=True)
            p_va = _sig(off_va + b + Xva_s @ w)
            tot_ll += float(np.sum(_ll_bin(yva, p_va)))
            tot_n += len(yva)
        mean_ll = tot_ll / max(tot_n, 1)
        if mean_ll < best_ll:
            best_ll = mean_ll
            best_cfg = (l1_p, l2)

    mu_full = np.mean(X_raw, axis=0)
    sd_full = np.maximum(np.std(X_raw, axis=0), 1e-6)
    X_s = np.clip((X_raw - mu_full) / sd_full, -6.0, 6.0)
    g0_full = float(np.max(np.abs(X_s.T @ (_sig(offset) - y)))) if X_s.shape[1] > 0 else 0.0
    l1_b, l2_b = best_cfg
    eff_l1_full = (l1_b * g0_full) if relative_l1 else l1_b
    if eff_l1_full > 0.0:
        w_full, b_full = _fit_logistic_enet_offset(X_s, y, offset, lam_l1=eff_l1_full, lam_l2=l2_b, fit_intercept=True)
    else:
        w_full, b_full = _fit_logistic_ridge_offset(X_s, y, offset, lam_l2=l2_b, fit_intercept=True)

    return {
        "mu": mu_full,
        "sd": sd_full,
        "w": w_full,
        "b": b_full,
        "l1": l1_b,
        "l2": l2_b,
        "loyo_ll": best_ll,
    }


def _pred_odd(mod: dict[str, Any], X_raw: np.ndarray, offset: np.ndarray) -> np.ndarray:
    X_s = np.clip(X_raw / mod["rms"], -6.0, 6.0)
    return _clip_p(_sig(offset + X_s @ mod["w"]))


def _pred_even(mod: dict[str, Any], X_raw: np.ndarray, offset: np.ndarray) -> np.ndarray:
    X_s = np.clip((X_raw - mod["mu"]) / mod["sd"], -6.0, 6.0)
    return _clip_p(_sig(offset + mod["b"] + X_s @ mod["w"]))


# ---------------------------------------------------------------------------
# Feature Matrix Builders (Strictly Odd for Set-1, Strictly Even for Tiebreak)
# ---------------------------------------------------------------------------

def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.zeros(len(df), dtype=np.float64)
    return np.nan_to_num(df[name].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def build_set1_features(df: pd.DataFrame, hyp_id: str) -> tuple[np.ndarray, list[str]]:
    """Build strictly ODD feature matrix (X(B, A) == -X(A, B)) for Target A: First-Set Winner."""
    L_s1 = _logit(_col(df, "p_set1_w4_markov"))
    L_pt = _logit(_col(df, "p_set1_point_markov"))
    L_as = _logit(_col(df, "p_set1_asym_markov"))
    L_m = _logit(_col(df, "p_match_b5"))

    is_bo5 = _col(df, "is_bo5")
    is_wta = _col(df, "is_wta")
    is_clay = _col(df, "is_clay")
    is_grass = _col(df, "is_grass")
    is_ind_h = _col(df, "is_indoor_hard")

    # H1: Format / Tour / Surface Set-1 variance & Markov dispersion calibration (all strictly ODD!)
    h1_dict: dict[str, np.ndarray] = {
        "L_s1": L_s1,
        "L_pt_minus_L_s1": L_pt - L_s1,
        "L_asym_minus_L_s1": L_as - L_s1,
        "L_s1_x_is_bo5": L_s1 * is_bo5,
        "L_s1_x_is_wta": L_s1 * is_wta,
        "L_s1_x_is_clay": L_s1 * is_clay,
        "L_s1_x_is_grass": L_s1 * is_grass,
        "L_s1_x_is_indoor_hard": L_s1 * is_ind_h,
        "L_s1_quad_abs": L_s1 * np.abs(L_s1),
        "L_match_minus_L_s1": L_m - L_s1,
    }

    # H2: Fast-starter / slow-starter player splits (strictly causal Set-1 vs Set-2+ history!)
    h2_dict: dict[str, np.ndarray] = {
        "s1_fast_start_win_resid_diff": _col(df, "s1_fast_start_win_resid_diff"),
        "s1_gm_share_split_diff": _col(df, "s1_gm_share_split_diff"),
        "s1_gm_margin_split_diff": _col(df, "s1_gm_margin_split_diff"),
        "s1_win_rate_ewm_diff": _col(df, "s1_win_rate_ewm_diff"),
        "s1_tb_win_rate_diff": _col(df, "s1_tb_win_rate_diff"),
        "s1_fast_start_x_bo5": _col(df, "s1_fast_start_win_resid_diff") * is_bo5,
        "s1_gm_split_x_bo5": _col(df, "s1_gm_share_split_diff") * is_bo5,
        "s1_fast_start_x_wta": _col(df, "s1_fast_start_win_resid_diff") * is_wta,
    }

    # H3: Fatigue, previous-match duration, layoff rust & qualifiers (B1/B2 + prior match)
    h3_dict: dict[str, np.ndarray] = {
        "s1_prev_match_min_diff": _col(df, "s1_prev_match_min_diff"),
        "s1_prev_match_sets_diff": _col(df, "s1_prev_match_sets_diff"),
        "s1_prev_match_lost_s1_diff": _col(df, "s1_prev_match_lost_s1_diff"),
        "b1_first_back_ret_diff": _col(df, "b1_first_back_ret_diff"),
        "b1_ret_decay_21d_diff": _col(df, "b1_ret_decay_21d_diff"),
        "b1_log_days_off_diff": _col(df, "b1_log_days_off_diff"),
        "b1_layoff_60d_diff": _col(df, "b1_layoff_60d_diff"),
        "b1_age_diff": _col(df, "b1_age_diff"),
        "b1_entry_wc_diff": _col(df, "b1_entry_wc_diff"),
        "b1_entry_pr_diff": _col(df, "b1_entry_pr_diff"),
        "b2_fatigue_min_3d_diff": _col(df, "b2_fatigue_min_3d_diff"),
        "b2_fatigue_sets_3d_diff": _col(df, "b2_fatigue_sets_3d_diff"),
        "b2_fatigue_games_7d_diff": _col(df, "b2_fatigue_games_7d_diff"),
        "b2_prior_5set_tb_diff": _col(df, "b2_prior_5set_tb_diff"),
        "b2_prior_heavy_min_diff": _col(df, "b2_prior_heavy_min_diff"),
        "b2_prev_wk_deep_diff": _col(df, "b2_prev_wk_deep_diff"),
        "b2_q_rounds_diff": _col(df, "b2_q_rounds_diff"),
        "b2_st_sets_diff": _col(df, "b2_st_sets_diff"),
        "min_3d_diff": _col(df, "min_3d_diff"),
        "tmin_diff": _col(df, "tmin_diff"),
    }

    # H4: Serve dominance, clutch BP, and serve-bot Set-1 variance interactions
    h4_extra: dict[str, np.ndarray] = {
        "b3_kal_s_diff": _col(df, "b3_kal_s_diff"),
        "b3_kal_r_diff": _col(df, "b3_kal_r_diff"),
        "b3_ewm_ace_rate_diff": _col(df, "b3_ewm_ace_rate_diff"),
        "b3_ewm_s1_won_diff": _col(df, "b3_ewm_s1_won_diff"),
        "b3_ewm_s2_won_diff": _col(df, "b3_ewm_s2_won_diff"),
        "b3_hold_prob_skill_diff": _col(df, "b3_hold_prob_skill_diff"),
        "b3_break_prob_skill_diff": _col(df, "b3_break_prob_skill_diff"),
        "s1_bp_saved_rate_diff": _col(df, "s1_bp_saved_rate_diff"),
        "s1_bp_conv_rate_diff": _col(df, "s1_bp_conv_rate_diff"),
        "L_s1_x_hold_min": L_s1 * (_col(df, "b3_hold_min") - 0.75),
        "L_s1_x_ace_mean": L_s1 * _col(df, "b3_ewm_ace_rate_mean"),
        "L_s1_x_hold_abs_diff": L_s1 * _col(df, "b3_hold_abs_diff_matchup"),
        "L_s1_x_w4_sigma_diff": L_s1 * _col(df, "w4_sigma_diff"),
    }

    chosen: dict[str, np.ndarray] = {}
    if hyp_id == "s1_h1_format_temp_cal":
        chosen.update(h1_dict)
    elif hyp_id == "s1_h2_fast_slow_starter":
        chosen.update(h1_dict)
        chosen.update(h2_dict)
    elif hyp_id == "s1_h3_fatigue_prev_dur_layoff":
        chosen.update(h1_dict)
        chosen.update(h3_dict)
    elif hyp_id in ("s1_h4_serve_asym_compound_enet", "compound_best"):
        chosen.update(h1_dict)
        chosen.update(h2_dict)
        chosen.update(h3_dict)
        chosen.update(h4_extra)
    elif hyp_id == "s1_h5_compact_physics_enet":
        all_d = {**h1_dict, **h2_dict, **h3_dict, **h4_extra}
        compact_s1_keys = [
            "L_s1", "L_asym_minus_L_s1", "L_pt_minus_L_s1",
            "L_s1_x_is_bo5", "L_s1_x_is_wta", "L_s1_x_is_indoor_hard", "L_s1_x_is_grass", "L_s1_quad_abs",
            "s1_fast_start_win_resid_diff", "s1_gm_share_split_diff", "s1_gm_margin_split_diff", "s1_gm_split_x_bo5",
            "L_s1_x_ace_mean", "L_s1_x_w4_sigma_diff", "b2_prev_wk_deep_diff", "b1_entry_wc_diff",
        ]
        for k in compact_s1_keys:
            chosen[k] = all_d[k]
    else:
        return np.zeros((len(df), 0), dtype=np.float64), []

    names = list(chosen.keys())
    return np.column_stack([chosen[k] for k in names]), names


def build_tb_features(df: pd.DataFrame, hyp_id: str, sub_target: str) -> tuple[np.ndarray, list[str]]:
    """Build strictly EVEN feature matrix (X(B, A) == X(A, B)) for Target B: Tiebreak props."""
    L_tbm_w4 = _logit(_col(df, "p_tb_match_w4_markov"))
    L_tbs1_w4 = _logit(_col(df, "p_tb_set1_w4_markov"))
    L_tbm_as = _logit(_col(df, "p_tb_match_asym_markov"))
    L_tbs1_as = _logit(_col(df, "p_tb_set1_asym_markov"))
    abs_L_m = np.abs(_logit(_col(df, "p_match_b5")))

    is_bo5 = _col(df, "is_bo5")
    is_wta = _col(df, "is_wta")
    is_clay = _col(df, "is_clay")
    is_grass = _col(df, "is_grass")
    is_ind_h = _col(df, "is_indoor_hard")
    is_out_h = _col(df, "is_outdoor_hard")

    L_base = L_tbs1_w4 if sub_target == "tb_set1" else L_tbm_w4
    L_asym = L_tbs1_as if sub_target == "tb_set1" else L_tbm_as

    # H1: Analytic Markov logit calibration + asymmetric per-player hold Markov
    h1_dict: dict[str, np.ndarray] = {
        "L_tb_w4": L_base,
        "L_tb_asym": L_asym,
        "L_tb_asym_minus_w4": L_asym - L_base,
        "L_tb_other_w4": L_tbm_w4 if sub_target == "tb_set1" else L_tbs1_w4,
        "abs_L_match": abs_L_m,
        "abs_L_match_sq": abs_L_m * abs_L_m,
        "is_wta": is_wta,
        "is_bo5": is_bo5,
        "is_clay": is_clay,
        "is_grass": is_grass,
        "is_indoor_hard": is_ind_h,
        "is_bo5_x_clay": is_bo5 * is_clay,
        "is_bo5_x_grass": is_bo5 * is_grass,
        "L_tb_x_is_wta": L_base * is_wta,
        "L_tb_x_is_bo5": L_base * is_bo5,
    }

    # H2: Surface-specific serve-bot interactions + ace / 1st-serve / height / venue speed
    h_min = _col(df, "b3_hold_min")
    h_prod = _col(df, "b3_hold_prod")
    h_mean = _col(df, "b3_hold_mean_matchup")
    h_adiff = _col(df, "b3_hold_abs_diff_matchup")
    ace_m = _col(df, "b3_ewm_ace_rate_mean")
    s1w_m = _col(df, "b3_ewm_s1_won_mean")
    s2w_m = _col(df, "b3_ewm_s2_won_mean")
    df_m = _col(df, "b3_ewm_df_rate_mean")
    kal_s_m = _col(df, "b3_kal_s_mean")
    kal_r_m = _col(df, "b3_kal_r_mean")
    ht_m = _col(df, "b4_ht_mean_c")
    elev = _col(df, "b4_elevation_km")
    cpi = _col(df, "b4_tourney_cpi")

    h2_dict: dict[str, np.ndarray] = {
        "b3_hold_min": h_min,
        "b3_hold_prod": h_prod,
        "b3_hold_mean_matchup": h_mean,
        "b3_hold_abs_diff_matchup": h_adiff,
        "b3_spw_min": _col(df, "b3_spw_min"),
        "b3_spw_prod": _col(df, "b3_spw_prod"),
        "b3_kal_s_mean": kal_s_m,
        "b3_kal_r_mean": kal_r_m,
        "b3_kal_s_abs_diff": _col(df, "b3_kal_s_abs_diff"),
        "b3_ewm_ace_rate_mean": ace_m,
        "b3_ewm_s1_won_mean": s1w_m,
        "b3_ewm_s2_won_mean": s2w_m,
        "b3_ewm_df_rate_mean": df_m,
        "b4_ht_mean_c": ht_m,
        "b4_elevation_km": elev,
        "b4_tourney_cpi": cpi,
        "b4_prior_cpi_spw": _col(df, "b4_prior_cpi_spw"),
        # Surface-specific serve-bot interactions
        "grass_x_hold_min": is_grass * h_min,
        "indoor_hard_x_hold_min": is_ind_h * h_min,
        "outdoor_hard_x_hold_min": is_out_h * h_min,
        "clay_x_hold_min": is_clay * h_min,
        "grass_x_ace": is_grass * ace_m,
        "indoor_hard_x_ace": is_ind_h * ace_m,
        "clay_x_kal_r": is_clay * kal_r_m,
        "wta_x_hold_min": is_wta * h_min,
        "bo5_x_hold_min": is_bo5 * h_min,
        "w4_sigma_sum": _col(df, "w4_sigma_sum"),
        "w4_sigma_diff": _col(df, "w4_sigma_diff"),
    }

    # H3: Player clutch / tiebreak-rate residuals & fatigue/dispersion context
    h3_dict: dict[str, np.ndarray] = {
        "tb_rate_per_set_mean": _col(df, "tb_rate_per_set_mean"),
        "tb_rate_per_set_min": _col(df, "tb_rate_per_set_min"),
        "tb_rate_per_set_max": _col(df, "tb_rate_per_set_max"),
        "tb_rate_per_set_prod": _col(df, "tb_rate_per_set_prod"),
        "tb_rate_per_set_abs_diff": _col(df, "tb_rate_per_set_abs_diff"),
        "tb_set1_rate_mean": _col(df, "tb_set1_rate_mean"),
        "tb_set1_rate_min": _col(df, "tb_set1_rate_min"),
        "tb_bp_saved_mean": _col(df, "tb_bp_saved_mean"),
        "tb_bp_saved_min": _col(df, "tb_bp_saved_min"),
        "tb_bp_conv_mean": _col(df, "tb_bp_conv_mean"),
        "tb_bp_faced_per_svgm_mean": _col(df, "tb_bp_faced_per_svgm_mean"),
        "tb_decider_rate_mean": _col(df, "tb_decider_rate_mean"),
        "tb_prev_match_tb_sum": _col(df, "tb_prev_match_tb_sum"),
        "tb_s1_gm_share_split_sum": _col(df, "tb_s1_gm_share_split_sum"),
        "tb_fast_start_abs_diff": _col(df, "tb_fast_start_abs_diff"),
        "b1_layoff_60d_sum": _col(df, "b1_layoff_60d_sum"),
        "b2_fatigue_min_3d_sum": _col(df, "b2_fatigue_min_3d_sum"),
        "b2_prior_5set_tb_sum": _col(df, "b2_prior_5set_tb_sum"),
        "b3_kal_unc_sum": _col(df, "b3_kal_unc_sum"),
    }

    chosen: dict[str, np.ndarray] = {}
    if hyp_id in ("tb_h1_markov_cal_asym_hold", "tb_h6_markov_coherent_cal"):
        chosen.update(h1_dict)
    elif hyp_id == "tb_h2_surface_servebot_physics":
        chosen.update(h1_dict)
        chosen.update(h2_dict)
    elif hyp_id == "tb_h3_player_clutch_tb_residuals":
        chosen.update(h1_dict)
        chosen.update(h3_dict)
    elif hyp_id in ("tb_h4_compound_coherent_enet", "compound_best"):
        chosen.update(h1_dict)
        chosen.update(h2_dict)
        chosen.update(h3_dict)
    elif hyp_id == "tb_h5_compact_coherent_enet":
        all_d = {**h1_dict, **h2_dict, **h3_dict}
        compact_tb_keys = [
            "L_tb_w4", "L_tb_asym_minus_w4", "abs_L_match",
            "is_wta", "is_bo5", "is_clay", "is_grass", "is_indoor_hard",
            "b3_hold_min", "b3_hold_prod", "b3_ewm_ace_rate_mean", "b3_ewm_s2_won_mean",
            "b3_kal_r_mean", "b4_ht_mean_c", "b4_tourney_cpi", "b4_elevation_km",
            "tb_rate_per_set_mean", "tb_rate_per_set_max", "tb_set1_rate_mean",
            "tb_bp_faced_per_svgm_mean", "tb_bp_conv_mean", "tb_decider_rate_mean",
            "tb_fast_start_abs_diff", "b1_layoff_60d_sum",
        ]
        for k in compact_tb_keys:
            chosen[k] = all_d[k]
    else:
        return np.zeros((len(df), 0), dtype=np.float64), []

    names = list(chosen.keys())
    return np.column_stack([chosen[k] for k in names]), names


# ---------------------------------------------------------------------------
# Candidate Fit & Predict Entry Points (Called by eval_set1_and_tiebreak.py)
# ---------------------------------------------------------------------------

def fit_candidate(train_df: pd.DataFrame, hypothesis_id: str = "baseline") -> dict[str, Any]:
    """Fit candidate model strictly on `train_df` (2019-2024)."""
    model: dict[str, Any] = {"hypothesis_id": hypothesis_id}
    if hypothesis_id == "baseline":
        return model

    years = train_df["year"].to_numpy(dtype=np.int32)
    y_s1 = train_df["y_set1_win"].to_numpy(dtype=np.float64)
    y_tbm = train_df["y_tb_match"].to_numpy(dtype=np.float64)
    y_tbs1 = train_df["y_tb_set1"].to_numpy(dtype=np.float64)

    off_s1 = _logit(_col(train_df, "p_set1_w4_markov"))
    off_tbm = _logit(_col(train_df, "p_tb_match_w4_markov"))
    off_tbs1 = _logit(_col(train_df, "p_tb_set1_w4_markov"))

    # Target A hypotheses
    if hypothesis_id.startswith("s1_") or hypothesis_id == "compound_best":
        use_enet = hypothesis_id in ("s1_h4_serve_asym_compound_enet", "s1_h5_compact_physics_enet", "compound_best")
        rel_l1 = hypothesis_id == "s1_h5_compact_physics_enet"
        X_s1, names_s1 = build_set1_features(train_df, hypothesis_id)
        mod_s1 = _loyo_select_odd_model(X_s1, y_s1, off_s1, years, use_enet=use_enet, relative_l1=rel_l1)
        mod_s1["feature_names"] = names_s1
        model["set1_model"] = mod_s1
        nnz = int(np.sum(np.abs(mod_s1["w"]) > 1e-7))
        print(
            f"  [Fit {hypothesis_id}] Set-1 LOYO LL={mod_s1['loyo_ll']:.6f} "
            f"(l1={mod_s1['l1']}, l2={mod_s1['l2']}, nnz={nnz}/{len(names_s1)})",
            flush=True,
        )

    # Target B hypotheses
    if hypothesis_id.startswith("tb_") or hypothesis_id == "compound_best":
        use_enet = hypothesis_id in ("tb_h4_compound_coherent_enet", "tb_h5_compact_coherent_enet", "compound_best")
        rel_l1 = hypothesis_id == "tb_h5_compact_coherent_enet"
        X_tbs1, names_tbs1 = build_tb_features(train_df, hypothesis_id, sub_target="tb_set1")
        mod_tbs1 = _loyo_select_even_model(X_tbs1, y_tbs1, off_tbs1, years, use_enet=use_enet, relative_l1=rel_l1)
        mod_tbs1["feature_names"] = names_tbs1
        model["tb_set1_model"] = mod_tbs1

        if hypothesis_id in ("tb_h4_compound_coherent_enet", "tb_h5_compact_coherent_enet", "tb_h6_markov_coherent_cal", "compound_best"):
            # Coherent conditional decomposition:
            # P(TB in match) = 1 - (1 - P(TB in Set 1)) * (1 - P(TB in Sets 2+ | no TB in Set 1))
            no_s1_tb = y_tbs1 < 0.5
            p_m_w4 = _clip_p(_col(train_df, "p_tb_match_w4_markov"))
            p_s1_w4 = _clip_p(_col(train_df, "p_tb_set1_w4_markov"))
            p_rest_w4 = np.clip((p_m_w4 - p_s1_w4) / np.maximum(1.0 - p_s1_w4, 1e-4), 1e-5, 1.0 - 1e-5)
            off_rest = _logit(p_rest_w4)

            X_tbr, names_tbr = build_tb_features(train_df, hypothesis_id, sub_target="tb_match")
            mod_tbr = _loyo_select_even_model(
                X_tbr[no_s1_tb], y_tbm[no_s1_tb], off_rest[no_s1_tb], years[no_s1_tb], use_enet=use_enet, relative_l1=rel_l1
            )
            mod_tbr["feature_names"] = names_tbr
            model["tb_rest_model"] = mod_tbr
            model["tb_coherent_mode"] = True
            nnz1 = int(np.sum(np.abs(mod_tbs1["w"]) > 1e-7))
            nnzr = int(np.sum(np.abs(mod_tbr["w"]) > 1e-7))
            print(
                f"  [Fit {hypothesis_id}] Coherent TB: Set1 LOYO LL={mod_tbs1['loyo_ll']:.6f} (l1={mod_tbs1['l1']}, l2={mod_tbs1['l2']}, nnz={nnz1}/{len(names_tbs1)}), "
                f"Rest|NoS1 LOYO LL={mod_tbr['loyo_ll']:.6f} (l1={mod_tbr['l1']}, l2={mod_tbr['l2']}, nnz={nnzr}/{len(names_tbr)})",
                flush=True,
            )
        else:
            X_tbm, names_tbm = build_tb_features(train_df, hypothesis_id, sub_target="tb_match")
            mod_tbm = _loyo_select_even_model(X_tbm, y_tbm, off_tbm, years, use_enet=use_enet, relative_l1=rel_l1)
            mod_tbm["feature_names"] = names_tbm
            model["tb_match_model"] = mod_tbm
            model["tb_coherent_mode"] = False
            nnz1 = int(np.sum(np.abs(mod_tbs1["w"]) > 1e-7))
            nnzm = int(np.sum(np.abs(mod_tbm["w"]) > 1e-7))
            print(
                f"  [Fit {hypothesis_id}] Direct TB: Match LOYO LL={mod_tbm['loyo_ll']:.6f} (l1={mod_tbm['l1']}, l2={mod_tbm['l2']}, nnz={nnzm}/{len(names_tbm)}), "
                f"Set1 LOYO LL={mod_tbs1['loyo_ll']:.6f} (l1={mod_tbs1['l1']}, l2={mod_tbs1['l2']}, nnz={nnz1}/{len(names_tbs1)})",
                flush=True,
            )

    return model


def predict_candidate(model: dict[str, Any], test_x: pd.DataFrame) -> pd.DataFrame:
    """Predict strictly calibrated `(p_set1, p_tb_match, p_tb_set1)` on `test_x`."""
    hyp_id = str(model["hypothesis_id"])

    p_s1 = _clip_p(_col(test_x, "p_set1_w4_markov"))
    p_tbm = _clip_p(_col(test_x, "p_tb_match_w4_markov"))
    p_tbs1 = _clip_p(_col(test_x, "p_tb_set1_w4_markov"))

    if "set1_model" in model:
        X_s1, _ = build_set1_features(test_x, hyp_id)
        p_s1 = _pred_odd(model["set1_model"], X_s1, _logit(p_s1))

    if "tb_set1_model" in model:
        X_tbs1, _ = build_tb_features(test_x, hyp_id, sub_target="tb_set1")
        p_tbs1 = _pred_even(model["tb_set1_model"], X_tbs1, _logit(p_tbs1))

        if model.get("tb_coherent_mode") and "tb_rest_model" in model:
            p_m_w4 = _clip_p(_col(test_x, "p_tb_match_w4_markov"))
            p_s1_w4 = _clip_p(_col(test_x, "p_tb_set1_w4_markov"))
            p_rest_w4 = np.clip((p_m_w4 - p_s1_w4) / np.maximum(1.0 - p_s1_w4, 1e-4), 1e-5, 1.0 - 1e-5)
            X_tbr, _ = build_tb_features(test_x, hyp_id, sub_target="tb_match")
            p_rest = _pred_even(model["tb_rest_model"], X_tbr, _logit(p_rest_w4))
            p_tbm = _clip_p(1.0 - (1.0 - p_tbs1) * (1.0 - p_rest))
        elif "tb_match_model" in model:
            X_tbm, _ = build_tb_features(test_x, hyp_id, sub_target="tb_match")
            p_tbm_raw = _pred_even(model["tb_match_model"], X_tbm, _logit(p_tbm))
            # Enforce exact physical coherence P(TB in match) >= P(TB in Set 1)
            p_tbm = _clip_p(np.maximum(p_tbm_raw, p_tbs1))

    return pd.DataFrame({
        "match_key": test_x["match_key"].to_numpy(),
        "p_set1": p_s1,
        "p_tb_match": p_tbm,
        "p_tb_set1": p_tbs1,
    })
