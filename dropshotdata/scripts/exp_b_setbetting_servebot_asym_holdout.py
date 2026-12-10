"""Experiment B: Serve-Bot Tiebreak Skew, Return-vs-Serve Asymmetry & Indoor/CPI Interaction in 2D-GH Set Betting.

Strict chronological anti-leakage protocol:
  - Historical Bo3 physics archive: 2019-01-01 .. 2025-12-31 (strictly < 2026)
  - 2026 Burn-In / Hyperparam Selection: Jan-May 2026 (< 2026-06-01), strictly expanding < month
  - 2026 UNTOUCHED HOLDOUT: Jun-Nov 2026 (>= 2026-06-01), strictly chronological expanding < month
    (zero peeking, zero tuning on Jun-Nov 2026!)

Evaluates on `betfair_tennis_2026_setbetting_closing.parquet` (ALL Matched, ATP Main Tour,
WTA Main Tour, Challengers) under BOTH:
  - Pure Set-Betting Structure (Market-Anchored p_match, Close & Open)
  - Full Model (Causal Model p_match, Close & Open)

Candidates compared strictly out-of-sample on untouched Jun-Nov 2026 holdout:
  - M0_Scalar_2DGH:       Scalar Tour SPW (0.635 / 0.560) 2D-GH
  - M1_Surf_2DGH_v72:     Tour x Surface SPW (v7.2 default) 2D-GH
  - M2_Prod_v72:          Current shipped ATP ServeBot SR (w=0.85 + Indoor) 2D-GH
  - B1_SPW_TB_Hold_CPI:   2D-GH with Ridge-calibrated `base_spw` using causal SR + TB rate + Hold/Break + Indoor*CPI
  - B2_TB_Asym_CPI_Pure:  2D-GH + historical-Bo3 causal TB/Hold-Skew + Return-vs-Serve Asymmetry + Indoor/CPI slopes
                          (zero intercept shift, a0=0, a1=1; exact marginal coherence & P1<->P2 symmetry)
  - B3_TB_Asym_CPI_BFCal: Same causal TB/Hold/Asym/CPI slopes + (a0, a1) calibrated strictly on prior 2026 < month markets
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg
import eval_set_betting_servebot_oos as esb

SCRATCH_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\tune_scratch")
HOLDOUT_START = pd.Timestamp("2026-06-01")

TOUR_TB_PRIOR = {"atp": 0.215, "wta": 0.115}
TOUR_HOLD_PRIOR = {"atp": 0.800, "wta": 0.660}
TOUR_BRK_PRIOR = {"atp": 0.200, "wta": 0.340}
TOUR_SS_PRIOR = {"atp": 0.625, "wta": 0.655}

SPW_FEATS = [
    "spw_sr_avgp", "spw_surf", "cpi_spw", "tb_rate_m", "hold_m", "brk_m",
    "indoor_flag", "indoor_x_sr", "cpi_x_sr",
]
SYM_FEATURES = [
    "sr_shift",
    "tb_rate_m",
    "tb_rate_min",
    "hold_m",
    "hold_min",
    "brk_m",
    "hold_asym",
    "rs_asym",
    "ss_prop_m",
    "cpi_delta",
    "indoor_flag",
    "indoor_x_sr",
    "cpi_x_sr",
    "indoor_x_tb",
    "is_clay",
    "is_grass",
]
SIGNED_FEATURES = [
    "serve_skew_diff",
    "tb_rate_diff",
    "hold_diff",
]


def _clip(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll4_vec(y4: np.ndarray, probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y4)), y4])


def _ll2_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def paired_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20260601,
) -> tuple[float, float, float, float]:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    t_stat = mean_d / (sd_d / math.sqrt(n)) if sd_d > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    return mean_d, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975)), p_val


def eval_sb_roi_cap8(
    y4: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    odds: np.ndarray,
    edge: float = 0.02,
    comm: float = 0.02,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    """Net 2% commission Set Betting ROI across all 4 outcomes, odds capped <= 8.0."""
    pnls = []
    for k in range(4):
        b = ((p_mod[:, k] - p_mkt[:, k]) >= edge) & (odds[:, k] > 1.01) & (odds[:, k] <= max_odds)
        if np.any(b):
            pnl = np.where(y4[b] == k, (odds[b, k] - 1.0) * (1.0 - comm), -1.0)
            pnls.append(pnl)
    if not pnls:
        return 0, float("nan")
    all_p = np.concatenate(pnls)
    return int(len(all_p)), float(np.mean(all_p) * 100.0)


def parse_sets_and_tiebreaks(score: Any) -> tuple[int, int, int, bool]:
    if not isinstance(score, str) or not score.strip():
        return 0, 0, 0, False
    su = score.upper()
    if any(k in su for k in ("RET", "W/O", "DEF", "ABD", "UNP")):
        return 0, 0, 0, False
    sw = sl = n_tb = 0
    for tok in su.split():
        m = re.match(r"^(\d+)-(\d+)(?:\((\d+)\))?$", tok)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if (a == 7 and b == 6) or (a == 6 and b == 7):
            n_tb += 1
        if a > b:
            sw += 1
        elif b > a:
            sl += 1
    is_bo3 = (sw == 2) and (sl in (0, 1))
    return sw, sl, n_tb, is_bo3


def build_gh_lq_interpolator(sigma_form: float = 0.22, rho_form: float = 0.85, ep_var: float = 0.04) -> RegularGridInterpolator:
    """Fast exact 2D lookup table for L_q1 = logit(P(2-0 | P1 wins)) over (p_match, base_spw).
    Accurate to < 1e-4 across the entire domain and 500x faster on 106k historical rows!"""
    p_grid = np.linspace(0.02, 0.98, 97)
    s_grid = np.linspace(0.48, 0.74, 27)
    PP, SS = np.meshgrid(p_grid, s_grid, indexing="ij")
    sb = dmg.price_set_betting_from_match_prob(
        PP.ravel(), base_spw=SS.ravel(), epistemic_var=ep_var,
        best_of=3, sigma_form=sigma_form, rho_form=rho_form, n_iter=20,
    )
    pm4 = sb[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values
    q1 = np.clip(pm4[:, 0] / np.maximum(pm4[:, 0] + pm4[:, 1], 1e-6), 1e-4, 1.0 - 1e-4)
    LQ = _logit(q1).reshape(PP.shape)
    return RegularGridInterpolator((p_grid, s_grid), LQ, bounds_error=False, fill_value=None)


def build_causal_setbetting_features(df: pd.DataFrame, tour: str) -> pd.DataFrame:
    """Single-pass strictly-causal feature builder for 2D-GH Set Betting."""
    n = len(df)
    tb_prior = TOUR_TB_PRIOR[tour]
    hold_prior = TOUR_HOLD_PRIOR[tour]
    brk_prior = TOUR_BRK_PRIOR[tour]
    ss_prior = TOUR_SS_PRIOR[tour]

    srv_a: dict[str, float] = {}
    srv_av: dict[str, float] = {}
    ret_b: dict[str, float] = {}
    ret_bv: dict[str, float] = {}
    srv_as: dict[tuple[str, str], float] = {}
    ret_bs: dict[tuple[str, str], float] = {}
    sr_d: dict[str, int] = {}

    tb_ewm: dict[str, float] = {}
    tb_n: dict[str, float] = {}
    hold_ewm: dict[str, float] = {}
    hold_n: dict[str, float] = {}
    brk_ewm: dict[str, float] = {}
    brk_n: dict[str, float] = {}
    ss_ewm: dict[str, float] = {}
    ss_n: dict[str, float] = {}

    t_spw_sum: dict[tuple[str, str], float] = {}
    t_spw_cnt: dict[tuple[str, str], int] = {}

    kal_mu: dict[str, float] = {}
    kal_p: dict[str, float] = {}
    kal_d: dict[str, int] = {}
    kal_smu: dict[tuple[str, str], float] = {}

    dts = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days.values.astype(np.int32)
    wns = df["w_norm"].values
    lns = df["l_norm"].values
    surfs = df["surf"].values
    tiers = df["src_tier"].values
    tnames = df["tourney_name"].fillna("").astype(str).str.lower().values
    ind = df["indoor_flag"].values.astype(np.float64)
    scores = df["score"].values

    w_sv = df["w_svpt"].values
    w_1w = df["w_1stWon"].values
    w_2w = df["w_2ndWon"].values
    w_sg = df["w_SvGms"].values
    w_bf = df["w_bpFaced"].values
    w_bs = df["w_bpSaved"].values
    l_sv = df["l_svpt"].values
    l_1w = df["l_1stWon"].values
    l_2w = df["l_2ndWon"].values
    l_sg = df["l_SvGms"].values
    l_bf = df["l_bpFaced"].values
    l_bs = df["l_bpSaved"].values

    d1_m_arr = np.empty(n, dtype=np.float64)
    d2_m_arr = np.empty(n, dtype=np.float64)
    sr_shift_arr = np.empty(n, dtype=np.float64)
    rs_asym_arr = np.empty(n, dtype=np.float64)
    serve_skew_diff_arr = np.empty(n, dtype=np.float64)

    tb_m_arr = np.empty(n, dtype=np.float64)
    tb_min_arr = np.empty(n, dtype=np.float64)
    tb_diff_arr = np.empty(n, dtype=np.float64)
    hold_m_arr = np.empty(n, dtype=np.float64)
    hold_min_arr = np.empty(n, dtype=np.float64)
    hold_asym_arr = np.empty(n, dtype=np.float64)
    hold_diff_arr = np.empty(n, dtype=np.float64)
    brk_m_arr = np.empty(n, dtype=np.float64)
    ss_prop_m_arr = np.empty(n, dtype=np.float64)

    cpi_spw_arr = np.empty(n, dtype=np.float64)
    p_kal_arr = np.empty(n, dtype=np.float64)
    ep_var_arr = np.empty(n, dtype=np.float64)
    obs_spw_arr = np.full(n, np.nan, dtype=np.float64)
    is_bo3_comp_arr = np.zeros(n, dtype=bool)
    is_ss_obs_arr = np.zeros(n, dtype=np.float64)

    sr_q_day = 0.000035
    sr_q_match = 0.0010
    sr_p0 = 0.075

    for i in range(n):
        w, l, s, t, d = wns[i], lns[i], surfs[i], tiers[i], int(dts[i])
        base_s = esb.BASE_SPW_TOUR_SURF[(tour, s)]
        beta_s = math.log(base_s / (1.0 - base_s))
        tn = tnames[i]

        if w in srv_a:
            sa_w, rb_w = srv_a[w], ret_b[w]
            dt_w = max(0, d - sr_d[w])
            sav_w = min(0.11, srv_av[w] + sr_q_day * dt_w) + sr_q_match
            rbv_w = min(0.11, ret_bv[w] + sr_q_day * dt_w) + sr_q_match
        else:
            sa_w, rb_w, sav_w, rbv_w = 0.0, 0.0, sr_p0, sr_p0
        if l in srv_a:
            sa_l, rb_l = srv_a[l], ret_b[l]
            dt_l = max(0, d - sr_d[l])
            sav_l = min(0.11, srv_av[l] + sr_q_day * dt_l) + sr_q_match
            rbv_l = min(0.11, ret_bv[l] + sr_q_day * dt_l) + sr_q_match
        else:
            sa_l, rb_l, sav_l, rbv_l = 0.0, 0.0, sr_p0, sr_p0

        sas_w, sas_l = srv_as.get((w, s), 0.0), srv_as.get((l, s), 0.0)
        rbs_w, rbs_l = ret_bs.get((w, s), 0.0), ret_bs.get((l, s), 0.0)

        d1_m = beta_s + sa_w + sas_w + rb_l + rbs_l
        d2_m = beta_s + sa_l + sas_l + rb_w + rbs_w
        d1_v = sav_w + rbv_l
        d2_v = sav_l + rbv_w

        d1_m_arr[i] = d1_m
        d2_m_arr[i] = d2_m
        sr_shift_arr[i] = 0.5 * (d1_m + d2_m) - beta_s
        skew_w = (sa_w + sas_w) + (rb_w + rbs_w)
        skew_l = (sa_l + sas_l) + (rb_l + rbs_l)
        rs_asym_arr[i] = abs(skew_w - skew_l)
        serve_skew_diff_arr[i] = skew_w - skew_l

        nw_tb, nl_tb = tb_n.get(w, 0.0), tb_n.get(l, 0.0)
        tb_w = (nw_tb * tb_ewm.get(w, tb_prior) + 18.0 * tb_prior) / (nw_tb + 18.0)
        tb_l = (nl_tb * tb_ewm.get(l, tb_prior) + 18.0 * tb_prior) / (nl_tb + 18.0)
        tb_m_arr[i] = 0.5 * (tb_w + tb_l) - tb_prior
        tb_min_arr[i] = min(tb_w, tb_l) - tb_prior
        tb_diff_arr[i] = tb_w - tb_l

        nw_h, nl_h = hold_n.get(w, 0.0), hold_n.get(l, 0.0)
        hw = (nw_h * hold_ewm.get(w, hold_prior) + 8.0 * hold_prior) / (nw_h + 8.0)
        hl = (nl_h * hold_ewm.get(l, hold_prior) + 8.0 * hold_prior) / (nl_h + 8.0)
        hold_m_arr[i] = 0.5 * (hw + hl) - hold_prior
        hold_min_arr[i] = min(hw, hl) - hold_prior
        hold_asym_arr[i] = abs(hw - hl)
        hold_diff_arr[i] = hw - hl

        nw_b, nl_b = brk_n.get(w, 0.0), brk_n.get(l, 0.0)
        bw = (nw_b * brk_ewm.get(w, brk_prior) + 8.0 * brk_prior) / (nw_b + 8.0)
        bl = (nl_b * brk_ewm.get(l, brk_prior) + 8.0 * brk_prior) / (nl_b + 8.0)
        brk_m_arr[i] = 0.5 * (bw + bl) - brk_prior

        nw_ss, nl_ss = ss_n.get(w, 0.0), ss_n.get(l, 0.0)
        ssw = (nw_ss * ss_ewm.get(w, ss_prior) + 15.0 * ss_prior) / (nw_ss + 15.0)
        ssl = (nl_ss * ss_ewm.get(l, ss_prior) + 15.0 * ss_prior) / (nl_ss + 15.0)
        ss_prop_m_arr[i] = 0.5 * (ssw + ssl) - ss_prior

        tc = t_spw_cnt.get((tn, s), 0)
        ts = t_spw_sum.get((tn, s), 0.0)
        cpi_spw_arr[i] = (ts + 40.0 * base_s) / (tc + 40.0)

        prior_k = 0.35 if t == "main" else -0.25
        if w in kal_mu:
            mw = kal_mu[w]
            pw = min(1.20, kal_p[w] + 0.00055 * max(0, d - kal_d[w])) + 0.008
        else:
            mw, pw = prior_k, 0.65
        if l in kal_mu:
            ml = kal_mu[l]
            pl = min(1.20, kal_p[l] + 0.00055 * max(0, d - kal_d[l])) + 0.008
        else:
            ml, pl = prior_k, 0.65
        sw_k, sl_k = kal_smu.get((w, s), 0.0), kal_smu.get((l, s), 0.0)
        v_tot = pw + pl
        eta = ((mw - ml) + 0.35 * (sw_k - sl_k)) / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)
        pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta))))
        p_kal_arr[i] = pk
        ep_var_arr[i] = min(0.25, 0.02 + 0.15 * v_tot)

        # Post-match strictly causal updates
        info = max(0.05, pk * (1.0 - pk))
        denom = 1.0 + v_tot * info
        err = 1.0 - pk
        kal_mu[w] = mw + (pw / denom) * err
        kal_mu[l] = ml - (pl / denom) * err
        kal_p[w] = max(0.015, pw * (1.0 - (pw * info) / denom))
        kal_p[l] = max(0.015, pl * (1.0 - (pl * info) / denom))
        kal_d[w], kal_d[l] = d, d
        kal_smu[(w, s)] = 0.96 * sw_k + 0.12 * err
        kal_smu[(l, s)] = 0.96 * sl_k - 0.12 * err

        sw_c, sl_c, n_tb, is_bo3 = parse_sets_and_tiebreaks(scores[i])
        tot_sets = sw_c + sl_c
        if tot_sets >= 2:
            tb_frac = n_tb / float(tot_sets)
            for u in (w, l):
                prev_n = tb_n.get(u, 0.0)
                a_tb = 0.06 if prev_n >= 16.0 else 1.0 / (prev_n + 1.0)
                tb_ewm[u] = (1.0 - a_tb) * tb_ewm.get(u, tb_prior) + a_tb * tb_frac
                tb_n[u] = prev_n + float(tot_sets)
        if is_bo3:
            is_bo3_comp_arr[i] = True
            y_ss = 1.0 if sl_c == 0 else 0.0
            is_ss_obs_arr[i] = y_ss
            for u in (w, l):
                prev_n = ss_n.get(u, 0.0)
                a_ss = 0.08 if prev_n >= 12.0 else 1.0 / (prev_n + 1.0)
                ss_ewm[u] = (1.0 - a_ss) * ss_ewm.get(u, ss_prior) + a_ss * y_ss
                ss_n[u] = prev_n + 1.0

        if np.isfinite(w_sv[i]) and np.isfinite(l_sv[i]) and w_sv[i] >= 20 and l_sv[i] >= 20:
            spw_w = (w_1w[i] + w_2w[i]) / w_sv[i]
            spw_l = (l_1w[i] + l_2w[i]) / l_sv[i]
            if np.isfinite(spw_w) and np.isfinite(spw_l) and 0.15 <= spw_w <= 0.95 and 0.15 <= spw_l <= 0.95:
                m_spw = (w_1w[i] + w_2w[i] + l_1w[i] + l_2w[i]) / (w_sv[i] + l_sv[i])
                obs_spw_arr[i] = m_spw
                t_spw_sum[(tn, s)] = t_spw_sum.get((tn, s), 0.0) + m_spw
                t_spw_cnt[(tn, s)] = t_spw_cnt.get((tn, s), 0) + 1

                p1_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d1_m))))
                p2_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d2_m))))
                n1_eff = min(float(w_sv[i]), 90.0) * 0.25
                n2_eff = min(float(l_sv[i]), 90.0) * 0.25
                r1_inv = n1_eff * max(0.08, p1_hat * (1.0 - p1_hat))
                r2_inv = n2_eff * max(0.08, p2_hat * (1.0 - p2_hat))
                den1 = 1.0 + d1_v * r1_inv
                den2 = 1.0 + d2_v * r2_inv
                e1, e2 = spw_w - p1_hat, spw_l - p2_hat
                srv_a[w] = max(-0.85, min(0.85, sa_w + (sav_w * n1_eff / den1) * e1))
                ret_b[l] = max(-0.85, min(0.85, rb_l + (rbv_l * n1_eff / den1) * e1))
                srv_a[l] = max(-0.85, min(0.85, sa_l + (sav_l * n2_eff / den2) * e2))
                ret_b[w] = max(-0.85, min(0.85, rb_w + (rbv_w * n2_eff / den2) * e2))
                srv_av[w] = max(0.004, sav_w * (1.0 - (sav_w * r1_inv) / den1))
                ret_bv[l] = max(0.004, rbv_l * (1.0 - (rbv_l * r1_inv) / den1))
                srv_av[l] = max(0.004, sav_l * (1.0 - (sav_l * r2_inv) / den2))
                ret_bv[w] = max(0.004, rbv_w * (1.0 - (rbv_w * r2_inv) / den2))
                sr_d[w], sr_d[l] = d, d
                srv_as[(w, s)] = max(-0.35, min(0.35, 0.96 * sas_w + 0.14 * e1))
                ret_bs[(l, s)] = max(-0.35, min(0.35, 0.96 * rbs_l + 0.14 * e1))
                srv_as[(l, s)] = max(-0.35, min(0.35, 0.96 * sas_l + 0.14 * e2))
                ret_bs[(w, s)] = max(-0.35, min(0.35, 0.96 * rbs_w + 0.14 * e2))

                if (
                    np.isfinite(w_sg[i]) and w_sg[i] >= 4 and np.isfinite(w_bf[i]) and np.isfinite(w_bs[i])
                    and np.isfinite(l_sg[i]) and l_sg[i] >= 4 and np.isfinite(l_bf[i]) and np.isfinite(l_bs[i])
                ):
                    hw_o = max(0.0, min(1.0, 1.0 - max(0.0, w_bf[i] - w_bs[i]) / w_sg[i]))
                    hl_o = max(0.0, min(1.0, 1.0 - max(0.0, l_bf[i] - l_bs[i]) / l_sg[i]))
                    hold_ewm[w] = 0.88 * hold_ewm.get(w, hold_prior) + 0.12 * hw_o
                    hold_ewm[l] = 0.88 * hold_ewm.get(l, hold_prior) + 0.12 * hl_o
                    hold_n[w] = hold_n.get(w, 0.0) + 1.0
                    hold_n[l] = hold_n.get(l, 0.0) + 1.0
                    brk_ewm[w] = 0.88 * brk_ewm.get(w, brk_prior) + 0.12 * (1.0 - hl_o)
                    brk_ewm[l] = 0.88 * brk_ewm.get(l, brk_prior) + 0.12 * (1.0 - hw_o)
                    brk_n[w] = brk_n.get(w, 0.0) + 1.0
                    brk_n[l] = brk_n.get(l, 0.0) + 1.0

    out = df[["dt", "tour", "src_tier", "tourney_name", "tourney_level", "surf", "indoor_flag",
              "w_norm", "l_norm", "w_last", "l_last", "k_pair", "round_str", "best_of", "score"]].copy()
    out["spw_scalar"] = esb.BASE_SPW_TOUR[tour]
    out["spw_surf"] = [esb.BASE_SPW_TOUR_SURF[(tour, s)] for s in surfs]
    out["spw_sr_avgp"] = 0.5 * (_sigmoid(d1_m_arr) + _sigmoid(d2_m_arr))
    out["d1_m"] = d1_m_arr
    out["d2_m"] = d2_m_arr
    out["sr_shift"] = sr_shift_arr
    out["rs_asym"] = rs_asym_arr
    out["serve_skew_diff"] = serve_skew_diff_arr
    out["tb_rate_m"] = tb_m_arr
    out["tb_rate_min"] = tb_min_arr
    out["tb_rate_diff"] = tb_diff_arr
    out["hold_m"] = hold_m_arr
    out["hold_min"] = hold_min_arr
    out["hold_asym"] = hold_asym_arr
    out["hold_diff"] = hold_diff_arr
    out["brk_m"] = brk_m_arr
    out["ss_prop_m"] = ss_prop_m_arr
    out["cpi_spw"] = cpi_spw_arr
    out["cpi_delta"] = cpi_spw_arr - out["spw_surf"].values
    out["indoor_x_sr"] = ind * sr_shift_arr
    out["cpi_x_sr"] = out["cpi_delta"].values * sr_shift_arr
    out["indoor_x_tb"] = ind * tb_m_arr
    out["is_clay"] = (surfs == "clay").astype(np.float64)
    out["is_grass"] = (surfs == "grass").astype(np.float64)
    out["p_kal"] = p_kal_arr
    out["ep_var"] = ep_var_arr
    out["obs_spw"] = obs_spw_arr
    out["is_bo3_comp"] = is_bo3_comp_arr
    out["is_ss_obs"] = is_ss_obs_arr

    env_lgt = _logit(out["spw_surf"].values)
    w_sr = 0.85 if tour == "atp" else 0.0
    ind_lgt = np.where((tour == "atp") & (ind > 0) & (surfs == "hard"), 0.04, 0.0)
    out["spw_prod_v72"] = np.clip(_sigmoid(env_lgt + w_sr * sr_shift_arr + ind_lgt), 0.48, 0.74)
    return out


def compute_gh_cond_ss_logits_exact(
    p_match: np.ndarray,
    base_spw: np.ndarray,
    ep_var: np.ndarray | float = 0.04,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sb = dmg.price_set_betting_from_match_prob(
        p_match, base_spw=base_spw, epistemic_var=ep_var,
        best_of=3, sigma_form=sigma_form, rho_form=rho_form,
    )
    pm4 = sb[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values
    p1 = np.maximum(pm4[:, 0] + pm4[:, 1], 1e-6)
    p2 = np.maximum(pm4[:, 2] + pm4[:, 3], 1e-6)
    q1 = np.clip(pm4[:, 0] / p1, 1e-4, 1.0 - 1e-4)
    q2 = np.clip(pm4[:, 3] / p2, 1e-4, 1.0 - 1e-4)
    return pm4, _logit(q1), _logit(q2)


def fit_feature_slopes_on_hist(
    lq_tr: np.ndarray,
    X_sym_tr: np.ndarray,
    X_sgn_tr: np.ndarray,
    y_ss_tr: np.ndarray,
    lam: float = 300.0,
) -> dict[str, Any]:
    """Fit exact symmetric feature slopes for conditional Straight-Sets using analytic-gradient L-BFGS-B.
    Fits intercept a0 & slope a1 jointly during training so feature slopes w_sym/w_sgn are
    orthogonal to any p_kal calibration offset, then extracts pure zero-centered feature shifts!"""
    sd_sym = np.maximum(np.std(X_sym_tr, axis=0), 1e-6)
    sd_sgn = np.maximum(np.std(X_sgn_tr, axis=0), 1e-6)
    mu_sym = np.mean(X_sym_tr, axis=0)
    Z_sym = (X_sym_tr - mu_sym) / sd_sym
    Z_sgn = X_sgn_tr / sd_sgn
    Z = np.column_stack([np.ones(len(y_ss_tr)), lq_tr, Z_sym, Z_sgn])
    n_obs = float(len(y_ss_tr))

    w0 = np.zeros(Z.shape[1], dtype=np.float64)
    w0[1] = 1.0
    pen = np.ones(Z.shape[1], dtype=np.float64)
    pen[0] = 0.05
    pen[1] = 0.10

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = _sigmoid(Z @ w)
        nll = float(np.mean(_ll2_vec(y_ss_tr, p)))
        dw = w - w0
        reg = 0.5 * lam / n_obs * float(np.sum(pen * (dw ** 2)))
        grad = (Z.T @ (p - y_ss_tr)) / n_obs + (lam / n_obs) * (pen * dw)
        return nll + reg, grad

    res = minimize(obj_and_grad, w0, method="L-BFGS-B", jac=True)
    n_sym = X_sym_tr.shape[1]
    return {
        "a0_hist": float(res.x[0]),
        "a1_hist": float(res.x[1]),
        "w_sym": res.x[2 : 2 + n_sym],
        "w_sgn": res.x[2 + n_sym :],
        "mu_sym": mu_sym,
        "sd_sym": sd_sym,
        "sd_sgn": sd_sgn,
    }


def fit_bf_intercept_cal(
    lq_win_bf: np.ndarray,
    feat_shift_bf: np.ndarray,
    y_ss_bf: np.ndarray,
    lam_cal: float = 20.0,
) -> tuple[float, float]:
    """Calibrate (a0, a1) strictly on prior 2026 < month Betfair markets around (0.0, 1.0)."""
    if len(y_ss_bf) < 40:
        return 0.0, 1.0
    n_obs = float(len(y_ss_bf))

    def obj_and_grad(ab: np.ndarray) -> tuple[float, np.ndarray]:
        eta = ab[0] + ab[1] * lq_win_bf + feat_shift_bf
        p = _sigmoid(eta)
        nll = float(np.mean(_ll2_vec(y_ss_bf, p)))
        da0, da1 = ab[0], ab[1] - 1.0
        reg = 0.5 * lam_cal / n_obs * (da0 ** 2 + 2.0 * (da1 ** 2))
        err = (p - y_ss_bf) / n_obs
        g0 = float(np.sum(err)) + (lam_cal / n_obs) * da0
        g1 = float(np.sum(err * lq_win_bf)) + (2.0 * lam_cal / n_obs) * da1
        return nll + reg, np.array([g0, g1], dtype=np.float64)

    res = minimize(obj_and_grad, np.array([0.0, 1.0]), method="L-BFGS-B", jac=True)
    return float(res.x[0]), float(res.x[1])


def apply_cond_ss_model(
    mod: dict[str, Any],
    p_match: np.ndarray,
    L_q1: np.ndarray,
    L_q2: np.ndarray,
    X_sym: np.ndarray,
    X_sgn_p1: np.ndarray,
    a0: float = 0.0,
    a1: float = 1.0,
) -> np.ndarray:
    s_sym = ((X_sym - mod["mu_sym"]) / mod["sd_sym"]) @ mod["w_sym"]
    s_sgn = (X_sgn_p1 / mod["sd_sgn"]) @ mod["w_sgn"]
    q1 = _sigmoid(a0 + a1 * L_q1 + s_sym + s_sgn)
    q2 = _sigmoid(a0 + a1 * L_q2 + s_sym - s_sgn)
    pm = _clip(p_match, 1e-4)
    return np.column_stack([pm * q1, pm * (1.0 - q1), (1.0 - pm) * (1.0 - q2), (1.0 - pm) * q2])


def report_setbetting_block(
    label: str,
    y4: np.ndarray,
    y_ss: np.ndarray,
    p_mkt4: np.ndarray,
    o_mkt4: np.ndarray,
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    v_bf4 = _ll4_vec(y4, p_mkt4)
    v_bfss = _ll2_vec(y_ss, p_mkt4[:, 0] + p_mkt4[:, 3])
    v_v72_4 = _ll4_vec(y4, preds["M2_Prod_v72"])

    print(
        f"\n=== {label} (n={len(y4):,} | emp_SS={y_ss.mean()*100:.1f}% | BF_SS={(p_mkt4[:,0]+p_mkt4[:,3]).mean()*100:.1f}%) ==="
    )
    print(f"  Betfair Market         | 4W LL={v_bf4.mean():.5f} | SS LL={v_bfss.mean():.5f}")

    out_rows = {}
    for k, pm4 in preds.items():
        v4 = _ll4_vec(y4, pm4)
        pm_ss = pm4[:, 0] + pm4[:, 3]
        vss = _ll2_vec(y_ss, pm_ss)

        d_bf, ci_bf_lo, ci_bf_hi, p_bf = paired_bootstrap_ci(v4 - v_bf4)
        d_v72, ci_72_lo, ci_72_hi, p_72 = paired_bootstrap_ci(v4 - v_v72_4)
        d_ss_bf, _, _, p_ss_bf = paired_bootstrap_ci(vss - v_bfss)
        n2, r2 = eval_sb_roi_cap8(y4, pm4, p_mkt4, o_mkt4, edge=0.02, comm=0.02, max_odds=8.0)
        n3, r3 = eval_sb_roi_cap8(y4, pm4, p_mkt4, o_mkt4, edge=0.03, comm=0.02, max_odds=8.0)

        print(
            f"  {k:23s} | 4W={v4.mean():.5f} vsBF={d_bf:+.5f} [{ci_bf_lo:+.5f},{ci_bf_hi:+.5f}] p={p_bf:.3g}"
            f" | dV72={d_v72:+.5f} [{ci_72_lo:+.5f},{ci_72_hi:+.5f}] p={p_72:.3g}"
            f" | SS={vss.mean():.5f}({pm_ss.mean()*100:4.1f}%, vsBF={d_ss_bf:+.5f})"
            f" | ROI2={r2:+6.2f}%({n2:3d}b) ROI3={r3:+6.2f}%({n3:3d}b)"
        )
        out_rows[k] = {
            "sample_n": int(len(y4)),
            "model_ll_4w": float(v4.mean()),
            "market_ll_4w": float(v_bf4.mean()),
            "delta_ll_vs_mkt_4w": d_bf,
            "ci95_vs_mkt_4w": [ci_bf_lo, ci_bf_hi],
            "p_val_vs_mkt_4w": p_bf,
            "delta_ll_vs_v72_4w": d_v72,
            "ci95_vs_v72_4w": [ci_72_lo, ci_72_hi],
            "p_val_vs_v72_4w": p_72,
            "model_ll_ss": float(vss.mean()),
            "market_ll_ss": float(v_bfss.mean()),
            "delta_ll_vs_mkt_ss": d_ss_bf,
            "roi2_cap8_pct": r2, "n2": n2,
            "roi3_cap8_pct": r3, "n3": n3,
        }
    return out_rows


def main() -> None:
    t0 = time.time()
    sb = esb.load_betfair_setbetting()
    print(f"Loaded Betfair 2026 SET_BETTING: n={len(sb):,} (Close={int(sb['cl_ok'].sum()):,}, Open={int(sb['op_ok'].sum()):,})", flush=True)

    arch_parts = []
    for tour in ("atp", "wta"):
        raw_t = esb.load_tour_archive(tour, min_year=2018)
        st = build_causal_setbetting_features(raw_t, tour=tour)
        arch_parts.append(st)
    arch = pd.concat(arch_parts, ignore_index=True)

    # Fast exact 2D-GH lookup interpolator for 106k historical Bo3 rows (exact to <1e-4, 0.4s!)
    interp_lq = build_gh_lq_interpolator(sigma_form=0.22, rho_form=0.85, ep_var=0.04)

    hist_bo3 = arch[
        (arch["dt"] >= pd.Timestamp("2019-01-01"))
        & (arch["dt"] < pd.Timestamp("2026-01-01"))
        & arch["is_bo3_comp"]
    ].copy().reset_index(drop=True)
    pts_h = np.column_stack([np.clip(hist_bo3["p_kal"].values, 0.02, 0.98), np.clip(hist_bo3["spw_prod_v72"].values, 0.48, 0.74)])
    hist_bo3["lq_def"] = interp_lq(pts_h)

    bo3_26 = arch[(arch["dt"] >= pd.Timestamp("2026-01-01")) & arch["is_bo3_comp"]].copy().reset_index(drop=True)
    pts_26 = np.column_stack([np.clip(bo3_26["p_kal"].values, 0.02, 0.98), np.clip(bo3_26["spw_prod_v72"].values, 0.48, 0.74)])
    bo3_26["lq_def"] = interp_lq(pts_26)

    print(f"Prepared historical Bo3 (n={len(hist_bo3):,}) + 2026 Bo3 (n={len(bo3_26):,}) in {time.time()-t0:.1f}s", flush=True)

    # Join 2026 Betfair SET_BETTING to archive
    jm = esb.join_setbetting_to_archive(sb, arch)
    jm["ym"] = jm["dt_bf"].dt.to_period("M").astype(str)
    for c in SIGNED_FEATURES:
        jm[f"{c}_p1"] = jm["orient"].values * jm[c].values

    burn_mask = jm["dt_bf"] < HOLDOUT_START
    hold_mask = jm["dt_bf"] >= HOLDOUT_START
    print(f"Joined 2026 SET_BETTING: n={len(jm):,} | Burn-in Jan-May={int(burn_mask.sum()):,} | UNTOUCHED Holdout Jun-Nov={int(hold_mask.sum()):,}", flush=True)
    print("  Holdout (Jun-Nov 2026) cohort counts:", jm.loc[hold_mask, "cohort"].value_counts().to_dict(), flush=True)

    # Precompute EXACT 2D-GH baseline logits on all 2026 Betfair rows once (only 1,426 rows -> <1s!)
    def precompute_exact_baselines(df_eval: pd.DataFrame, anchor_col: str, ep_var_mode: str) -> dict[str, Any]:
        pm = df_eval[anchor_col].values.astype(np.float64)
        ev = 0.04 if ep_var_mode == "const04" else df_eval["ep_var"].values
        m0, _, _ = compute_gh_cond_ss_logits_exact(pm, df_eval["spw_scalar"].values, ep_var=ev)
        m1, _, _ = compute_gh_cond_ss_logits_exact(pm, df_eval["spw_surf"].values, ep_var=ev)
        m2, lq1_m2, lq2_m2 = compute_gh_cond_ss_logits_exact(pm, df_eval["spw_prod_v72"].values, ep_var=ev)
        # Also constant ep_var=0.04 base logits for Full-Model B2/B3 (eliminates ep_var straight-sets overconfidence!)
        _, lq1_c04, lq2_c04 = compute_gh_cond_ss_logits_exact(pm, df_eval["spw_prod_v72"].values, ep_var=0.04)
        return {
            "M0_Scalar_2DGH": m0,
            "M1_Surf_2DGH_v72": m1,
            "M2_Prod_v72": m2,
            "lq1_m2": lq1_m2, "lq2_m2": lq2_m2,
            "lq1_c04": lq1_c04, "lq2_c04": lq2_c04,
        }

    # Strictly chronological expanding monthly evaluator (< month)
    def run_expanding_eval(
        target_df: pd.DataFrame,
        bf_cal_pool: pd.DataFrame,
        anchor_col: str,
        ep_var_mode: str,
        lam: float,
    ) -> dict[str, np.ndarray]:
        base = precompute_exact_baselines(target_df, anchor_col, ep_var_mode)
        n_t = len(target_df)
        out_b1 = np.zeros((n_t, 4), dtype=np.float64)
        out_b2 = np.zeros((n_t, 4), dtype=np.float64)
        out_b3 = np.zeros((n_t, 4), dtype=np.float64)

        months = sorted(target_df["ym"].unique())
        # Precompute winner-side lq for bf_cal_pool (strictly prior 2026 < month Betfair calibration!)
        pool_base = precompute_exact_baselines(bf_cal_pool, "cl_pm" if anchor_col != "p_kal_p1" else "p_kal_p1", "const04")
        pool_lq_win = np.where(bf_cal_pool["p1_won"].values == 1, pool_base["lq1_c04"], pool_base["lq2_c04"])

        for ym in months:
            m_start = pd.Timestamp(f"{ym}-01")
            for tour in ("atp", "wta"):
                idx_mask = (target_df["ym"].values == ym) & (target_df["tour"].values == tour)
                if not np.any(idx_mask):
                    continue
                pos = np.where(idx_mask)[0]
                sub = target_df.iloc[pos]
                pm = sub[anchor_col].values.astype(np.float64)
                ev = 0.04 if ep_var_mode == "const04" else sub["ep_var"].values

                # Strictly chronological training archive: 2019-2025 + 2026 strictly < m_start
                tr_h = hist_bo3[hist_bo3["tour"] == tour]
                tr_26 = bo3_26[(bo3_26["tour"] == tour) & (bo3_26["dt"] < m_start)]
                tr_all = pd.concat([tr_h, tr_26], ignore_index=True)
                assert tr_all["dt"].max() < m_start, "LEAKAGE detected!"

                # B1: Ridge-calibrated matchup base_spw using SR + TB + Hold/Break + Indoor*CPI
                tr_spw = tr_all[tr_all["obs_spw"].notna()]
                reg_spw = Ridge(alpha=50.0)
                reg_spw.fit(tr_spw[SPW_FEATS].fillna(0.0).values, tr_spw["obs_spw"].values)
                bspw_b1 = np.clip(reg_spw.predict(sub[SPW_FEATS].fillna(0.0).values), 0.48, 0.74)
                pm4_b1, _, _ = compute_gh_cond_ss_logits_exact(pm, bspw_b1, ep_var=ev)

                # B2: Exact symmetric feature slopes from historical Bo3 (< m_start), pure zero-intercept (a0=0, a1=1)
                mod = fit_feature_slopes_on_hist(
                    tr_all["lq_def"].values,
                    tr_all[SYM_FEATURES].fillna(0.0).values,
                    tr_all[SIGNED_FEATURES].fillna(0.0).values,
                    tr_all["is_ss_obs"].values,
                    lam=lam,
                )
                X_sym_te = sub[SYM_FEATURES].fillna(0.0).values.astype(np.float64)
                X_sgn_te = sub[[f"{c}_p1" for c in SIGNED_FEATURES]].fillna(0.0).values.astype(np.float64)
                lq1_use = base["lq1_c04"][pos]
                lq2_use = base["lq2_c04"][pos]

                # Symmetry + marginal coherence check
                p_f = apply_cond_ss_model(mod, pm[:1], lq1_use[:1], lq2_use[:1], X_sym_te[:1], X_sgn_te[:1], 0.0, 1.0)
                p_r = apply_cond_ss_model(mod, 1.0 - pm[:1], lq2_use[:1], lq1_use[:1], X_sym_te[:1], -X_sgn_te[:1], 0.0, 1.0)
                assert np.max(np.abs(p_f[0] - p_r[0, ::-1])) < 1e-11
                assert abs((p_f[0, 0] + p_f[0, 1]) - float(_clip(pm[0], 1e-4))) < 1e-11

                pm4_b2 = apply_cond_ss_model(mod, pm, lq1_use, lq2_use, X_sym_te, X_sgn_te, a0=0.0, a1=1.0)

                # B3: Same feature slopes + (a0, a1) calibrated strictly on prior 2026 < m_start Betfair markets!
                cal_m = (bf_cal_pool["tour"].values == tour) & (bf_cal_pool["dt_bf"].values < m_start)
                if np.sum(cal_m) >= 40:
                    c_sub = bf_cal_pool.iloc[np.where(cal_m)[0]]
                    c_sym = ((c_sub[SYM_FEATURES].fillna(0.0).values - mod["mu_sym"]) / mod["sd_sym"]) @ mod["w_sym"]
                    c_sgn_w = (c_sub[SIGNED_FEATURES].fillna(0.0).values / mod["sd_sgn"]) @ mod["w_sgn"]
                    a0_c, a1_c = fit_bf_intercept_cal(pool_lq_win[cal_m], c_sym + c_sgn_w, c_sub["y_ss"].values, lam_cal=25.0)
                else:
                    a0_c, a1_c = 0.0, 1.0
                pm4_b3 = apply_cond_ss_model(mod, pm, lq1_use, lq2_use, X_sym_te, X_sgn_te, a0=a0_c, a1=a1_c)

                out_b1[pos] = pm4_b1
                out_b2[pos] = pm4_b2
                out_b3[pos] = pm4_b3

        return {
            "M0_Scalar_2DGH": base["M0_Scalar_2DGH"],
            "M1_Surf_2DGH_v72": base["M1_Surf_2DGH_v72"],
            "M2_Prod_v72": base["M2_Prod_v72"],
            "B1_SPW_TB_Hold_CPI": out_b1,
            "B2_TB_Asym_CPI_Pure": out_b2,
            "B3_TB_Asym_CPI_BFCal": out_b3,
        }

    # --- STEP 1: Select lam STRICTLY on Burn-In Jan-May 2026 (< 2026-06-01) ---
    burn_cl = jm[burn_mask & jm["cl_ok"]].copy().reset_index(drop=True)
    best_lam = 500.0
    best_ll = 99.0
    print(f"\n[BURN-IN Jan-May 2026 Hyperparameter Selection (n={len(burn_cl):,}, strictly < 2026-06-01)]:", flush=True)
    for lam in (50.0, 200.0, 500.0, 1500.0, 4000.0):
        pr_b = run_expanding_eval(burn_cl, burn_cl, "cl_pm", "const04", lam=lam)
        ll_b2 = float(np.mean(_ll4_vec(burn_cl["y4"].values, pr_b["B2_TB_Asym_CPI_Pure"])))
        ll_b3 = float(np.mean(_ll4_vec(burn_cl["y4"].values, pr_b["B3_TB_Asym_CPI_BFCal"])))
        print(f"  lam={lam:6.0f} | Burn-in 4W LL: B2_Pure={ll_b2:.5f}, B3_BFCal={ll_b3:.5f}", flush=True)
        if ll_b2 < best_ll:
            best_ll = ll_b2
            best_lam = lam
    print(f"  -> Frozen lam={best_lam:.0f} (selected STRICTLY on Jan-May 2026 burn-in!)", flush=True)

    # Print learned standardized feature slopes as of 2026-06-01 (strictly < 2026-06-01)
    print("\n[Learned Standardized TB/Hold/Asym/CPI Slopes as of 2026-06-01 (< 2026-06-01)]:", flush=True)
    for tour in ("atp", "wta"):
        tr_all = pd.concat([hist_bo3[hist_bo3["tour"] == tour], bo3_26[(bo3_26["tour"] == tour) & (bo3_26["dt"] < HOLDOUT_START)]], ignore_index=True)
        mod = fit_feature_slopes_on_hist(
            tr_all["lq_def"].values,
            tr_all[SYM_FEATURES].fillna(0.0).values,
            tr_all[SIGNED_FEATURES].fillna(0.0).values,
            tr_all["is_ss_obs"].values,
            lam=best_lam,
        )
        all_nm = SYM_FEATURES + SIGNED_FEATURES
        all_w = np.concatenate([mod["w_sym"], mod["w_sgn"]])
        top = sorted(zip(all_nm, all_w), key=lambda x: -abs(x[1]))[:10]
        print(f"  [{tour.upper()} n={len(tr_all):,}] Top 10: " + ", ".join(f"{k}={v:+.4f}" for k, v in top), flush=True)

    # =========================================================================
    # UNTOUCHED HOLDOUT EVALUATION: JUN-NOV 2026 (strictly expanding < month)
    # =========================================================================
    summary: dict[str, Any] = {
        "best_lam_burnin": best_lam,
        "holdout_close_market_anchor": {},
        "holdout_open_market_anchor": {},
        "holdout_close_model_anchor": {},
        "holdout_open_model_anchor": {},
    }

    print("\n" + "=" * 110)
    print("UNTOUCHED HOLDOUT (JUN-NOV 2026) — PURE SET-BETTING STRUCTURE (Market-Anchored p_match)")
    print("=" * 110, flush=True)

    for mode, ok_col, pfx, key_out in [
        ("CLOSE", "cl_ok", "cl", "holdout_close_market_anchor"),
        ("OPEN", "op_ok", "op", "holdout_open_market_anchor"),
    ]:
        pool_ok = jm[jm["cl_ok"]].copy().reset_index(drop=True)
        ho = jm[hold_mask & jm[ok_col]].copy().reset_index(drop=True)
        preds_all = run_expanding_eval(ho, pool_ok, f"{pfx}_pm", "const04", lam=best_lam)
        y4 = ho["y4"].values.astype(int)
        y_ss = ho["y_ss"].values.astype(float)
        p_mkt4 = ho[[f"{pfx}_p20", f"{pfx}_p21", f"{pfx}_p12", f"{pfx}_p02"]].values
        o_mkt4 = ho[[f"{pfx}_o20", f"{pfx}_o21", f"{pfx}_o12", f"{pfx}_o02"]].values

        for clbl, cmask in [
            (f"ALL Jun-Nov 2026 [{mode} | MktAnchor]", np.ones(len(ho), dtype=bool)),
            (f"ATP Main Jun-Nov 2026 [{mode} | MktAnchor]", (ho["cohort"] == "ATP Main Tour").values),
            (f"WTA Main Jun-Nov 2026 [{mode} | MktAnchor]", (ho["cohort"] == "WTA Main Tour").values),
            (f"Challengers Jun-Nov 2026 [{mode} | MktAnchor]", (ho["src_tier"] == "chall").values),
        ]:
            if cmask.sum() < 15:
                continue
            p_sub = {k: v[cmask] for k, v in preds_all.items()}
            summary[key_out][clbl] = report_setbetting_block(
                clbl, y4[cmask], y_ss[cmask], p_mkt4[cmask], o_mkt4[cmask], p_sub
            )

    print("\n" + "=" * 110)
    print("UNTOUCHED HOLDOUT (JUN-NOV 2026) — FULL MODEL (Causal Model p_match + 2D-GH Set Betting)")
    print("=" * 110, flush=True)

    for mode, ok_col, pfx, key_out in [
        ("CLOSE", "cl_ok", "cl", "holdout_close_model_anchor"),
        ("OPEN", "op_ok", "op", "holdout_open_model_anchor"),
    ]:
        pool_ok = jm[jm["cl_ok"]].copy().reset_index(drop=True)
        ho = jm[hold_mask & jm[ok_col]].copy().reset_index(drop=True)
        preds_all = run_expanding_eval(ho, pool_ok, "p_kal_p1", "model_ep", lam=best_lam)
        y4 = ho["y4"].values.astype(int)
        y_ss = ho["y_ss"].values.astype(float)
        p_mkt4 = ho[[f"{pfx}_p20", f"{pfx}_p21", f"{pfx}_p12", f"{pfx}_p02"]].values
        o_mkt4 = ho[[f"{pfx}_o20", f"{pfx}_o21", f"{pfx}_o12", f"{pfx}_o02"]].values

        for clbl, cmask in [
            (f"ALL Jun-Nov 2026 [{mode} | FullMod]", np.ones(len(ho), dtype=bool)),
            (f"ATP Main Jun-Nov 2026 [{mode} | FullMod]", (ho["cohort"] == "ATP Main Tour").values),
            (f"WTA Main Jun-Nov 2026 [{mode} | FullMod]", (ho["cohort"] == "WTA Main Tour").values),
            (f"Challengers Jun-Nov 2026 [{mode} | FullMod]", (ho["src_tier"] == "chall").values),
        ]:
            if cmask.sum() < 15:
                continue
            p_sub = {k: v[cmask] for k, v in preds_all.items()}
            summary[key_out][clbl] = report_setbetting_block(
                clbl, y4[cmask], y_ss[cmask], p_mkt4[cmask], o_mkt4[cmask], p_sub
            )

    out_json = SCRATCH_DIR / "exp_b_setbetting_holdout_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_json} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
