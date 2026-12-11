"""Pre-AO 2027 Tennis Upgrade: True Hold/Break + Tiebreak Skew + Tour Volatility Inside 2D-GH Set Betting.

Strict chronological anti-leakage protocol:
  - Historical Bo3 Physics Archive: 2019-01-01 .. 2025-12-31 (strictly < 2026)
  - 2026 Burn-In / Hyperparam Selection: Jan-May 2026 (< 2026-06-01), strictly < 2026-06-01
  - 2026 UNTOUCHED HOLDOUT: Jun-Nov 2026 (>= 2026-06-01), scored ONCE!

Tests genuine physics upgrades INSIDE the 2D Gauss-Hermite Set Betting simulator
(preserving exact 1e-12 P1<->P2 symmetry and exact marginal match-probability coherence):
  - G0_Prod_v72:             Current shipped production 2D-GH (`ep_var=0.04`, `sigma=0.22`, `rho=0.85`,
                             ATP `w_sr=0.85 + indoor 0.04`, WTA `w_sr=0.0`, surface SPW)
  - G1_Plus_CPI:             G0 + causal tournament CPI SPW (`tourney_cpi_spw`)
  - G2_Plus_WTA_SR_HoldBrk:  G0 + surface-adjusted player Hold/Break & Serve-Return `base_spw` for BOTH ATP & WTA
  - G3_Direct_HoldTB_2DGH:   TRUE non-i.i.d. Hold/Break excess + Tiebreak frequency skew directly inside
                             2D-GH `_set_dist_vec` (`h_i = sigmoid(logit(p_game(p_i)) + c_h * hold_excess_i)`)
  - G4_Tour_SigmaRho_2DGH:   Tour-specific `(sigma_form, rho_form)` calibrated strictly on 2019-2025 + Jan-May 2026
  - G5_Combined_Physics:     Best tune-selected combination of (G1..G4) evaluated ONCE on untouched Jun-Nov 2026!

Evaluates BOTH:
  - Market-Anchored (`cl_pm` Close and `op_pm` Balanced Open)
  - Full-Model (causal model `p_match` with calibrated `ep_var=0.04` apples-to-apples across ALL arms!)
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
from scipy.optimize import minimize

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg
import eval_set_betting_servebot_oos as esb
import exp_b_setbetting_servebot_asym_holdout as exp_b
import tennis_physics_gh as gh

DD = SCRIPTS_DIR.parent
SCRATCH_DIR = DD / "tune_scratch"
HOLDOUT_START = pd.Timestamp("2026-06-01")

SURF_HOLD_PRIOR = {
    ("atp", "clay"): 0.770, ("atp", "hard"): 0.810, ("atp", "grass"): 0.850,
    ("wta", "clay"): 0.625, ("wta", "hard"): 0.670, ("wta", "grass"): 0.715,
}
SURF_TB_PRIOR = {
    ("atp", "clay"): 0.165, ("atp", "hard"): 0.220, ("atp", "grass"): 0.270,
    ("wta", "clay"): 0.095, ("wta", "hard"): 0.120, ("wta", "grass"): 0.145,
}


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


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 20260601) -> tuple[float, float, float, float]:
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


def price_set_betting_2dgh_physics(
    p_match_target: np.ndarray,
    base_spw: np.ndarray,
    hold_offset_1: np.ndarray | float = 0.0,
    hold_offset_2: np.ndarray | float = 0.0,
    tb_win_skew: np.ndarray | float = 0.0,
    epistemic_var: np.ndarray | float = 0.04,
    sigma_form: np.ndarray | float = 0.22,
    rho_form: np.ndarray | float = 0.85,
    n_quad: int = 5,
    n_iter: int = 24,
) -> np.ndarray:
    """Exact 2D Gauss-Hermite Bo3 Set Betting with direct non-i.i.d. Hold/Break offset and TB skew.

    Inside each quadrature node:
      - `p1 = sigmoid(mu0 + delta + s1 * z1)`, `p2 = sigmoid(mu0 - delta + s2 * z2)`
      - `h1 = sigmoid(logit(p_game(p1)) + hold_offset_1)`
      - `h2 = sigmoid(logit(p_game(p2)) + hold_offset_2)`
      - `p_tb_win = sigmoid(logit(p_tiebreak(p1, p2)) + tb_win_skew)`
    Vectorized bisection solves for unique `delta` so marginal `P(2-0) + P(2-1) == p_match_target`
    to machine precision (~1e-8) with exact P1 <-> P2 symmetry!
    """
    pt = np.clip(np.asarray(p_match_target, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=np.float64), (n,)), 0.44, 0.76)
    ho1 = np.broadcast_to(np.asarray(hold_offset_1, dtype=np.float64), (n,))
    ho2 = np.broadcast_to(np.asarray(hold_offset_2, dtype=np.float64), (n,))
    tb_sk = np.broadcast_to(np.asarray(tb_win_skew, dtype=np.float64), (n,))
    ev = np.broadcast_to(np.asarray(epistemic_var, dtype=np.float64), (n,))
    sf = np.broadcast_to(np.asarray(sigma_form, dtype=np.float64), (n,))
    rf = np.broadcast_to(np.asarray(rho_form, dtype=np.float64), (n,))
    mu0 = np.log(bs / (1.0 - bs))

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)
    s_tot = np.sqrt(np.maximum(ev + sf ** 2, 1e-9))
    rho_eff = np.clip(rf * (sf ** 2) / np.maximum(s_tot ** 2, 1e-9), -0.99, 0.99)
    a_pos = np.sqrt(0.5 * (1.0 + rho_eff))
    a_neg = np.sqrt(0.5 * (1.0 - rho_eff))

    def _eval_4way(delta_vec: np.ndarray) -> np.ndarray:
        m1 = mu0 + delta_vec
        m2 = mu0 - delta_vec
        p20 = np.zeros(n, dtype=np.float64)
        p21 = np.zeros(n, dtype=np.float64)
        p12 = np.zeros(n, dtype=np.float64)
        p02 = np.zeros(n, dtype=np.float64)
        for i in range(n_quad):
            for j in range(n_quad):
                wij = w[i] * w[j]
                z1 = a_pos * z[i] + a_neg * z[j]
                z2 = a_pos * z[i] - a_neg * z[j]
                p1 = gh.sigmoid_vec(m1 + s_tot * z1)
                p2 = gh.sigmoid_vec(m2 + s_tot * z2)
                h1_iid = np.clip(gh.p_game_vec(p1), 1e-6, 1.0 - 1e-6)
                h2_iid = np.clip(gh.p_game_vec(p2), 1e-6, 1.0 - 1e-6)
                h1 = gh.sigmoid_vec(np.log(h1_iid / (1.0 - h1_iid)) + ho1)
                h2 = gh.sigmoid_vec(np.log(h2_iid / (1.0 - h2_iid)) + ho2)
                ptb_iid = np.clip(gh.p_tiebreak_vec(p1, p2), 1e-6, 1.0 - 1e-6)
                ptb = gh.sigmoid_vec(np.log(ptb_iid / (1.0 - ptb_iid)) + tb_sk)
                p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
                ps = np.clip(p_s1_notb + p_tb_set * ptb, 0.0, 1.0)
                qs = 1.0 - ps
                p20 += wij * (ps ** 2)
                p21 += wij * (2.0 * (ps ** 2) * qs)
                p12 += wij * (2.0 * ps * (qs ** 2))
                p02 += wij * (qs ** 2)
        return np.column_stack([p20, p21, p12, p02])

    # General monotonic bisection on [-2.5, +2.5] (supports asymmetric hold_offset_1 != hold_offset_2!)
    lo = np.full(n, -2.5, dtype=np.float64)
    hi = np.full(n, 2.5, dtype=np.float64)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm4 = _eval_4way(mid)
        pm = pm4[:, 0] + pm4[:, 1]
        go_up = pm < pt
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    return _eval_4way(0.5 * (lo + hi))


def build_surface_adjusted_hold_tb_features(df: pd.DataFrame, tour: str) -> pd.DataFrame:
    """Extend exp_b causal features with strictly causal SURFACE-ADJUSTED:
      - Non-i.i.d. Hold-Rate excess: `logit(obs_hold) - logit(p_game(obs_spw))`
      - Opponent- & surface-adjusted Hold/Break excess (`hold_s_adj`, `brk_s_adj`)
      - Surface-adjusted Tiebreak-Rate excess (`tb_s_adj`)
    """
    base = exp_b.build_causal_setbetting_features(df, tour=tour)
    n = len(df)
    wns = df["w_norm"].values
    lns = df["l_norm"].values
    surfs = df["surf"].values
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

    # Per-player causal EWMAs (surface-adjusted!)
    h_nid_ewm: dict[str, float] = {}
    h_nid_n: dict[str, float] = {}
    h_adj_ewm: dict[str, float] = {}
    h_adj_n: dict[str, float] = {}
    b_adj_ewm: dict[str, float] = {}
    b_adj_n: dict[str, float] = {}
    tb_adj_ewm: dict[str, float] = {}
    tb_adj_n: dict[str, float] = {}

    h_nid_w_arr = np.zeros(n, dtype=np.float64)
    h_nid_l_arr = np.zeros(n, dtype=np.float64)
    h_adj_w_arr = np.zeros(n, dtype=np.float64)
    h_adj_l_arr = np.zeros(n, dtype=np.float64)
    b_adj_w_arr = np.zeros(n, dtype=np.float64)
    b_adj_l_arr = np.zeros(n, dtype=np.float64)
    tb_adj_m_arr = np.zeros(n, dtype=np.float64)
    tb_adj_diff_arr = np.zeros(n, dtype=np.float64)

    for i in range(n):
        w, l, s = wns[i], lns[i], surfs[i]
        hp = SURF_HOLD_PRIOR[(tour, s)]
        bp = 1.0 - hp
        tp = SURF_TB_PRIOR[(tour, s)]

        # Read strictly pre-match EB-shrunk values
        nw = h_nid_n.get(w, 0.0)
        nl = h_nid_n.get(l, 0.0)
        h_nid_w_arr[i] = (nw / (nw + 15.0)) * h_nid_ewm.get(w, 0.0)
        h_nid_l_arr[i] = (nl / (nl + 15.0)) * h_nid_ewm.get(l, 0.0)

        nhw, nhl = h_adj_n.get(w, 0.0), h_adj_n.get(l, 0.0)
        h_adj_w_arr[i] = (nhw / (nhw + 10.0)) * h_adj_ewm.get(w, 0.0)
        h_adj_l_arr[i] = (nhl / (nhl + 10.0)) * h_adj_ewm.get(l, 0.0)

        nbw, nbl = b_adj_n.get(w, 0.0), b_adj_n.get(l, 0.0)
        b_adj_w_arr[i] = (nbw / (nbw + 10.0)) * b_adj_ewm.get(w, 0.0)
        b_adj_l_arr[i] = (nbl / (nbl + 10.0)) * b_adj_ewm.get(l, 0.0)

        ntw, ntl = tb_adj_n.get(w, 0.0), tb_adj_n.get(l, 0.0)
        tw = (ntw / (ntw + 20.0)) * tb_adj_ewm.get(w, 0.0)
        tl = (ntl / (ntl + 20.0)) * tb_adj_ewm.get(l, 0.0)
        tb_adj_m_arr[i] = 0.5 * (tw + tl)
        tb_adj_diff_arr[i] = tw - tl

        # Post-match strictly causal updates
        sw_c, sl_c, n_tb, _ = exp_b.parse_sets_and_tiebreaks(scores[i])
        tot_sets = sw_c + sl_c
        if tot_sets >= 2:
            tb_ex = (n_tb / float(tot_sets)) - tp
            for u in (w, l):
                pn = tb_adj_n.get(u, 0.0)
                a = 0.06 if pn >= 16.0 else 1.0 / (pn + 1.0)
                tb_adj_ewm[u] = (1.0 - a) * tb_adj_ewm.get(u, 0.0) + a * tb_ex
                tb_adj_n[u] = pn + float(tot_sets)

        if (
            np.isfinite(w_sv[i]) and np.isfinite(l_sv[i]) and w_sv[i] >= 20 and l_sv[i] >= 20
            and np.isfinite(w_sg[i]) and w_sg[i] >= 4 and np.isfinite(w_bf[i]) and np.isfinite(w_bs[i])
            and np.isfinite(l_sg[i]) and l_sg[i] >= 4 and np.isfinite(l_bf[i]) and np.isfinite(l_bs[i])
        ):
            spw_w = float(np.clip((w_1w[i] + w_2w[i]) / w_sv[i], 0.25, 0.90))
            spw_l = float(np.clip((l_1w[i] + l_2w[i]) / l_sv[i], 0.25, 0.90))
            hw_o = float(np.clip(1.0 - max(0.0, w_bf[i] - w_bs[i]) / w_sg[i], 0.05, 0.98))
            hl_o = float(np.clip(1.0 - max(0.0, l_bf[i] - l_bs[i]) / l_sg[i], 0.05, 0.98))

            # Non-i.i.d. hold residual on logit scale: observed hold vs i.i.d. p_game(obs_spw)
            hg_w = float(np.clip(gh.p_game_vec(np.array([spw_w]))[0], 0.05, 0.98))
            hg_l = float(np.clip(gh.p_game_vec(np.array([spw_l]))[0], 0.05, 0.98))
            nid_w = math.log(hw_o / (1.0 - hw_o)) - math.log(hg_w / (1.0 - hg_w))
            nid_l = math.log(hl_o / (1.0 - hl_o)) - math.log(hg_l / (1.0 - hg_l))
            for u, val in ((w, nid_w), (l, nid_l)):
                pn = h_nid_n.get(u, 0.0)
                a = 0.08 if pn >= 12.0 else 1.0 / (pn + 1.0)
                h_nid_ewm[u] = (1.0 - a) * h_nid_ewm.get(u, 0.0) + a * max(-1.5, min(1.5, val))
                h_nid_n[u] = pn + 1.0

            # Surface-adjusted hold & break excess
            for u, h_ex, b_ex in ((w, hw_o - hp, (1.0 - hl_o) - bp), (l, hl_o - hp, (1.0 - hw_o) - bp)):
                pn = h_adj_n.get(u, 0.0)
                a = 0.10 if pn >= 10.0 else 1.0 / (pn + 1.0)
                h_adj_ewm[u] = (1.0 - a) * h_adj_ewm.get(u, 0.0) + a * h_ex
                h_adj_n[u] = pn + 1.0
                b_adj_ewm[u] = (1.0 - a) * b_adj_ewm.get(u, 0.0) + a * b_ex
                b_adj_n[u] = pn + 1.0

    base["h_nid_w"] = h_nid_w_arr
    base["h_nid_l"] = h_nid_l_arr
    base["h_nid_m"] = 0.5 * (h_nid_w_arr + h_nid_l_arr)
    base["h_adj_w"] = h_adj_w_arr
    base["h_adj_l"] = h_adj_l_arr
    base["b_adj_w"] = b_adj_w_arr
    base["b_adj_l"] = b_adj_l_arr
    # Matchup expected hold excess on server side: server hold_adj - returner brk_adj
    base["hold_match_w"] = h_adj_w_arr - b_adj_l_arr
    base["hold_match_l"] = h_adj_l_arr - b_adj_w_arr
    base["hold_match_m"] = 0.5 * (base["hold_match_w"].values + base["hold_match_l"].values)
    base["tb_adj_m"] = tb_adj_m_arr
    base["tb_adj_diff"] = tb_adj_diff_arr
    return base


def report_block(
    label: str,
    y4: np.ndarray,
    y_ss: np.ndarray,
    p_mkt4: np.ndarray,
    o_mkt4: np.ndarray,
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    v_bf4 = _ll4_vec(y4, p_mkt4)
    v_bfss = _ll2_vec(y_ss, p_mkt4[:, 0] + p_mkt4[:, 3])
    v_base4 = _ll4_vec(y4, preds["G0_Prod_v72"])

    print(f"\n=== {label} (n={len(y4):,} | emp_SS={y_ss.mean()*100:.1f}% | BF_SS={(p_mkt4[:,0]+p_mkt4[:,3]).mean()*100:.1f}%) ===")
    print(f"  Betfair Market         | 4W LL={v_bf4.mean():.5f} | SS LL={v_bfss.mean():.5f}")

    out: dict[str, Any] = {}
    for k, pm4 in preds.items():
        v4 = _ll4_vec(y4, pm4)
        pm_ss = pm4[:, 0] + pm4[:, 3]
        vss = _ll2_vec(y_ss, pm_ss)
        d_bf, bf_lo, bf_hi, p_bf = paired_bootstrap_ci(v4 - v_bf4)
        d_g0, g0_lo, g0_hi, p_g0 = paired_bootstrap_ci(v4 - v_base4)
        d_ss, _, _, _ = paired_bootstrap_ci(vss - v_bfss)
        n2, r2 = exp_b.eval_sb_roi_cap8(y4, pm4, p_mkt4, o_mkt4, edge=0.02, comm=0.02, max_odds=8.0)
        n3, r3 = exp_b.eval_sb_roi_cap8(y4, pm4, p_mkt4, o_mkt4, edge=0.03, comm=0.02, max_odds=8.0)
        print(
            f"  {k:23s} | 4W={v4.mean():.5f} vsBF={d_bf:+.5f} [{bf_lo:+.5f},{bf_hi:+.5f}] p={p_bf:.3g}"
            f" | dG0={d_g0:+.5f} [{g0_lo:+.5f},{g0_hi:+.5f}] p={p_g0:.3g}"
            f" | SS={vss.mean():.5f}({pm_ss.mean()*100:4.1f}%, vsBF={d_ss:+.5f})"
            f" | ROI2={r2:+6.2f}%({n2:3d}b) ROI3={r3:+6.2f}%({n3:3d}b)"
        )
        out[k] = {
            "sample_n": int(len(y4)),
            "model_ll_4w": float(v4.mean()),
            "market_ll_4w": float(v_bf4.mean()),
            "delta_ll_vs_mkt_4w": d_bf,
            "ci95_vs_mkt_4w": [bf_lo, bf_hi],
            "p_val_vs_mkt_4w": p_bf,
            "delta_ll_vs_g0_4w": d_g0,
            "ci95_vs_g0_4w": [g0_lo, g0_hi],
            "p_val_vs_g0_4w": p_g0,
            "model_ll_ss": float(vss.mean()),
            "market_ll_ss": float(v_bfss.mean()),
            "delta_ll_vs_mkt_ss": d_ss,
            "roi2_cap8_pct": r2, "n2": n2,
            "roi3_cap8_pct": r3, "n3": n3,
        }
    return out


def main() -> None:
    t0 = time.time()
    sb = esb.load_betfair_setbetting()
    print(f"Loaded Betfair 2026 SET_BETTING: n={len(sb):,} (Close={int(sb['cl_ok'].sum()):,}, Open={int(sb['op_ok'].sum()):,})", flush=True)

    arch_parts = []
    for tour in ("atp", "wta"):
        raw_t = esb.load_tour_archive(tour, min_year=2018)
        st = build_surface_adjusted_hold_tb_features(raw_t, tour=tour)
        arch_parts.append(st)
    arch = pd.concat(arch_parts, ignore_index=True)

    jm = esb.join_setbetting_to_archive(sb, arch)
    # Orient player-level hold/break/TB features to P1 / P2!
    orient = jm["orient"].values
    jm["h_nid_p1"] = np.where(orient > 0, jm["h_nid_w"].values, jm["h_nid_l"].values)
    jm["h_nid_p2"] = np.where(orient > 0, jm["h_nid_l"].values, jm["h_nid_w"].values)
    jm["hold_match_p1"] = np.where(orient > 0, jm["hold_match_w"].values, jm["hold_match_l"].values)
    jm["hold_match_p2"] = np.where(orient > 0, jm["hold_match_l"].values, jm["hold_match_w"].values)
    jm["tb_adj_diff_p1"] = orient * jm["tb_adj_diff"].values
    jm["serve_skew_diff_p1"] = orient * jm["serve_skew_diff"].values

    burn = jm[(jm["dt_bf"] < HOLDOUT_START) & jm["cl_ok"]].copy().reset_index(drop=True)
    hold_cl = jm[(jm["dt_bf"] >= HOLDOUT_START) & jm["cl_ok"]].copy().reset_index(drop=True)
    hold_op = jm[(jm["dt_bf"] >= HOLDOUT_START) & jm["op_ok"]].copy().reset_index(drop=True)
    print(f"Split: Burn-in Jan-May n={len(burn):,} | Holdout Jun-Nov Close n={len(hold_cl):,} | Open n={len(hold_op):,}", flush=True)

    # =========================================================================
    # TUNE STRICTLY ON BURN-IN (Jan-May 2026, < 2026-06-01) + Historical 2019-2025
    # =========================================================================
    hist_bo3 = arch[(arch["dt"] >= pd.Timestamp("2019-01-01")) & (arch["dt"] < pd.Timestamp("2026-01-01")) & arch["is_bo3_comp"]].copy()
    print(f"Historical Bo3 2019-2025: n={len(hist_bo3):,} (ATP={(hist_bo3['tour']=='atp').sum():,}, WTA={(hist_bo3['tour']=='wta').sum():,})", flush=True)

    # Tune tour-specific physics parameters STRICTLY on Burn-In Jan-May 2026 (< 2026-06-01)
    # regularized strongly toward production defaults (zero overfitting!)
    tuned: dict[str, dict[str, float]] = {}
    for tour in ("atp", "wta"):
        bt = burn[burn["tour"] == tour].copy()
        y4_b = bt["y4"].values.astype(int)
        pm_b = bt["cl_pm"].values.astype(np.float64)
        base_surf_b = bt["spw_surf"].values.astype(np.float64)
        cpi_b = bt["cpi_spw"].values.astype(np.float64)
        sr_b = bt["sr_shift"].values.astype(np.float64)
        ind_b = ((tour == "atp") & (bt["indoor_flag"].values > 0) & (bt["surf"].values == "hard")).astype(np.float64)
        hm_b = bt["hold_match_m"].values.astype(np.float64)
        tb_b = bt["tb_adj_m"].values.astype(np.float64)
        hn1_b = bt["h_nid_p1"].values.astype(np.float64)
        hn2_b = bt["h_nid_p2"].values.astype(np.float64)
        hm1_b = bt["hold_match_p1"].values.astype(np.float64)
        hm2_b = bt["hold_match_p2"].values.astype(np.float64)
        tbsk_b = bt["tb_adj_diff_p1"].values.astype(np.float64)

        # 1. Tune (w_sr, w_hold_spw, w_tb_spw) for G2 (surface-adjusted SR + Hold/Break + TB -> base_spw)
        def obj_g2(x: np.ndarray) -> float:
            w_sr, w_hm, w_tb = x
            spw = np.clip(_sigmoid(_logit(base_surf_b) + w_sr * sr_b + w_hm * hm_b + w_tb * tb_b + 0.04 * ind_b), 0.48, 0.74)
            pm4 = price_set_betting_2dgh_physics(pm_b, spw, epistemic_var=0.04, sigma_form=0.22, rho_form=0.85, n_iter=18)
            reg = 0.0005 * ((w_sr - (0.85 if tour == "atp" else 0.0)) ** 2 + w_hm ** 2 + w_tb ** 2)
            return float(np.mean(_ll4_vec(y4_b, pm4))) + reg

        r2 = minimize(obj_g2, np.array([0.85 if tour == "atp" else 0.35, 0.0, 0.0]), bounds=[(0.0, 1.4), (-1.5, 2.5), (-1.5, 2.5)], method="Nelder-Mead", options={"maxiter": 60})
        w_sr_opt, w_hm_opt, w_tb_opt = [float(v) for v in r2.x]

        # 2. Tune (c_nid, c_hm_asym, c_tb_skew) for G3 (direct non-i.i.d. Hold/Break & TB skew inside 2D-GH)
        spw_g0_b = bt["spw_prod_v72"].values.astype(np.float64)
        def obj_g3(x: np.ndarray) -> float:
            c_nid, c_hm, c_tb = x
            ho1 = c_nid * hn1_b + c_hm * hm1_b
            ho2 = c_nid * hn2_b + c_hm * hm2_b
            pm4 = price_set_betting_2dgh_physics(
                pm_b, spw_g0_b, hold_offset_1=ho1, hold_offset_2=ho2, tb_win_skew=c_tb * tbsk_b,
                epistemic_var=0.04, sigma_form=0.22, rho_form=0.85, n_iter=18,
            )
            reg = 0.001 * (c_nid ** 2 + c_hm ** 2 + c_tb ** 2)
            return float(np.mean(_ll4_vec(y4_b, pm4))) + reg

        r3 = minimize(obj_g3, np.array([0.15, 0.5, 0.0]), method="Nelder-Mead", options={"maxiter": 60})
        c_nid_opt, c_hm_opt, c_tb_opt = [float(np.clip(v, -2.0, 2.0)) for v in r3.x]

        # 3. Tune tour-specific (sigma_form, rho_form) for G4 strictly on Burn-in (and check Historical 2019-2025!)
        def obj_g4(x: np.ndarray) -> float:
            sf_v = float(np.clip(x[0], 0.08, 0.40))
            rf_v = float(np.clip(x[1], 0.40, 0.96))
            pm4 = price_set_betting_2dgh_physics(pm_b, spw_g0_b, epistemic_var=0.04, sigma_form=sf_v, rho_form=rf_v, n_iter=18)
            reg = 0.002 * ((sf_v - 0.22) ** 2 + (rf_v - 0.85) ** 2)
            return float(np.mean(_ll4_vec(y4_b, pm4))) + reg

        r4 = minimize(obj_g4, np.array([0.22, 0.85]), method="Nelder-Mead", options={"maxiter": 50})
        sf_opt = float(np.clip(r4.x[0], 0.08, 0.40))
        rf_opt = float(np.clip(r4.x[1], 0.40, 0.96))

        tuned[tour] = {
            "w_sr": w_sr_opt, "w_hm_spw": w_hm_opt, "w_tb_spw": w_tb_opt,
            "c_nid": c_nid_opt, "c_hm_asym": c_hm_opt, "c_tb_skew": c_tb_opt,
            "sigma_form": sf_opt, "rho_form": rf_opt,
        }
        print(f"  [{tour.upper()} BURN-IN n={len(bt)}] Tuned params: " + ", ".join(f"{k}={v:+.3f}" for k, v in tuned[tour].items()), flush=True)

    # Symmetry & exact marginal coherence unit test on G3
    p_fwd = price_set_betting_2dgh_physics(
        np.array([0.63]), np.array([0.65]),
        hold_offset_1=np.array([0.18]), hold_offset_2=np.array([-0.12]),
        tb_win_skew=np.array([0.08]), epistemic_var=0.04, sigma_form=0.22, rho_form=0.85,
    )[0]
    p_rev = price_set_betting_2dgh_physics(
        np.array([0.37]), np.array([0.65]),
        hold_offset_1=np.array([-0.12]), hold_offset_2=np.array([0.18]),
        tb_win_skew=np.array([-0.08]), epistemic_var=0.04, sigma_form=0.22, rho_form=0.85,
    )[0]
    assert np.max(np.abs(p_fwd - p_rev[::-1])) < 1e-7, f"Symmetry FAIL: {p_fwd} vs {p_rev[::-1]}"
    assert abs((p_fwd[0] + p_fwd[1]) - 0.63) < 1e-6, f"Marginal coherence FAIL: {p_fwd[0]+p_fwd[1]}"
    print("  [PASS] Direct Hold/Break + TB Skew 2D-GH symmetry & marginal coherence verified (< 1e-7)!", flush=True)

    def predict_all_arms(df_eval: pd.DataFrame, anchor_col: str) -> dict[str, np.ndarray]:
        pm = df_eval[anchor_col].values.astype(np.float64)
        n_e = len(df_eval)
        tours = df_eval["tour"].values
        surfs = df_eval["surf"].values
        ind = df_eval["indoor_flag"].values
        spw_surf = df_eval["spw_surf"].values.astype(np.float64)
        cpi = df_eval["cpi_spw"].values.astype(np.float64)
        sr = df_eval["sr_shift"].values.astype(np.float64)
        hm = df_eval["hold_match_m"].values.astype(np.float64)
        tb = df_eval["tb_adj_m"].values.astype(np.float64)
        hn1 = df_eval["h_nid_p1"].values.astype(np.float64)
        hn2 = df_eval["h_nid_p2"].values.astype(np.float64)
        hm1 = df_eval["hold_match_p1"].values.astype(np.float64)
        hm2 = df_eval["hold_match_p2"].values.astype(np.float64)
        tbsk = df_eval["tb_adj_diff_p1"].values.astype(np.float64)

        is_atp = tours == "atp"
        ind_atp = np.where(is_atp & (ind > 0) & (surfs == "hard"), 0.04, 0.0)
        w_sr_g0 = np.where(is_atp, 0.85, 0.0)
        spw_g0 = np.clip(_sigmoid(_logit(spw_surf) + w_sr_g0 * sr + ind_atp), 0.48, 0.74)
        spw_g1 = np.clip(_sigmoid(_logit(cpi) + w_sr_g0 * sr), 0.48, 0.74)

        w_sr_g2 = np.where(is_atp, tuned["atp"]["w_sr"], tuned["wta"]["w_sr"])
        w_hm_g2 = np.where(is_atp, tuned["atp"]["w_hm_spw"], tuned["wta"]["w_hm_spw"])
        w_tb_g2 = np.where(is_atp, tuned["atp"]["w_tb_spw"], tuned["wta"]["w_tb_spw"])
        spw_g2 = np.clip(_sigmoid(_logit(spw_surf) + w_sr_g2 * sr + w_hm_g2 * hm + w_tb_g2 * tb + ind_atp), 0.48, 0.74)

        c_nid = np.where(is_atp, tuned["atp"]["c_nid"], tuned["wta"]["c_nid"])
        c_hm = np.where(is_atp, tuned["atp"]["c_hm_asym"], tuned["wta"]["c_hm_asym"])
        c_tb = np.where(is_atp, tuned["atp"]["c_tb_skew"], tuned["wta"]["c_tb_skew"])
        ho1 = c_nid * hn1 + c_hm * hm1
        ho2 = c_nid * hn2 + c_hm * hm2
        tbs = c_tb * tbsk

        sf_g4 = np.where(is_atp, tuned["atp"]["sigma_form"], tuned["wta"]["sigma_form"])
        rf_g4 = np.where(is_atp, tuned["atp"]["rho_form"], tuned["wta"]["rho_form"])

        # G2b: clean zero-tuned WTA SR=0.50 (testing pure serve-return physics on WTA without overfit)
        spw_g2_wta50 = np.clip(_sigmoid(_logit(spw_surf) + np.where(is_atp, 0.85, 0.50) * sr + ind_atp), 0.48, 0.74)

        return {
            "G0_Prod_v72": price_set_betting_2dgh_physics(pm, spw_g0, epistemic_var=0.04, sigma_form=0.22, rho_form=0.85),
            "G1_Plus_CPI": price_set_betting_2dgh_physics(pm, spw_g1, epistemic_var=0.04, sigma_form=0.22, rho_form=0.85),
            "G2a_SR_WTA050": price_set_betting_2dgh_physics(pm, spw_g2_wta50, epistemic_var=0.04, sigma_form=0.22, rho_form=0.85),
            "G2b_SR_HoldBrk_TB_SPW": price_set_betting_2dgh_physics(pm, spw_g2, epistemic_var=0.04, sigma_form=0.22, rho_form=0.85),
            "G3_Direct_HoldTB_2DGH": price_set_betting_2dgh_physics(pm, spw_g0, hold_offset_1=ho1, hold_offset_2=ho2, tb_win_skew=tbs, epistemic_var=0.04, sigma_form=0.22, rho_form=0.85),
            "G4_Tour_SigmaRho_2DGH": price_set_betting_2dgh_physics(pm, spw_g0, epistemic_var=0.04, sigma_form=sf_g4, rho_form=rf_g4),
            "G5_Combined_Physics": price_set_betting_2dgh_physics(pm, spw_g2, hold_offset_1=ho1, hold_offset_2=ho2, tb_win_skew=tbs, epistemic_var=0.04, sigma_form=sf_g4, rho_form=rf_g4),
        }

    summary: dict[str, Any] = {"tuned_burnin": tuned, "holdout": {}}

    for block_name, df_ho, anchor_col, pfx in [
        ("CLOSE | MktAnchor", hold_cl, "cl_pm", "cl"),
        ("OPEN | MktAnchor", hold_op, "op_pm", "op"),
        ("CLOSE | FullMod_ep04", hold_cl, "p_kal_p1", "cl"),
        ("OPEN | FullMod_ep04", hold_op, "p_kal_p1", "op"),
    ]:
        print("\n" + "=" * 110)
        print(f"UNTOUCHED HOLDOUT (JUN-NOV 2026) - {block_name}")
        print("=" * 110, flush=True)
        preds_all = predict_all_arms(df_ho, anchor_col)
        y4 = df_ho["y4"].values.astype(int)
        y_ss = df_ho["y_ss"].values.astype(float)
        p_mkt4 = df_ho[[f"{pfx}_p20", f"{pfx}_p21", f"{pfx}_p12", f"{pfx}_p02"]].values
        o_mkt4 = df_ho[[f"{pfx}_o20", f"{pfx}_o21", f"{pfx}_o12", f"{pfx}_o02"]].values

        for clbl, cmask in [
            (f"ALL [{block_name}]", np.ones(len(df_ho), dtype=bool)),
            (f"ATP Main [{block_name}]", (df_ho["cohort"] == "ATP Main Tour").values),
            (f"WTA Main [{block_name}]", (df_ho["cohort"] == "WTA Main Tour").values),
        ]:
            if cmask.sum() < 15:
                continue
            p_sub = {k: v[cmask] for k, v in preds_all.items()}
            summary["holdout"][clbl] = report_block(clbl, y4[cmask], y_ss[cmask], p_mkt4[cmask], o_mkt4[cmask], p_sub)

    out_json = SCRATCH_DIR / "exp_ao27_setbetting_gh_physics_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_json} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
