"""AO 2027 Rigorous OOS Benchmark: Asymmetric Player-Specific Serve-Bot Physics (spw_1, spw_2)
inside Dropshotverse's 2D Gauss-Hermite Derivative Pricer.

Evaluates strictly out-of-sample across ALL THREE settled Betfair Tennis derivative markets:
  1. Set Betting Bo3 (4-way: 2-0, 2-1, 1-2, 0-2)
       - Dataset: betfair_tennis_2026_setbetting_closing.parquet (matched clean Bo3)
       - Strict Split: Tune Jan-May 2026 (< 2026-06-01) | UNTOUCHED Holdout Jun-Nov 2026 (>= 2026-06-01)
  2. Total Games O/U (COMBINED_TOTAL, 2-way Over/Under at primary pre-off line)
       - Dataset: betfair_tennis_totals_hc_2024_2026.parquet
       - Strict Split: Tune < 2025-07-01 | UNTOUCHED Holdout >= 2025-07-01
  3. Game Handicap (HANDICAP, 2-way P1 hc vs P2 -hc at primary pre-off line)
       - Dataset: betfair_tennis_totals_hc_2024_2026.parquet
       - Strict Split: Tune < 2025-07-01 | UNTOUCHED Holdout >= 2025-07-01

Strictly causal feature pipeline (ZERO leakage):
  - Player serve/return Kalman (a_i > 0 strong server, b_i > 0 strong returner, surface offsets,
    posterior variances), raw EB-shrunk SPW/RPW, ace rate, non-i.i.d. hold excess, and deferred
    strictly-prior-date tournament CPI SPW computed in chronological pass using ONLY matches < date.
  - All shrinkage/slope hyperparameters fit STRICTLY on historical (< split) or Tune (< split);
    UNTOUCHED Holdout is scored ONCE with exact frozen parameters.

Candidates compared (all matching p_match_target to <1e-7 with exact <1e-10 P1<->P2 symmetry):
  - M0_Surf_Scalar:       Baseline surface scalar base_spw (no player serve/return, no CPI)
  - M0b_Surf_CPI:         Strictly causal tournament CPI SPW (no player serve/return)
  - M0c_Prod_v72:         Current shipped production (CPI/surface + ATP w_sr=0.85, WTA w_sr=0.0)
  - A1_PairSPW_SR_Hist:   Candidate A1: Match-pair causal pair_spw (Kalman SR slope fit strictly
                          on prior historical match SPW for BOTH ATP & WTA)
  - A2_PairSPW_SR_Tune:   Candidate A2: Match-pair causal pair_spw (SR + raw SPW/RPW + Ace + Hold
                          weights fit strictly on Tune)
  - B1_Asym_MAP_Var:      Candidate B1: Full asymmetric (mu1, mu2) + asymmetric epistemic variances
                          (v1, v2) via MAP variance-weighted bisection matching p_match_target
  - B2_Asym_Skew_Vol:     Candidate B2: Asymmetric serve-botness volatility (s1, s2) + style-clash
                          |skew_1 - skew_2| + favorite-servebot logit(p)*(skew_1 - skew_2)
  - B3_Asym_HoldOffset:   Candidate B3: Direct asymmetric non-i.i.d. hold-rate offsets (ho1, ho2)
                          inside 2D-GH set/game DP matching p_match_target

Verified OOS Holdout Verdict (CLEAN FALSIFICATION - DO NOT PROMOTE BEYOND M0c_Prod_v72):
  1. Mathematical Theorem 1 (verified numerically, max_diff=6.61e-11):
     Under equal variance (v1==v2, sf1==sf2, ho1==ho2==0), bisecting (mu1_0 + t, mu2_0 - t)
     to hit exact p_match_target is mathematically identical to symmetric Candidate A
     (mu_pair + delta, mu_pair - delta) with mu_pair = 0.5 * (mu1_0 + mu2_0).
  2. Current shipped production (M0c_Prod_v72: ATP pair_spw w_sr=0.85 + CPI/indoor, WTA w_sr=0.0)
     already captures the genuine pair_spw gain over surface scalar M0_Surf_Scalar across all 3
     untouched holdouts (Close):
       - Set Betting ALL (n=600):      -0.00062 LL (ATP Main n=305: -0.00153, p=0.081)
       - Total Games ALL (n=1,199):    -0.00202 LL (ATP Main n=567: -0.00460, beats BF Close -0.00156)
       - Game Handicap ALL (n=1,422):  -0.00162 LL (ATP Main n=685: -0.00357, beats BF Close -0.00433)
  3. All extensions beyond M0c_Prod_v72 are flat/noise or regress on untouched holdout:
       - A1_PairSPW_SR_Hist (turning on WTA w=0.67, ATP w=0.68): vs Prod -0.00005 SB (p=0.75),
         -0.00010 Totals (p=0.89), -0.00029 Handicap (p=0.59); hurts ATP across all 3 markets.
       - B1_Asym_MAP_Var: -0.00057 SB (p=0.35, hurts WTA SS bias), +0.00013 Totals (p=0.89,
         worse bias +0.0337), +0.00008 Handicap (p=0.91).
       - B2_Asym_Skew_Vol: -0.00051 SB (p=0.12), regresses Totals (+0.00084 Close / +0.00145 Open)
         and Handicap (+0.00154 Close / +0.00247 Open, p=0.082); Tune signs flip across markets.
       - B3_Asym_HoldOffset: -0.00007 SB (p=0.69), +0.00029 Totals (ATP Main +0.00129, p=0.047 worse),
         -0.00012 Handicap (p=0.83).
  Production code (derivative_markets_gh.py & export_v7_live_ratings.py) left untouched.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
import time
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg
import eval_set_betting_servebot_oos as esb
import exp_d_tennis_total_games_handicap_oos as exp_d
import export_v7_live_ratings as ev7
import tennis_physics_gh as gh

RAW_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw")
SCRATCH_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\tune_scratch")
BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")

SB_SPLIT_DATE = pd.Timestamp("2026-06-01")
TH_SPLIT_DATE = pd.Timestamp("2025-07-01")

BASE_SPW_TOUR = {"atp": 0.635, "wta": 0.560}
BASE_SPW_TOUR_SURF = {
    ("atp", "clay"): 0.618, ("atp", "hard"): 0.642, ("atp", "grass"): 0.669,
    ("wta", "clay"): 0.541, ("wta", "hard"): 0.568, ("wta", "grass"): 0.594,
}
TOUR_MEAN_ACE = {"atp": 0.082, "wta": 0.042}
SURF_HOLD_PRIOR = {
    ("atp", "clay"): 0.770, ("atp", "hard"): 0.810, ("atp", "grass"): 0.850,
    ("wta", "clay"): 0.625, ("wta", "hard"): 0.670, ("wta", "grass"): 0.715,
}
ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}


def _clip(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll2_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def _ll4_vec(y4: np.ndarray, probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y4)), y4])


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _last_name(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def paired_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20270101,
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


def eval_roi2_cap8(
    y: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    o1: np.ndarray,
    o2: np.ndarray,
    edge: float = 0.03,
    comm: float = 0.02,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    ok = np.isfinite(y) & np.isfinite(p_mod) & np.isfinite(p_mkt) & np.isfinite(o1) & np.isfinite(o2)
    b1 = ok & ((p_mod - p_mkt) >= edge) & (o1 > 1.01) & (o1 <= max_odds)
    b2 = ok & (((1.0 - p_mod) - (1.0 - p_mkt)) >= edge) & (o2 > 1.01) & (o2 <= max_odds)
    pnl = np.concatenate([
        np.where(y[b1] == 1.0, (o1[b1] - 1.0) * (1.0 - comm), -1.0),
        np.where(y[b2] == 0.0, (o2[b2] - 1.0) * (1.0 - comm), -1.0),
    ])
    if len(pnl) == 0:
        return 0, float("nan")
    return int(len(pnl)), float(np.mean(pnl) * 100.0)


def eval_roi4_cap8(
    y4: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    odds: np.ndarray,
    edge: float = 0.02,
    comm: float = 0.02,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    pnls = []
    for k in range(4):
        b = ((p_mod[:, k] - p_mkt[:, k]) >= edge) & (odds[:, k] > 1.01) & (odds[:, k] <= max_odds)
        if np.any(b):
            pnls.append(np.where(y4[b] == k, (odds[b, k] - 1.0) * (1.0 - comm), -1.0))
    if not pnls:
        return 0, float("nan")
    all_p = np.concatenate(pnls)
    return int(len(all_p)), float(np.mean(all_p) * 100.0)


# =============================================================================
# GENERALIZED ASYMMETRIC 2D-GH PRICER (EXACT < 1e-10 P1 <-> P2 SYMMETRY)
# =============================================================================
def price_asymmetric_2dgh_set_betting(
    p_match_target: np.ndarray | float,
    mu1_prior: np.ndarray | float,
    mu2_prior: np.ndarray | float,
    ep_var_1: np.ndarray | float = 0.04,
    ep_var_2: np.ndarray | float = 0.04,
    sigma_form_1: np.ndarray | float = 0.22,
    sigma_form_2: np.ndarray | float = 0.22,
    rho_form: float = 0.85,
    hold_offset_1: np.ndarray | float = 0.0,
    hold_offset_2: np.ndarray | float = 0.0,
    bisect_w1: np.ndarray | float = 1.0,
    bisect_w2: np.ndarray | float = 1.0,
    best_of: np.ndarray | int = 3,
    n_quad: int = 5,
    n_iter: int = 36,
) -> pd.DataFrame:
    """Generalized exact 2D-GH Bo3/Bo5 Set Betting pricer with asymmetric player parameters.

    Bisects scalar `t` on symmetric interval `[-3.5, +3.5]` with:
      m1(t) = mu1_prior + t * bisect_w1
      m2(t) = mu2_prior - t * bisect_w2
    so that marginal P(P1 wins) == p_match_target to < 1e-9 while preserving
    EXACT (< 1e-10) P1 <-> P2 orientation symmetry.
    """
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=np.float64)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    m1_0 = np.broadcast_to(np.asarray(mu1_prior, dtype=np.float64), (n,))
    m2_0 = np.broadcast_to(np.asarray(mu2_prior, dtype=np.float64), (n,))
    v1 = np.maximum(0.0, np.broadcast_to(np.asarray(ep_var_1, dtype=np.float64), (n,)))
    v2 = np.maximum(0.0, np.broadcast_to(np.asarray(ep_var_2, dtype=np.float64), (n,)))
    sf1 = np.maximum(1e-4, np.broadcast_to(np.asarray(sigma_form_1, dtype=np.float64), (n,)))
    sf2 = np.maximum(1e-4, np.broadcast_to(np.asarray(sigma_form_2, dtype=np.float64), (n,)))
    ho1 = np.broadcast_to(np.asarray(hold_offset_1, dtype=np.float64), (n,))
    ho2 = np.broadcast_to(np.asarray(hold_offset_2, dtype=np.float64), (n,))
    bw1 = np.maximum(1e-6, np.broadcast_to(np.asarray(bisect_w1, dtype=np.float64), (n,)))
    bw2 = np.maximum(1e-6, np.broadcast_to(np.asarray(bisect_w2, dtype=np.float64), (n,)))
    bo = np.broadcast_to(np.asarray(best_of, dtype=int), (n,))
    is5 = bo == 5
    has_ho = bool(np.any(ho1 != 0.0) or np.any(ho2 != 0.0))

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)

    s1 = np.sqrt(np.maximum(v1 + sf1 ** 2, 1e-9))
    s2 = np.sqrt(np.maximum(v2 + sf2 ** 2, 1e-9))
    rho_eff = np.clip(rho_form * (sf1 * sf2) / np.maximum(s1 * s2, 1e-9), -0.99, 0.99)
    a_pos = np.sqrt(0.5 * (1.0 + rho_eff))
    a_neg = np.sqrt(0.5 * (1.0 - rho_eff))

    def _eval_pm(t_vec: np.ndarray) -> np.ndarray:
        m1 = m1_0 + t_vec * bw1
        m2 = m2_0 - t_vec * bw2
        pm_tot = np.zeros(n, dtype=np.float64)
        for i in range(n_quad):
            for j in range(n_quad):
                wij = w[i] * w[j]
                z1 = a_pos * z[i] + a_neg * z[j]
                z2 = a_pos * z[i] - a_neg * z[j]
                p1 = gh.sigmoid_vec(m1 + s1 * z1)
                p2 = gh.sigmoid_vec(m2 + s2 * z2)
                h1 = gh.p_game_vec(p1)
                h2 = gh.p_game_vec(p2)
                if has_ho:
                    h1c = np.clip(h1, 1e-6, 1.0 - 1e-6)
                    h2c = np.clip(h2, 1e-6, 1.0 - 1e-6)
                    h1 = gh.sigmoid_vec(np.log(h1c / (1.0 - h1c)) + ho1)
                    h2 = gh.sigmoid_vec(np.log(h2c / (1.0 - h2c)) + ho2)
                ptb = gh.p_tiebreak_vec(p1, p2)
                p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
                ps = np.clip(p_s1_notb + p_tb_set * ptb, 0.0, 1.0)
                qs = 1.0 - ps
                pm_bo3 = (ps ** 2) * (1.0 + 2.0 * qs)
                if np.any(is5):
                    pm_bo5 = (ps ** 3) * (1.0 + 3.0 * qs + 6.0 * (qs ** 2))
                    pm_tot += wij * np.where(is5, pm_bo5, pm_bo3)
                else:
                    pm_tot += wij * pm_bo3
        return pm_tot

    lo = np.full(n, -3.5, dtype=np.float64)
    hi = np.full(n, 3.5, dtype=np.float64)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = _eval_pm(mid)
        go_up = pm < pt
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    t_star = 0.5 * (lo + hi)

    m1 = m1_0 + t_star * bw1
    m2 = m2_0 - t_star * bw2
    out = {
        "p_match": np.zeros(n),
        "p_2_0": np.zeros(n), "p_2_1": np.zeros(n), "p_1_2": np.zeros(n), "p_0_2": np.zeros(n),
        "p_3_0": np.zeros(n), "p_3_1": np.zeros(n), "p_3_2": np.zeros(n),
        "p_2_3": np.zeros(n), "p_1_3": np.zeros(n), "p_0_3": np.zeros(n),
        "p_straight_sets": np.zeros(n),
        "p_deciding_set": np.zeros(n),
        "p_tiebreak_match": np.zeros(n),
        "exp_total_games": np.zeros(n),
    }
    for i in range(n_quad):
        for j in range(n_quad):
            wij = w[i] * w[j]
            z1 = a_pos * z[i] + a_neg * z[j]
            z2 = a_pos * z[i] - a_neg * z[j]
            p1 = gh.sigmoid_vec(m1 + s1 * z1)
            p2 = gh.sigmoid_vec(m2 + s2 * z2)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            if has_ho:
                h1c = np.clip(h1, 1e-6, 1.0 - 1e-6)
                h2c = np.clip(h2, 1e-6, 1.0 - 1e-6)
                h1 = gh.sigmoid_vec(np.log(h1c / (1.0 - h1c)) + ho1)
                h2 = gh.sigmoid_vec(np.log(h2c / (1.0 - h2c)) + ho2)
            ptb = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, eg_set = dmg._set_dist_vec(h1, h2)
            ps = np.clip(p_s1_notb + p_tb_set * ptb, 0.0, 1.0)
            qs = 1.0 - ps

            p20 = ps ** 2
            p21 = 2.0 * (ps ** 2) * qs
            p12 = 2.0 * ps * (qs ** 2)
            p02 = qs ** 2
            p30 = ps ** 3
            p31 = 3.0 * (ps ** 3) * qs
            p32 = 6.0 * (ps ** 3) * (qs ** 2)
            p23 = 6.0 * (ps ** 2) * (qs ** 3)
            p13 = 3.0 * ps * (qs ** 3)
            p03 = qs ** 3

            pm = np.where(is5, p30 + p31 + p32, p20 + p21)
            p_str = np.where(is5, p30 + p03, p20 + p02)
            p_dec = np.where(is5, p32 + p23, p21 + p12)
            e_sets = np.where(
                is5,
                3.0 * (p30 + p03) + 4.0 * (p31 + p13) + 5.0 * (p32 + p23),
                2.0 * (p20 + p02) + 3.0 * (p21 + p12),
            )
            qtb = 1.0 - p_tb_set
            p_tb_m = np.where(
                is5,
                (p30 + p03) * (1.0 - qtb ** 3) + (p31 + p13) * (1.0 - qtb ** 4) + (p32 + p23) * (1.0 - qtb ** 5),
                (p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3),
            )
            out["p_match"] += wij * pm
            out["p_2_0"] += wij * np.where(is5, 0.0, p20)
            out["p_2_1"] += wij * np.where(is5, 0.0, p21)
            out["p_1_2"] += wij * np.where(is5, 0.0, p12)
            out["p_0_2"] += wij * np.where(is5, 0.0, p02)
            out["p_3_0"] += wij * np.where(is5, p30, 0.0)
            out["p_3_1"] += wij * np.where(is5, p31, 0.0)
            out["p_3_2"] += wij * np.where(is5, p32, 0.0)
            out["p_2_3"] += wij * np.where(is5, p23, 0.0)
            out["p_1_3"] += wij * np.where(is5, p13, 0.0)
            out["p_0_3"] += wij * np.where(is5, p03, 0.0)
            out["p_straight_sets"] += wij * p_str
            out["p_deciding_set"] += wij * p_dec
            out["p_tiebreak_match"] += wij * p_tb_m
            out["exp_total_games"] += wij * (e_sets * eg_set)
    return pd.DataFrame(out)


def price_asymmetric_2dgh_games_and_handicaps(
    p_match_target: np.ndarray | float,
    total_line: np.ndarray | float,
    handicap_p1: np.ndarray | float,
    mu1_prior: np.ndarray | float,
    mu2_prior: np.ndarray | float,
    ep_var_1: np.ndarray | float = 0.04,
    ep_var_2: np.ndarray | float = 0.04,
    sigma_form_1: np.ndarray | float = 0.22,
    sigma_form_2: np.ndarray | float = 0.22,
    rho_form: float = 0.85,
    hold_offset_1: np.ndarray | float = 0.0,
    hold_offset_2: np.ndarray | float = 0.0,
    bisect_w1: np.ndarray | float = 1.0,
    bisect_w2: np.ndarray | float = 1.0,
    best_of: np.ndarray | int = 3,
    n_quad: int = 5,
    n_iter: int = 36,
) -> pd.DataFrame:
    """Generalized exact discrete 2D-GH Total Games O/U & Game Handicap pricer.

    Preserves exact (< 1e-10) P1 <-> P2 orientation symmetry and marginal coherence.
    """
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=np.float64)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    tl = np.broadcast_to(np.asarray(total_line, dtype=np.float64), (n,))
    hc = np.broadcast_to(np.asarray(handicap_p1, dtype=np.float64), (n,))
    m1_0 = np.broadcast_to(np.asarray(mu1_prior, dtype=np.float64), (n,))
    m2_0 = np.broadcast_to(np.asarray(mu2_prior, dtype=np.float64), (n,))
    v1 = np.maximum(0.0, np.broadcast_to(np.asarray(ep_var_1, dtype=np.float64), (n,)))
    v2 = np.maximum(0.0, np.broadcast_to(np.asarray(ep_var_2, dtype=np.float64), (n,)))
    sf1 = np.maximum(1e-4, np.broadcast_to(np.asarray(sigma_form_1, dtype=np.float64), (n,)))
    sf2 = np.maximum(1e-4, np.broadcast_to(np.asarray(sigma_form_2, dtype=np.float64), (n,)))
    ho1 = np.broadcast_to(np.asarray(hold_offset_1, dtype=np.float64), (n,))
    ho2 = np.broadcast_to(np.asarray(hold_offset_2, dtype=np.float64), (n,))
    bw1 = np.maximum(1e-6, np.broadcast_to(np.asarray(bisect_w1, dtype=np.float64), (n,)))
    bw2 = np.maximum(1e-6, np.broadcast_to(np.asarray(bisect_w2, dtype=np.float64), (n,)))
    bo = np.broadcast_to(np.asarray(best_of, dtype=int), (n,))
    is5 = bo == 5
    has_ho = bool(np.any(ho1 != 0.0) or np.any(ho2 != 0.0))

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)

    s1 = np.sqrt(np.maximum(v1 + sf1 ** 2, 1e-9))
    s2 = np.sqrt(np.maximum(v2 + sf2 ** 2, 1e-9))
    rho_eff = np.clip(rho_form * (sf1 * sf2) / np.maximum(s1 * s2, 1e-9), -0.99, 0.99)
    a_pos = np.sqrt(0.5 * (1.0 + rho_eff))
    a_neg = np.sqrt(0.5 * (1.0 - rho_eff))

    def _eval_pm(t_vec: np.ndarray) -> np.ndarray:
        m1 = m1_0 + t_vec * bw1
        m2 = m2_0 - t_vec * bw2
        pm_tot = np.zeros(n, dtype=np.float64)
        for i in range(n_quad):
            for j in range(n_quad):
                wij = w[i] * w[j]
                z1 = a_pos * z[i] + a_neg * z[j]
                z2 = a_pos * z[i] - a_neg * z[j]
                p1 = gh.sigmoid_vec(m1 + s1 * z1)
                p2 = gh.sigmoid_vec(m2 + s2 * z2)
                h1 = gh.p_game_vec(p1)
                h2 = gh.p_game_vec(p2)
                if has_ho:
                    h1c = np.clip(h1, 1e-6, 1.0 - 1e-6)
                    h2c = np.clip(h2, 1e-6, 1.0 - 1e-6)
                    h1 = gh.sigmoid_vec(np.log(h1c / (1.0 - h1c)) + ho1)
                    h2 = gh.sigmoid_vec(np.log(h2c / (1.0 - h2c)) + ho2)
                ptb = gh.p_tiebreak_vec(p1, p2)
                p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
                ps = np.clip(p_s1_notb + p_tb_set * ptb, 0.0, 1.0)
                qs = 1.0 - ps
                pm_bo3 = (ps ** 2) * (1.0 + 2.0 * qs)
                if np.any(is5):
                    pm_bo5 = (ps ** 3) * (1.0 + 3.0 * qs + 6.0 * (qs ** 2))
                    pm_tot += wij * np.where(is5, pm_bo5, pm_bo3)
                else:
                    pm_tot += wij * pm_bo3
        return pm_tot

    lo = np.full(n, -3.5, dtype=np.float64)
    hi = np.full(n, 3.5, dtype=np.float64)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = _eval_pm(mid)
        go_up = pm < pt
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    t_star = 0.5 * (lo + hi)

    m1 = m1_0 + t_star * bw1
    m2 = m2_0 - t_star * bw2

    pmf_tot = np.zeros((n, 66), dtype=np.float64)
    pmf_mrg = np.zeros((n, 61), dtype=np.float64)
    for i in range(n_quad):
        for j in range(n_quad):
            wij = w[i] * w[j]
            z1 = a_pos * z[i] + a_neg * z[j]
            z2 = a_pos * z[i] - a_neg * z[j]
            p1 = gh.sigmoid_vec(m1 + s1 * z1)
            p2 = gh.sigmoid_vec(m2 + s2 * z2)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            if has_ho:
                h1c = np.clip(h1, 1e-6, 1.0 - 1e-6)
                h2c = np.clip(h2, 1e-6, 1.0 - 1e-6)
                h1 = gh.sigmoid_vec(np.log(h1c / (1.0 - h1c)) + ho1)
                h2 = gh.sigmoid_vec(np.log(h2c / (1.0 - h2c)) + ho2)
            ptb = gh.p_tiebreak_vec(p1, p2)

            wt, lt, wm, lm = dmg._set_score_pmf_vec(h1, h2, ptb)
            wt2 = dmg._conv_batch(wt, wt)
            lt2 = dmg._conv_batch(lt, lt)
            wm2 = dmg._conv_batch(wm, wm)
            lm2 = dmg._conv_batch(lm, lm)
            wt2_lt = dmg._conv_batch(wt2, lt)
            lt2_wt = dmg._conv_batch(lt2, wt)
            wm2_lm = dmg._conv_batch(wm2, lm)
            lm2_wm = dmg._conv_batch(lm2, wm)

            bo3_tot = np.zeros((n, 66), dtype=np.float64)
            bo3_tot[:, :27] += wt2 + lt2
            bo3_tot[:, :40] += 2.0 * (wt2_lt + lt2_wt)

            bo3_mrg = np.zeros((n, 61), dtype=np.float64)
            bo3_mrg[:, 18:43] += wm2 + lm2
            bo3_mrg[:, 12:49] += 2.0 * (wm2_lm + lm2_wm)

            if np.any(is5):
                wt3 = dmg._conv_batch(wt2, wt)
                lt3 = dmg._conv_batch(lt2, lt)
                wm3 = dmg._conv_batch(wm2, wm)
                lm3 = dmg._conv_batch(lm2, lm)
                wt3_lt = dmg._conv_batch(wt3, lt)
                lt3_wt = dmg._conv_batch(lt3, wt)
                wm3_lm = dmg._conv_batch(wm3, lm)
                lm3_wm = dmg._conv_batch(lm3, wm)
                wt3_lt2 = dmg._conv_batch(wt3, lt2)
                lt3_wt2 = dmg._conv_batch(lt3, wt2)
                wm3_lm2 = dmg._conv_batch(wm3, lm2)
                lm3_wm2 = dmg._conv_batch(lm3, wm2)

                bo5_tot = np.zeros((n, 66), dtype=np.float64)
                bo5_tot[:, :40] += wt3 + lt3
                bo5_tot[:, :53] += 3.0 * (wt3_lt + lt3_wt)
                bo5_tot[:, :66] += 6.0 * (wt3_lt2 + lt3_wt2)

                bo5_mrg = np.zeros((n, 61), dtype=np.float64)
                bo5_mrg[:, 12:49] += wm3 + lm3
                bo5_mrg[:, 6:55] += 3.0 * (wm3_lm + lm3_wm)
                bo5_mrg[:, 0:61] += 6.0 * (wm3_lm2 + lm3_wm2)

                pmf_tot += wij * np.where(is5[:, None], bo5_tot, bo3_tot)
                pmf_mrg += wij * np.where(is5[:, None], bo5_mrg, bo3_mrg)
            else:
                pmf_tot += wij * bo3_tot
                pmf_mrg += wij * bo3_mrg

    pmf_tot = pmf_tot / np.maximum(pmf_tot.sum(axis=1, keepdims=True), 1e-12)
    pmf_mrg = pmf_mrg / np.maximum(pmf_mrg.sum(axis=1, keepdims=True), 1e-12)

    g_vals = np.arange(66, dtype=np.float64)[None, :]
    m_vals = (np.arange(61, dtype=np.float64) - 30.0)[None, :]

    exp_tot = (pmf_tot * g_vals).sum(axis=1)
    exp_mrg = (pmf_mrg * m_vals).sum(axis=1)

    p_over = (pmf_tot * (g_vals > tl[:, None] + 1e-9)).sum(axis=1)
    p_push_tot = (pmf_tot * (np.abs(g_vals - tl[:, None]) <= 1e-9)).sum(axis=1)
    p_over_ex_push = p_over / np.maximum(1.0 - p_push_tot, 1e-12)

    p_cov = (pmf_mrg * (m_vals + hc[:, None] > 1e-9)).sum(axis=1)
    p_push_hc = (pmf_mrg * (np.abs(m_vals + hc[:, None]) <= 1e-9)).sum(axis=1)
    p_cov_ex_push = p_cov / np.maximum(1.0 - p_push_hc, 1e-12)

    return pd.DataFrame({
        "p_match": pt,
        "exp_total_games": exp_tot,
        "p_over_games": p_over_ex_push,
        "p_under_games": 1.0 - p_over_ex_push,
        "p_push_games": p_push_tot,
        "exp_game_margin": exp_mrg,
        "p_cover_handicap": p_cov_ex_push,
        "p_push_handicap": p_push_hc,
    })


def verify_symmetry_and_theorem1() -> None:
    """Assert exact (< 1e-10) P1 <-> P2 symmetry and verify Theorem 1 (additive bisection invariance)."""
    # 1. Full asymmetric symmetry test (different mu1/mu2, ep_var, sigma_form, hold_offset, bisect_w)
    pt = np.array([0.67, 0.33, 0.50])
    m1 = np.array([0.82, 0.41, 0.72])
    m2 = np.array([0.41, 0.82, 0.54])
    v1 = np.array([0.055, 0.025, 0.060])
    v2 = np.array([0.025, 0.055, 0.030])
    sf1 = np.array([0.24, 0.19, 0.25])
    sf2 = np.array([0.19, 0.24, 0.20])
    ho1 = np.array([0.14, -0.09, 0.12])
    ho2 = np.array([-0.09, 0.14, -0.08])
    bw1 = np.array([0.65, 0.35, 0.60])
    bw2 = np.array([0.35, 0.65, 0.40])

    sb_ab = price_asymmetric_2dgh_set_betting(
        pt[:2], m1[:2], m2[:2], ep_var_1=v1[:2], ep_var_2=v2[:2],
        sigma_form_1=sf1[:2], sigma_form_2=sf2[:2], hold_offset_1=ho1[:2], hold_offset_2=ho2[:2],
        bisect_w1=bw1[:2], bisect_w2=bw2[:2], best_of=3,
    )
    assert abs(sb_ab["p_match"].iloc[0] - 0.67) < 1e-8
    assert abs(sb_ab["p_2_0"].iloc[0] - sb_ab["p_0_2"].iloc[1]) < 1e-10
    assert abs(sb_ab["p_2_1"].iloc[0] - sb_ab["p_1_2"].iloc[1]) < 1e-10
    assert abs(sb_ab["p_tiebreak_match"].iloc[0] - sb_ab["p_tiebreak_match"].iloc[1]) < 1e-10
    assert abs(sb_ab["exp_total_games"].iloc[0] - sb_ab["exp_total_games"].iloc[1]) < 1e-10

    gh_ab = price_asymmetric_2dgh_games_and_handicaps(
        pt[:2], total_line=22.5, handicap_p1=np.array([-2.5, 2.5]),
        mu1_prior=m1[:2], mu2_prior=m2[:2], ep_var_1=v1[:2], ep_var_2=v2[:2],
        sigma_form_1=sf1[:2], sigma_form_2=sf2[:2], hold_offset_1=ho1[:2], hold_offset_2=ho2[:2],
        bisect_w1=bw1[:2], bisect_w2=bw2[:2], best_of=3,
    )
    assert abs(gh_ab["exp_total_games"].iloc[0] - gh_ab["exp_total_games"].iloc[1]) < 1e-10
    assert abs(gh_ab["p_over_games"].iloc[0] - gh_ab["p_over_games"].iloc[1]) < 1e-10
    assert abs(gh_ab["exp_game_margin"].iloc[0] + gh_ab["exp_game_margin"].iloc[1]) < 1e-10
    assert abs(gh_ab["p_cover_handicap"].iloc[0] - (1.0 - gh_ab["p_cover_handicap"].iloc[1])) < 1e-10

    # Also Bo5 symmetry
    gh5 = price_asymmetric_2dgh_games_and_handicaps(
        pt[:2], total_line=38.5, handicap_p1=np.array([-4.5, 4.5]),
        mu1_prior=m1[:2], mu2_prior=m2[:2], ep_var_1=v1[:2], ep_var_2=v2[:2],
        sigma_form_1=sf1[:2], sigma_form_2=sf2[:2], hold_offset_1=ho1[:2], hold_offset_2=ho2[:2],
        bisect_w1=bw1[:2], bisect_w2=bw2[:2], best_of=5,
    )
    assert abs(gh5["p_over_games"].iloc[0] - gh5["p_over_games"].iloc[1]) < 1e-10
    assert abs(gh5["p_cover_handicap"].iloc[0] - (1.0 - gh5["p_cover_handicap"].iloc[1])) < 1e-10

    # 2. Theorem 1 verification: with symmetric (v1==v2, sf1==sf2, ho1==ho2==0, bw1==bw2==1),
    # seeding from asymmetric (mu1_prior, mu2_prior) is mathematically identical to seeding from
    # scalar mu_pair = 0.5 * (mu1_prior + mu2_prior) once bisected to exact p_match_target!
    mu_pair = 0.5 * (m1[:1] + m2[:1])
    sb_asym_eq = price_asymmetric_2dgh_set_betting(pt[:1], m1[:1], m2[:1], best_of=3)
    sb_pair_eq = price_asymmetric_2dgh_set_betting(pt[:1], mu_pair, mu_pair, best_of=3)
    max_diff_t1 = float(np.max(np.abs(
        sb_asym_eq[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values
        - sb_pair_eq[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values
    )))
    assert max_diff_t1 < 1e-9, f"Theorem 1 check failed: max_diff={max_diff_t1}"
    print(f"[PASS] Exact <1e-10 P1<->P2 symmetry (Bo3 & Bo5) + Theorem 1 verified (max_diff={max_diff_t1:.2e})", flush=True)


# =============================================================================
# STRICTLY CAUSAL SERVE/RETURN FEATURE BUILDER (PRODUCTION SIGN CONVENTION)
# =============================================================================
def build_causal_serve_return_archive(tour: str, min_year: int = 2018) -> pd.DataFrame:
    """Single-pass strictly causal serve/return state using ridge_tennis_ratings.py sign convention:
      logit(spw_i_vs_j) = beta_s + (a_i + as_i) - (b_j + bs_j)
      where a_i > 0 = strong server, b_j > 0 = strong returner.

    Uses deferred date-boundary flush for tournament CPI SPW so concurrent matches on the same
    tournament date NEVER leak into one another.
    """
    df = esb.load_tour_archive(tour, min_year=min_year)
    n = len(df)
    mean_ace = TOUR_MEAN_ACE[tour]

    # Opponent- & surface-adjusted Kalman Serve/Return (a_i > 0 server, b_i > 0 returner)
    srv_a: dict[str, float] = {}
    srv_av: dict[str, float] = {}
    ret_b: dict[str, float] = {}
    ret_bv: dict[str, float] = {}
    srv_as: dict[tuple[str, str], float] = {}
    ret_bs: dict[tuple[str, str], float] = {}
    sr_d: dict[str, int] = {}
    sr_n: dict[str, int] = {}

    # Raw surface-adjusted SPW / RPW / Ace / Non-i.i.d. Hold EWMAs
    raw_spw: dict[str, float] = {}
    raw_rpw: dict[str, float] = {}
    raw_n: dict[str, float] = {}
    ace_ewm: dict[str, float] = {}
    ace_n: dict[str, float] = {}
    h_nid_ewm: dict[str, float] = {}
    h_nid_n: dict[str, float] = {}
    h_adj_ewm: dict[str, float] = {}
    h_adj_n: dict[str, float] = {}

    # Strictly prior-date tournament CPI SPW accumulator (flushed only when date advances!)
    t_spw_sum: dict[tuple[str, str], float] = {}
    t_spw_cnt: dict[tuple[str, str], int] = {}
    pending_cpi: list[tuple[tuple[str, str], float]] = []
    prev_day: int | None = None

    # Strictly causal Online Adaptive Kalman (for Full-Model arm verification)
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

    w_sv = df["w_svpt"].values
    w_1w = df["w_1stWon"].values
    w_2w = df["w_2ndWon"].values
    w_ac = df["w_ace"].values
    w_sg = df["w_SvGms"].values
    w_bf = df["w_bpFaced"].values
    w_bs = df["w_bpSaved"].values
    l_sv = df["l_svpt"].values
    l_1w = df["l_1stWon"].values
    l_2w = df["l_2ndWon"].values
    l_ac = df["l_ace"].values
    l_sg = df["l_SvGms"].values
    l_bf = df["l_bpFaced"].values
    l_bs = df["l_bpSaved"].values

    # Pre-match output arrays (oriented to winner=1, loser=2 in archive)
    sr1_arr = np.empty(n, dtype=np.float64)       # (a_w + as_w) - (b_l + bs_l)
    sr2_arr = np.empty(n, dtype=np.float64)       # (a_l + as_l) - (b_w + bs_w)
    v1_arr = np.empty(n, dtype=np.float64)        # var(a_w) + var(b_l)
    v2_arr = np.empty(n, dtype=np.float64)        # var(a_l) + var(b_w)
    skew_w_arr = np.empty(n, dtype=np.float64)    # (a_w + as_w) - (b_w + bs_w)
    skew_l_arr = np.empty(n, dtype=np.float64)    # (a_l + as_l) - (b_l + bs_l)
    raw_spw_w_arr = np.empty(n, dtype=np.float64)
    raw_rpw_w_arr = np.empty(n, dtype=np.float64)
    raw_spw_l_arr = np.empty(n, dtype=np.float64)
    raw_rpw_l_arr = np.empty(n, dtype=np.float64)
    ace_w_arr = np.empty(n, dtype=np.float64)
    ace_l_arr = np.empty(n, dtype=np.float64)
    h_nid_w_arr = np.empty(n, dtype=np.float64)
    h_nid_l_arr = np.empty(n, dtype=np.float64)
    h_adj_w_arr = np.empty(n, dtype=np.float64)
    h_adj_l_arr = np.empty(n, dtype=np.float64)
    cpi_spw_arr = np.empty(n, dtype=np.float64)
    has_cpi_arr = np.zeros(n, dtype=bool)
    p_kal_arr = np.empty(n, dtype=np.float64)
    obs_spw_arr = np.full(n, np.nan, dtype=np.float64)
    obs_spw_w_arr = np.full(n, np.nan, dtype=np.float64)
    obs_spw_l_arr = np.full(n, np.nan, dtype=np.float64)

    sr_q_day = 0.000035
    sr_q_match = 0.0010
    sr_p0 = 0.075

    for i in range(n):
        w, l, s, t, d = wns[i], lns[i], surfs[i], tiers[i], int(dts[i])

        # Flush deferred CPI updates only when calendar date strictly advances (ZERO same-date CPI leakage!)
        if prev_day is not None and d > prev_day and pending_cpi:
            for ck_p, mspw_p in pending_cpi:
                t_spw_sum[ck_p] = t_spw_sum.get(ck_p, 0.0) + mspw_p
                t_spw_cnt[ck_p] = t_spw_cnt.get(ck_p, 0) + 1
            pending_cpi.clear()
        prev_day = d

        base_s = BASE_SPW_TOUR_SURF[(tour, s)]
        beta_s = math.log(base_s / (1.0 - base_s))
        hp_s = SURF_HOLD_PRIOR[(tour, s)]
        tn = tnames[i]

        # 1. Pre-match causal CPI
        tc = t_spw_cnt.get((tn, s), 0)
        ts = t_spw_sum.get((tn, s), 0.0)
        if tc >= 10:
            cpi_spw_arr[i] = (ts + 40.0 * base_s) / (tc + 40.0)
            has_cpi_arr[i] = True
        else:
            cpi_spw_arr[i] = base_s
            has_cpi_arr[i] = False

        # 2. Pre-match causal Kalman Serve/Return (a_i > 0 strong server, b_i > 0 strong returner)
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

        a_w_tot, b_w_tot = sa_w + sas_w, rb_w + rbs_w
        a_l_tot, b_l_tot = sa_l + sas_l, rb_l + rbs_l

        sr1 = a_w_tot - b_l_tot
        sr2 = a_l_tot - b_w_tot
        d1_m = beta_s + sr1
        d2_m = beta_s + sr2
        d1_v = sav_w + rbv_l
        d2_v = sav_l + rbv_w

        sr1_arr[i] = sr1
        sr2_arr[i] = sr2
        v1_arr[i] = d1_v
        v2_arr[i] = d2_v
        skew_w_arr[i] = a_w_tot - b_w_tot
        skew_l_arr[i] = a_l_tot - b_l_tot

        # 3. Pre-match raw EB-shrunk SPW/RPW, Ace, Non-i.i.d. Hold excess, Hold adj
        nr_w, nr_l = raw_n.get(w, 0.0), raw_n.get(l, 0.0)
        raw_spw_w_arr[i] = (nr_w / (nr_w + 10.0)) * raw_spw.get(w, 0.0)
        raw_rpw_w_arr[i] = (nr_w / (nr_w + 10.0)) * raw_rpw.get(w, 0.0)
        raw_spw_l_arr[i] = (nr_l / (nr_l + 10.0)) * raw_spw.get(l, 0.0)
        raw_rpw_l_arr[i] = (nr_l / (nr_l + 10.0)) * raw_rpw.get(l, 0.0)

        na_w, na_l = ace_n.get(w, 0.0), ace_n.get(l, 0.0)
        ace_w_arr[i] = (na_w / (na_w + 8.0)) * (ace_ewm.get(w, mean_ace) - mean_ace)
        ace_l_arr[i] = (na_l / (na_l + 8.0)) * (ace_ewm.get(l, mean_ace) - mean_ace)

        nh_w, nh_l = h_nid_n.get(w, 0.0), h_nid_n.get(l, 0.0)
        h_nid_w_arr[i] = (nh_w / (nh_w + 15.0)) * h_nid_ewm.get(w, 0.0)
        h_nid_l_arr[i] = (nh_l / (nh_l + 15.0)) * h_nid_ewm.get(l, 0.0)

        nha_w, nha_l = h_adj_n.get(w, 0.0), h_adj_n.get(l, 0.0)
        h_adj_w_arr[i] = (nha_w / (nha_w + 10.0)) * h_adj_ewm.get(w, 0.0)
        h_adj_l_arr[i] = (nha_l / (nha_l + 10.0)) * h_adj_ewm.get(l, 0.0)

        # 4. Pre-match causal Kalman win prob
        prior_k = 0.40 if t == "main" else -0.25
        if w in kal_mu:
            mw = kal_mu[w]
            pw = min(1.20, kal_p[w] + ev7.KALMAN_Q_DAY * max(0, d - kal_d[w])) + ev7.KALMAN_Q_MATCH
        else:
            mw, pw = prior_k, ev7.KALMAN_P0
        if l in kal_mu:
            ml = kal_mu[l]
            pl = min(1.20, kal_p[l] + ev7.KALMAN_Q_DAY * max(0, d - kal_d[l])) + ev7.KALMAN_Q_MATCH
        else:
            ml, pl = prior_k, ev7.KALMAN_P0
        sw_k, sl_k = kal_smu.get((w, s), 0.0), kal_smu.get((l, s), 0.0)
        v_tot = pw + pl
        eta = ((mw - ml) + 0.35 * (sw_k - sl_k)) / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)
        pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta))))
        p_kal_arr[i] = pk

        # --- POST-MATCH STRICTLY CAUSAL UPDATES ---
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

        if np.isfinite(w_sv[i]) and np.isfinite(l_sv[i]) and w_sv[i] >= 20 and l_sv[i] >= 20:
            spw_w = (w_1w[i] + w_2w[i]) / w_sv[i]
            spw_l = (l_1w[i] + l_2w[i]) / l_sv[i]
            if np.isfinite(spw_w) and np.isfinite(spw_l) and 0.15 <= spw_w <= 0.95 and 0.15 <= spw_l <= 0.95:
                m_spw = (w_1w[i] + w_2w[i] + l_1w[i] + l_2w[i]) / (w_sv[i] + l_sv[i])
                obs_spw_arr[i] = m_spw
                obs_spw_w_arr[i] = spw_w
                obs_spw_l_arr[i] = spw_l
                pending_cpi.append(((tn, s), float(m_spw)))

                p1_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d1_m))))
                p2_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d2_m))))
                n1_eff = min(float(w_sv[i]), 90.0) * 0.25
                n2_eff = min(float(l_sv[i]), 90.0) * 0.25
                r1_inv = n1_eff * max(0.08, p1_hat * (1.0 - p1_hat))
                r2_inv = n2_eff * max(0.08, p2_hat * (1.0 - p2_hat))
                den1 = 1.0 + d1_v * r1_inv
                den2 = 1.0 + d2_v * r2_inv
                e1, e2 = spw_w - p1_hat, spw_l - p2_hat

                # Production sign convention: server a_i UP (+e), returner b_j DOWN (-e)
                srv_a[w] = max(-0.85, min(0.85, sa_w + (sav_w * n1_eff / den1) * e1))
                ret_b[l] = max(-0.85, min(0.85, rb_l - (rbv_l * n1_eff / den1) * e1))
                srv_a[l] = max(-0.85, min(0.85, sa_l + (sav_l * n2_eff / den2) * e2))
                ret_b[w] = max(-0.85, min(0.85, rb_w - (rbv_w * n2_eff / den2) * e2))
                srv_av[w] = max(0.004, sav_w * (1.0 - (sav_w * r1_inv) / den1))
                ret_bv[l] = max(0.004, rbv_l * (1.0 - (rbv_l * r1_inv) / den1))
                srv_av[l] = max(0.004, sav_l * (1.0 - (sav_l * r2_inv) / den2))
                ret_bv[w] = max(0.004, rbv_w * (1.0 - (rbv_w * r2_inv) / den2))
                sr_d[w], sr_d[l] = d, d
                sr_n[w] = sr_n.get(w, 0) + 1
                sr_n[l] = sr_n.get(l, 0) + 1

                srv_as[(w, s)] = max(-0.35, min(0.35, 0.96 * sas_w + 0.14 * e1))
                ret_bs[(l, s)] = max(-0.35, min(0.35, 0.96 * rbs_l - 0.14 * e1))
                srv_as[(l, s)] = max(-0.35, min(0.35, 0.96 * sas_l + 0.14 * e2))
                ret_bs[(w, s)] = max(-0.35, min(0.35, 0.96 * rbs_w - 0.14 * e2))

                # Raw surface-adjusted SPW & RPW EWMAs
                for u, spw_o, rpw_o in ((w, spw_w - base_s, (1.0 - spw_l) - (1.0 - base_s)),
                                        (l, spw_l - base_s, (1.0 - spw_w) - (1.0 - base_s))):
                    pn = raw_n.get(u, 0.0)
                    a_r = 0.08 if pn >= 12.0 else 1.0 / (pn + 1.0)
                    raw_spw[u] = (1.0 - a_r) * raw_spw.get(u, 0.0) + a_r * spw_o
                    raw_rpw[u] = (1.0 - a_r) * raw_rpw.get(u, 0.0) + a_r * rpw_o
                    raw_n[u] = pn + 1.0

                if np.isfinite(w_ac[i]) and np.isfinite(l_ac[i]):
                    for u, ac_r in ((w, float(w_ac[i]) / float(w_sv[i])), (l, float(l_ac[i]) / float(l_sv[i]))):
                        pn = ace_n.get(u, 0.0)
                        a_a = 0.10 if pn >= 10.0 else 1.0 / (pn + 1.0)
                        ace_ewm[u] = (1.0 - a_a) * ace_ewm.get(u, mean_ace) + a_a * ac_r
                        ace_n[u] = pn + 1.0

                if (
                    np.isfinite(w_sg[i]) and w_sg[i] >= 4 and np.isfinite(w_bf[i]) and np.isfinite(w_bs[i])
                    and np.isfinite(l_sg[i]) and l_sg[i] >= 4 and np.isfinite(l_bf[i]) and np.isfinite(l_bs[i])
                ):
                    hw_o = float(np.clip(1.0 - max(0.0, w_bf[i] - w_bs[i]) / w_sg[i], 0.05, 0.98))
                    hl_o = float(np.clip(1.0 - max(0.0, l_bf[i] - l_bs[i]) / l_sg[i], 0.05, 0.98))
                    hg_w = float(np.clip(gh.p_game_vec(np.array([spw_w]))[0], 0.05, 0.98))
                    hg_l = float(np.clip(gh.p_game_vec(np.array([spw_l]))[0], 0.05, 0.98))
                    nid_w = math.log(hw_o / (1.0 - hw_o)) - math.log(hg_w / (1.0 - hg_w))
                    nid_l = math.log(hl_o / (1.0 - hl_o)) - math.log(hg_l / (1.0 - hg_l))
                    for u, val in ((w, nid_w), (l, nid_l)):
                        pn = h_nid_n.get(u, 0.0)
                        a_h = 0.08 if pn >= 12.0 else 1.0 / (pn + 1.0)
                        h_nid_ewm[u] = (1.0 - a_h) * h_nid_ewm.get(u, 0.0) + a_h * max(-1.5, min(1.5, val))
                        h_nid_n[u] = pn + 1.0
                    for u, hex_v in ((w, hw_o - hp_s), (l, hl_o - hp_s)):
                        pn = h_adj_n.get(u, 0.0)
                        a_ha = 0.10 if pn >= 10.0 else 1.0 / (pn + 1.0)
                        h_adj_ewm[u] = (1.0 - a_ha) * h_adj_ewm.get(u, 0.0) + a_ha * hex_v
                        h_adj_n[u] = pn + 1.0

    out = df[["dt", "tour", "src_tier", "tourney_name", "tourney_level", "surf", "indoor_flag",
              "w_norm", "l_norm", "w_last", "l_last", "k_pair", "round_str", "best_of", "score"]].copy()
    out["spw_surf"] = [BASE_SPW_TOUR_SURF[(tour, s)] for s in surfs]
    out["cpi_spw"] = cpi_spw_arr
    out["has_cpi"] = has_cpi_arr
    # Environment SPW: causal CPI if >=10 prior matches else surface (+ ATP indoor hard bump)
    ind_lgt = np.where((tour == "atp") & (ind > 0) & (surfs == "hard") & (~has_cpi_arr), ev7.ATP_INDOOR_HARD_SPW_LOGIT_BUMP, 0.0)
    out["spw_env"] = np.clip(_sigmoid(_logit(np.where(has_cpi_arr, np.clip(cpi_spw_arr, 0.48, 0.72), out["spw_surf"].values)) + ind_lgt), 0.48, 0.74)
    out["sr1_w"] = sr1_arr
    out["sr2_l"] = sr2_arr
    out["pair_sr_shift"] = 0.5 * (sr1_arr + sr2_arr)
    out["v1_w"] = v1_arr
    out["v2_l"] = v2_arr
    out["skew_w"] = skew_w_arr
    out["skew_l"] = skew_l_arr
    out["raw_spw_w"] = raw_spw_w_arr
    out["raw_rpw_w"] = raw_rpw_w_arr
    out["raw_spw_l"] = raw_spw_l_arr
    out["raw_rpw_l"] = raw_rpw_l_arr
    out["pair_raw_spw_rpw"] = 0.5 * ((raw_spw_w_arr - raw_rpw_l_arr) + (raw_spw_l_arr - raw_rpw_w_arr))
    out["ace_w"] = ace_w_arr
    out["ace_l"] = ace_l_arr
    out["pair_ace"] = 0.5 * (ace_w_arr + ace_l_arr)
    out["h_nid_w"] = h_nid_w_arr
    out["h_nid_l"] = h_nid_l_arr
    out["h_adj_w"] = h_adj_w_arr
    out["h_adj_l"] = h_adj_l_arr
    out["pair_hold_adj"] = 0.5 * (h_adj_w_arr + h_adj_l_arr)
    out["p_kal"] = p_kal_arr
    out["obs_spw"] = obs_spw_arr
    out["obs_spw_w"] = obs_spw_w_arr
    out["obs_spw_l"] = obs_spw_l_arr
    return out


def fit_historical_spw_calibrators(arch: pd.DataFrame, cutoff_date: pd.Timestamp) -> dict[str, dict[str, Any]]:
    """Fit causal pair_spw logit slope and multi-feature Ridge STRICTLY on historical matches < cutoff_date."""
    cal: dict[str, dict[str, Any]] = {}
    feats = ["pair_sr_shift", "pair_raw_spw_rpw", "pair_ace", "pair_hold_adj"]
    for tour in ("atp", "wta"):
        sub = arch[
            (arch["tour"] == tour)
            & (arch["dt"] >= pd.Timestamp("2019-01-01"))
            & (arch["dt"] < cutoff_date)
            & arch["obs_spw"].notna()
        ].copy()
        assert sub["dt"].max() < cutoff_date, "Historical SPW calibration leakage!"
        y_lgt = _logit(np.clip(sub["obs_spw"].values, 0.25, 0.88))
        env_lgt = _logit(sub["spw_env"].values)
        resid = y_lgt - env_lgt

        # 1-parameter OLS slope on pair_sr_shift
        x_sr = sub["pair_sr_shift"].values
        w_sr = float(np.dot(x_sr, resid) / max(np.dot(x_sr, x_sr), 1e-9))
        w_sr = float(np.clip(w_sr, 0.0, 1.5))

        # Multi-feature Ridge on (pair_sr_shift, pair_raw_spw_rpw, pair_ace, pair_hold_adj)
        X = sub[feats].fillna(0.0).values.astype(np.float64)
        reg = Ridge(alpha=50.0, fit_intercept=False)
        reg.fit(X, resid)

        r2_env = 1.0 - float(np.var(resid) / np.var(y_lgt))
        r2_sr = 1.0 - float(np.var(resid - w_sr * x_sr) / np.var(y_lgt))
        r2_full = 1.0 - float(np.var(resid - reg.predict(X)) / np.var(y_lgt))

        cal[tour] = {
            "n_hist": int(len(sub)),
            "w_sr_hist": w_sr,
            "ridge_feats": feats,
            "ridge_coef": [float(v) for v in reg.coef_],
            "r2_env": r2_env,
            "r2_sr": r2_sr,
            "r2_full": r2_full,
        }
    return cal


def _orient_features_p1_p2(df: pd.DataFrame, p1_is_winner: np.ndarray) -> pd.DataFrame:
    """Orient all player-specific features cleanly to (P1, P2)."""
    w_is_1 = np.asarray(p1_is_winner, dtype=bool)
    out = df.copy()
    out["sr1_p1"] = np.where(w_is_1, df["sr1_w"].values, df["sr2_l"].values)
    out["sr2_p2"] = np.where(w_is_1, df["sr2_l"].values, df["sr1_w"].values)
    out["v1_p1"] = np.where(w_is_1, df["v1_w"].values, df["v2_l"].values)
    out["v2_p2"] = np.where(w_is_1, df["v2_l"].values, df["v1_w"].values)
    out["skew_p1"] = np.where(w_is_1, df["skew_w"].values, df["skew_l"].values)
    out["skew_p2"] = np.where(w_is_1, df["skew_l"].values, df["skew_w"].values)
    out["h_nid_p1"] = np.where(w_is_1, df["h_nid_w"].values, df["h_nid_l"].values)
    out["h_nid_p2"] = np.where(w_is_1, df["h_nid_l"].values, df["h_nid_w"].values)
    out["skew_diff_p1"] = out["skew_p1"].values - out["skew_p2"].values
    out["skew_clash"] = np.abs(out["skew_diff_p1"].values)
    return out


# =============================================================================
# CANDIDATE COMPUTATION HELPER
# =============================================================================
def _build_pair_mu_arrays(df: pd.DataFrame, hist_cal: dict[str, dict[str, Any]], tune_w_sr: dict[str, float]) -> dict[str, np.ndarray]:
    tours = df["tour"].values
    is_atp = tours == "atp"
    mu_surf = _logit(df["spw_surf"].values)
    mu_env = _logit(df["spw_env"].values)
    psr = df["pair_sr_shift"].values

    # M0c Current Prod v7.2: ATP w_sr=0.85, WTA w_sr=0.0
    mu_prod = np.clip(mu_env + np.where(is_atp, 0.85, 0.0) * psr, _logit(0.48), _logit(0.74))

    # A1: Historical SPW-calibrated 1-param SR for BOTH ATP & WTA
    w_hist = np.where(is_atp, hist_cal["atp"]["w_sr_hist"], hist_cal["wta"]["w_sr_hist"])
    mu_a1_hist = np.clip(mu_env + w_hist * psr, _logit(0.48), _logit(0.74))

    # A1b: Historical SPW-calibrated Multi-Feature Ridge (SR + Raw SPW/RPW + Ace + Hold)
    feats = hist_cal["atp"]["ridge_feats"]
    X = df[feats].fillna(0.0).values.astype(np.float64)
    sh_atp = X @ np.asarray(hist_cal["atp"]["ridge_coef"], dtype=np.float64)
    sh_wta = X @ np.asarray(hist_cal["wta"]["ridge_coef"], dtype=np.float64)
    mu_a1_full = np.clip(mu_env + np.where(is_atp, sh_atp, sh_wta), _logit(0.48), _logit(0.74))

    # A2: Tune-NLL-calibrated 1-param w_sr per tour
    w_tune = np.where(is_atp, tune_w_sr["atp"], tune_w_sr["wta"])
    mu_a2_tune = np.clip(mu_env + w_tune * psr, _logit(0.48), _logit(0.74))

    return {
        "mu_surf": mu_surf,
        "mu_env": mu_env,
        "mu_prod": mu_prod,
        "mu_a1_hist": mu_a1_hist,
        "mu_a1_full": mu_a1_full,
        "mu_a2_tune": mu_a2_tune,
    }


def _tune_market_params_strict(
    df_tune: pd.DataFrame,
    market_kind: str,
    p_anchor_col: str,
    hist_cal: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Fit ALL market-specific shrinkage/asymmetry parameters STRICTLY on Tune split."""
    n = len(df_tune)
    tours = df_tune["tour"].values
    pm = df_tune[p_anchor_col].values.astype(np.float64)
    bo = df_tune["best_of_eff"].values.astype(int) if "best_of_eff" in df_tune.columns else np.full(n, 3, dtype=int)
    mu_env = _logit(df_tune["spw_env"].values)
    psr = df_tune["pair_sr_shift"].values

    def _loss_from_params(
        sub_idx: np.ndarray,
        mu1: np.ndarray,
        mu2: np.ndarray,
        v1: np.ndarray | float = 0.04,
        v2: np.ndarray | float = 0.04,
        sf1: np.ndarray | float = 0.22,
        sf2: np.ndarray | float = 0.22,
        ho1: np.ndarray | float = 0.0,
        ho2: np.ndarray | float = 0.0,
        bw1: np.ndarray | float = 1.0,
        bw2: np.ndarray | float = 1.0,
    ) -> float:
        sub = df_tune.iloc[sub_idx]
        pm_s = pm[sub_idx]
        bo_s = bo[sub_idx]
        if market_kind == "SET_BETTING":
            res = price_asymmetric_2dgh_set_betting(
                pm_s, mu1, mu2, ep_var_1=v1, ep_var_2=v2,
                sigma_form_1=sf1, sigma_form_2=sf2, hold_offset_1=ho1, hold_offset_2=ho2,
                bisect_w1=bw1, bisect_w2=bw2, best_of=bo_s, n_iter=24,
            )
            pm4 = res[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values
            return float(np.mean(_ll4_vec(sub["y4"].values.astype(int), pm4)))
        else:
            res = price_asymmetric_2dgh_games_and_handicaps(
                pm_s, sub["tl_s1"].values, sub["hc_s1"].values, mu1, mu2,
                ep_var_1=v1, ep_var_2=v2, sigma_form_1=sf1, sigma_form_2=sf2,
                hold_offset_1=ho1, hold_offset_2=ho2, bisect_w1=bw1, bisect_w2=bw2,
                best_of=bo_s, n_iter=24,
            )
            col = "p_over_games" if market_kind == "COMBINED_TOTAL" else "p_cover_handicap"
            return float(np.mean(_ll2_vec(sub["side1_won"].values.astype(np.float64), res[col].values)))

    # 1. Tune A2: 1-param w_sr per tour (regularized lightly toward hist_cal w_sr_hist)
    tune_w_sr: dict[str, float] = {}
    for tour in ("atp", "wta"):
        idx = np.where(tours == tour)[0]
        if len(idx) < 40:
            tune_w_sr[tour] = hist_cal[tour]["w_sr_hist"]
            continue
        w_prior = hist_cal[tour]["w_sr_hist"]
        def obj_a2(x: np.ndarray) -> float:
            w_v = float(np.clip(x[0], 0.0, 1.5))
            mu_p = np.clip(mu_env[idx] + w_v * psr[idx], _logit(0.48), _logit(0.74))
            return _loss_from_params(idx, mu_p, mu_p) + 0.0005 * ((w_v - w_prior) ** 2)
        res = minimize(obj_a2, np.array([w_prior]), method="Nelder-Mead", options={"maxiter": 35, "xatol": 0.02})
        tune_w_sr[tour] = float(np.clip(res.x[0], 0.0, 1.5))

    # Precompute A1_Hist mu_pair for B-candidates
    mu_a1 = np.clip(
        mu_env + np.where(tours == "atp", hist_cal["atp"]["w_sr_hist"], hist_cal["wta"]["w_sr_hist"]) * psr,
        _logit(0.48), _logit(0.74),
    )
    all_idx = np.arange(n)

    # 2. Tune B1: MAP asymmetric epistemic variance scale c_ep in [0, 1.5]
    # v1_eff = 0.04 + c_ep * (v1_p1 - 0.05), clipped to [0.005, 0.25]; bw1 = v1_eff / (v1_eff + v2_eff)
    w_sr_vec = np.where(tours == "atp", hist_cal["atp"]["w_sr_hist"], hist_cal["wta"]["w_sr_hist"])
    mu1_prior_b1 = np.clip(mu_env + w_sr_vec * df_tune["sr1_p1"].values, _logit(0.44), _logit(0.78))
    mu2_prior_b1 = np.clip(mu_env + w_sr_vec * df_tune["sr2_p2"].values, _logit(0.44), _logit(0.78))
    v1_raw = df_tune["v1_p1"].values
    v2_raw = df_tune["v2_p2"].values

    def obj_b1(x: np.ndarray) -> float:
        c_ep = float(np.clip(x[0], 0.0, 1.5))
        v1_e = np.clip(0.04 + c_ep * (v1_raw - 0.05), 0.005, 0.25)
        v2_e = np.clip(0.04 + c_ep * (v2_raw - 0.05), 0.005, 0.25)
        w1_e = 2.0 * v1_e / np.maximum(v1_e + v2_e, 1e-6)
        w2_e = 2.0 * v2_e / np.maximum(v1_e + v2_e, 1e-6)
        return _loss_from_params(all_idx, mu1_prior_b1, mu2_prior_b1, v1=v1_e, v2=v2_e, bw1=w1_e, bw2=w2_e) + 0.0005 * (c_ep ** 2)

    r_b1 = minimize(obj_b1, np.array([0.4]), method="Nelder-Mead", options={"maxiter": 30, "xatol": 0.03})
    c_ep_opt = float(np.clip(r_b1.x[0], 0.0, 1.5))

    # 3. Tune B2: Asymmetric serve-botness volatility (c_sd) + clash (c_clash) + fav-servebot (c_fav_bot)
    sk1 = df_tune["skew_p1"].values
    sk2 = df_tune["skew_p2"].values
    clash = df_tune["skew_clash"].values
    fav_sk = _logit(pm) * df_tune["skew_diff_p1"].values

    def obj_b2(x: np.ndarray) -> float:
        c_sd = float(np.clip(x[0], -1.0, 1.0))
        c_cl = float(np.clip(x[1], -0.5, 0.5))
        c_fb = float(np.clip(x[2], -0.3, 0.3))
        sf1_e = np.clip(0.22 * np.exp(np.clip(c_sd * sk1, -0.6, 0.6)), 0.08, 0.42)
        sf2_e = np.clip(0.22 * np.exp(np.clip(c_sd * sk2, -0.6, 0.6)), 0.08, 0.42)
        mu_p = np.clip(mu_a1 + c_cl * clash + c_fb * fav_sk, _logit(0.46), _logit(0.76))
        reg = 0.001 * (c_sd ** 2 + c_cl ** 2 + c_fb ** 2)
        return _loss_from_params(all_idx, mu_p, mu_p, sf1=sf1_e, sf2=sf2_e) + reg

    r_b2 = minimize(obj_b2, np.array([0.0, 0.0, 0.0]), method="Nelder-Mead", options={"maxiter": 50})
    c_sd_opt = float(np.clip(r_b2.x[0], -1.0, 1.0))
    c_cl_opt = float(np.clip(r_b2.x[1], -0.5, 0.5))
    c_fb_opt = float(np.clip(r_b2.x[2], -0.3, 0.3))

    # 4. Tune B3: Direct asymmetric non-i.i.d. hold-rate offset c_ho inside 2D-GH
    hn1 = df_tune["h_nid_p1"].values
    hn2 = df_tune["h_nid_p2"].values

    def obj_b3(x: np.ndarray) -> float:
        c_ho = float(np.clip(x[0], -1.5, 1.5))
        return _loss_from_params(all_idx, mu_a1, mu_a1, ho1=c_ho * hn1, ho2=c_ho * hn2) + 0.001 * (c_ho ** 2)

    r_b3 = minimize(obj_b3, np.array([0.15]), method="Nelder-Mead", options={"maxiter": 30, "xatol": 0.02})
    c_ho_opt = float(np.clip(r_b3.x[0], -1.5, 1.5))

    return {
        "tune_n": int(n),
        "tune_w_sr": tune_w_sr,
        "b1_c_ep": c_ep_opt,
        "b2_c_sd": c_sd_opt,
        "b2_c_clash": c_cl_opt,
        "b2_c_fav_bot": c_fb_opt,
        "b3_c_ho": c_ho_opt,
    }


def _score_candidates(
    df_eval: pd.DataFrame,
    market_kind: str,
    p_anchor_col: str,
    hist_cal: dict[str, dict[str, Any]],
    tuned: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute frozen candidate predictions on an evaluation split."""
    n = len(df_eval)
    tours = df_eval["tour"].values
    pm = df_eval[p_anchor_col].values.astype(np.float64)
    bo = df_eval["best_of_eff"].values.astype(int) if "best_of_eff" in df_eval.columns else np.full(n, 3, dtype=int)
    mus = _build_pair_mu_arrays(df_eval, hist_cal, tuned["tune_w_sr"])

    def _run(
        mu1: np.ndarray,
        mu2: np.ndarray,
        v1: np.ndarray | float = 0.04,
        v2: np.ndarray | float = 0.04,
        sf1: np.ndarray | float = 0.22,
        sf2: np.ndarray | float = 0.22,
        ho1: np.ndarray | float = 0.0,
        ho2: np.ndarray | float = 0.0,
        bw1: np.ndarray | float = 1.0,
        bw2: np.ndarray | float = 1.0,
    ) -> np.ndarray:
        if market_kind == "SET_BETTING":
            res = price_asymmetric_2dgh_set_betting(
                pm, mu1, mu2, ep_var_1=v1, ep_var_2=v2,
                sigma_form_1=sf1, sigma_form_2=sf2, hold_offset_1=ho1, hold_offset_2=ho2,
                bisect_w1=bw1, bisect_w2=bw2, best_of=bo, n_iter=36,
            )
            return res[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values
        else:
            res = price_asymmetric_2dgh_games_and_handicaps(
                pm, df_eval["tl_s1"].values, df_eval["hc_s1"].values, mu1, mu2,
                ep_var_1=v1, ep_var_2=v2, sigma_form_1=sf1, sigma_form_2=sf2,
                hold_offset_1=ho1, hold_offset_2=ho2, bisect_w1=bw1, bisect_w2=bw2,
                best_of=bo, n_iter=36,
            )
            col = "p_over_games" if market_kind == "COMBINED_TOTAL" else "p_cover_handicap"
            return res[col].values

    # B1: MAP asymmetric variance bisection
    w_sr_vec = np.where(tours == "atp", hist_cal["atp"]["w_sr_hist"], hist_cal["wta"]["w_sr_hist"])
    mu_env = mus["mu_env"]
    mu1_b1 = np.clip(mu_env + w_sr_vec * df_eval["sr1_p1"].values, _logit(0.44), _logit(0.78))
    mu2_b1 = np.clip(mu_env + w_sr_vec * df_eval["sr2_p2"].values, _logit(0.44), _logit(0.78))
    v1_b1 = np.clip(0.04 + tuned["b1_c_ep"] * (df_eval["v1_p1"].values - 0.05), 0.005, 0.25)
    v2_b1 = np.clip(0.04 + tuned["b1_c_ep"] * (df_eval["v2_p2"].values - 0.05), 0.005, 0.25)
    bw1_b1 = 2.0 * v1_b1 / np.maximum(v1_b1 + v2_b1, 1e-6)
    bw2_b1 = 2.0 * v2_b1 / np.maximum(v1_b1 + v2_b1, 1e-6)

    # B2: Asymmetric serve-botness volatility + clash + fav-servebot
    sf1_b2 = np.clip(0.22 * np.exp(np.clip(tuned["b2_c_sd"] * df_eval["skew_p1"].values, -0.6, 0.6)), 0.08, 0.42)
    sf2_b2 = np.clip(0.22 * np.exp(np.clip(tuned["b2_c_sd"] * df_eval["skew_p2"].values, -0.6, 0.6)), 0.08, 0.42)
    mu_b2 = np.clip(
        mus["mu_a1_hist"]
        + tuned["b2_c_clash"] * df_eval["skew_clash"].values
        + tuned["b2_c_fav_bot"] * (_logit(pm) * df_eval["skew_diff_p1"].values),
        _logit(0.46), _logit(0.76),
    )

    # B3: Direct asymmetric non-i.i.d. hold-rate offsets
    ho1_b3 = tuned["b3_c_ho"] * df_eval["h_nid_p1"].values
    ho2_b3 = tuned["b3_c_ho"] * df_eval["h_nid_p2"].values

    return {
        "M0_Surf_Scalar": _run(mus["mu_surf"], mus["mu_surf"]),
        "M0b_Surf_CPI": _run(mus["mu_env"], mus["mu_env"]),
        "M0c_Prod_v72": _run(mus["mu_prod"], mus["mu_prod"]),
        "A1_PairSPW_SR_Hist": _run(mus["mu_a1_hist"], mus["mu_a1_hist"]),
        "A1b_PairSPW_Full_Hist": _run(mus["mu_a1_full"], mus["mu_a1_full"]),
        "A2_PairSPW_SR_Tune": _run(mus["mu_a2_tune"], mus["mu_a2_tune"]),
        "B1_Asym_MAP_Var": _run(mu1_b1, mu2_b1, v1=v1_b1, v2=v2_b1, bw1=bw1_b1, bw2=bw2_b1),
        "B2_Asym_Skew_Vol": _run(mu_b2, mu_b2, sf1=sf1_b2, sf2=sf2_b2),
        "B3_Asym_HoldOffset": _run(mus["mu_a1_hist"], mus["mu_a1_hist"], ho1=ho1_b3, ho2=ho2_b3),
    }


def _report_set_betting(
    label: str,
    y4: np.ndarray,
    y_ss: np.ndarray,
    p_mkt4: np.ndarray,
    o_mkt4: np.ndarray,
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    v_bf = _ll4_vec(y4, p_mkt4)
    v_m0 = _ll4_vec(y4, preds["M0_Surf_Scalar"])
    v_pr = _ll4_vec(y4, preds["M0c_Prod_v72"])
    print(f"\n--- {label} (n={len(y4):,} | BF_4W={v_bf.mean():.5f} | empSS={y_ss.mean()*100:.1f}%) ---")
    out: dict[str, Any] = {"sample_n": int(len(y4)), "market_ll": float(v_bf.mean()), "arms": {}}
    for k, pm4 in preds.items():
        v = _ll4_vec(y4, pm4)
        pm_ss = pm4[:, 0] + pm4[:, 3]
        d_bf, bf_lo, bf_hi, p_bf = paired_bootstrap_ci(v - v_bf)
        d_m0, m0_lo, m0_hi, p_m0 = paired_bootstrap_ci(v - v_m0)
        d_pr, pr_lo, pr_hi, p_pr = paired_bootstrap_ci(v - v_pr)
        n2, r2 = eval_roi4_cap8(y4, pm4, p_mkt4, o_mkt4, edge=0.02, comm=0.02, max_odds=8.0)
        n3, r3 = eval_roi4_cap8(y4, pm4, p_mkt4, o_mkt4, edge=0.03, comm=0.02, max_odds=8.0)
        ss_bias = float(np.mean(pm_ss) - np.mean(y_ss))
        print(
            f"  {k:22s} | LL={v.mean():.5f} | vsM0={d_m0:+.5f}[{m0_lo:+.5f},{m0_hi:+.5f}] p={p_m0:.3g}"
            f" | vsProd={d_pr:+.5f}[{pr_lo:+.5f},{pr_hi:+.5f}] p={p_pr:.3g}"
            f" | vsBF={d_bf:+.5f} p={p_bf:.3g} | SSb={ss_bias:+.3f}"
            f" | ROI2={r2:+6.2f}%({n2:3d}b) ROI3={r3:+6.2f}%({n3:3d}b)"
        )
        out["arms"][k] = {
            "ll": float(v.mean()),
            "d_vs_m0": d_m0, "ci_vs_m0": [m0_lo, m0_hi], "p_vs_m0": p_m0,
            "d_vs_prod": d_pr, "ci_vs_prod": [pr_lo, pr_hi], "p_vs_prod": p_pr,
            "d_vs_bf": d_bf, "ci_vs_bf": [bf_lo, bf_hi], "p_vs_bf": p_bf,
            "ss_bias": ss_bias,
            "roi2_cap8_pct": r2, "n2": n2,
            "roi3_cap8_pct": r3, "n3": n3,
        }
    return out


def _report_binary_market(
    label: str,
    y: np.ndarray,
    p_mkt: np.ndarray,
    o1: np.ndarray,
    o2: np.ndarray,
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    ok = np.isfinite(y) & np.isfinite(p_mkt) & np.isfinite(o1) & np.isfinite(o2)
    for arr in preds.values():
        ok &= np.isfinite(arr)
    y_c, pm_c, o1_c, o2_c = y[ok], p_mkt[ok], o1[ok], o2[ok]
    v_bf = _ll2_vec(y_c, pm_c)
    v_m0 = _ll2_vec(y_c, preds["M0_Surf_Scalar"][ok])
    v_pr = _ll2_vec(y_c, preds["M0c_Prod_v72"][ok])
    print(f"\n--- {label} (n={len(y_c):,} | BF_LL={v_bf.mean():.5f} | empRate={y_c.mean()*100:.1f}%) ---")
    out: dict[str, Any] = {"sample_n": int(len(y_c)), "market_ll": float(v_bf.mean()), "arms": {}}
    for k, arr in preds.items():
        p_c = arr[ok]
        v = _ll2_vec(y_c, p_c)
        d_bf, bf_lo, bf_hi, p_bf = paired_bootstrap_ci(v - v_bf)
        d_m0, m0_lo, m0_hi, p_m0 = paired_bootstrap_ci(v - v_m0)
        d_pr, pr_lo, pr_hi, p_pr = paired_bootstrap_ci(v - v_pr)
        n3, r3 = eval_roi2_cap8(y_c, p_c, pm_c, o1_c, o2_c, edge=0.03, comm=0.02, max_odds=8.0)
        n5, r5 = eval_roi2_cap8(y_c, p_c, pm_c, o1_c, o2_c, edge=0.05, comm=0.02, max_odds=8.0)
        bias = float(np.mean(p_c) - np.mean(y_c))
        print(
            f"  {k:22s} | LL={v.mean():.5f} | vsM0={d_m0:+.5f}[{m0_lo:+.5f},{m0_hi:+.5f}] p={p_m0:.3g}"
            f" | vsProd={d_pr:+.5f}[{pr_lo:+.5f},{pr_hi:+.5f}] p={p_pr:.3g}"
            f" | vsBF={d_bf:+.5f} p={p_bf:.3g} | bias={bias:+.4f}"
            f" | ROI3={r3:+6.2f}%({n3:3d}b) ROI5={r5:+6.2f}%({n5:3d}b)"
        )
        out["arms"][k] = {
            "ll": float(v.mean()),
            "d_vs_m0": d_m0, "ci_vs_m0": [m0_lo, m0_hi], "p_vs_m0": p_m0,
            "d_vs_prod": d_pr, "ci_vs_prod": [pr_lo, pr_hi], "p_vs_prod": p_pr,
            "d_vs_bf": d_bf, "ci_vs_bf": [bf_lo, bf_hi], "p_vs_bf": p_bf,
            "prob_bias": bias,
            "roi3_cap8_pct": r3, "n3": n3,
            "roi5_cap8_pct": r5, "n5": n5,
        }
    return out


# =============================================================================
# MAIN UNIFIED BENCHMARK RUNNER
# =============================================================================
def main() -> None:
    t0 = time.time()
    verify_symmetry_and_theorem1()

    print("\nBuilding strictly causal 2018-2026 ATP & WTA serve/return archives...", flush=True)
    arch_parts = [build_causal_serve_return_archive(tour, min_year=2018) for tour in ("atp", "wta")]
    arch = pd.concat(arch_parts, ignore_index=True)
    print(f"Built causal archive: n={len(arch):,} matches ({time.time() - t0:.1f}s)", flush=True)

    summary: dict[str, Any] = {
        "protocol": "Strict Zero-Leakage Tune vs Untouched Holdout across Set Betting, Total Games O/U, Game Handicap",
        "set_betting": {},
        "total_games": {},
        "game_handicap": {},
    }

    # =========================================================================
    # 1. TENNIS SET BETTING (2026 Betfair Bo3, Split: 2026-06-01)
    # =========================================================================
    print("\n" + "=" * 115)
    print("MARKET 1: TENNIS SET BETTING Bo3 (Tune < 2026-06-01 | UNTOUCHED Holdout >= 2026-06-01)")
    print("=" * 115, flush=True)

    hist_cal_sb = fit_historical_spw_calibrators(arch, SB_SPLIT_DATE)
    for tour in ("atp", "wta"):
        c = hist_cal_sb[tour]
        print(
            f"  [{tour.upper()} Hist SPW Cal < 2026-06-01 n={c['n_hist']:,}] w_sr={c['w_sr_hist']:.3f} | "
            f"R2: env={c['r2_env']:.4f} -> sr={c['r2_sr']:.4f} -> full={c['r2_full']:.4f} | "
            f"ridge={dict(zip(c['ridge_feats'], np.round(c['ridge_coef'], 3)))}"
        )

    sb_raw = esb.load_betfair_setbetting()
    jm_sb = esb.join_setbetting_to_archive(sb_raw, arch)
    jm_sb = _orient_features_p1_p2(jm_sb, jm_sb["orient"].values > 0)
    jm_sb["best_of_eff"] = 3

    sb_tune = jm_sb[(jm_sb["dt_bf"] < SB_SPLIT_DATE) & jm_sb["cl_ok"]].copy().reset_index(drop=True)
    sb_hold_cl = jm_sb[(jm_sb["dt_bf"] >= SB_SPLIT_DATE) & jm_sb["cl_ok"]].copy().reset_index(drop=True)
    sb_hold_op = jm_sb[(jm_sb["dt_bf"] >= SB_SPLIT_DATE) & jm_sb["op_ok"]].copy().reset_index(drop=True)
    print(
        f"  Matched Set Betting total={len(jm_sb):,} | Tune(<2026-06-01)={len(sb_tune):,} | "
        f"UNTOUCHED Holdout Close={len(sb_hold_cl):,}, Open={len(sb_hold_op):,}",
        flush=True,
    )

    tuned_sb = _tune_market_params_strict(sb_tune, "SET_BETTING", "cl_pm", hist_cal_sb)
    print(f"  [TUNE-ONLY Set Betting Params]: {json.dumps(tuned_sb)}", flush=True)
    summary["set_betting"]["hist_cal"] = hist_cal_sb
    summary["set_betting"]["tuned_params"] = tuned_sb
    summary["set_betting"]["holdout"] = {}

    for b_lbl, df_ho, a_col, pfx in [
        ("SB Close | MktAnchor", sb_hold_cl, "cl_pm", "cl"),
        ("SB Open  | MktAnchor", sb_hold_op, "op_pm", "op"),
    ]:
        preds = _score_candidates(df_ho, "SET_BETTING", a_col, hist_cal_sb, tuned_sb)
        y4 = df_ho["y4"].values.astype(int)
        y_ss = df_ho["y_ss"].values.astype(np.float64)
        p_mkt4 = df_ho[[f"{pfx}_p20", f"{pfx}_p21", f"{pfx}_p12", f"{pfx}_p02"]].values
        o_mkt4 = df_ho[[f"{pfx}_o20", f"{pfx}_o21", f"{pfx}_o12", f"{pfx}_o02"]].values
        for sl_name, mask in [
            (f"ALL [{b_lbl}]", np.ones(len(df_ho), dtype=bool)),
            (f"ATP Main [{b_lbl}]", (df_ho["cohort"] == "ATP Main Tour").values),
            (f"WTA Main [{b_lbl}]", (df_ho["cohort"] == "WTA Main Tour").values),
        ]:
            if mask.sum() < 20:
                continue
            p_sub = {k: v[mask] for k, v in preds.items()}
            summary["set_betting"]["holdout"][sl_name] = _report_set_betting(
                sl_name, y4[mask], y_ss[mask], p_mkt4[mask], o_mkt4[mask], p_sub
            )

    # =========================================================================
    # 2 & 3. TENNIS TOTAL GAMES O/U & GAME HANDICAP (Split: 2025-07-01)
    # =========================================================================
    hist_cal_th = fit_historical_spw_calibrators(arch, TH_SPLIT_DATE)
    print("\n" + "=" * 115)
    print("HISTORICAL SPW CALIBRATORS (< 2025-07-01) FOR TOTAL GAMES & GAME HANDICAP")
    print("=" * 115)
    for tour in ("atp", "wta"):
        c = hist_cal_th[tour]
        print(
            f"  [{tour.upper()} Hist SPW Cal < 2025-07-01 n={c['n_hist']:,}] w_sr={c['w_sr_hist']:.3f} | "
            f"R2: env={c['r2_env']:.4f} -> sr={c['r2_sr']:.4f} -> full={c['r2_full']:.4f} | "
            f"ridge={dict(zip(c['ridge_feats'], np.round(c['ridge_coef'], 3)))}"
        )

    bf_lines = pd.read_parquet(BF_DIR / "betfair_tennis_totals_hc_2024_2026.parquet")
    mo = exp_d.load_match_odds_by_event()

    # Prepare completed 2024+ archive with parsed game scores
    arc24 = arch[arch["dt"] >= pd.Timestamp("2024-06-01")].copy().reset_index(drop=True)
    parsed = [exp_d.parse_score_games(sc) for sc in arc24["score"].values]
    arc24["wg"] = [x[0] for x in parsed]
    arc24["lg"] = [x[1] for x in parsed]
    arc24["sets_won_w"] = [x[3] for x in parsed]
    arc24["score_ok"] = [x[4] for x in parsed]
    arc24["best_of_i"] = pd.to_numeric(arc24["best_of"], errors="coerce").fillna(3).astype(int)
    arc24["best_of_eff"] = np.where(arc24["sets_won_w"] == 3, 5, np.where(arc24["best_of_i"] == 5, 5, 3))
    arc24["tot_games"] = arc24["wg"] + arc24["lg"]
    arc24["margin_w"] = arc24["wg"] - arc24["lg"]
    arc24 = arc24[arc24["score_ok"]].reset_index(drop=True)

    for mt, out_key in [("COMBINED_TOTAL", "total_games"), ("HANDICAP", "game_handicap")]:
        print("\n" + "=" * 115)
        print(f"MARKET: {mt} (Tune < 2025-07-01 | UNTOUCHED Holdout >= 2025-07-01)")
        print("=" * 115, flush=True)

        prim = exp_d.select_primary_line(bf_lines[bf_lines["market_type"] == mt])
        prim["event_id"] = prim["event_id"].astype(str)
        prim["bf_date"] = pd.to_datetime(prim["market_time"].astype(str).str.slice(0, 10), errors="coerce")

        j = prim.merge(mo, on="event_id", how="inner")
        jm = j.merge(arc24, left_on=["w_last_bf", "l_last_bf"], right_on=["w_last", "l_last"], how="inner")
        jm = jm[(jm["w_norm_bf"].str[:1] == jm["w_norm"].str[:1]) & (jm["l_norm_bf"].str[:1] == jm["l_norm"].str[:1])].copy()
        jm["gap"] = (jm["bf_date"] - jm["dt"]).dt.days
        jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= 14)].copy()
        jm["abs_gap"] = jm["gap"].abs()
        jm = jm.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(["dt", "tour", "w_norm", "l_norm"]).reset_index(drop=True)

        if mt == "COMBINED_TOTAL":
            exp_won = (jm["tot_games"].values > jm["line"].values).astype(int)
            bad = exp_won != jm["side1_won"].values
            if np.any(bad):
                jm = jm[~bad].reset_index(drop=True)
            assert int(((jm["tot_games"].values > jm["line"].values).astype(int) != jm["side1_won"].values).sum()) == 0
            jm["p_mo_cl_s1"] = jm["mo_cl_p_w"].values
            jm["p_mo_op_s1"] = jm["mo_op_p_w"].values
            jm["hc_s1"] = 0.0
            jm["tl_s1"] = jm["line"].values
            jm = _orient_features_p1_p2(jm, np.ones(len(jm), dtype=bool))
        else:
            s1_last = jm["side1_name"].map(_norm).map(_last_name)
            s2_last = jm["side2_name"].map(_norm).map(_last_name)
            s1_is_w = (s1_last == jm["w_last"]) & (s2_last == jm["l_last"])
            s1_is_l = (s1_last == jm["l_last"]) & (s2_last == jm["w_last"])
            jm = jm[s1_is_w | s1_is_l].copy().reset_index(drop=True)
            s1_w = (jm["side1_name"].map(_norm).map(_last_name) == jm["w_last"]).values
            margin_s1 = np.where(s1_w, jm["margin_w"].values, -jm["margin_w"].values)
            exp_won = ((margin_s1 + jm["side1_hc"].values) > 0.0).astype(int)
            bad = exp_won != jm["side1_won"].values
            if np.any(bad):
                jm = jm[~bad].reset_index(drop=True)
                s1_w = (jm["side1_name"].map(_norm).map(_last_name) == jm["w_last"]).values
                margin_s1 = np.where(s1_w, jm["margin_w"].values, -jm["margin_w"].values)
            assert int((((margin_s1 + jm["side1_hc"].values) > 0.0).astype(int) != jm["side1_won"].values).sum()) == 0
            jm["p_mo_cl_s1"] = np.where(s1_w, jm["mo_cl_p_w"].values, 1.0 - jm["mo_cl_p_w"].values)
            jm["p_mo_op_s1"] = np.where(s1_w, jm["mo_op_p_w"].values, 1.0 - jm["mo_op_p_w"].values)
            jm["hc_s1"] = jm["side1_hc"].values
            jm["tl_s1"] = 22.5
            jm = _orient_features_p1_p2(jm, s1_w)

        df_tune = jm[jm["bf_date"] < TH_SPLIT_DATE].copy().reset_index(drop=True)
        df_ho = jm[jm["bf_date"] >= TH_SPLIT_DATE].copy().reset_index(drop=True)
        print(
            f"  Matched & verified 0 settlement mismatches: total={len(jm):,} | "
            f"Tune(<2025-07-01)={len(df_tune):,} | UNTOUCHED Holdout(>=2025-07-01)={len(df_ho):,} "
            f"(Bo5={int((df_ho['best_of_eff'] == 5).sum())})",
            flush=True,
        )

        tuned_m = _tune_market_params_strict(df_tune, mt, "p_mo_cl_s1", hist_cal_th)
        print(f"  [TUNE-ONLY {mt} Params]: {json.dumps(tuned_m)}", flush=True)
        summary[out_key]["hist_cal"] = hist_cal_th
        summary[out_key]["tuned_params"] = tuned_m
        summary[out_key]["holdout_close"] = {}
        summary[out_key]["holdout_open"] = {}

        # Holdout vs Betfair Close
        preds_cl = _score_candidates(df_ho, mt, "p_mo_cl_s1", hist_cal_th, tuned_m)
        y_ho = df_ho["side1_won"].values.astype(np.float64)
        for sl_name, mask in [
            (f"ALL [{mt} | MktAnch vs Close]", np.ones(len(df_ho), dtype=bool)),
            (f"ATP Main [{mt} | MktAnch vs Close]", ((df_ho["tour"] == "atp") & (df_ho["src_tier"] == "main")).values),
            (f"WTA Main [{mt} | MktAnch vs Close]", ((df_ho["tour"] == "wta") & (df_ho["src_tier"] == "main")).values),
            (f"Chall+125 [{mt} | MktAnch vs Close]", (df_ho["src_tier"] == "chall").values),
        ]:
            if mask.sum() < 20:
                continue
            p_sub = {k: v[mask] for k, v in preds_cl.items()}
            summary[out_key]["holdout_close"][sl_name] = _report_binary_market(
                sl_name, y_ho[mask], df_ho["side1_close_fair_p"].values[mask],
                df_ho["side1_close_ltp"].values[mask], df_ho["side2_close_ltp"].values[mask], p_sub,
            )

        # Holdout vs Betfair Balanced Open
        df_ho_op = df_ho[df_ho["side1_open_fair_p"].notna() & df_ho["p_mo_op_s1"].notna()].copy().reset_index(drop=True)
        preds_op = _score_candidates(df_ho_op, mt, "p_mo_op_s1", hist_cal_th, tuned_m)
        y_op = df_ho_op["side1_won"].values.astype(np.float64)
        for sl_name, mask in [
            (f"ALL [{mt} | MktAnch vs BalOpen]", np.ones(len(df_ho_op), dtype=bool)),
            (f"ATP Main [{mt} | MktAnch vs BalOpen]", ((df_ho_op["tour"] == "atp") & (df_ho_op["src_tier"] == "main")).values),
            (f"WTA Main [{mt} | MktAnch vs BalOpen]", ((df_ho_op["tour"] == "wta") & (df_ho_op["src_tier"] == "main")).values),
        ]:
            if mask.sum() < 20:
                continue
            p_sub = {k: v[mask] for k, v in preds_op.items()}
            summary[out_key]["holdout_open"][sl_name] = _report_binary_market(
                sl_name, y_op[mask], df_ho_op["side1_open_fair_p"].values[mask],
                df_ho_op["side1_open_ltp"].values[mask], df_ho_op["side2_open_ltp"].values[mask], p_sub,
            )

    out_json = SCRATCH_DIR / "exp_ao27_asymmetric_servebot_2dgh_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full summary -> {out_json} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
