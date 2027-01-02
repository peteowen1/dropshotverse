"""Production Tennis Derivatives Dispersion & Hold-Rate Model (dropshotverse Wave 4 Champion).

Promotes the locked 2025-2026 OOS champion (`h8_sparse_enet_mu0_plus_h4_sigma`,
n=6,495 completed ATP+WTA matches, Joint 0.957543 -> 0.954846, -0.002697 vs baseline
p<0.0001, -0.000702 vs Wave 3 H4, -0.000342 vs H6 p=0.0040; Total Games CRPS
3.50279 -> 3.47307 p<0.0001; TG MAE 5.2015 -> 5.1139; Set Betting mLL 1.259908 -> 1.258505;
O/U 22.5 LL 0.609795 -> 0.607761 p=0.0075) into live Dropshotverse production and
Cloudflare R2 (`tennis/v7_deriv_dispersion_model.json`), preserving 100% backward
compatibility with legacy H4 dispersion consumers.

Provides:
  1. `fit_deriv_dispersion_model(...)`: fits H4 format/tour-specific 2D Gauss-Hermite
     dispersion baselines `(sigma_sum, sigma_diff)` + B1/B2 Newton-Ridge weights AND
     H8 sparse Elastic-Net (L1+L2) symmetric B3/B4 hold-rate `mu0` modulation weights
     tuned via LOYO CV. Verifies locked 2025-2026 OOS parity (`Joint = 0.954846`,
     `TG CRPS = 3.47307`, `Set Betting mLL = 1.258505`, `O/U 22.5 LL = 0.607761`) when
     fit on `<= 2024`, then fits the full production artifact on `2019-2026`.
  2. `predict_deriv_sigmas(p1_state, p2_state, tour, best_of, model_json)`: exact
     player-swap symmetric (`predict(A, B) == predict(B, A)` bit-for-bit), positive
     finite bounded `(sigma_sum, sigma_diff)` predictor with graceful fallback.
  3. `predict_deriv_base_spw(p1_state, p2_state, tour, surface, best_of, model_json, ...)`:
     exact player-swap symmetric, bounded `[0.42, 0.78]` matchup `base_spw` predictor
     using the additive `mu0_hold_model` block with graceful fallback to default
     tour x surface `base_spw` when absent.
  4. `write_deriv_dispersion_model_json(...)`, `load_deriv_dispersion_model(allow_remote=True)`,
     and `validate_deriv_dispersion_model_json(...)` for daily R2 durability.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erf

import base_layer_model as blm
import derivative_markets_gh as dmg
import tennis_physics_gh as gh

SCRIPTS_DIR = Path(__file__).resolve().parent
DD = SCRIPTS_DIR.parent
BLOG_DIR = DD / "blog"
SCRATCH_DIR = DD / "tune_scratch"
RAW_GH_DIR = DD / "raw" / "github"

DERIV_DISP_MODEL_FILENAME = "v7_deriv_dispersion_model.json"
DERIV_DISP_MODEL_PATH = BLOG_DIR / DERIV_DISP_MODEL_FILENAME
DERIV_DISP_MODEL_R2_URL = "https://data.inthegame.blog/tennis/v7_deriv_dispersion_model.json"

GROUP_KEYS: tuple[str, str, str] = ("atp_bo3", "atp_bo5", "wta_bo3")

# D-77: Verified OOS (<= 2024 fit -> Locked 2025-2026 & Betfair 2023-2025 Bo5 Slam)
# Surface-aware Bo5 & Market-Anchored dispersion overrides.
# Physics: sigma_diff^2 = sigma_true_matchday^2 + sigma_anchor_epistemic^2.
# (1) Universal Hard Bo5 (AO/USO) has materially lower match-day form correlation than
#     specialist Clay/Grass Bo5 (RG/Wimbledon), which caused pooled H4 (0.1497) to
#     over-price Hard Bo5 FAV 3-0 by +4.2 pp.
# (2) Market-Anchored derivative pricing (anchored on sharp MO close/open) carries lower
#     epistemic error than B5-anchored pricing, lowering optimal sigma_diff on ATP Bo5
#     Hard (0.1497 -> 0.1219, -54.0 bps Pinnacle / -58.8 bps Betfair) and ATP Bo3
#     (0.1814 -> 0.1660, -6.5 bps across all 3 surfaces). WTA Bo3 stays unchanged (0.1772).
DEFAULT_SURFACE_GROUPS: dict[str, dict[str, float]] = {
    "atp_bo5_hard": {
        "log_sigma_sum": math.log(0.113037674751252),
        "log_sigma_diff": math.log(0.1336),
        "sigma_sum": 0.113037674751252,
        "sigma_diff": 0.1336,
    },
    "atp_bo5_nonhard": {
        "log_sigma_sum": math.log(0.113037674751252),
        "log_sigma_diff": math.log(0.1585),
        "sigma_sum": 0.113037674751252,
        "sigma_diff": 0.1585,
    },
}

DEFAULT_MARKET_ANCHORED_GROUPS: dict[str, dict[str, float]] = {
    "atp_bo3": {
        "log_sigma_sum": math.log(0.22112129473329423),
        "log_sigma_diff": math.log(0.1660),
        "sigma_sum": 0.22112129473329423,
        "sigma_diff": 0.1660,
    },
    # D-78: ATP Main Indoor Hard MA dispersion (fit <= 2024; 3.5-yr Betfair Indoor Totals n=97
    # +17.4 bps / 6%qK -3.11% -> -51.1 bps / 6%qK +10.54%, 2%qK +15.34%; Indoor HC n=155 -153.3 bps,
    # Locked 2025-26 n=70 -166.9 bps / 6%qK +39.63%).
    "atp_bo3_indoor_hard": {
        "log_sigma_sum": math.log(0.2280),
        "log_sigma_diff": math.log(0.2104),
        "sigma_sum": 0.2280,
        "sigma_diff": 0.2104,
    },
    "atp_bo5": {
        "log_sigma_sum": math.log(0.113037674751252),
        "log_sigma_diff": math.log(0.1341),
        "sigma_sum": 0.113037674751252,
        "sigma_diff": 0.1341,
    },
    "atp_bo5_hard": {
        "log_sigma_sum": math.log(0.113037674751252),
        "log_sigma_diff": math.log(0.1219),
        "sigma_sum": 0.113037674751252,
        "sigma_diff": 0.1219,
    },
    "atp_bo5_nonhard": {
        "log_sigma_sum": math.log(0.113037674751252),
        "log_sigma_diff": math.log(0.1479),
        "sigma_sum": 0.113037674751252,
        "sigma_diff": 0.1479,
    },
    "wta_bo3": {
        "log_sigma_sum": math.log(0.17951084435661838),
        "log_sigma_diff": math.log(0.17715863972547005),
        "sigma_sum": 0.17951084435661838,
        "sigma_diff": 0.17715863972547005,
    },
}

# D-78: Tier-specific dispersion baselines (fit strictly <= 2024 on 42,601 ATP Challenger scorelines;
# Locked 2025-2026 n=17,490: Joint -26.0 bps t=-12.11, TG CRPS 3.3668 -> 3.3077, HC-2.5 -6.3 bps).
DEFAULT_TIER_GROUPS: dict[str, dict[str, float]] = {
    "atp_challenger_bo3": {
        "log_sigma_sum": math.log(0.1654),
        "log_sigma_diff": math.log(0.2284),
        "sigma_sum": 0.1654,
        "sigma_diff": 0.2284,
    },
}

# D-78: Strictly pre-holdout (<= 2024) Challenger & WTA lower-tier empirical base_spw by surface.
# Challengers have -1.6 to -2.4 pp lower hold rates than Main Tour (hard 0.6243 vs 0.6420,
# clay 0.5941 vs 0.6180, grass 0.6528 vs 0.6690).
BASE_SPW_BY_TOUR_SURFACE_CHALLENGER: dict[tuple[str, str], float] = {
    ("atp", "clay"): 0.5941,
    ("atp", "hard"): 0.6243,
    ("atp", "grass"): 0.6528,
    ("wta", "clay"): 0.5378,
    ("wta", "hard"): 0.5586,
    ("wta", "grass"): 0.5754,
}

# D-78: Empirical-Bayes venue SPW priors (fit strictly <= 2024, shrink k=30-40) for Indoor Hard
# and Clay venues (Locked 2025-2026 Indoor SPW RMSE 0.05251 -> 0.05077; Betfair Clay Totals
# n=120 -56.3 -> -101.1 bps, 6%qK +72.13%).
DEFAULT_INDOOR_HARD_VENUE_SPW: dict[str, float] = {
    "atp_finals": 0.6675,
    "dallas": 0.6639,
    "basel": 0.6557,
    "vienna": 0.6541,
    "almaty": 0.6522,
    "paris": 0.6503,
    "antwerp": 0.6497,
    "marseille": 0.6494,
    "belgrade": 0.6492,
    "metz": 0.6484,
    "sofia": 0.6438,
    "stockholm": 0.6410,
    "rotterdam": 0.6404,
    "montpellier": 0.6371,
}

DEFAULT_CLAY_VENUE_SPW: dict[str, dict[str, float]] = {
    "atp": {
        "caja magica": 0.6405,
        "madrid": 0.6405,
        "roy emerson arena": 0.6368,
        "gstaad": 0.6368,
        "kitzbuhel": 0.6227,
        "foro italico": 0.6212,
        "rome": 0.6212,
        "am rothenbaum": 0.6172,
        "hamburg": 0.6172,
        "roland garros": 0.6136,
        "french open": 0.6136,
        "monte-carlo": 0.6046,
        "monte carlo": 0.6046,
    },
    "wta": {
        "caja magica": 0.5647,
        "madrid": 0.5647,
        "foro italico": 0.5513,
        "rome": 0.5513,
        "roland garros": 0.5494,
        "french open": 0.5494,
        "am rothenbaum": 0.5473,
        "hamburg": 0.5473,
        "bogota": 0.5349,
    },
}

DEFAULT_CLAY_WEATHER_SPW_WEIGHTS: dict[str, dict[str, float]] = {
    "atp": {
        "carry_index_c": -0.0010,
        "temp_max_c_10": 0.0054,
        "humidity_c_20": 0.0006,
        "rain_3d_log1p": 0.0009,
        "wind_max_kmh_10": -0.0029,
        "wet_ball_index": -0.0028,
    },
    "wta": {
        "carry_index_c": -0.0026,
        "temp_max_c_10": 0.0004,
        "humidity_c_20": -0.0040,
        "rain_3d_log1p": 0.0028,
        "wind_max_kmh_10": -0.0052,
        "wet_ball_index": -0.0016,
    },
}

B1_B2_DISP_COLS: list[str] = [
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

BASE_SPW_BY_TOUR_SURFACE: dict[tuple[str, str], float] = {
    ("atp", "clay"): 0.618,
    ("atp", "hard"): 0.642,
    ("atp", "grass"): 0.669,
    ("wta", "clay"): 0.541,
    ("wta", "hard"): 0.568,
    ("wta", "grass"): 0.594,
}

# Production legacy 2D-GH dispersion defaults (sigma_form=0.22, rho_form=0.85, epistemic_var=0.04)
LEGACY_SIGMA_FORM = 0.22
LEGACY_RHO_FORM = 0.85
LEGACY_EPISTEMIC_VAR = 0.04

DELTA_LOG_SIGMA_MIN = -0.35
DELTA_LOG_SIGMA_MAX = 0.35
SIGMA_MIN = 0.02
SIGMA_MAX = 0.65

DELTA_MU0_MIN = -0.45
DELTA_MU0_MAX = 0.45
BASE_SPW_MIN = 0.42
BASE_SPW_MAX = 0.78

MU0_ENET_FEATURE_NAMES: list[str] = [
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

LAM_GRID_DEFAULT: tuple[float, ...] = (100.0, 500.0, 2500.0, 10000.0, 1e9)
MU0_L1_GRID_DEFAULT: tuple[float, ...] = (0.05, 0.15, 0.30, 0.45)
MU0_L2_GRID_DEFAULT: tuple[float, ...] = (600.0, 2000.0, 6000.0, 15000.0)

_SET_RE = re.compile(r"^\[?(\d+)-(\d+)\]?(?:\((\d+)\))?$")

_DERIV_MODEL_CACHE: dict[str, Any] | None = None
_DERIV_MODEL_CHECKED = False


def _f(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _clip_p(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def sigma_form_to_sum_diff(
    sigma_form: float = LEGACY_SIGMA_FORM,
    rho_form: float = LEGACY_RHO_FORM,
    epistemic_var: float = LEGACY_EPISTEMIC_VAR,
) -> tuple[float, float]:
    """Convert `(sigma_form, rho_form, epistemic_var)` to eigen-rotated `(sigma_sum, sigma_diff)`."""
    sf = float(sigma_form)
    rf = float(rho_form)
    ev = float(epistemic_var)
    s2 = max(ev + sf * sf, 1e-9)
    s = math.sqrt(s2)
    rho_eff = max(-0.99, min(0.99, rf * (sf * sf) / s2))
    sig_sum = s * math.sqrt(0.5 * (1.0 + rho_eff))
    sig_diff = s * math.sqrt(0.5 * (1.0 - rho_eff))
    return float(sig_sum), float(sig_diff)


BASELINE_SIGMA_SUM, BASELINE_SIGMA_DIFF = sigma_form_to_sum_diff(
    LEGACY_SIGMA_FORM, LEGACY_RHO_FORM, LEGACY_EPISTEMIC_VAR
)


def group_key_for_match(tour: str = "atp", best_of: int = 3) -> str:
    """Return canonical dispersion group key: 'atp_bo3', 'atp_bo5', or 'wta_bo3'."""
    t = str(tour or "atp").strip().lower()
    if t == "wta":
        return "wta_bo3"
    try:
        bo = int(best_of)
    except Exception:
        bo = 3
    return "atp_bo5" if bo == 5 else "atp_bo3"


def _group_ids_from_df(df: pd.DataFrame) -> np.ndarray:
    """0 = atp_bo3, 1 = atp_bo5, 2 = wta_bo3."""
    if "is_wta" in df.columns:
        is_wta = df["is_wta"].to_numpy(dtype=np.float64) >= 0.5
    else:
        is_wta = df["tour"].astype(str).str.lower().to_numpy() == "wta"
    is_bo5 = df["best_of"].to_numpy(dtype=np.int32) == 5
    return np.where(is_wta, 2, np.where(is_bo5, 1, 0)).astype(np.int32)


def default_base_spw(tour: pd.Series, surface: pd.Series) -> np.ndarray:
    """Return production tour x surface base_spw vector."""
    t_arr = tour.astype(str).str.lower().to_numpy()
    s_arr = surface.astype(str).str.lower().to_numpy()
    out = np.empty(len(t_arr), dtype=np.float64)
    for i, (t, s) in enumerate(zip(t_arr, s_arr)):
        s_clean = s if s in ("hard", "clay", "grass") else "hard"
        out[i] = BASE_SPW_BY_TOUR_SURFACE.get((t, s_clean), 0.635 if t == "atp" else 0.560)
    return out


# ---------------------------------------------------------------------------
# Fast Vectorized 2D Gauss-Hermite Joint Pricer (matches gh_joint.py bit-for-bit)
# ---------------------------------------------------------------------------

def _p_match_only_vec(
    m1: np.ndarray,
    m2: np.ndarray,
    sig_sum: np.ndarray,
    sig_diff: np.ndarray,
    bo: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    n = len(m1)
    nq = len(z)
    is5 = bo == 5
    pm_tot = np.zeros(n, dtype=np.float64)
    for i in range(nq):
        zi = sig_sum * z[i]
        wi = w[i]
        for j in range(nq):
            wij = wi * w[j]
            zj = sig_diff * z[j]
            p1 = gh.sigmoid_vec(m1 + zi + zj)
            p2 = gh.sigmoid_vec(m2 + zi - zj)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            p_tb_win = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
            ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0)
            qs = 1.0 - ps
            pm3 = ps * ps * (1.0 + 2.0 * qs)
            pm5 = (ps ** 3) * (1.0 + 3.0 * qs + 6.0 * qs * qs)
            pm_tot += wij * np.where(is5, pm5, pm3)
    return pm_tot


def price_joint_derivatives(
    p_match_target: np.ndarray,
    base_spw: np.ndarray | float = 0.635,
    best_of: np.ndarray | int = 3,
    sigma_sum_override: np.ndarray | None = None,
    sigma_diff_override: np.ndarray | None = None,
    n_quad: int = 5,
    n_iter: int = 24,
) -> pd.DataFrame:
    """Single-pass vectorized 2D-GH Set Betting + Total Games PMF pricer."""
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=np.float64)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=np.float64), (n,)), 0.42, 0.78)
    bo = np.broadcast_to(np.asarray(best_of, dtype=np.int32), (n,))
    mu0 = np.log(bs / (1.0 - bs))

    if sigma_sum_override is not None and sigma_diff_override is not None:
        sig_sum = np.clip(np.broadcast_to(np.asarray(sigma_sum_override, dtype=np.float64), (n,)), 0.01, 0.85)
        sig_diff = np.clip(np.broadcast_to(np.asarray(sigma_diff_override, dtype=np.float64), (n,)), 0.01, 0.85)
    else:
        sig_sum = np.full(n, BASELINE_SIGMA_SUM, dtype=np.float64)
        sig_diff = np.full(n, BASELINE_SIGMA_DIFF, dtype=np.float64)

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)

    lo = np.zeros(n, dtype=np.float64)
    hi = np.full(n, 2.5, dtype=np.float64)
    p_hi = np.maximum(pt, 1.0 - pt)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = _p_match_only_vec(mu0 + mid, mu0 - mid, sig_sum, sig_diff, bo, z, w)
        go_up = pm < p_hi
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)

    delta_pos = np.where(np.abs(pt - 0.5) < 1e-12, 0.0, 0.5 * (lo + hi))
    delta = np.where(pt >= 0.5, delta_pos, -delta_pos)
    m1 = mu0 + delta
    m2 = mu0 - delta

    is5 = bo == 5
    has_bo5 = bool(np.any(is5))

    p_2_0 = np.zeros(n, dtype=np.float64)
    p_2_1 = np.zeros(n, dtype=np.float64)
    p_1_2 = np.zeros(n, dtype=np.float64)
    p_0_2 = np.zeros(n, dtype=np.float64)
    p_3_0 = np.zeros(n, dtype=np.float64)
    p_3_1 = np.zeros(n, dtype=np.float64)
    p_3_2 = np.zeros(n, dtype=np.float64)
    p_2_3 = np.zeros(n, dtype=np.float64)
    p_1_3 = np.zeros(n, dtype=np.float64)
    p_0_3 = np.zeros(n, dtype=np.float64)
    p_tb_match = np.zeros(n, dtype=np.float64)
    pmf_tot = np.zeros((n, 66), dtype=np.float64)

    for i in range(n_quad):
        zi = sig_sum * z[i]
        wi = w[i]
        for j in range(n_quad):
            wij = wi * w[j]
            zj = sig_diff * z[j]
            p1 = gh.sigmoid_vec(m1 + zi + zj)
            p2 = gh.sigmoid_vec(m2 + zi - zj)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            ptb = gh.p_tiebreak_vec(p1, p2)

            wt, lt, _, _ = dmg._set_score_pmf_vec(h1, h2, ptb)
            ps = np.clip(wt.sum(axis=1), 0.0, 1.0)
            qs = np.clip(lt.sum(axis=1), 0.0, 1.0)
            p_tb_set = np.clip(wt[:, 13] + lt[:, 13], 0.0, 1.0)
            qtb = 1.0 - p_tb_set

            p20 = ps * ps
            p21 = 2.0 * ps * ps * qs
            p12 = 2.0 * ps * qs * qs
            p02 = qs * qs

            wt2 = dmg._conv_batch(wt, wt)
            lt2 = dmg._conv_batch(lt, lt)
            wt2_lt = dmg._conv_batch(wt2, lt)
            lt2_wt = dmg._conv_batch(lt2, wt)

            bo3_tot = np.zeros((n, 66), dtype=np.float64)
            bo3_tot[:, :27] += wt2 + lt2
            bo3_tot[:, :40] += 2.0 * (wt2_lt + lt2_wt)

            if has_bo5:
                p30 = ps ** 3
                p31 = 3.0 * (ps ** 3) * qs
                p32 = 6.0 * (ps ** 3) * (qs ** 2)
                p23 = 6.0 * (ps ** 2) * (qs ** 3)
                p13 = 3.0 * ps * (qs ** 3)
                p03 = qs ** 3

                wt3 = dmg._conv_batch(wt2, wt)
                lt3 = dmg._conv_batch(lt2, lt)
                wt3_lt = dmg._conv_batch(wt3, lt)
                lt3_wt = dmg._conv_batch(lt3, wt)
                wt3_lt2 = dmg._conv_batch(wt3, lt2)
                lt3_wt2 = dmg._conv_batch(lt3, wt2)

                bo5_tot = np.zeros((n, 66), dtype=np.float64)
                bo5_tot[:, :40] += wt3 + lt3
                bo5_tot[:, :53] += 3.0 * (wt3_lt + lt3_wt)
                bo5_tot[:, :66] += 6.0 * (wt3_lt2 + lt3_wt2)

                p_3_0 += wij * np.where(is5, p30, 0.0)
                p_3_1 += wij * np.where(is5, p31, 0.0)
                p_3_2 += wij * np.where(is5, p32, 0.0)
                p_2_3 += wij * np.where(is5, p23, 0.0)
                p_1_3 += wij * np.where(is5, p13, 0.0)
                p_0_3 += wij * np.where(is5, p03, 0.0)
                p_2_0 += wij * np.where(is5, 0.0, p20)
                p_2_1 += wij * np.where(is5, 0.0, p21)
                p_1_2 += wij * np.where(is5, 0.0, p12)
                p_0_2 += wij * np.where(is5, 0.0, p02)

                ptb_m = np.where(
                    is5,
                    (p30 + p03) * (1.0 - qtb ** 3) + (p31 + p13) * (1.0 - qtb ** 4) + (p32 + p23) * (1.0 - qtb ** 5),
                    (p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3),
                )
                p_tb_match += wij * ptb_m
                pmf_tot += wij * np.where(is5[:, None], bo5_tot, bo3_tot)
            else:
                p_2_0 += wij * p20
                p_2_1 += wij * p21
                p_1_2 += wij * p12
                p_0_2 += wij * p02
                p_tb_match += wij * ((p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3))
                pmf_tot += wij * bo3_tot

    bo3_sum = np.maximum(p_2_0 + p_2_1 + p_1_2 + p_0_2, 1e-12)
    p_2_0 = np.where(is5, 0.0, p_2_0 / bo3_sum)
    p_2_1 = np.where(is5, 0.0, p_2_1 / bo3_sum)
    p_1_2 = np.where(is5, 0.0, p_1_2 / bo3_sum)
    p_0_2 = np.where(is5, 0.0, p_0_2 / bo3_sum)

    if has_bo5:
        bo5_sum = np.maximum(p_3_0 + p_3_1 + p_3_2 + p_2_3 + p_1_3 + p_0_3, 1e-12)
        p_3_0 = np.where(is5, p_3_0 / bo5_sum, 0.0)
        p_3_1 = np.where(is5, p_3_1 / bo5_sum, 0.0)
        p_3_2 = np.where(is5, p_3_2 / bo5_sum, 0.0)
        p_2_3 = np.where(is5, p_2_3 / bo5_sum, 0.0)
        p_1_3 = np.where(is5, p_1_3 / bo5_sum, 0.0)
        p_0_3 = np.where(is5, p_0_3 / bo5_sum, 0.0)

    pmf_tot = pmf_tot / np.maximum(pmf_tot.sum(axis=1, keepdims=True), 1e-12)
    g_vals = np.arange(66, dtype=np.float64)[None, :]
    exp_tot = (pmf_tot * g_vals).sum(axis=1)
    sd_tot = np.sqrt(np.maximum(0.25, (pmf_tot * (g_vals - exp_tot[:, None]) ** 2).sum(axis=1)))
    p_over_22_5 = np.clip((pmf_tot * (g_vals > 22.5)).sum(axis=1), 1e-5, 1.0 - 1e-5)

    p_match_out = np.where(is5, p_3_0 + p_3_1 + p_3_2, p_2_0 + p_2_1)
    return pd.DataFrame({
        "p_match": np.clip(p_match_out, 1e-6, 1.0 - 1e-6),
        "p_2_0": p_2_0,
        "p_2_1": p_2_1,
        "p_1_2": p_1_2,
        "p_0_2": p_0_2,
        "p_3_0": p_3_0,
        "p_3_1": p_3_1,
        "p_3_2": p_3_2,
        "p_2_3": p_2_3,
        "p_1_3": p_1_3,
        "p_0_3": p_0_3,
        "exp_total_games": exp_tot,
        "sd_total_games": sd_tot,
        "p_over_22_5": p_over_22_5,
        "p_tiebreak_match": np.clip(p_tb_match, 1e-6, 1.0 - 1e-6),
    })


# ---------------------------------------------------------------------------
# Completed Match Dataset Loader & Strictly Proper Joint Scoring
# ---------------------------------------------------------------------------

def _parse_completed_score(score: object, best_of: int) -> tuple[int, int, int, int, int, bool]:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return 0, 0, 0, 0, 0, False
    s = str(score).strip().upper()
    if not s:
        return 0, 0, 0, 0, 0, False
    for bad_tok in ("RET", "W/O", "WO", "DEF", "WALKOVER", "ABN", "UNP", "ABD"):
        if bad_tok in s:
            return 0, 0, 0, 0, 0, False

    ws = ls = wg = lg = ntb = 0
    for tok in s.split():
        m = _SET_RE.match(tok)
        if not m:
            return 0, 0, 0, 0, 0, False
        a = int(m.group(1))
        b = int(m.group(2))
        if max(a, b) >= 10 and abs(a - b) <= 4 and (ws + ls) >= 2:
            return 0, 0, 0, 0, 0, False
        wg += a
        lg += b
        if a > b:
            ws += 1
        elif b > a:
            ls += 1
        else:
            return 0, 0, 0, 0, 0, False
        if m.group(3) is not None or (max(a, b) == 7 and min(a, b) == 6):
            ntb += 1

    tot_g = wg + lg
    if best_of == 5:
        valid = (ws == 3) and (ls in (0, 1, 2)) and (tot_g >= 18)
    else:
        valid = (ws == 2) and (ls in (0, 1)) and (tot_g >= 12)
    return ws, ls, wg, lg, ntb, valid


def _load_raw_scores_2019_2026(raw_gh_dir: Path = RAW_GH_DIR) -> pd.DataFrame:
    parts = []
    for tour in ("atp", "wta"):
        tdir = raw_gh_dir / tour
        for yr in range(2019, 2027):
            fp = tdir / f"{tour}_matches_{yr}.csv"
            if not fp.exists():
                continue
            d = pd.read_csv(
                fp,
                usecols=["tourney_date", "winner_id", "loser_id", "score", "best_of"],
                low_memory=False,
            )
            dt = pd.to_datetime(d["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
            wu = tour + ":" + d["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
            lu = tour + ":" + d["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
            u_lo = np.minimum(wu, lu)
            u_hi = np.maximum(wu, lu)
            d["pair_key"] = dt.dt.strftime("%Y-%m-%d") + "|" + tour + "|" + u_lo + "|" + u_hi
            d["raw_best_of"] = pd.to_numeric(d["best_of"], errors="coerce")
            parts.append(d[["pair_key", "score", "raw_best_of"]])
    return pd.concat(parts, ignore_index=True).drop_duplicates("pair_key", keep="first")


def load_completed_derivatives_dataset(
    wf_path: Path | None = None,
    elo_path: Path | None = None,
    bl_feat_path: Path | None = None,
    deriv_feat_path: Path | None = None,
    raw_gh_dir: Path = RAW_GH_DIR,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load completed 2019-2026 ATP+WTA derivatives dataset aligned bit-for-bit with eval_oos.py.

    Returns `(df, X_base, X_ext_64, y, X_disp_16)`.
    """
    wf_p = wf_path or (SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    elo_p = elo_path or (SCRATCH_DIR / "elo_raw_ratings_full.parquet")
    bl_p = bl_feat_path or (SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet")
    dv_p = deriv_feat_path or (SCRATCH_DIR / "base_layer_deriv_features_2019_2026.parquet")

    raw = pd.read_parquet(wf_p)
    raw = raw[raw["year"].between(2019, 2026)].copy()
    raw["date"] = pd.to_datetime(raw["date"])

    elo_cols = ["date", "tour", "winner_uid", "loser_uid", "surface", "best_of"]
    elo = pd.read_parquet(elo_p, columns=elo_cols)
    elo["date"] = pd.to_datetime(elo["date"])
    keys = ["date", "tour", "winner_uid", "loser_uid"]
    elo = elo.drop_duplicates(keys)
    raw = raw.merge(elo, on=keys, how="left")
    raw = raw.sort_values(["date", "tour", "winner_uid", "loser_uid"]).reset_index(drop=True)

    u_lo = np.minimum(raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    u_hi = np.maximum(raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    raw["pair_key"] = raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["tour"].astype(str) + "|" + u_lo + "|" + u_hi

    scores_df = _load_raw_scores_2019_2026(raw_gh_dir=raw_gh_dir)
    raw = raw.merge(scores_df, on="pair_key", how="left")

    bo_arr = pd.to_numeric(raw["best_of"], errors="coerce").fillna(raw["raw_best_of"]).fillna(3).astype(int).to_numpy()
    parsed = [_parse_completed_score(sc, int(b)) for sc, b in zip(raw["score"].values, bo_arr)]
    ws = np.array([p[0] for p in parsed], dtype=np.int32)
    ls = np.array([p[1] for p in parsed], dtype=np.int32)
    wg = np.array([p[2] for p in parsed], dtype=np.int32)
    lg = np.array([p[3] for p in parsed], dtype=np.int32)
    valid_mask = np.array([p[5] for p in parsed], dtype=bool)

    raw = raw.loc[valid_mask].reset_index(drop=True)
    bo_arr = bo_arr[valid_mask]
    ws, ls, wg, lg = ws[valid_mask], ls[valid_mask], wg[valid_mask], lg[valid_mask]

    y = raw["y"].to_numpy(dtype=np.float64)
    u1 = np.where(y == 1.0, raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    u2 = np.where(y == 1.0, raw["loser_uid"].astype(str), raw["winner_uid"].astype(str))
    u_lo2 = np.minimum(u1, u2)
    u_hi2 = np.maximum(u1, u2)
    orient = np.where(u1 < u2, 1.0, -1.0)[:, None]
    d_str = raw["date"].dt.strftime("%Y-%m-%d").to_numpy()
    t_str = raw["tour"].astype(str).to_numpy()
    pair_keys = pd.Index(d_str + "|" + t_str + "|" + u_lo2 + "|" + u_hi2)

    sets_a = np.where(y == 1.0, ws, ls)
    sets_b = np.where(y == 1.0, ls, ws)
    y_set_code = np.array([f"{int(a)}-{int(b)}" for a, b in zip(sets_a, sets_b)], dtype=object)
    total_games = (wg + lg).astype(np.float64)
    over_22_5 = (total_games > 22.5).astype(np.float64)

    iso = raw["date"].dt.isocalendar()
    tour_week = (
        raw["tour"].astype(str) + "_" + iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    )
    surf_series = raw["surface"].fillna("Hard").astype(str)

    df = pd.DataFrame({
        "match_key": d_str + "|" + t_str + "|" + u1 + "|" + u2,
        "pair_key": pair_keys.to_numpy(),
        "date": raw["date"],
        "year": raw["year"].astype(int),
        "tour": raw["tour"].astype(str),
        "is_wta": (raw["tour"].astype(str).str.lower() == "wta").astype(np.float64),
        "surface": surf_series,
        "is_clay": (surf_series.str.lower() == "clay").astype(np.float64),
        "is_grass": (surf_series.str.lower() == "grass").astype(np.float64),
        "best_of": bo_arr.astype(np.int32),
        "is_bo5": (bo_arr == 5).astype(np.float64),
        "tour_week": tour_week.to_numpy(),
        "y": y,
        "y_set_code": y_set_code,
        "total_games": total_games,
        "over_22_5": over_22_5,
    })

    X_base = np.column_stack([
        raw["L_v6"].to_numpy(dtype=np.float64),
        raw["L_m3"].to_numpy(dtype=np.float64),
        raw[blm.AUX_LEAN].fillna(0.0).to_numpy(dtype=np.float64),
    ])

    bl_tbl = pd.read_parquet(bl_p).set_index("pair_key")
    sub_bl = bl_tbl.reindex(pair_keys)[blm.ALL_RAW_DIFF_COLS].fillna(0.0).to_numpy(dtype=np.float64) * orient
    is_wta_col = df["is_wta"].to_numpy(dtype=np.float64)[:, None]
    idx_brk = blm.ALL_RAW_DIFF_COLS.index("b3_break_prob_skill_diff")
    idx_gkal = blm.ALL_RAW_DIFF_COLS.index("b3_alltier_game_kalman_diff")
    X_ext = np.hstack([sub_bl, is_wta_col * sub_bl[:, idx_brk : idx_brk + 1], is_wta_col * sub_bl[:, idx_gkal : idx_gkal + 1]])

    dv_tbl = pd.read_parquet(dv_p).set_index("pair_key")
    X_disp = dv_tbl.reindex(pair_keys)[B1_B2_DISP_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    return df, X_base, X_ext, y, X_disp


def load_mu0_features_for_df(
    df: pd.DataFrame,
    deriv_feat_path: Path | None = None,
) -> np.ndarray:
    """Build 19-column symmetric H8 `mu0` feature matrix aligned to `MU0_ENET_FEATURE_NAMES`."""
    dv_p = Path(deriv_feat_path) if deriv_feat_path is not None else (SCRATCH_DIR / "base_layer_deriv_features_2019_2026.parquet")
    dv_tbl = pd.read_parquet(dv_p).set_index("pair_key")
    pkeys = pd.Index(df["pair_key"].astype(str).to_numpy())
    sub = dv_tbl.reindex(pkeys)

    kal_s = sub["b3_kal_s_mean"].fillna(0.0).to_numpy(dtype=np.float64)
    kal_r = sub["b3_kal_r_mean"].fillna(0.0).to_numpy(dtype=np.float64)
    spw_base = sub["b3_spw_base_sf"].fillna(0.0).to_numpy(dtype=np.float64)
    spw_ex = sub["b3_spw_mean"].fillna(0.0).to_numpy(dtype=np.float64) - spw_base
    hold_m_brk = (sub["b3_hold_prob_mean"] - sub["b3_break_prob_mean"]).fillna(0.0).to_numpy(dtype=np.float64)
    cpi_ex = sub["b4_prior_cpi_spw"].fillna(0.0).to_numpy(dtype=np.float64) - spw_base

    surf_low = df["surface"].fillna("Hard").astype(str).str.lower()
    is_clay = (surf_low == "clay").to_numpy(dtype=np.float64)
    is_grass = (surf_low == "grass").to_numpy(dtype=np.float64)
    is_wta = (df["tour"].astype(str).str.lower() == "wta").to_numpy(dtype=np.float64)
    is_bo5 = (df["best_of"].to_numpy(dtype=np.int32) == 5).astype(np.float64)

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


def compute_derivative_losses(df: pd.DataFrame, pred: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute exact per-match strictly proper scoring vectors matching eval_oos.py."""
    is5 = df["best_of"].to_numpy(dtype=np.int32) == 5
    yc = df["y_set_code"].astype(str).to_numpy()
    b3_map = {"2-0": 0, "2-1": 1, "1-2": 2, "0-2": 3}
    b5_map = {"3-0": 0, "3-1": 1, "3-2": 2, "2-3": 3, "1-3": 4, "0-3": 5}
    b3 = np.column_stack([pred[c].to_numpy(dtype=np.float64) for c in ("p_2_0", "p_2_1", "p_1_2", "p_0_2")])
    b5 = np.column_stack([pred[c].to_numpy(dtype=np.float64) for c in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")])
    pt = np.array([b5[i, b5_map[yc[i]]] if is5[i] else b3[i, b3_map[yc[i]]] for i in range(len(df))], dtype=np.float64)
    sb_mll = -np.log(_clip_p(pt))

    y_tg = df["total_games"].to_numpy(dtype=np.float64)
    mu = pred["exp_total_games"].to_numpy(dtype=np.float64)
    sd = np.maximum(pred["sd_total_games"].to_numpy(dtype=np.float64), 0.25)
    z = (y_tg - mu) / sd
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    tg_crps = sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    tg_ae = np.abs(y_tg - mu)

    y_o = df["over_22_5"].to_numpy(dtype=np.float64)
    po = _clip_p(pred["p_over_22_5"].to_numpy(dtype=np.float64))
    ou_ll = -(y_o * np.log(po) + (1.0 - y_o) * np.log(1.0 - po))
    joint = 0.5 * sb_mll + 0.25 * (tg_crps / 5.0) + 0.25 * ou_ll
    return {
        "joint_loss": joint,
        "sb_mll": sb_mll,
        "tg_crps": tg_crps,
        "tg_ae": tg_ae,
        "ou225_ll": ou_ll,
    }


def _fit_group_sigmas(
    df: pd.DataFrame,
    p_win: np.ndarray,
    base_spw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize baseline `(log_sigma_sum, log_sigma_diff)` separately for ATP Bo3, ATP Bo5, WTA Bo3."""
    init_u = float(math.log(BASELINE_SIGMA_SUM))
    init_v = float(math.log(BASELINE_SIGMA_DIFF))
    gids = _group_ids_from_df(df)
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
            u = float(np.clip(theta[0], math.log(0.02), math.log(0.60)))
            v = float(np.clip(theta[1], math.log(0.02), math.log(0.60)))
            pr = price_joint_derivatives(
                pw_g,
                base_spw=spw_g,
                best_of=bo_g,
                sigma_sum_override=np.full(len(pw_g), math.exp(u)),
                sigma_diff_override=np.full(len(pw_g), math.exp(v)),
                n_quad=3,
                n_iter=14,
            )
            prior_pen = 0.0005 * ((u - init_u) ** 2 + (v - init_v) ** 2)
            return float(compute_derivative_losses(sub_df, pr)["joint_loss"].mean() + prior_pen)

        res = minimize(
            obj,
            np.array([init_u, init_v], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 28, "xatol": 0.03, "fatol": 2e-5},
        )
        log_ss_grp[g] = float(np.clip(res.x[0], math.log(0.02), math.log(0.60)))
        log_sd_grp[g] = float(np.clip(res.x[1], math.log(0.02), math.log(0.60)))

    return log_ss_grp, log_sd_grp


def _newton_ridge_step(X: np.ndarray, grad: np.ndarray, hess: np.ndarray, lam: float) -> np.ndarray:
    h_pos = np.maximum(hess, 1e-4)
    A = X.T @ (h_pos[:, None] * X) + float(lam) * np.eye(X.shape[1])
    b = -(X.T @ grad)
    return np.linalg.solve(A, b).astype(np.float64)


def _sig_vec(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _newton_enet_cd(
    X_aug: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    l1_frac: float,
    lam_l2: float,
    max_iter: int = 100,
) -> np.ndarray:
    """Exact proximal coordinate descent on weighted quadratic Newton objective with L1 + L2."""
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
    mean_d, t_all = _cluster_t_stat(diff_oof, tour_week)
    yr_ts = []
    for yr in sorted(np.unique(years)):
        m = years == yr
        _, t_yr = _cluster_t_stat(diff_oof[m], tour_week[m])
        yr_ts.append(t_yr)
    t_worst = float(min(yr_ts)) if yr_ts else 0.0
    score = (-mean_d) * (0.5 * t_all + 0.5 * t_worst)
    return float(score), float(mean_d), float(t_all), float(t_worst)


def _fit_mu0_enet_core(
    df: pd.DataFrame,
    p_win: np.ndarray,
    X_mu0: np.ndarray,
    sig_sum: np.ndarray,
    sig_diff: np.ndarray,
    l1_grid: tuple[float, ...] = MU0_L1_GRID_DEFAULT,
    l2_grid: tuple[float, ...] = MU0_L2_GRID_DEFAULT,
    fixed_l1: float | None = None,
    fixed_l2: float | None = None,
) -> dict[str, Any]:
    """Fit H8 sparse Elastic-Net symmetric B3/B4 `mu0` hold-rate model stacked on H4 dispersion."""
    base_spw0 = np.clip(default_base_spw(df["tour"], df["surface"]), BASE_SPW_MIN, BASE_SPW_MAX)
    mu0_base = np.log(base_spw0 / (1.0 - base_spw0))
    bo = df["best_of"].to_numpy(dtype=np.int32)

    def _loss_at_mu0(mu0_vec: np.ndarray) -> np.ndarray:
        spw_vec = np.clip(_sig_vec(mu0_vec), BASE_SPW_MIN, BASE_SPW_MAX)
        pr = price_joint_derivatives(
            p_win,
            base_spw=spw_vec,
            best_of=bo,
            sigma_sum_override=sig_sum,
            sigma_diff_override=sig_diff,
            n_quad=3,
            n_iter=14,
        )
        return compute_derivative_losses(df, pr)["joint_loss"]

    eps_m = 0.05
    Lm0 = _loss_at_mu0(mu0_base)
    Lm_p = _loss_at_mu0(mu0_base + eps_m)
    Lm_m = _loss_at_mu0(mu0_base - eps_m)
    g_m = (Lm_p - Lm_m) / (2.0 * eps_m)
    h_m = np.clip((Lm_p - 2.0 * Lm0 + Lm_m) / (eps_m * eps_m), 1e-4, 4.0)

    Xm_raw = np.asarray(X_mu0, dtype=np.float64)
    mu_xm = Xm_raw.mean(axis=0)
    sd_xm = np.maximum(Xm_raw.std(axis=0), 1e-6)
    Xms_aug = np.column_stack([np.ones(len(df), dtype=np.float64), (Xm_raw - mu_xm) / sd_xm])

    if fixed_l1 is not None and fixed_l2 is not None:
        l1_opt, l2_opt = float(fixed_l1), float(fixed_l2)
    else:
        years = df["year"].to_numpy(dtype=np.int32)
        uniq_yrs = sorted(np.unique(years))
        if "tour_week" in df.columns:
            tour_week = df["tour_week"].to_numpy()
        else:
            tour_week = np.array([f"{t}_{y}" for t, y in zip(df["tour"].astype(str), years)], dtype=object)

        l1_opt, l2_opt = 0.0, 1e9
        best_score = -1e9
        if len(uniq_yrs) >= 2:
            fold_cache = []
            for yr in uniq_yrs:
                tr_m = years != yr
                te_m = ~tr_m
                mx_f = Xm_raw[tr_m].mean(axis=0)
                sx_f = np.maximum(Xm_raw[tr_m].std(axis=0), 1e-6)
                Xtr_f = np.column_stack([np.ones(int(tr_m.sum()), dtype=np.float64), (Xm_raw[tr_m] - mx_f) / sx_f])
                Xte_f = np.column_stack([np.ones(int(te_m.sum()), dtype=np.float64), (Xm_raw[te_m] - mx_f) / sx_f])
                fold_cache.append((tr_m, te_m, Xtr_f, Xte_f))

            for l1_frac in l1_grid:
                for lam_l2 in l2_grid:
                    dm_oof = np.zeros(len(df), dtype=np.float64)
                    nnz_folds = []
                    for tr_m, te_m, Xtr_f, Xte_f in fold_cache:
                        wm_f = _newton_enet_cd(Xtr_f, g_m[tr_m], h_m[tr_m], l1_frac=l1_frac, lam_l2=lam_l2)
                        nnz_folds.append(int(np.sum(np.abs(wm_f[1:]) > 1e-7)))
                        dm_oof[te_m] = np.clip(Xte_f @ wm_f, DELTA_MU0_MIN, DELTA_MU0_MAX)
                    L_cand_oof = _loss_at_mu0(mu0_base + dm_oof)
                    score_m, mean_d, t_all, t_worst = _snr_gain_loyo_score(L_cand_oof - Lm0, years, tour_week)
                    avg_nnz = float(np.mean(nnz_folds))
                    if mean_d < -1e-5 and t_all > 2.5 and t_worst > 1.0 and avg_nnz >= 2.0 and score_m > best_score:
                        best_score = score_m
                        l1_opt, l2_opt = float(l1_frac), float(lam_l2)
        else:
            l1_opt, l2_opt = float(l1_grid[0]), float(l2_grid[0])

    if l2_opt >= 1e8:
        w_full = np.zeros(Xms_aug.shape[1], dtype=np.float64)
    else:
        w_full = _newton_enet_cd(Xms_aug, g_m, h_m, l1_frac=l1_opt, lam_l2=l2_opt)

    return {
        "feature_names": list(MU0_ENET_FEATURE_NAMES),
        "l1_frac": float(l1_opt),
        "lam_l2": float(l2_opt),
        "delta_mu0_min": DELTA_MU0_MIN,
        "delta_mu0_max": DELTA_MU0_MAX,
        "base_spw_min": BASE_SPW_MIN,
        "base_spw_max": BASE_SPW_MAX,
        "intercept": float(w_full[0]),
        "mu_xm": [float(v) for v in mu_xm],
        "sd_xm": [float(v) for v in sd_xm],
        "w_mu0": [float(v) for v in w_full[1:]],
    }


def _apply_mu0_batch(
    mu0_params: dict[str, Any] | None,
    df: pd.DataFrame,
    X_mu0: np.ndarray,
) -> np.ndarray:
    base_spw0 = np.clip(default_base_spw(df["tour"], df["surface"]), BASE_SPW_MIN, BASE_SPW_MAX)
    if not isinstance(mu0_params, dict):
        return base_spw0
    mu0_base = np.log(base_spw0 / (1.0 - base_spw0))
    mu_xm = np.asarray(mu0_params["mu_xm"], dtype=np.float64)
    sd_xm = np.maximum(np.asarray(mu0_params["sd_xm"], dtype=np.float64), 1e-6)
    w_mu0 = np.asarray(mu0_params["w_mu0"], dtype=np.float64)
    intercept = float(mu0_params["intercept"])
    d_min = float(mu0_params.get("delta_mu0_min", DELTA_MU0_MIN))
    d_max = float(mu0_params.get("delta_mu0_max", DELTA_MU0_MAX))
    s_min = float(mu0_params.get("base_spw_min", BASE_SPW_MIN))
    s_max = float(mu0_params.get("base_spw_max", BASE_SPW_MAX))
    Xms = (np.asarray(X_mu0, dtype=np.float64) - mu_xm) / sd_xm
    d_mu0 = np.clip(intercept + Xms @ w_mu0, d_min, d_max)
    return np.clip(_sig_vec(mu0_base + d_mu0), s_min, s_max)


def _fit_dispersion_core(
    df: pd.DataFrame,
    p_win: np.ndarray,
    X_disp: np.ndarray,
    lam_grid: tuple[float, ...] = LAM_GRID_DEFAULT,
    fixed_lam: float | None = None,
) -> dict[str, Any]:
    """Fit H4 group sigmas + B1/B2 Newton-Ridge dispersion modulation on a training dataframe."""
    base_spw = default_base_spw(df["tour"], df["surface"])
    bo = df["best_of"].to_numpy(dtype=np.int32)
    gids = _group_ids_from_df(df)

    log_ss_grp, log_sd_grp = _fit_group_sigmas(df, p_win, base_spw)
    u0 = log_ss_grp[gids]
    v0 = log_sd_grp[gids]

    eps = 0.08

    def _loss_at(u_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
        pr = price_joint_derivatives(
            p_win,
            base_spw=base_spw,
            best_of=bo,
            sigma_sum_override=np.exp(np.clip(u_vec, math.log(SIGMA_MIN), math.log(SIGMA_MAX))),
            sigma_diff_override=np.exp(np.clip(v_vec, math.log(SIGMA_MIN), math.log(SIGMA_MAX))),
            n_quad=3,
            n_iter=14,
        )
        return compute_derivative_losses(df, pr)["joint_loss"]

    L0 = _loss_at(u0, v0)
    Lu_p = _loss_at(u0 + eps, v0)
    Lu_m = _loss_at(u0 - eps, v0)
    Lv_p = _loss_at(u0, v0 + eps)
    Lv_m = _loss_at(u0, v0 - eps)

    g_u = (Lu_p - Lu_m) / (2.0 * eps)
    h_u = np.clip((Lu_p - 2.0 * L0 + Lu_m) / (eps * eps), 1e-4, 2.0)
    g_v = (Lv_p - Lv_m) / (2.0 * eps)
    h_v = np.clip((Lv_p - 2.0 * L0 + Lv_m) / (eps * eps), 1e-4, 2.0)

    X_raw = np.asarray(X_disp, dtype=np.float64)
    mu_x = X_raw.mean(axis=0)
    sd_x = np.maximum(X_raw.std(axis=0), 1e-6)
    Xs = (X_raw - mu_x) / sd_x

    if fixed_lam is not None:
        best_lam = float(fixed_lam)
    else:
        years = df["year"].to_numpy(dtype=np.int32)
        uniq_yrs = sorted(np.unique(years))
        best_lam = 1e9
        best_cv = float(L0.mean())
        if len(uniq_yrs) >= 2:
            for lam in lam_grid:
                if lam >= 1e8:
                    cv_l = float(L0.mean())
                else:
                    du_oof = np.zeros(len(df), dtype=np.float64)
                    dv_oof = np.zeros(len(df), dtype=np.float64)
                    for yr in uniq_yrs:
                        tr_m = years != yr
                        te_m = ~tr_m
                        mx_f = X_raw[tr_m].mean(axis=0)
                        sx_f = np.maximum(X_raw[tr_m].std(axis=0), 1e-6)
                        Xtr_f = (X_raw[tr_m] - mx_f) / sx_f
                        Xte_f = (X_raw[te_m] - mx_f) / sx_f
                        wu_f = _newton_ridge_step(Xtr_f, g_u[tr_m], h_u[tr_m], lam)
                        wv_f = _newton_ridge_step(Xtr_f, g_v[tr_m], h_v[tr_m], lam)
                        du_oof[te_m] = np.clip(Xte_f @ wu_f, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
                        dv_oof[te_m] = np.clip(Xte_f @ wv_f, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
                    cv_l = float(_loss_at(u0 + du_oof, v0 + dv_oof).mean())
                if cv_l < best_cv - 1e-6:
                    best_cv = cv_l
                    best_lam = float(lam)
        else:
            best_lam = float(lam_grid[0])

    if best_lam >= 1e8:
        w_u = np.zeros(Xs.shape[1], dtype=np.float64)
        w_v = np.zeros(Xs.shape[1], dtype=np.float64)
    else:
        w_u = _newton_ridge_step(Xs, g_u, h_u, best_lam)
        w_v = _newton_ridge_step(Xs, g_v, h_v, best_lam)

    groups_dict = {
        gk: {
            "log_sigma_sum": float(log_ss_grp[idx]),
            "log_sigma_diff": float(log_sd_grp[idx]),
            "sigma_sum": float(math.exp(log_ss_grp[idx])),
            "sigma_diff": float(math.exp(log_sd_grp[idx])),
        }
        for idx, gk in enumerate(GROUP_KEYS)
    }
    return {
        "groups": groups_dict,
        "log_ss_grp": log_ss_grp,
        "log_sd_grp": log_sd_grp,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "w_u": w_u,
        "w_v": w_v,
        "lam_disp": float(best_lam),
    }


def _apply_dispersion_batch(
    fit_params: dict[str, Any],
    df: pd.DataFrame,
    X_disp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gids = _group_ids_from_df(df)
    log_ss_grp = np.asarray(fit_params["log_ss_grp"], dtype=np.float64)
    log_sd_grp = np.asarray(fit_params["log_sd_grp"], dtype=np.float64)
    mu_x = np.asarray(fit_params["mu_x"], dtype=np.float64)
    sd_x = np.maximum(np.asarray(fit_params["sd_x"], dtype=np.float64), 1e-6)
    w_u = np.asarray(fit_params["w_u"], dtype=np.float64)
    w_v = np.asarray(fit_params["w_v"], dtype=np.float64)

    Xs = (np.asarray(X_disp, dtype=np.float64) - mu_x) / sd_x
    log_ss = log_ss_grp[gids] + np.clip(Xs @ w_u, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
    log_sd = log_sd_grp[gids] + np.clip(Xs @ w_v, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
    sig_sum = np.exp(np.clip(log_ss, math.log(SIGMA_MIN), math.log(SIGMA_MAX)))
    sig_diff = np.exp(np.clip(log_sd, math.log(SIGMA_MIN), math.log(SIGMA_MAX)))
    return sig_sum, sig_diff


def fit_deriv_dispersion_model(
    wf_path: Path | None = None,
    elo_path: Path | None = None,
    bl_feat_path: Path | None = None,
    deriv_feat_path: Path | None = None,
    raw_gh_dir: Path = RAW_GH_DIR,
    lam_ext_b5: float = 2000.0,
    lam_grid: tuple[float, ...] = LAM_GRID_DEFAULT,
    fixed_lam_disp: float | None = None,
    mu0_l1_grid: tuple[float, ...] = MU0_L1_GRID_DEFAULT,
    mu0_l2_grid: tuple[float, ...] = MU0_L2_GRID_DEFAULT,
    fixed_mu0_l1: float | None = None,
    fixed_mu0_l2: float | None = None,
    verify_oos: bool = True,
    df: pd.DataFrame | None = None,
    X_disp: np.ndarray | None = None,
    p_win: np.ndarray | None = None,
    X_mu0: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit H4 Bo3/Bo5/tour dispersion + H8 sparse Elastic-Net `mu0` hold-rate model and verify 2025-2026 OOS parity.

    When `df`, `X_disp`, and `p_win` are all supplied (e.g. in unit tests), fits directly on
    the provided synthetic dataset without reading local scratch parquets (optionally fitting
    `mu0_hold_model` when `X_mu0` is also supplied).
    Otherwise loads the canonical 2019-2026 completed derivatives dataset, verifies exact locked
    2025-2026 OOS parity (`Joint = 0.954846`, `TG CRPS = 3.47307`, `Set Betting mLL = 1.258505`,
    `O/U 22.5 LL = 0.607761`) when `verify_oos=True`, and then fits the full 2019-2026
    production JSON artifact.
    """
    if df is not None and X_disp is not None and p_win is not None:
        df_c = df.reset_index(drop=True)
        pw_c = np.asarray(p_win, dtype=np.float64)
        xd_c = np.asarray(X_disp, dtype=np.float64)
        years = df_c["year"].to_numpy(dtype=np.int32)
        fit_full = _fit_dispersion_core(
            df_c,
            pw_c,
            xd_c,
            lam_grid=lam_grid,
            fixed_lam=fixed_lam_disp,
        )
        mu0_full: dict[str, Any] | None = None
        if X_mu0 is not None:
            ss_c, sd_c = _apply_dispersion_batch(fit_full, df_c, xd_c)
            mu0_full = _fit_mu0_enet_core(
                df_c,
                pw_c,
                np.asarray(X_mu0, dtype=np.float64),
                ss_c,
                sd_c,
                l1_grid=mu0_l1_grid,
                l2_grid=mu0_l2_grid,
                fixed_l1=fixed_mu0_l1,
                fixed_l2=fixed_mu0_l2,
            )
        return _assemble_model_json(
            fit_full=fit_full,
            mu0_full=mu0_full,
            years=years,
            n_train=len(df_c),
            oos_report={},
        )

    full_df, X_base, X_ext, y, full_X_disp = load_completed_derivatives_dataset(
        wf_path=wf_path,
        elo_path=elo_path,
        bl_feat_path=bl_feat_path,
        deriv_feat_path=deriv_feat_path,
        raw_gh_dir=raw_gh_dir,
    )
    full_X_mu0 = load_mu0_features_for_df(full_df, deriv_feat_path=deriv_feat_path)
    years = full_df["year"].to_numpy(dtype=np.int32)

    oos_report: dict[str, Any] = {}
    if verify_oos:
        tr_m = years <= 2024
        ho_m = (years == 2025) | (years == 2026)
        tr_df = full_df.loc[tr_m].reset_index(drop=True)
        ho_df = full_df.loc[ho_m].reset_index(drop=True)

        # Baseline legacy R1_v7_Lean + default (sigma_form=0.22, rho_form=0.85, ev=0.04)
        w_b0, sd_b0 = blm.fit_baseline_r1_lean(X_base[tr_m], y[tr_m])
        L_ho_base = np.column_stack([X_base[ho_m, :2], X_base[ho_m, 2:] / sd_b0]) @ w_b0
        p_ho_base = _clip_p(blm._sig_vec(L_ho_base))
        ho_base_spw = default_base_spw(ho_df["tour"], ho_df["surface"])
        pr_base = price_joint_derivatives(
            p_match_target=p_ho_base,
            base_spw=ho_base_spw,
            best_of=ho_df["best_of"].to_numpy(dtype=np.int32),
            n_quad=5,
            n_iter=24,
        )
        base_losses = compute_derivative_losses(ho_df, pr_base)

        # B5 win-probability anchor fit strictly on <= 2024
        w_j, sd_bj, sd_ej = blm.fit_mirrored_ridge_joint(
            X_base[tr_m], X_ext[tr_m], y[tr_m], lam_ext=lam_ext_b5
        )
        L_tr_b5 = np.column_stack([X_base[tr_m, :2], X_base[tr_m, 2:] / sd_bj, X_ext[tr_m] / sd_ej]) @ w_j
        L_ho_b5 = np.column_stack([X_base[ho_m, :2], X_base[ho_m, 2:] / sd_bj, X_ext[ho_m] / sd_ej]) @ w_j
        p_tr_b5 = _clip_p(blm._sig_vec(L_tr_b5))
        p_ho_b5 = _clip_p(blm._sig_vec(L_ho_b5))

        fit_oos = _fit_dispersion_core(
            tr_df,
            p_tr_b5,
            full_X_disp[tr_m],
            lam_grid=lam_grid,
            fixed_lam=fixed_lam_disp,
        )
        sig_sum_tr, sig_diff_tr = _apply_dispersion_batch(fit_oos, tr_df, full_X_disp[tr_m])
        mu0_oos = _fit_mu0_enet_core(
            tr_df,
            p_tr_b5,
            full_X_mu0[tr_m],
            sig_sum_tr,
            sig_diff_tr,
            l1_grid=mu0_l1_grid,
            l2_grid=mu0_l2_grid,
            fixed_l1=fixed_mu0_l1,
            fixed_l2=fixed_mu0_l2,
        )

        sig_sum_ho, sig_diff_ho = _apply_dispersion_batch(fit_oos, ho_df, full_X_disp[ho_m])
        spw_ho_h8 = _apply_mu0_batch(mu0_oos, ho_df, full_X_mu0[ho_m])
        pr_ho = price_joint_derivatives(
            p_match_target=p_ho_b5,
            base_spw=spw_ho_h8,
            best_of=ho_df["best_of"].to_numpy(dtype=np.int32),
            sigma_sum_override=sig_sum_ho,
            sigma_diff_override=sig_diff_ho,
            n_quad=5,
            n_iter=24,
        )
        ho_losses = compute_derivative_losses(ho_df, pr_ho)

        joint_oos = float(ho_losses["joint_loss"].mean())
        sb_oos = float(ho_losses["sb_mll"].mean())
        crps_oos = float(ho_losses["tg_crps"].mean())
        mae_oos = float(ho_losses["tg_ae"].mean())
        ou_oos = float(ho_losses["ou225_ll"].mean())

        base_joint = float(base_losses["joint_loss"].mean())
        base_sb = float(base_losses["sb_mll"].mean())
        base_crps = float(base_losses["tg_crps"].mean())
        base_mae = float(base_losses["tg_ae"].mean())
        base_ou = float(base_losses["ou225_ll"].mean())

        if abs(joint_oos - 0.954846) > 5e-6:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED on Joint: got {joint_oos:.6f}, expected 0.954846"
            )
        if abs(crps_oos - 3.47307) > 5e-5:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED on TG CRPS: got {crps_oos:.5f}, expected 3.47307"
            )
        if abs(sb_oos - 1.258505) > 5e-6:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED on Set Betting mLL: got {sb_oos:.6f}, expected 1.258505"
            )
        if abs(ou_oos - 0.607761) > 5e-6:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED on O/U 22.5 LL: got {ou_oos:.6f}, expected 0.607761"
            )

        oos_report = {
            "n_oos": int(ho_m.sum()),
            "n_bo3": int((ho_df["best_of"] == 3).sum()),
            "n_bo5": int((ho_df["best_of"] == 5).sum()),
            "baseline_joint_loss": round(base_joint, 6),
            "joint_loss": round(joint_oos, 6),
            "delta_joint_vs_baseline": round(joint_oos - base_joint, 6),
            "baseline_set_betting_mll": round(base_sb, 6),
            "set_betting_mll": round(sb_oos, 6),
            "baseline_total_games_crps": round(base_crps, 5),
            "total_games_crps": round(crps_oos, 5),
            "baseline_total_games_mae": round(base_mae, 4),
            "total_games_mae": round(mae_oos, 4),
            "baseline_ou_22_5_ll": round(base_ou, 6),
            "ou_22_5_ll": round(ou_oos, 6),
            "lam_disp_oos": float(fit_oos["lam_disp"]),
            "mu0_l1_oos": float(mu0_oos["l1_frac"]),
            "mu0_l2_oos": float(mu0_oos["lam_l2"]),
            "oos_fit_params": {
                "groups": fit_oos["groups"],
                "mu_x": [float(v) for v in fit_oos["mu_x"]],
                "sd_x": [float(v) for v in fit_oos["sd_x"]],
                "w_log_sigma_sum": [float(v) for v in fit_oos["w_u"]],
                "w_log_sigma_diff": [float(v) for v in fit_oos["w_v"]],
                "mu0_hold_model": mu0_oos,
            },
        }

    # Full production fit on 2019-2026 completed matches
    w_full, sd_bf, sd_ef = blm.fit_mirrored_ridge_joint(X_base, X_ext, y, lam_ext=lam_ext_b5)
    L_all_b5 = np.column_stack([X_base[:, :2], X_base[:, 2:] / sd_bf, X_ext / sd_ef]) @ w_full
    p_all_b5 = _clip_p(blm._sig_vec(L_all_b5))

    fit_full = _fit_dispersion_core(
        full_df,
        p_all_b5,
        full_X_disp,
        lam_grid=lam_grid,
        fixed_lam=fixed_lam_disp,
    )
    sig_sum_all, sig_diff_all = _apply_dispersion_batch(fit_full, full_df, full_X_disp)
    mu0_full = _fit_mu0_enet_core(
        full_df,
        p_all_b5,
        full_X_mu0,
        sig_sum_all,
        sig_diff_all,
        l1_grid=mu0_l1_grid,
        l2_grid=mu0_l2_grid,
        fixed_l1=fixed_mu0_l1,
        fixed_l2=fixed_mu0_l2,
    )
    return _assemble_model_json(
        fit_full=fit_full,
        mu0_full=mu0_full,
        years=years,
        n_train=len(full_df),
        oos_report=oos_report,
    )


def _assemble_model_json(
    fit_full: dict[str, Any],
    years: np.ndarray,
    n_train: int,
    oos_report: dict[str, Any],
    mu0_full: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model_version": "v7.3_deriv_dispersion_h8_enet_mu0" if mu0_full is not None else "v7.2_deriv_dispersion_h4_b1b2",
        "source_pr": "dropshotverse#95" if mu0_full is not None else "dropshotverse#93",
        "champion_tag": "h8_sparse_enet_mu0_plus_h4_sigma" if mu0_full is not None else "h4_b1_b2_fatigue_layoff_dispersion",
        "trained_years": f"{int(years.min())}-{int(years.max())}",
        "n_train_matches": int(n_train),
        "lam_disp": float(fit_full["lam_disp"]),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_legacy_defaults": {
            "sigma_form": LEGACY_SIGMA_FORM,
            "rho_form": LEGACY_RHO_FORM,
            "epistemic_var": LEGACY_EPISTEMIC_VAR,
            "sigma_sum": BASELINE_SIGMA_SUM,
            "sigma_diff": BASELINE_SIGMA_DIFF,
        },
        "bounds": {
            "delta_log_sigma_min": DELTA_LOG_SIGMA_MIN,
            "delta_log_sigma_max": DELTA_LOG_SIGMA_MAX,
            "sigma_min": SIGMA_MIN,
            "sigma_max": SIGMA_MAX,
        },
        "group_order": list(GROUP_KEYS),
        "groups": fit_full["groups"],
        "surface_groups": {k: dict(v) for k, v in DEFAULT_SURFACE_GROUPS.items()},
        "market_anchored_groups": {k: dict(v) for k, v in DEFAULT_MARKET_ANCHORED_GROUPS.items()},
        "tier_groups": {k: dict(v) for k, v in DEFAULT_TIER_GROUPS.items()},
        "base_spw_challenger": {f"{t}_{s}": float(v) for (t, s), v in BASE_SPW_BY_TOUR_SURFACE_CHALLENGER.items()},
        "indoor_hard_venue_spw": dict(DEFAULT_INDOOR_HARD_VENUE_SPW),
        "clay_venue_spw": {t: dict(m) for t, m in DEFAULT_CLAY_VENUE_SPW.items()},
        "clay_weather_spw_weights": {t: dict(m) for t, m in DEFAULT_CLAY_WEATHER_SPW_WEIGHTS.items()},
        "feature_names": list(B1_B2_DISP_COLS),
        "mu_x": [float(v) for v in fit_full["mu_x"]],
        "sd_x": [float(v) for v in fit_full["sd_x"]],
        "w_log_sigma_sum": [float(v) for v in fit_full["w_u"]],
        "w_log_sigma_diff": [float(v) for v in fit_full["w_v"]],
        "locked_oos_2025_2026_verification": oos_report,
    }
    if mu0_full is not None:
        out["mu0_hold_model"] = mu0_full
    return out


def validate_deriv_dispersion_model_json(model_json: Any) -> dict[str, Any]:
    """Validate schema, group keys, bounds, finiteness, and optional H8 `mu0_hold_model` block."""
    if not isinstance(model_json, dict):
        raise ValueError("v7_deriv_dispersion_model.json must be a JSON object")

    n_feat = len(B1_B2_DISP_COLS)
    if list(model_json.get("feature_names") or []) != list(B1_B2_DISP_COLS):
        raise ValueError(f"v7_deriv_dispersion_model.json feature_names mismatch (expected {n_feat} features)")

    groups = model_json.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("v7_deriv_dispersion_model.json missing groups dict")
    for gk in GROUP_KEYS:
        g = groups.get(gk)
        if not isinstance(g, dict):
            raise ValueError(f"v7_deriv_dispersion_model.json missing group '{gk}'")
        for fld in ("log_sigma_sum", "log_sigma_diff", "sigma_sum", "sigma_diff"):
            val = _f(g.get(fld), float("nan"))
            if not math.isfinite(val):
                raise ValueError(f"v7_deriv_dispersion_model.json non-finite {gk}.{fld}")
        if not (SIGMA_MIN <= float(g["sigma_sum"]) <= SIGMA_MAX):
            raise ValueError(f"v7_deriv_dispersion_model.json out-of-bounds {gk}.sigma_sum={g['sigma_sum']}")
        if not (SIGMA_MIN <= float(g["sigma_diff"]) <= SIGMA_MAX):
            raise ValueError(f"v7_deriv_dispersion_model.json out-of-bounds {gk}.sigma_diff={g['sigma_diff']}")

    for vec_key in ("mu_x", "sd_x", "w_log_sigma_sum", "w_log_sigma_diff"):
        arr = np.asarray(model_json.get(vec_key) or [], dtype=np.float64)
        if len(arr) != n_feat or not np.all(np.isfinite(arr)):
            raise ValueError(f"v7_deriv_dispersion_model.json invalid or non-finite {vec_key}")
    sd_arr = np.asarray(model_json["sd_x"], dtype=np.float64)
    if np.any(sd_arr <= 0.0):
        raise ValueError("v7_deriv_dispersion_model.json sd_x must be strictly positive")

    mu0_blk = model_json.get("mu0_hold_model")
    if mu0_blk is not None:
        if not isinstance(mu0_blk, dict):
            raise ValueError("v7_deriv_dispersion_model.json mu0_hold_model must be a JSON object")
        n_m = len(MU0_ENET_FEATURE_NAMES)
        if list(mu0_blk.get("feature_names") or []) != list(MU0_ENET_FEATURE_NAMES):
            raise ValueError(f"v7_deriv_dispersion_model.json mu0_hold_model feature_names mismatch (expected {n_m})")
        if not math.isfinite(_f(mu0_blk.get("intercept"), float("nan"))):
            raise ValueError("v7_deriv_dispersion_model.json mu0_hold_model non-finite intercept")
        for vec_key in ("mu_xm", "sd_xm", "w_mu0"):
            arr = np.asarray(mu0_blk.get(vec_key) or [], dtype=np.float64)
            if len(arr) != n_m or not np.all(np.isfinite(arr)):
                raise ValueError(f"v7_deriv_dispersion_model.json mu0_hold_model invalid or non-finite {vec_key}")
        if np.any(np.asarray(mu0_blk["sd_xm"], dtype=np.float64) <= 0.0):
            raise ValueError("v7_deriv_dispersion_model.json mu0_hold_model sd_xm must be strictly positive")

    for opt_grp_key in ("surface_groups", "market_anchored_groups", "tier_groups"):
        opt_blk = model_json.get(opt_grp_key)
        if opt_blk is not None:
            if not isinstance(opt_blk, dict):
                raise ValueError(f"v7_deriv_dispersion_model.json {opt_grp_key} must be a JSON object")
            for gk, g in opt_blk.items():
                if not isinstance(g, dict):
                    raise ValueError(f"v7_deriv_dispersion_model.json invalid {opt_grp_key}.{gk}")
                for fld in ("log_sigma_sum", "log_sigma_diff", "sigma_sum", "sigma_diff"):
                    val = _f(g.get(fld), float("nan"))
                    if not math.isfinite(val):
                        raise ValueError(f"v7_deriv_dispersion_model.json non-finite {opt_grp_key}.{gk}.{fld}")
                if not (SIGMA_MIN <= float(g["sigma_sum"]) <= SIGMA_MAX):
                    raise ValueError(f"v7_deriv_dispersion_model.json out-of-bounds {opt_grp_key}.{gk}.sigma_sum")
                if not (SIGMA_MIN <= float(g["sigma_diff"]) <= SIGMA_MAX):
                    raise ValueError(f"v7_deriv_dispersion_model.json out-of-bounds {opt_grp_key}.{gk}.sigma_diff")

    return model_json


def write_deriv_dispersion_model_json(
    model_json: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """Validate and atomically write `v7_deriv_dispersion_model.json`."""
    validate_deriv_dispersion_model_json(model_json)
    target = Path(out_path) if out_path is not None else DERIV_DISP_MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def load_deriv_dispersion_model(
    model_path: Path | None = None,
    allow_remote: bool = True,
) -> dict[str, Any] | None:
    """Lazy-load `v7_deriv_dispersion_model.json` (auto-fetching from R2 if absent locally)."""
    global _DERIV_MODEL_CACHE, _DERIV_MODEL_CHECKED
    if model_path is None and _DERIV_MODEL_CHECKED:
        return _DERIV_MODEL_CACHE

    p = Path(model_path) if model_path is not None else DERIV_DISP_MODEL_PATH
    if not p.exists() and allow_remote:
        try:
            req = urllib.request.Request(
                DERIV_DISP_MODEL_R2_URL, headers={"User-Agent": "dropshotverse-v72-deriv/1.0"}
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_txt = resp.read().decode("utf-8")
            obj = json.loads(raw_txt)
            validate_deriv_dispersion_model_json(obj)
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(raw_txt, encoding="utf-8")
            except Exception:
                pass
            if model_path is None:
                _DERIV_MODEL_CACHE = obj
                _DERIV_MODEL_CHECKED = True
            return obj
        except Exception:
            if model_path is None:
                _DERIV_MODEL_CHECKED = True
            return None

    if not p.exists():
        if model_path is None:
            _DERIV_MODEL_CHECKED = True
        return None

    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        validate_deriv_dispersion_model_json(obj)
    except Exception:
        obj = None

    if model_path is None:
        _DERIV_MODEL_CACHE = obj
        _DERIV_MODEL_CHECKED = True
    return obj


# ---------------------------------------------------------------------------
# Exact Symmetric Live Dispersion Inference Helper
# ---------------------------------------------------------------------------

_DERIV_BL_SENTINEL_KEYS: tuple[str, ...] = (
    "bl_days_since_last_comp",
    "bl_first_back_ret",
    "bl_ret_decay_21d",
    "bl_mins_3d",
    "bl_sets_3d",
    "bl_games_7d",
    "bl_kal_s",
    "bl_kal_g",
)


def has_deriv_dispersion_state(state: dict[str, Any] | None) -> bool:
    """Return True if a player state dict carries valid causal `bl_*` dispersion signals."""
    if not isinstance(state, dict) or not state:
        return False
    if "bl_has_state" in state:
        return _f(state.get("bl_has_state"), 0.0) >= 0.5
    for k in _DERIV_BL_SENTINEL_KEYS:
        if k in state and math.isfinite(_f(state.get(k), float("nan"))):
            return True
    return False


def _extract_single_player_disp_state(
    state: dict[str, Any],
    match_ts: pd.Timestamp | None,
    entry_str: str,
    mu_x_map: dict[str, float],
) -> dict[str, float]:
    asof = pd.to_datetime(state.get("ratings_as_of"), errors="coerce")
    if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
        asof = asof.tz_localize(None)
    dt_d = (
        max(0.0, float((match_ts - asof).days))
        if (match_ts is not None and pd.notna(match_ts) and pd.notna(asof))
        else 0.0
    )

    # B1: layoff, retirement decay, entry
    raw_dsl = _f(state.get("bl_days_since_last_comp"), float("nan"))
    if not math.isfinite(raw_dsl):
        raw_dsl = _f(state.get("days_since_last"), 14.0)
    days_off = min(365.0, max(1.0, raw_dsl + dt_d))
    log_days_off = math.log1p(days_off)
    lay60 = 1.0 if days_off > 60.0 else 0.0
    lay120 = 1.0 if days_off > 120.0 else 0.0

    first_back_ret = 1.0 if _f(state.get("bl_first_back_ret"), 0.0) >= 0.5 else 0.0
    ds_ret = _f(state.get("bl_days_since_self_ret"), 999.0)
    if dt_d == 0.0 and ("bl_ret_decay_21d" in state) and math.isfinite(_f(state.get("bl_ret_decay_21d"), float("nan"))):
        ret_d21 = max(0.0, min(1.0, _f(state.get("bl_ret_decay_21d"), 0.0)))
    else:
        gap_r = ds_ret + dt_d
        ret_d21 = math.exp(-max(1.0, gap_r) / 21.0) if gap_r <= 365.0 else 0.0

    ent_up = str(entry_str or "").strip().upper()
    entry_wc = 1.0 if ent_up == "WC" else 0.0
    entry_pr = 1.0 if ent_up in ("PR", "SR") else 0.0

    # B2: short-window fatigue (decays smoothly to 0 beyond window)
    w3 = math.exp(-dt_d / 3.0) if dt_d <= 3.0 else 0.0
    w3_lin = max(0.0, 1.0 - dt_d / 3.0) if dt_d <= 3.0 else 0.0
    w7_lin = max(0.0, 1.0 - dt_d / 7.0) if dt_d <= 7.0 else 0.0
    min_3d = max(0.0, _f(state.get("bl_mins_3d"), 0.0)) * w3
    sets_3d = max(0.0, _f(state.get("bl_sets_3d"), 0.0)) * w3_lin
    games_7d = max(0.0, _f(state.get("bl_games_7d"), 0.0)) * w7_lin
    prior_5set_tb = max(0.0, _f(state.get("bl_prior_5set_tb"), 0.0)) if dt_d <= 3.0 else 0.0
    prior_heavy_min = max(0.0, _f(state.get("bl_prior_heavy_min"), 0.0)) if dt_d <= 3.0 else 0.0
    prev_wk_deep = max(0.0, _f(state.get("bl_prev_wk_deep"), 0.0)) if dt_d <= 10.0 else 0.0

    if "bl_st_sets" in state and math.isfinite(_f(state.get("bl_st_sets"), float("nan"))):
        st_sets = max(0.0, _f(state.get("bl_st_sets"), 0.0)) if dt_d <= 5.0 else 0.0
    else:
        st_sets = 0.5 * mu_x_map.get("b2_st_sets_sum", 5.675)

    # B3 uncertainty: neutral mean-imputation when live snapshot omits Kalman variance cols
    if "bl_kal_unc" in state and math.isfinite(_f(state.get("bl_kal_unc"), float("nan"))):
        kal_unc = max(0.0, _f(state.get("bl_kal_unc")))
    elif (
        "bl_kal_s_var" in state
        and "bl_kal_r_var" in state
        and math.isfinite(_f(state.get("bl_kal_s_var"), float("nan")))
        and math.isfinite(_f(state.get("bl_kal_r_var"), float("nan")))
    ):
        kal_unc = math.sqrt(max(0.0, _f(state.get("bl_kal_s_var")) + _f(state.get("bl_kal_r_var"))))
    else:
        kal_unc = 0.5 * mu_x_map.get("b3_kal_unc_sum", 0.0666)

    if "bl_kal_w_unc" in state and math.isfinite(_f(state.get("bl_kal_w_unc"), float("nan"))):
        kal_w_unc = max(0.0, _f(state.get("bl_kal_w_unc")))
    elif "bl_kal_w_var" in state and math.isfinite(_f(state.get("bl_kal_w_var"), float("nan"))):
        kal_w_unc = math.sqrt(max(0.0, _f(state.get("bl_kal_w_var"))))
    else:
        kal_w_unc = 0.5 * mu_x_map.get("b3_kal_w_unc_sum", 0.7969)

    return {
        "first_back_ret": first_back_ret,
        "ret_d21": ret_d21,
        "log_days_off": log_days_off,
        "lay60": lay60,
        "lay120": lay120,
        "entry_wc": entry_wc,
        "entry_pr": entry_pr,
        "min_3d": min_3d,
        "sets_3d": sets_3d,
        "games_7d": games_7d,
        "prior_5set_tb": prior_5set_tb,
        "prior_heavy_min": prior_heavy_min,
        "prev_wk_deep": prev_wk_deep,
        "st_sets": st_sets,
        "kal_unc": kal_unc,
        "kal_w_unc": kal_w_unc,
    }


def build_deriv_dispersion_features(
    p1_state: dict[str, Any],
    p2_state: dict[str, Any],
    *,
    mu_x: np.ndarray | list[float] | None = None,
    match_date: str | pd.Timestamp | None = None,
    p1_entry: str = "",
    p2_entry: str = "",
) -> np.ndarray:
    """Build exact 16-element player-swap-symmetric feature vector aligned to `B1_B2_DISP_COLS`."""
    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else None
    if m_ts is not None and pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)

    mu_map: dict[str, float] = {}
    if mu_x is not None and len(mu_x) == len(B1_B2_DISP_COLS):
        mu_map = {col: _f(v, 0.0) for col, v in zip(B1_B2_DISP_COLS, mu_x)}

    s1 = _extract_single_player_disp_state(p1_state, m_ts, p1_entry, mu_map)
    s2 = _extract_single_player_disp_state(p2_state, m_ts, p2_entry, mu_map)

    vals = [
        s1["first_back_ret"] + s2["first_back_ret"],
        s1["ret_d21"] + s2["ret_d21"],
        s1["log_days_off"] + s2["log_days_off"],
        s1["lay60"] + s2["lay60"],
        s1["lay120"] + s2["lay120"],
        s1["entry_wc"] + s2["entry_wc"],
        s1["entry_pr"] + s2["entry_pr"],
        s1["min_3d"] + s2["min_3d"],
        s1["sets_3d"] + s2["sets_3d"],
        s1["games_7d"] + s2["games_7d"],
        s1["prior_5set_tb"] + s2["prior_5set_tb"],
        s1["prior_heavy_min"] + s2["prior_heavy_min"],
        s1["prev_wk_deep"] + s2["prev_wk_deep"],
        s1["st_sets"] + s2["st_sets"],
        s1["kal_unc"] + s2["kal_unc"],
        s1["kal_w_unc"] + s2["kal_w_unc"],
    ]
    arr = np.asarray(vals, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, 0.0)


def _resolve_dispersion_group(
    model_json: dict[str, Any],
    *,
    tour: str,
    best_of: int,
    surface: str = "",
    market_anchored: bool = False,
    tier: str = "",
    indoor: bool = False,
) -> dict[str, Any] | None:
    """Resolve the active dispersion baseline group with 100% legacy backward compatibility.

    - Legacy calls (`surface=""`, `market_anchored=False`, `tier=""`, `indoor=False`)
      resolve strictly from `groups[g_key]`.
    - When `tier` is Challenger (`"c"`, `"ch"`, `"chall"`, `"challenger"`) on ATP Bo3,
      selects `tier_groups["atp_challenger_bo3"]` (D-78).
    - When `market_anchored=True`, prefers `market_anchored_groups` (using `atp_bo5_hard` /
      `atp_bo5_nonhard` on ATP Bo5, or `atp_bo3_indoor_hard` when `indoor=True` on ATP Hard Bo3).
    - When `market_anchored=False` and `surface` is supplied on ATP Bo5, checks `surface_groups`
      (`atp_bo5_hard` / `atp_bo5_nonhard`), falling back to `groups[g_key]`.
    """
    g_key = group_key_for_match(tour=tour, best_of=best_of)
    t_raw = str(tier or "").strip().lower()
    if g_key == "atp_bo3" and t_raw in ("c", "ch", "chall", "challenger"):
        t_groups = model_json.get("tier_groups")
        if isinstance(t_groups, dict) and isinstance(t_groups.get("atp_challenger_bo3"), dict):
            return t_groups["atp_challenger_bo3"]
        return DEFAULT_TIER_GROUPS["atp_challenger_bo3"]

    s_raw = str(surface or "").strip().lower()
    surf_key: str | None = None
    if g_key == "atp_bo5" and s_raw:
        surf_key = "atp_bo5_hard" if "hard" in s_raw else "atp_bo5_nonhard"
    elif g_key == "atp_bo3" and bool(indoor) and (not s_raw or "hard" in s_raw):
        surf_key = "atp_bo3_indoor_hard"

    if market_anchored:
        ma_groups = model_json.get("market_anchored_groups")
        if isinstance(ma_groups, dict):
            if surf_key and isinstance(ma_groups.get(surf_key), dict):
                return ma_groups[surf_key]
            if isinstance(ma_groups.get(g_key), dict):
                return ma_groups[g_key]
        elif surf_key and surf_key in DEFAULT_MARKET_ANCHORED_GROUPS:
            return DEFAULT_MARKET_ANCHORED_GROUPS[surf_key]
        elif g_key in DEFAULT_MARKET_ANCHORED_GROUPS:
            return DEFAULT_MARKET_ANCHORED_GROUPS[g_key]

    if surf_key:
        s_groups = model_json.get("surface_groups")
        if isinstance(s_groups, dict) and isinstance(s_groups.get(surf_key), dict):
            return s_groups[surf_key]

    groups = model_json.get("groups")
    if not isinstance(groups, dict):
        return None
    grp = groups.get(g_key)
    return grp if isinstance(grp, dict) else None


def predict_deriv_sigmas(
    p1_state: dict[str, Any] | None,
    p2_state: dict[str, Any] | None,
    tour: str = "atp",
    best_of: int = 3,
    model_json: dict[str, Any] | None = None,
    *,
    surface: str = "",
    market_anchored: bool = False,
    tier: str = "",
    indoor: bool = False,
    match_date: str | pd.Timestamp | None = None,
    p1_entry: str = "",
    p2_entry: str = "",
) -> tuple[float, float]:
    """Predict calibrated 2D-GH `(sigma_sum, sigma_diff)` with exact player-swap symmetry.

    Guarantees:
      - Exact symmetry: `predict_deriv_sigmas(A, B, ...) == predict_deriv_sigmas(B, A, ...)`
        bit-for-bit (when `p1_entry` and `p2_entry` are swapped correspondingly).
      - Strictly positive finite outputs bounded within `[sigma_min, sigma_max]` (`[0.02, 0.65]`).
      - Backward compatible: omitting `surface`, `market_anchored`, `tier`, and `indoor`
        reproduces legacy `(tour, best_of)` group baselines bit-for-bit.
      - D-77/D-78 support: `surface="Hard"` on ATP Bo5, `market_anchored=True`, `tier="challenger"`,
        and `indoor=True` on ATP Hard Bo3 select the verified OOS dispersion baselines.
    """
    if not isinstance(model_json, dict):
        return float(BASELINE_SIGMA_SUM), float(BASELINE_SIGMA_DIFF)

    grp = _resolve_dispersion_group(
        model_json,
        tour=tour,
        best_of=best_of,
        surface=surface,
        market_anchored=market_anchored,
        tier=tier,
        indoor=indoor,
    )
    if not isinstance(grp, dict):
        return float(BASELINE_SIGMA_SUM), float(BASELINE_SIGMA_DIFF)

    bounds = model_json.get("bounds") or {}
    d_min = _f(bounds.get("delta_log_sigma_min"), DELTA_LOG_SIGMA_MIN)
    d_max = _f(bounds.get("delta_log_sigma_max"), DELTA_LOG_SIGMA_MAX)
    s_min = max(1e-4, _f(bounds.get("sigma_min"), SIGMA_MIN))
    s_max = max(s_min, _f(bounds.get("sigma_max"), SIGMA_MAX))

    base_u = _f(grp.get("log_sigma_sum"), float("nan"))
    base_v = _f(grp.get("log_sigma_diff"), float("nan"))
    if not (math.isfinite(base_u) and math.isfinite(base_v)):
        return float(BASELINE_SIGMA_SUM), float(BASELINE_SIGMA_DIFF)

    grp_sig_sum = float(max(s_min, min(s_max, math.exp(base_u))))
    grp_sig_diff = float(max(s_min, min(s_max, math.exp(base_v))))

    if not (has_deriv_dispersion_state(p1_state) and has_deriv_dispersion_state(p2_state)):
        return grp_sig_sum, grp_sig_diff
    assert p1_state is not None and p2_state is not None

    n_feat = len(B1_B2_DISP_COLS)
    mu_x = np.asarray(model_json.get("mu_x") or [], dtype=np.float64)
    sd_x = np.asarray(model_json.get("sd_x") or [], dtype=np.float64)
    w_u = np.asarray(model_json.get("w_log_sigma_sum") or [], dtype=np.float64)
    w_v = np.asarray(model_json.get("w_log_sigma_diff") or [], dtype=np.float64)
    if (
        len(mu_x) != n_feat
        or len(sd_x) != n_feat
        or len(w_u) != n_feat
        or len(w_v) != n_feat
        or not (
            np.all(np.isfinite(mu_x))
            and np.all(np.isfinite(sd_x))
            and np.all(np.isfinite(w_u))
            and np.all(np.isfinite(w_v))
        )
    ):
        return grp_sig_sum, grp_sig_diff

    x_raw = build_deriv_dispersion_features(
        p1_state,
        p2_state,
        mu_x=mu_x,
        match_date=match_date,
        p1_entry=p1_entry,
        p2_entry=p2_entry,
    )
    xs = (x_raw - mu_x) / np.maximum(sd_x, 1e-6)
    du = float(np.clip(np.dot(xs, w_u), d_min, d_max))
    dv = float(np.clip(np.dot(xs, w_v), d_min, d_max))

    sig_sum = math.exp(base_u + du)
    sig_diff = math.exp(base_v + dv)
    if not (math.isfinite(sig_sum) and math.isfinite(sig_diff)):
        return grp_sig_sum, grp_sig_diff

    return (
        float(max(s_min, min(s_max, sig_sum))),
        float(max(s_min, min(s_max, sig_diff))),
    )


def build_deriv_mu0_features(
    p1_state: dict[str, Any],
    p2_state: dict[str, Any],
    tour: str = "atp",
    surface: str = "Hard",
    best_of: int = 3,
    *,
    is_indoor: float = 0.0,
    elevation_km: float = 0.0,
    tourney_cpi: float = 0.0,
    prior_cpi_spw: float | None = None,
) -> np.ndarray:
    """Build exact 19-element player-swap-symmetric feature vector aligned to `MU0_ENET_FEATURE_NAMES`."""
    t_low = str(tour or "atp").strip().lower()
    s_raw = str(surface or "Hard").strip().lower()
    s_clean = s_raw if s_raw in ("hard", "clay", "grass") else "hard"
    bo = 5 if int(best_of) == 5 else 3

    b_spw = float(BASE_SPW_BY_TOUR_SURFACE.get((t_low, s_clean), 0.635 if t_low == "atp" else 0.560))
    b_s1_in = 0.620 if t_low == "atp" else 0.615
    b_s1_won = 0.725 if t_low == "atp" else 0.655
    b_s2_won = 0.515 if t_low == "atp" else 0.465
    ht_med = 186.0 if t_low == "atp" else 173.0

    def _p_vals(st: dict[str, Any]) -> dict[str, float]:
        s_tot = _f(st.get("bl_kal_s"), 0.0) + 0.5 * _f(st.get(f"bl_kal_s_{s_clean}"), 0.0)
        r_tot = _f(st.get("bl_kal_r"), 0.0) + 0.5 * _f(st.get(f"bl_kal_r_{s_clean}"), 0.0)
        s1_in_abs = max(0.40, min(0.82, b_s1_in + _f(st.get("bl_ewm_s1_in"), 0.0)))
        ht_raw = _f(st.get("bl_height_cm"), float("nan"))
        ht_c = ht_raw if (math.isfinite(ht_raw) and 145.0 <= ht_raw <= 220.0) else ht_med
        return {
            "kal_s": s_tot,
            "kal_r": r_tot,
            "kal_s1": _f(st.get("bl_kal_s1"), 0.0),
            "kal_r1": _f(st.get("bl_kal_r1"), 0.0),
            "kal_s2": _f(st.get("bl_kal_s2"), 0.0),
            "kal_r2": _f(st.get("bl_kal_r2"), 0.0),
            "s1_in_abs": s1_in_abs,
            "s1_won": _f(st.get("bl_ewm_s1_won"), 0.0),
            "s2_won": _f(st.get("bl_ewm_s2_won"), 0.0),
            "ace": _f(st.get("bl_ewm_ace_rate"), 0.0),
            "hold": blm.p_hold_exact(b_spw + s_tot),
            "brk": 1.0 - blm.p_hold_exact(b_spw - r_tot),
            "ht": ht_c,
        }

    p1 = _p_vals(p1_state)
    p2 = _p_vals(p2_state)

    def _spw_blend(srv: dict[str, float], ret: dict[str, float]) -> float:
        p_comp = (
            srv["s1_in_abs"] * max(0.25, min(0.92, b_s1_won + srv["kal_s1"] - ret["kal_r1"]))
            + (1.0 - srv["s1_in_abs"]) * max(0.20, min(0.85, b_s2_won + srv["kal_s2"] - ret["kal_r2"]))
        )
        return 0.5 * p_comp + 0.5 * max(0.25, min(0.90, b_spw + srv["kal_s"] - ret["kal_r"]))

    spw_mean = 0.5 * (_spw_blend(p1, p2) + _spw_blend(p2, p1))
    kal_s_mean = 0.5 * (p1["kal_s"] + p2["kal_s"])
    kal_r_mean = 0.5 * (p1["kal_r"] + p2["kal_r"])
    hold_m_brk = 0.5 * (p1["hold"] + p2["hold"]) - 0.5 * (p1["brk"] + p2["brk"])
    ht_mean_c = (0.5 * (p1["ht"] + p2["ht"]) - ht_med) / 10.0
    cpi_spw_ex = (_f(prior_cpi_spw, b_spw) - b_spw) if prior_cpi_spw is not None else 0.0

    is_clay = 1.0 if s_clean == "clay" else 0.0
    is_grass = 1.0 if s_clean == "grass" else 0.0
    is_wta = 1.0 if t_low == "wta" else 0.0
    is_bo5 = 1.0 if bo == 5 else 0.0

    vals = [
        kal_s_mean - kal_r_mean,
        kal_s_mean,
        kal_r_mean,
        spw_mean - b_spw,
        hold_m_brk,
        0.5 * (p1["ace"] + p2["ace"]),
        0.5 * (p1["s1_won"] + p2["s1_won"]),
        0.5 * (p1["s2_won"] + p2["s2_won"]),
        ht_mean_c,
        float(is_indoor),
        float(elevation_km),
        float(tourney_cpi),
        cpi_spw_ex,
        is_clay,
        is_grass,
        is_wta,
        is_bo5,
        is_bo5 * is_clay,
        is_bo5 * is_grass,
    ]
    arr = np.asarray(vals, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, 0.0)


def _lookup_venue_base_spw(
    tour: str,
    surface: str,
    *,
    is_indoor: float = 0.0,
    tourney_name: str = "",
    model_json: dict[str, Any] | None = None,
) -> float | None:
    """Resolve optional D-78 venue EB `base_spw` prior for Indoor Hard or Clay venues."""
    tn = str(tourney_name or "").strip().lower()
    if not tn:
        return None
    t_low = "wta" if str(tour or "atp").strip().lower() == "wta" else "atp"
    s_clean = str(surface or "hard").strip().lower()
    if s_clean == "clay":
        clay_tbl = (model_json.get("clay_venue_spw") if isinstance(model_json, dict) else None) or DEFAULT_CLAY_VENUE_SPW
        sub = clay_tbl.get(t_low) if isinstance(clay_tbl, dict) else None
        if isinstance(sub, dict):
            for key, val in sub.items():
                if key in tn:
                    return float(val)
    elif s_clean == "hard" and t_low == "atp" and float(is_indoor) >= 0.5:
        ind_tbl = (model_json.get("indoor_hard_venue_spw") if isinstance(model_json, dict) else None) or DEFAULT_INDOOR_HARD_VENUE_SPW
        if isinstance(ind_tbl, dict):
            if "finals" in tn and "atp_finals" in ind_tbl:
                return float(ind_tbl["atp_finals"])
            for key, val in ind_tbl.items():
                if key != "atp_finals" and key in tn:
                    return float(val)
    return None


def predict_deriv_base_spw(
    p1_state: dict[str, Any] | None,
    p2_state: dict[str, Any] | None,
    tour: str = "atp",
    surface: str = "Hard",
    best_of: int = 3,
    model_json: dict[str, Any] | None = None,
    *,
    is_indoor: float = 0.0,
    elevation_km: float = 0.0,
    tourney_cpi: float = 0.0,
    prior_cpi_spw: float | None = None,
    tier: str = "",
    tourney_name: str = "",
    weather_spw_delta: float = 0.0,
) -> float:
    """Predict calibrated H8 matchup `base_spw` with exact player-swap symmetry and safe fallback.

    Optional D-78 extensions (100% backward-compatible when omitted):
      - `tier="challenger"` / `"125"` uses Challenger/lower-tier empirical `base_spw` (`-1.6..-2.4 pp`).
      - `tourney_name` resolves Indoor Hard or Clay venue EB `base_spw` when `prior_cpi_spw` is absent.
      - `weather_spw_delta` adds match-day `sportweather` Clay SPW shift (clamped to `[-0.035, +0.035]`).
    """
    t_low = str(tour or "atp").strip().lower()
    s_raw = str(surface or "Hard").strip().lower()
    s_clean = s_raw if s_raw in ("hard", "clay", "grass") else "hard"
    tier_low = str(tier or "").strip().lower()
    is_lower_tier = tier_low in ("c", "ch", "chall", "challenger", "125", "125k", "wta125", "q", "quali")

    if is_lower_tier:
        ch_tbl = model_json.get("base_spw_challenger") if isinstance(model_json, dict) else None
        if isinstance(ch_tbl, dict) and f"{t_low}_{s_clean}" in ch_tbl:
            default_spw = float(ch_tbl[f"{t_low}_{s_clean}"])
        else:
            default_spw = float(
                BASE_SPW_BY_TOUR_SURFACE_CHALLENGER.get(
                    (t_low, s_clean),
                    BASE_SPW_BY_TOUR_SURFACE.get((t_low, s_clean), 0.620 if t_low == "atp" else 0.550),
                )
            )
    else:
        default_spw = float(BASE_SPW_BY_TOUR_SURFACE.get((t_low, s_clean), 0.635 if t_low == "atp" else 0.560))

    wx_delta = max(-0.035, min(0.035, _f(weather_spw_delta, 0.0)))
    venue_spw = None
    if prior_cpi_spw is None and not is_lower_tier and tourney_name:
        venue_spw = _lookup_venue_base_spw(
            t_low, s_clean, is_indoor=is_indoor, tourney_name=tourney_name, model_json=model_json
        )
    eff_default_spw = float(max(BASE_SPW_MIN, min(BASE_SPW_MAX, (venue_spw if venue_spw is not None else default_spw) + wx_delta)))

    if not isinstance(model_json, dict):
        return eff_default_spw
    mu0_blk = model_json.get("mu0_hold_model")
    if not isinstance(mu0_blk, dict):
        return eff_default_spw
    if not (has_deriv_dispersion_state(p1_state) and has_deriv_dispersion_state(p2_state)):
        return eff_default_spw
    assert p1_state is not None and p2_state is not None

    n_m = len(MU0_ENET_FEATURE_NAMES)
    mu_xm = np.asarray(mu0_blk.get("mu_xm") or [], dtype=np.float64)
    sd_xm = np.asarray(mu0_blk.get("sd_xm") or [], dtype=np.float64)
    w_mu0 = np.asarray(mu0_blk.get("w_mu0") or [], dtype=np.float64)
    intercept = _f(mu0_blk.get("intercept"), float("nan"))
    if (
        len(mu_xm) != n_m
        or len(sd_xm) != n_m
        or len(w_mu0) != n_m
        or not (math.isfinite(intercept) and np.all(np.isfinite(mu_xm)) and np.all(np.isfinite(sd_xm)) and np.all(np.isfinite(w_mu0)))
    ):
        return eff_default_spw

    d_min = _f(mu0_blk.get("delta_mu0_min"), DELTA_MU0_MIN)
    d_max = _f(mu0_blk.get("delta_mu0_max"), DELTA_MU0_MAX)
    s_min = max(0.35, _f(mu0_blk.get("base_spw_min"), BASE_SPW_MIN))
    s_max = min(0.85, max(s_min, _f(mu0_blk.get("base_spw_max"), BASE_SPW_MAX)))

    x_raw = build_deriv_mu0_features(
        p1_state,
        p2_state,
        tour=t_low,
        surface=s_clean,
        best_of=best_of,
        is_indoor=is_indoor,
        elevation_km=elevation_km,
        tourney_cpi=tourney_cpi,
        prior_cpi_spw=prior_cpi_spw if prior_cpi_spw is not None else venue_spw,
    )
    xs = (x_raw - mu_xm) / np.maximum(sd_xm, 1e-6)
    d_mu0 = float(np.clip(intercept + float(np.dot(xs, w_mu0)), d_min, d_max))
    spw0 = max(s_min, min(s_max, eff_default_spw))
    mu0_base = math.log(spw0 / (1.0 - spw0))
    spw_out = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, mu0_base + d_mu0))))
    if not math.isfinite(spw_out):
        return eff_default_spw
    return float(max(s_min, min(s_max, spw_out)))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fit, verify locked 2025-2026 OOS parity, and export v7_deriv_dispersion_model.json."
    )
    ap.add_argument("--no-verify-oos", action="store_true", help="Skip locked 2025-2026 OOS parity verification.")
    ap.add_argument("--out", type=Path, default=DERIV_DISP_MODEL_PATH)
    args = ap.parse_args()

    t0 = time.time()
    print("=== Fitting & Verifying Dropshotverse Derivatives Dispersion + Hold-Rate Model (H4 + H8) ===", flush=True)
    model_json = fit_deriv_dispersion_model(verify_oos=not args.no_verify_oos)
    out_p = write_deriv_dispersion_model_json(model_json, out_path=args.out)
    ver = model_json.get("locked_oos_2025_2026_verification") or {}
    if ver:
        print(
            f"  Verified locked 2025-2026 OOS (n={ver['n_oos']}): "
            f"Joint={ver['joint_loss']:.6f} (dBase={ver['delta_joint_vs_baseline']:+.6f}), "
            f"SB mLL={ver['set_betting_mll']:.6f}, TG CRPS={ver['total_games_crps']:.5f}, "
            f"TG MAE={ver['total_games_mae']:.4f}, OU22.5 LL={ver['ou_22_5_ll']:.6f}",
            flush=True,
        )
    print("  Production group sigmas (2019-2026):", flush=True)
    for gk in GROUP_KEYS:
        g = model_json["groups"][gk]
        print(f"    {gk:8s}: sigma_sum={g['sigma_sum']:.6f}, sigma_diff={g['sigma_diff']:.6f}", flush=True)
    mu0_blk = model_json.get("mu0_hold_model") or {}
    if mu0_blk:
        nnz = sum(1 for v in mu0_blk["w_mu0"] if abs(v) > 1e-7)
        print(
            f"  Production H8 mu0_hold_model: l1={mu0_blk['l1_frac']}, l2={mu0_blk['lam_l2']}, "
            f"intercept={mu0_blk['intercept']:+.5f}, nonzero={nnz}/{len(mu0_blk['w_mu0'])}",
            flush=True,
        )
    print(
        f"  Wrote {out_p} ({out_p.stat().st_size:,} bytes, {len(model_json['feature_names'])} disp features, "
        f"lam_disp={model_json['lam_disp']}, n_train={model_json['n_train_matches']:,}) in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
