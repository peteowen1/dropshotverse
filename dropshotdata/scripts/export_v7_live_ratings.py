"""Export Dropshotverse v7.2 R1_L2_Offset_Lean Live Ratings & 2D GH Set-Betting Matchup Pricer.

Produces `dropshotdata/blog/v7_ratings.parquet` using BOTH:
  1. OOS-proven Two-Horizon Ridge Bradley-Terry + Surface Offset + Ridge Serve/Return
     (`ridge_tennis_ratings.py`) across ATP and WTA (Tour + Challengers + Qualifiers), AND
  2. Full per-player state required by the frozen `R1_L2_Offset_Lean` composite
     (`dropshotdata/blog/v7_r1_lean_models/`: Elo, Set/Game Elo, Hierarchical Serve/Return
     posterior, Playstyle form, Rank points, and decayed Fatigue / Surface-Transition state).

Verified strictly OOS (2020-2026 Pinnacle Closing, n=23,584):
  - R1_L2_Offset_Lean: ALL 0.58838 (ATP 0.58844, WTA 0.58830; >=5pp ROI +2.21% / +191.6u)
  - WTA 2023-2026 (n=6,434): >=3pp +3.43%, >=5pp +5.57% vs Pinnacle Close
  - 2D GH Set Betting (tour x surface / CPI SPW):
      WTA beats Betfair Close LL outright (-0.0139 4W, -0.0075 SS on 2026 matched);
      ATP beats Betfair Close Straight-Sets LL (-0.0087); Challengers beat BF Close (-0.0044)
"""
from __future__ import annotations

import bisect
import gc
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common
import age_decay_projection as adp
import base_layer_model as blm
import bridge_tennismylife as bridge
import deriv_dispersion_model as ddm
import derivative_markets_gh as dmg
import elo_raw_ratings_for_xgb as elo_xgb
import hierarchical_model as hm
import ridge_tennis_ratings as rtr
import tennis_physics_gh as gh
from simulate_tournament import DD

BLOG_DIR = DD / "blog"
SCRATCH_DIR = DD / "tune_scratch"
OUT_PATH = BLOG_DIR / "v7_ratings.parquet"
CPI_OUT_PATH = BLOG_DIR / "v7_tourney_cpi.parquet"
BUNDLE_DIR = BLOG_DIR / "v7_r1_lean_models"
BUNDLE_R2_URL = "https://data.inthegame.blog/tennis/v7_r1_lean_models.zip"

BASE_SPW_BY_TOUR = {"atp": 0.635, "wta": 0.560}
BASE_SPW_BY_TOUR_SURFACE = {
    ("atp", "clay"): 0.618,
    ("atp", "hard"): 0.642,
    ("atp", "grass"): 0.669,
    ("wta", "clay"): 0.541,
    ("wta", "hard"): 0.568,
    ("wta", "grass"): 0.594,
}
# OOS-verified matchup-specific serve-bot SPW logit shrinkage weights (2019-2025 OLS slope=0.839 on ATP;
# verified strictly OOS on 2026 Betfair SET_BETTING: ATP Main p=0.0375 pure structure / p=0.0018 full model,
# zero regression on WTA where w_wta=0.0 preserves empirical straight-sets calibration).
MATCHUP_SR_SPW_WEIGHT_BY_TOUR = {"atp": 0.85, "wta": 0.0}
ATP_INDOOR_HARD_SPW_LOGIT_BUMP = 0.04
# Strictly pre-holdout (< 2025-07-01) ATP Main Tour `sr_shift` means when `tourney_cpi_spw` is present.
# Subtracting these inside `compute_matchup_base_spw()` prevents double-counting ATP main-tour & indoor
# serve strength on top of `tourney_cpi_spw` (locked 2025-07..2026-06 6% AU Betfair OOS: ATP Main Totals
# +1.32% -> +9.75% / +7.57% exB, Indoor Totals -28.2% -> +7.6%, Bo5 Slam Totals +24.2% -> +28.3% / +24.6% exB).
ATP_SR_SHIFT_CPI_MEAN_BY_ENV = {
    "clay": 0.0211,
    "grass": 0.0370,
    "hard": 0.0435,
    "hard_indoor": 0.0684,
}
# Fallback calibrated v7.1 Ridge BT weights (used only if frozen R1_L2_Offset_Lean bundle or rich state is absent)
LOGIT_SCALE_BY_TOUR = {"atp": 1.90, "wta": 2.03}
FAST_DELTA_WEIGHT_BY_TOUR = {"atp": 2.87, "wta": 2.61}
SURF_COL = {"hard": "ridge_bt_hard", "clay": "ridge_bt_clay", "grass": "ridge_bt_grass"}
SURF_IDX = {"hard": 0, "clay": 1, "grass": 2}

WTA_CHALL_QUALI_LEVELS = frozenset({"C", "I", "G", "P", "PM", "W"})
CHALLENGER_TOURNEY_LEVELS = frozenset({"C", "CH", "CHALL", "CHALLENGER"})
LOWER_PRICING_LEVELS = frozenset({"C", "CH", "CHALL", "CHALLENGER", "Q", "QUALI", "QUALIFYING"})
WTA_LOWER_PRICING_LEVELS = LOWER_PRICING_LEVELS

# Strictly causal Online Adaptive Kalman hyperparameters (verified in exp_c & exp_ao27:
# WTA 125+Quali -0.0428 LL, p=1.9e-7; WTA Main blend -0.00124 LL vs BF Open p=0.045, -0.00095 vs BF Close).
KALMAN_Q_DAY = 0.00055
KALMAN_Q_MATCH = 0.008
KALMAN_P0 = 0.65
KALMAN_PRIOR_BY_TIER = {"tour": 0.40, "lower": -0.25, "futures": -0.95}
# Principled Ornstein-Uhlenbeck mean reversion on kal_mu over long inactivity gaps:
# gaps <= 120d (offseason / normal 2-4 month injury) leave skill untouched; multi-year
# absences decay smoothly toward Tour/Challenger replacement (-0.25) with tau=2.0 yr
# (verified OOS 2021-2026: >=365d comeback LL improves 0.5958 -> 0.5257, 180-365d 0.5728 -> 0.5510).
KALMAN_OU_GRACE_DAYS = 120.0
KALMAN_OU_TAU_YR = 2.0
KALMAN_OU_MU0 = KALMAN_PRIOR_BY_TIER["lower"]
ELO_LAYOFF_DECAY = 0.3
ELO_DECAY_MODE = adp.DEFAULT_MODE
ELO_ELOLAG_ALPHA = adp.M6_ELOLAG_ALPHA
# OOS-verified WTA logit blend weights onto WTA 197k ITF Online Kalman (strictly Tune < 2025-07-01):
#   - Main Tour (r1_l2_lean): alpha=0.08 (-0.00124 LL vs BF Open p=0.0448, -0.00095 vs BF Close)
#   - WTA 125K / Qualifying (r1_l2_lean, tourney_level in C/Q): alpha=0.70 (Tune opt 0.709; Holdout -0.00125 LL)
#   - WTA Fallback (ridge_bt_v71 when rich Elo/bundle absent): alpha=0.93 (Tune opt 0.934; Holdout n=1,013
#     -0.02349 LL Close p=0.000381, -0.01639 LL Open p=0.0240; WTA 125K Open -0.00124 vs BF Open, ROI5 +10.04%)
WTA_MAIN_KALMAN_BLEND_WEIGHT = 0.08
WTA_LOWER_KALMAN_BLEND_WEIGHT = 0.70
WTA_FALLBACK_KALMAN_BLEND_WEIGHT = 0.93

# OOS-verified ATP logit blend weights onto ATP 126k ITF Futures + Challenger Online Kalman (strictly Tune < 2025-07-01):
#   - ATP Main Tour (r1_l2_lean): alpha=0.00 (cleanly null on Holdout n=1,960: dLL=+0.00001, p=0.926)
#   - ATP Challengers / Qualifying (r1_l2_lean, tourney_level in C/Q): alpha=0.70 (Tune opt 0.685 vs Elo+Ridge /
#     0.727 vs Elo on n=6,771; Holdout n=2,615 Close -0.01028 LL p=0.000393 vs Elo+Ridge & -0.01466 p=4.42e-5 vs Elo;
#     Holdout n=2,227 Balanced Open -0.00990 LL p=0.00105)
#   - ATP Fallback (ridge_bt_v71 when rich Elo/bundle absent): alpha=0.75 (Tune opt 0.745 on n=6,976; Holdout n=3,530
#     Close -0.02452 LL p=1.51e-14, n=3,255 Pure Chall -0.02512 p=7.08e-14, n=3,001 Open -0.02271 p=2.58e-11)
ATP_MAIN_KALMAN_BLEND_WEIGHT = 0.0
ATP_LOWER_KALMAN_BLEND_WEIGHT = 0.70
ATP_FALLBACK_KALMAN_BLEND_WEIGHT = 0.75

# Exp A / AO27 ATP-Challenger-only causal fatigue/layoff/decayed-retirement logit adjustment
# (calibrated strictly on Tune < 2025-07-01; zero effect on Main Tour where p=0.34..0.81
# and zero effect on WTA 125K/Quali where fatigue regressed +0.00136 OOS).
CHALL_FATIGUE_BETAS = {
    "log_days": -0.0178,
    "matches_7d": -0.0104,
    "ret_decay_30d": -0.1351,
    "prev_3set_recent": -0.0336,
}
CHALL_RET_DECAY_TAU_DAYS = 30.0
CHALL_FATIGUE_MAX_SHIFT = 0.35

# D-71 strictly round-flushed ATP-Challenger-only offset (calibrated strictly on Tune < 2025-07-01
# in `exp_d71_round_flushed_oos.py`; Locked Holdout >= 2025-07-01: ALL n=13,152 -16.84 bps p<1e-4,
# BF Close n=3,688 -21.59 bps p=0.0059, BF Balanced Open n=3,131 -21.54 bps p=0.0111, 2%qK +2.95% / 6%qK +2.42%).
# Main Tour RF_WT_Ace_RPW failed OOS replication (+1.42..+9.77 bps on B5) and is intentionally NOT wired.
CHALL_RF_GM_SCALE = 1.8120
CHALL_RF_BETAS = {
    "wt_gm": 1.05709,
    "srgm": -0.07626,
    "deluck": -1.66458,
}
CHALL_RF_MAX_SHIFT = 0.45
CHALL_RF_WT_WINDOW_DAYS = 10.0
CHALL_RF_DELUCK_DECAY_DAYS = 60.0
RF_PLAYER_STATE_COLS: tuple[str, ...] = (
    "rf_gm_mu",
    "rf_gm_var",
    "rf_sr_a",
    "rf_sr_av",
    "rf_sr_b",
    "rf_sr_bv",
    "rf_deluck_tb_bp",
    "rf_wt_gm_res",
    "rf_wt_days",
)

# D-76 ATP-Challenger-only v5 Ridge model (calibrated strictly on Tune < 2025-07-01 in
# `exp_d76_challengers_v5_oos.py`; Locked Holdout >= 2025-07-01 pure Challengers:
# ALL n=13,214 -141.52 bps t=-9.82; BF Close n=3,688 -138.5 bps p=5.97e-7;
# BF Balanced Open n=3,131 -159.0 bps, within +50.2 bps of BF Open, 2%qK +11.02% / 6%qK +12.47%;
# 4/4 consecutive years 2023-2026 green even under paranoid 14-day rank lag).
CHALL_V5_BETAS: dict[str, float] = {
    "kal_lgt": 0.051185,
    "kal_surf_only": 0.003334,
    "ka_lgt": 0.079149,
    "ka_surf_only": 0.023892,
    "ks_lgt": 0.137095,
    "mom_kal_diff": -0.036538,
    "gm_lgt_cal": 0.121146,
    "wt_gm_diff": 0.041352,
    "sr_lgt_gh": 0.077733,
    "srgm_diff": -0.003432,
    "deluck_diff": -0.257176,
    "fat_shift": 0.846608,
    "lpts_diff": 0.051964,
    "has_rank_diff": 0.170793,
    "rk_mom90_diff": -0.075549,
    "rk_best_diff": 0.061291,
    "rk_off_peak_diff": 0.056464,
    "age_diff": -0.029220,
    "young_lt21_diff": 0.059044,
    "old_gt31_diff": -0.002239,
    "n_prior_log_diff": -0.105519,
    "n_surf_log_diff": 0.141324,
    "ld_diff": -0.047947,
    "l60_diff": -0.111466,
    "m7_diff": -0.004847,
    "m14_diff": 0.023585,
    "ret30_diff": 0.123263,
    "prev_ret_diff": -0.122258,
    "p3s_diff": -0.062819,
    "att_ka_lgt": 0.113871,
    "att_kal_lgt": 0.081185,
    "hivar_lpts_diff": 0.028488,
    "hivar_young_lt21_diff": 0.014245,
    "hivar_rk_mom90_diff": 0.212543,
    "att_sr_lgt_gh": 0.099619,
    "att_gm_lgt_cal": 0.140477,
    "quali_x_ka_lgt": 0.047424,
    "grass_x_ka_lgt": -0.111314,
}
CHALL_V5_PLAYER_STATE_COLS: tuple[str, ...] = (
    "ch5_has_state",
    "ch5_ka_mu",
    "ch5_ka_var",
    "ch5_ka_hard",
    "ch5_ka_clay",
    "ch5_ka_grass",
    "ch5_ks_mu",
    "ch5_lpts",
    "ch5_rk_mom90",
    "ch5_rk_best",
    "ch5_dob_days",
    "ch5_n_prior",
    "ch5_n_hard",
    "ch5_n_clay",
    "ch5_n_grass",
    "ch5_m14",
    "ch5_prev_ret",
)

# D-79 WTA-lower-tier-only (125K + Qualifiers) v5 Ridge model (exact WTA mirror of D-76;
# calibrated strictly on Tune < 2025-07-01 n=149,194 matches in `exp_d79_wta_v5_oos.py`;
# Locked Holdout >= 2025-07-01: ALL n=14,962 -132.9 bps t=-7.42 p=1.17e-13;
# Betfair 2023-26 ALL Close n=8,208 -89.6 bps p=2.72e-5, Open n=7,058 -96.9 bps,
# 2%qK +0.98% -> +2.56%, 6%AU qK -0.48% -> +1.58%; Locked Betfair 6%AU qK -1.18% -> +0.30%).
WTA_V5_BETAS: dict[str, float] = {
    "kal_lgt": -0.182971,
    "kal_surf": -0.020790,
    "ka_lgt": 0.056438,
    "ka_surf": 0.110016,
    "ks_lgt": 0.114362,
    "mom_kal": -0.118234,
    "gm_diff": 6.716706,
    "wt_gm": 0.350844,
    "lpts_diff": 0.074797,
    "has_rk": 0.056335,
    "rk_mom90": -0.004149,
    "rk_best": 0.064952,
    "rk_off": 0.033571,
    "age_diff": -0.028767,
    "y20_diff": 0.129535,
    "o31_diff": 0.023098,
    "n_pr_log": 0.112315,
    "n_sf_log": 0.105846,
    "ld_diff": 0.033213,
    "l60_diff": -0.328901,
    "prev_ret": -0.309994,
    "att_ka": 0.323284,
    "att_kal": 0.057854,
    "hv_lpts": -0.211573,
    "hv_y20": -0.133576,
}
FATIGUE_ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

_BUNDLE_CACHE: dict[str, Any] | None = None
_BUNDLE_CHECKED = False
_LAST_BL_SF_BASES: dict[str, dict[str, dict[str, float]]] | None = None


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x)))))


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _f(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _load_r1_lean_bundle() -> dict[str, Any] | None:
    """Lazy-load frozen v7.2 R1_L2_Offset_Lean boosters + meta.json once per process.

    Auto-fetches `v7_r1_lean_models.zip` from R2 if not cached locally.
    """
    global _BUNDLE_CACHE, _BUNDLE_CHECKED
    if _BUNDLE_CHECKED:
        return _BUNDLE_CACHE
    _BUNDLE_CHECKED = True
    meta_path = BUNDLE_DIR / "meta.json"
    if not meta_path.exists():
        try:
            import io, urllib.request, zipfile
            req = urllib.request.Request(BUNDLE_R2_URL, headers={"User-Agent": "dropshotverse-v72/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                zf.extractall(BUNDLE_DIR)
        except Exception:
            return None
    if not meta_path.exists():
        return None
    try:
        import xgboost as xgb
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arms: dict[str, list[Any]] = {}
        for arm_name, fnames in (meta.get("models") or {}).items():
            mods = []
            for fn in fnames:
                p = BUNDLE_DIR / fn
                if not p.exists():
                    return None
                bst = xgb.Booster()
                bst.load_model(str(p))
                mods.append(bst)
            arms[arm_name] = mods
        _BUNDLE_CACHE = {"meta": meta, "arms": arms, "xgb": xgb}
        return _BUNDLE_CACHE
    except Exception:
        return None


def adjust_tennis_market_overlay(
    p_mkt: float,
    age_diff: float = 0.0,
    qual_diff: float = 0.0,
    ll_diff: float = 0.0,
    age_beta_per_yr: float = -0.010,
    qual_beta: float = 0.13,
    ll_beta: float = 0.09,
) -> float:
    """Apply empirically validated orthogonal market-residual alpha adjustments.

    Calibrated strictly OOS against Pinnacle Closing (`2020-2026`, `n = 23,584`):
      - Veteran overpricing (`age_diff = age_1 - age_2`, `z = -3.40`, `p = 0.00067`)
      - Qualifier on-site match sharpness (`qual_diff = is_Q1 - is_Q2`, `z = +3.08`, `p = 0.0021`)
      - Lucky Loser on-site match sharpness (`ll_diff = is_LL1 - is_LL2`, `z = +1.85`, WTA `z = +2.06`)

    Guaranteed antisymmetric: swapping players (`1 - p_mkt` and negating diffs)
    returns `1 - p_adj` to machine precision.
    """
    ad = max(-12.0, min(12.0, _f(age_diff, 0.0)))
    qd = max(-1.0, min(1.0, _f(qual_diff, 0.0)))
    ld = max(-1.0, min(1.0, _f(ll_diff, 0.0)))
    shift = max(-0.25, min(0.25, age_beta_per_yr * ad + qual_beta * qd + ll_beta * ld))
    return max(1e-4, min(1.0 - 1e-4, _sigmoid(_logit(p_mkt) + shift)))


def project_v7_elo_rating(
    elo_val: float,
    dt_days: float,
    *,
    tour: str = "atp",
    age_last: float | None = None,
    age_now: float | None = None,
    elo_state: float | None = None,
    mu_bar_elo: float | None = None,
    alpha_lag: float = ELO_ELOLAG_ALPHA,
    mode: str = ELO_DECAY_MODE,
) -> float:
    """Project a v7_ratings Elo value forward by `dt_days` with ZERO double-counting.

    - When zero-drift `elo_state` is present (and finite), applies exact M6_EloLag
      `project_elo_lag_as_of(elo_state, dt_days, tour=tour, age_now=age_now, mu_bar_elo=mu_bar_elo)`.
      At `dt_days == 0.0`, this reproduces stored `elo_overall` identically (< 1e-6)
      without double-counting the lag shift; with missing DOB (`age_now` or `mu_bar_elo` None),
      `elo_lag_delta` gracefully returns 0.0 (pure OU layoff decay).
    - When `elo_state` is absent (legacy v7_ratings rows or set_elo/game_elo), falls back
      cleanly to `elo_val` at `dt_days <= 0` and `project_elo_as_of(..., zero_drift=True)`
      for `dt_days > 0` without double-counting.
    """
    if elo_state is not None and math.isfinite(elo_state):
        mb = mu_bar_elo if (mu_bar_elo is not None and math.isfinite(mu_bar_elo)) else None
        return adp.project_elo_lag_as_of(
            float(elo_state),
            max(0.0, float(dt_days)),
            tour=tour,
            age_now=age_now,
            mu_bar_elo=mb,
            alpha_lag=alpha_lag,
            mode=mode,
        )
    if dt_days <= 0.0:
        return float(elo_val)
    return adp.project_elo_as_of(
        float(elo_val),
        float(dt_days),
        tour=tour,
        age_last=age_last,
        age_now=age_now,
        alpha_age=alpha_lag,
        mode=mode,
        zero_drift=True,
    )


def _score_r1_l2_lean(
    r1: dict[str, Any],
    r2: dict[str, Any],
    tour: str,
    surface: str,
    best_of: int,
    match_date: str | pd.Timestamp | None,
    round_label: str,
    tourney_level: str,
    h2h_diff: float,
    tmin_diff: float,
    bundle: dict[str, Any],
    *,
    is_indoor: bool = False,
    altitude_m: float = 0.0,
    tourney_cpi: float = 0.0,
    p1_entry: str = "",
    p2_entry: str = "",
    base_layer_model: dict[str, Any] | None = None,
) -> tuple[float, bool, float]:
    """Exact antisymmetric R1_L2_Offset_Lean inference (v6_gh + v6_offset + m3_fatigue + L2/B5 head)."""
    meta = bundle["meta"]
    arms = bundle["arms"]
    xgb = bundle["xgb"]
    t_key = str(tour or "wta").lower()
    s_key = str(surface or "Hard").lower()
    if s_key not in ("hard", "clay", "grass"):
        s_key = "hard"
    surf_cap = {"hard": "Hard", "clay": "Clay", "grass": "Grass"}[s_key]
    scol = SURF_COL[s_key]

    asof1 = pd.to_datetime(r1.get("ratings_as_of"), errors="coerce")
    asof2 = pd.to_datetime(r2.get("ratings_as_of"), errors="coerce")
    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else max(
        [x for x in (asof1, asof2) if pd.notna(x)], default=pd.Timestamp.utcnow().tz_localize(None)
    )
    if pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)
    dt1 = max(0.0, float((m_ts - asof1).days)) if pd.notna(asof1) and pd.notna(m_ts) else 0.0
    dt2 = max(0.0, float((m_ts - asof2).days)) if pd.notna(asof2) and pd.notna(m_ts) else 0.0

    # 1. Elo + Set/Game Elo + Layoff + Load
    age1 = _f(r1.get("player_age"), float("nan"))
    age2 = _f(r2.get("player_age"), float("nan"))
    age1_last = age1 if math.isfinite(age1) else None
    age2_last = age2 if math.isfinite(age2) else None
    age1_now = (age1 + dt1 / adp.DAYS_PER_YEAR) if math.isfinite(age1) else None
    age2_now = (age2 + dt2 / adp.DAYS_PER_YEAR) if math.isfinite(age2) else None
    age_diff = (age1_now - age2_now) if (age1_now is not None and age2_now is not None) else float("nan")

    def _proj_r(
        val: float,
        dt_d: float,
        a_last: float | None,
        a_now: float | None,
        mu_bar: float | None = None,
        state_val: float | None = None,
    ) -> float:
        return project_v7_elo_rating(
            val,
            dt_d,
            tour=t_key,
            age_last=a_last,
            age_now=a_now,
            elo_state=state_val,
            mu_bar_elo=mu_bar,
            alpha_lag=ELO_ELOLAG_ALPHA,
            mode=ELO_DECAY_MODE,
        )

    def _opt_f(row: dict[str, Any], key: str, fallback_key: str | None = None) -> float | None:
        v = _f(row.get(key), float("nan"))
        if math.isfinite(v):
            return v
        if fallback_key is not None:
            v2 = _f(row.get(fallback_key), float("nan"))
            if math.isfinite(v2):
                return v2
        return None

    mb1 = _opt_f(r1, "mu_bar_elo")
    mb2 = _opt_f(r2, "mu_bar_elo")
    mbs1 = _opt_f(r1, f"mu_bar_{s_key}", "mu_bar_elo")
    mbs2 = _opt_f(r2, f"mu_bar_{s_key}", "mu_bar_elo")
    st1 = _opt_f(r1, "elo_state_overall")
    st2 = _opt_f(r2, "elo_state_overall")
    has_surf1 = math.isfinite(_f(r1.get(f"elo_{s_key}"), float("nan")))
    has_surf2 = math.isfinite(_f(r2.get(f"elo_{s_key}"), float("nan")))
    sts1 = _opt_f(r1, f"elo_state_{s_key}", None if has_surf1 else "elo_state_overall")
    sts2 = _opt_f(r2, f"elo_state_{s_key}", None if has_surf2 else "elo_state_overall")

    elo1 = _proj_r(_f(r1.get("elo_overall"), 1500.0), dt1, age1_last, age1_now, mb1, st1)
    elo2 = _proj_r(_f(r2.get("elo_overall"), 1500.0), dt2, age2_last, age2_now, mb2, st2)
    elos1 = _proj_r(_f(r1.get(f"elo_{s_key}"), _f(r1.get("elo_overall"), 1500.0)), dt1, age1_last, age1_now, mbs1, sts1)
    elos2 = _proj_r(_f(r2.get(f"elo_{s_key}"), _f(r2.get("elo_overall"), 1500.0)), dt2, age2_last, age2_now, mbs2, sts2)
    set1 = _proj_r(_f(r1.get("set_elo"), 1500.0), dt1, age1_last, age1_now)
    set2 = _proj_r(_f(r2.get("set_elo"), 1500.0), dt2, age2_last, age2_now)
    gam1 = _proj_r(_f(r1.get("game_elo"), 1500.0), dt1, age1_last, age1_now)
    gam2 = _proj_r(_f(r2.get("game_elo"), 1500.0), dt2, age2_last, age2_now)
    elo_p = 1.0 / (1.0 + 10.0 ** ((elo2 - elo1) / 400.0))
    set_p = 1.0 / (1.0 + 10.0 ** ((set2 - set1) / 400.0))
    gam_p = 1.0 / (1.0 + 10.0 ** ((gam2 - gam1) / 400.0))

    lm1 = pd.to_datetime(r1.get("last_match_date"), errors="coerce")
    lm2 = pd.to_datetime(r2.get("last_match_date"), errors="coerce")
    w1 = max(0.0, float((m_ts - lm1).days) / 7.0) if pd.notna(lm1) and pd.notna(m_ts) else 2.0
    w2 = max(0.0, float((m_ts - lm2).days) / 7.0) if pd.notna(lm2) and pd.notna(m_ts) else 2.0
    load1 = _f(r1.get("recent_load_tau21"), 0.0) * math.exp(-dt1 / 21.0)
    load2 = _f(r2.get("recent_load_tau21"), 0.0) * math.exp(-dt2 / 21.0)

    n_prior_diff = _f(r1.get("n_prior"), 0.0) - _f(r2.get("n_prior"), 0.0)

    # 2. Ridge BT + Fast Delta + Surface Variance
    rbt1, rbt2 = _f(r1.get("ridge_bt_overall"), 0.0), _f(r2.get("ridge_bt_overall"), 0.0)
    rbts1, rbts2 = _f(r1.get(scol), 0.0), _f(r2.get(scol), 0.0)
    rbt_tot1, rbt_tot2 = rbt1 + rbts1, rbt2 + rbts2
    rbtf1, rbtf2 = _f(r1.get("ridge_bt_fast_delta"), 0.0), _f(r2.get("ridge_bt_fast_delta"), 0.0)
    rbtv1 = max(0.0, _f(r1.get("ridge_bt_var"), 0.04)) + max(0.0, _f(r1.get(f"ridge_bt_surf_var_{s_key}"), 0.02))
    rbtv2 = max(0.0, _f(r2.get("ridge_bt_var"), 0.04)) + max(0.0, _f(r2.get(f"ridge_bt_surf_var_{s_key}"), 0.02))
    ridge_bt_tot_diff = rbt_tot1 - rbt_tot2
    ridge_btv_sum = rbtv1 + rbtv2
    ridge_bt_tempered = ridge_bt_tot_diff / math.sqrt(1.0 + 1.5 * max(0.0, ridge_btv_sum))

    # 3. Ridge Serve/Return 2D GH (exact match to ridge_tennis_ratings.py)
    beta_s = _f(r1.get(f"rsr_beta_{s_key}"), _f(r2.get(f"rsr_beta_{s_key}"), _logit(BASE_SPW_BY_TOUR_SURFACE.get((t_key, s_key), 0.60))))
    rsr_d1_m = beta_s + _f(r1.get("rsr_a"), 0.0) + _f(r1.get(f"rsr_as_{s_key}"), 0.0) - _f(r2.get("rsr_b"), 0.0) - _f(r2.get(f"rsr_bs_{s_key}"), 0.0)
    rsr_d2_m = beta_s + _f(r2.get("rsr_a"), 0.0) + _f(r2.get(f"rsr_as_{s_key}"), 0.0) - _f(r1.get("rsr_b"), 0.0) - _f(r1.get(f"rsr_bs_{s_key}"), 0.0)
    rsr_d1_v = max(1e-4, _f(r1.get("rsr_av"), 0.02) + _f(r1.get(f"rsr_asv_{s_key}"), 0.01) + _f(r2.get("rsr_bv"), 0.02) + _f(r2.get(f"rsr_bsv_{s_key}"), 0.01))
    rsr_d2_v = max(1e-4, _f(r2.get("rsr_av"), 0.02) + _f(r2.get(f"rsr_asv_{s_key}"), 0.01) + _f(r1.get("rsr_bv"), 0.02) + _f(r1.get(f"rsr_bsv_{s_key}"), 0.01))
    is_slam_10tb = np.array([tourney_level == "G", tourney_level == "G"], dtype=bool)
    bo_2 = np.array([int(best_of), int(best_of)])

    def _sym_gh_logit(m1: float, v1: float, m2: float, v2: float, sf: float, rf: float, es: float = 1.0, nq: int = 5) -> float:
        pv = gh.p_match_gh_vec(
            np.array([m1, m2]), np.array([v1, v2]),
            np.array([m2, m1]), np.array([v2, v1]),
            bo_2, sigma_form=sf, rho_form=rf, epistemic_scale=es, n_quad=nq, deciding_tb_10=is_slam_10tb,
        )
        return 0.5 * (_logit(float(pv[0])) - _logit(float(pv[1])))

    ridge_sr_logit_gh = _sym_gh_logit(rsr_d1_m, rsr_d1_v, rsr_d2_m, rsr_d2_v, sf=0.14, rf=0.85)

    # 4. Hierarchical Point-Model Serve/Return 2D GH (fallback to rsr posterior if hier cols absent)
    hd1_m = _f(r1.get("hier_srv_mu"), float("nan"))
    hd2_m = _f(r2.get("hier_srv_mu"), float("nan"))
    hr1_m = _f(r1.get("hier_ret_mu"), 0.0)
    hr2_m = _f(r2.get("hier_ret_mu"), 0.0)
    if math.isfinite(hd1_m) and math.isfinite(hd2_m):
        d1_m = hd1_m + hr2_m
        d2_m = hd2_m + hr1_m
        d1_v = max(1e-4, _f(r1.get("hier_srv_var"), 0.02) + _f(r2.get("hier_ret_var"), 0.02))
        d2_v = max(1e-4, _f(r2.get("hier_srv_var"), 0.02) + _f(r1.get("hier_ret_var"), 0.02))
    else:
        d1_m, d2_m, d1_v, d2_v = rsr_d1_m, rsr_d2_m, rsr_d1_v, rsr_d2_v

    hier_logit_gh = _sym_gh_logit(d1_m, d1_v, d2_m, d2_v, sf=0.22, rf=0.85)
    hier_gh_logit = _sym_gh_logit(d1_m, d1_v, d2_m, d2_v, sf=0.14, rf=0.85)
    hier_pt_logit = _sym_gh_logit(d1_m, 0.0, d2_m, 0.0, sf=0.0, rf=0.0, es=0.0, nq=1)
    hier_gh_diff_vs_point = hier_gh_logit - hier_pt_logit

    # 5. Playstyle, Rank Points & Decayed Fatigue / Surface Transition
    sf1, sf2 = _f(r1.get("serve_form"), float("nan")), _f(r2.get("serve_form"), float("nan"))
    rf1, rf2 = _f(r1.get("return_form"), float("nan")), _f(r2.get("return_form"), float("nan"))
    serve_form_diff = (sf1 - sf2) if (math.isfinite(sf1) and math.isfinite(sf2)) else float("nan")
    return_form_diff = (rf1 - rf2) if (math.isfinite(rf1) and math.isfinite(rf2)) else float("nan")

    min3_1 = _f(r1.get("min_3d_asof"), 0.0) * math.exp(-dt1 / 3.0)
    min3_2 = _f(r2.get("min_3d_asof"), 0.0) * math.exp(-dt2 / 3.0)
    min14_1 = _f(r1.get("min_14d_asof"), 0.0) * math.exp(-dt1 / 14.0)
    min14_2 = _f(r2.get("min_14d_asof"), 0.0) * math.exp(-dt2 / 14.0)
    min_3d_diff = min3_1 - min3_2
    min_14d_diff = min14_1 - min14_2
    log_min_3d_diff = math.log1p(max(0.0, min3_1)) - math.log1p(max(0.0, min3_2))
    s30_1 = _f(r1.get(f"surf30_{s_key}"), 0.0) if dt1 <= 35.0 else 0.0
    s30_2 = _f(r2.get(f"surf30_{s_key}"), 0.0) if dt2 <= 35.0 else 0.0
    surf30_diff = s30_1 - s30_2
    first_surf_diff = float(s30_1 == 0.0) - float(s30_2 == 0.0)

    rp1, rp2 = _f(r1.get("rank_points"), 0.0), _f(r2.get("rank_points"), 0.0)
    log_rank_pts_diff = (math.log1p(rp1) - math.log1p(rp2)) if (rp1 > 0.0 and rp2 > 0.0) else 0.0

    elo_logit_pwinner = _logit(elo_p)
    feat_row = {
        "elo_overall_diff": elo1 - elo2,
        "elo_surface_diff": elos1 - elos2,
        "elo_logit_pwinner": elo_logit_pwinner,
        "hier_dmean_diff": d1_m - d2_m,
        "hier_dvar_diff": d1_v - d2_v,
        "hier_dvar_sum": d1_v + d2_v,
        "weeks_since_last_diff": w1 - w2,
        "n_prior_diff": n_prior_diff,
        "h2h_diff": _f(h2h_diff, 0.0),
        "best_of": float(best_of),
        "age_diff": age_diff,
        "fatigue_diff": min_14d_diff,
        "serve_form_diff_targeted": serve_form_diff,
        "return_form_diff_targeted": return_form_diff,
        "recent_load_diff": load1 - load2,
        "set_elo_diff": set1 - set2,
        "set_elo_logit_pwinner": _logit(set_p),
        "game_elo_diff": gam1 - gam2,
        "game_elo_logit_pwinner": _logit(gam_p),
        "hier_logit_gh": hier_logit_gh,
        "hier_gh_logit": hier_gh_logit,
        "hier_gh_diff_vs_point": hier_gh_diff_vs_point,
        "ridge_bt_diff": rbt1 - rbt2,
        "ridge_bts_diff": rbts1 - rbts2,
        "ridge_bt_tot_diff": ridge_bt_tot_diff,
        "ridge_btf_diff": rbtf1 - rbtf2,
        "ridge_btv_sum": ridge_btv_sum,
        "ridge_btv_diff": rbtv1 - rbtv2,
        "ridge_bt_tempered": ridge_bt_tempered,
        "ridge_sr_logit_gh": ridge_sr_logit_gh,
        "ridge_sr_gh_logit": ridge_sr_logit_gh,
        "ridge_sr_dmean_diff": rsr_d1_m - rsr_d2_m,
        "ridge_dmean_diff": rsr_d1_m - rsr_d2_m,
        "ridge_sr_dvar_sum": rsr_d1_v + rsr_d2_v,
        "ridge_dvar_sum": rsr_d1_v + rsr_d2_v,
        "ridge_vs_elo_disagree": ridge_sr_logit_gh - elo_logit_pwinner,
        "min_3d_diff": min_3d_diff,
        "min_14d_diff": min_14d_diff,
        "tmin_diff": _f(tmin_diff, 0.0),
        "log_min_3d_diff": log_min_3d_diff,
        "surf30_diff": surf30_diff,
        "first_surf_diff": first_surf_diff,
        "log_rank_pts_diff": log_rank_pts_diff,
        "surface": surf_cap,
        "round": round_label,
        "tourney_level": tourney_level,
        "tour": t_key,
    }

    cat_cols = meta["cat_cols"]
    cat_levels = meta["cat_levels"]
    unsigned = set(meta["unsigned"])

    def _run_arm(arm_name: str, num_cols: list[str], bm_val: float | None = None) -> float:
        fwd = {c: [feat_row[c]] for c in num_cols}
        rev = {c: [feat_row[c] if c in unsigned else (-feat_row[c] if isinstance(feat_row[c], (int, float)) and math.isfinite(feat_row[c]) else feat_row[c])] for c in num_cols}
        X_f = pd.DataFrame(fwd)
        X_r = pd.DataFrame(rev)
        for cc in cat_cols:
            val = str(feat_row[cc])
            if val not in cat_levels[cc]:
                val = cat_levels[cc][0]
            X_f[cc] = pd.Categorical([val], categories=cat_levels[cc])
            X_r[cc] = pd.Categorical([val], categories=cat_levels[cc])
        if bm_val is not None:
            dfwd = xgb.DMatrix(X_f, base_margin=np.array([bm_val]), enable_categorical=True)
            drev = xgb.DMatrix(X_r, base_margin=np.array([-bm_val]), enable_categorical=True)
        else:
            dfwd = xgb.DMatrix(X_f, enable_categorical=True)
            drev = xgb.DMatrix(X_r, enable_categorical=True)
        lgs = [0.5 * (float(m.predict(dfwd, output_margin=True)[0]) - float(m.predict(drev, output_margin=True)[0])) for m in arms[arm_name]]
        return float(np.mean(lgs))

    L_gh = _run_arm("v6_gh", meta["v6_gh_num"])
    bm = max(-5.0, min(5.0, 0.5 * ridge_sr_logit_gh + 0.5 * hier_logit_gh))
    L_off = _run_arm("v6_offset", meta["v6_off_num"], bm_val=bm)
    L_v6 = 0.45 * L_gh + 0.55 * L_off
    L_m3 = _run_arm("m3_fatigue", meta["m3_num"])

    w_std = meta["w_std"]
    sd = meta["sd"]
    aux_vals = [_f(feat_row[c], 0.0) for c in meta["aux_lean"]]
    eta_legacy = w_std[0] * L_v6 + w_std[1] * L_m3 + sum(w_std[2 + k] * (aux_vals[k] / sd[k]) for k in range(len(aux_vals)))

    bl_applied = False
    bl_delta = 0.0
    eta = eta_legacy
    if (
        isinstance(base_layer_model, dict)
        and blm.has_base_layer_state(r1)
        and blm.has_base_layer_state(r2)
    ):
        jh = base_layer_model.get("joint_head") or {}
        w_b = jh.get("w_base") or []
        sd_b = base_layer_model.get("sd_base") or []
        if len(w_b) == 2 + len(aux_vals) and len(sd_b) == len(aux_vals):
            eta_base = (
                float(w_b[0]) * L_v6
                + float(w_b[1]) * L_m3
                + sum(float(w_b[2 + k]) * (aux_vals[k] / max(float(sd_b[k]), 1e-6)) for k in range(len(aux_vals)))
            )
            ext_off = blm.predict_base_layer_logit_offset(
                r1,
                r2,
                surface=s_key,
                is_indoor=is_indoor,
                altitude_m=altitude_m,
                tourney_cpi=tourney_cpi,
                model_json=base_layer_model,
                tour=t_key,
                best_of=int(best_of),
                match_date=match_date,
                p1_entry=p1_entry,
                p2_entry=p2_entry,
                mode="joint_ext",
            )
            eta = eta_base + ext_off
            bl_applied = True
            bl_delta = float(eta - eta_legacy)

    return max(1e-4, min(1.0 - 1e-4, _sigmoid(eta))), bl_applied, bl_delta


# Strictly causal same-tournament-week court-speed shock parameters (darts#60 transfer, D-71):
# Prior completed rounds of the exact same (year, tourney_name, surface) predict upcoming match SPW
# residual with r=+0.2146 (slope=+0.832, n=14,081 ATP Main) & r=+0.2206 (slope=+1.013, n=40,606 Chall);
# Tune (<2025-07-01) EB-shrunk slope b_wk=+0.637 cuts Locked ATP Main (n=2,158) Total Games CRPS
# 3.6044 -> 3.6022 (p<1e-4 vs legacy), Indoor SPW RMSE 0.04690 -> 0.04617, and OU22.5 LL -2.7 bps.
SAME_WEEK_CPI_PRIOR_N = 14.0
SAME_WEEK_CPI_MIN_MATCHES = 3
SAME_WEEK_CPI_LOGIT_SLOPE = 0.637
SAME_WEEK_CPI_MAX_SHIFT = 0.25


def compute_same_week_cpi_shock(
    prior_match_spw_logit_resids: Any,
    *,
    k0: float = SAME_WEEK_CPI_PRIOR_N,
    slope: float = SAME_WEEK_CPI_LOGIT_SLOPE,
    min_matches: int = SAME_WEEK_CPI_MIN_MATCHES,
    max_shift: float = SAME_WEEK_CPI_MAX_SHIFT,
) -> float:
    """Compute strictly causal EB-shrunk same-tournament-week court-speed SPW logit shift.

    Pass the list/array of `(logit(actual_match_spw) - logit(expected_match_spw))`
    from strictly prior completed rounds (`round_ord < current_round_ord`) of the exact
    same event week. Returns `0.0` when fewer than `min_matches` valid residuals exist.
    """
    if prior_match_spw_logit_resids is None:
        return 0.0
    vals = []
    for v in prior_match_spw_logit_resids:
        x = _f(v, float("nan"))
        if math.isfinite(x):
            vals.append(x)
    n_obs = len(vals)
    if n_obs < int(min_matches):
        return 0.0
    raw = float(slope) * (sum(vals) / (float(n_obs) + max(0.0, float(k0))))
    cap = abs(float(max_shift))
    return float(max(-cap, min(cap, raw)))


def compute_matchup_base_spw(
    r1: dict,
    r2: dict,
    tour: str = "wta",
    surface: str = "Hard",
    tourney_cpi_spw: float | None = None,
    is_indoor: bool = False,
    same_week_cpi_logit_shift: float = 0.0,
) -> float:
    """Compute exact P1 <-> P2 symmetric matchup-specific `base_spw` for 2D GH Set Betting.

    Combines environment speed (`tourney_cpi_spw` if supplied, else `BASE_SPW_BY_TOUR_SURFACE`)
    with ATP matchup-specific Ridge Serve/Return logit shift
    `0.5 * ((rsr_a1 + rsr_as1 + rsr_b2 + rsr_bs2) + (rsr_a2 + rsr_as2 + rsr_b1 + rsr_bs1))`
    (captures serve-bot tiebreak skew vs clay/return grinder matchups), indoor hard bump
    when tournament CPI is not already provided, and optional strictly causal
    `same_week_cpi_logit_shift` from `compute_same_week_cpi_shock()`. Leaves WTA at
    `w_sr = 0.0` (zero WTA drift).
    """
    t_key = str(tour or "wta").lower()
    s_key = str(surface or "Hard").lower()
    if s_key not in ("hard", "clay", "grass"):
        s_key = "hard"

    has_cpi = tourney_cpi_spw is not None and math.isfinite(float(tourney_cpi_spw))
    if has_cpi:
        base_env = max(0.48, min(0.72, float(tourney_cpi_spw)))
    else:
        base_env = BASE_SPW_BY_TOUR_SURFACE.get((t_key, s_key), BASE_SPW_BY_TOUR.get(t_key, 0.600))

    wk_shift = max(-SAME_WEEK_CPI_MAX_SHIFT, min(SAME_WEEK_CPI_MAX_SHIFT, _f(same_week_cpi_logit_shift, 0.0)))
    w_sr = MATCHUP_SR_SPW_WEIGHT_BY_TOUR.get(t_key, 0.0)
    indoor_lgt = ATP_INDOOR_HARD_SPW_LOGIT_BUMP if (t_key == "atp" and s_key == "hard" and bool(is_indoor) and not has_cpi) else 0.0
    if w_sr == 0.0 and indoor_lgt == 0.0 and wk_shift == 0.0:
        return float(base_env)

    # Model convention in `ridge_tennis_ratings.py`: logit(spw_i_vs_j) = beta_s + (a_i + as_i) - (b_j + bs_j),
    # where `rsr_a > 0` is a stronger server and `rsr_b > 0` is a stronger returner.
    sr1 = (
        _f(r1.get("rsr_a"), 0.0) + _f(r1.get(f"rsr_as_{s_key}"), 0.0)
        - _f(r2.get("rsr_b"), 0.0) - _f(r2.get(f"rsr_bs_{s_key}"), 0.0)
    )
    sr2 = (
        _f(r2.get("rsr_a"), 0.0) + _f(r2.get(f"rsr_as_{s_key}"), 0.0)
        - _f(r1.get("rsr_b"), 0.0) - _f(r1.get(f"rsr_bs_{s_key}"), 0.0)
    )
    sr_shift = 0.5 * (sr1 + sr2)
    if t_key == "atp" and has_cpi:
        env_key = "hard_indoor" if (s_key == "hard" and bool(is_indoor)) else s_key
        sr_shift -= ATP_SR_SHIFT_CPI_MEAN_BY_ENV.get(env_key, 0.0)
    return float(max(0.48, min(0.74, _sigmoid(_logit(base_env) + w_sr * sr_shift + indoor_lgt + wk_shift))))


def compute_kalman_win_logit(
    r1: dict,
    r2: dict,
    surface: str = "Hard",
    match_date: str | pd.Timestamp | None = None,
    tour: str | None = None,
) -> float | None:
    """Compute exact antisymmetric Online Adaptive Kalman win logit from `kal_mu`/`kal_var`/`kal_surf_*`.

    Returns `None` if either player lacks finite `kal_mu` or `kal_var` so synthetic minimal
    test dicts without Kalman fields behave identically to prior versions.
    """
    m1 = _f(r1.get("kal_mu"), float("nan"))
    m2 = _f(r2.get("kal_mu"), float("nan"))
    v1 = _f(r1.get("kal_var"), float("nan"))
    v2 = _f(r2.get("kal_var"), float("nan"))
    if not (math.isfinite(m1) and math.isfinite(m2) and math.isfinite(v1) and math.isfinite(v2)):
        return None
    s_key = str(surface or "Hard").lower()
    if s_key not in ("hard", "clay", "grass"):
        s_key = "hard"
    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else pd.NaT
    if pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)

    def _proj_kal(r: dict, m_base: float, v_base: float, sw_base: float) -> tuple[float, float, float]:
        asof = pd.to_datetime(r.get("ratings_as_of"), errors="coerce")
        if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
            asof = asof.tz_localize(None)
        dt = max(0.0, float((m_ts - asof).days)) if (pd.notna(m_ts) and pd.notna(asof)) else 0.0
        p_out = min(1.20, max(0.015, v_base) + KALMAN_Q_DAY * dt) + KALMAN_Q_MATCH
        if dt <= 0.0:
            return m_base, p_out, sw_base
        t_k = str(r.get("tour") or tour or "wta").lower()
        ag = _f(r.get("player_age"), float("nan"))
        a_last = ag if math.isfinite(ag) else None
        a_now = (ag + dt / adp.DAYS_PER_YEAR) if math.isfinite(ag) else None
        m_out, dec = _kalman_ou_decay(m_base, dt, tour=t_k, age_last=a_last, age_now=a_now)
        return m_out, p_out, sw_base * dec

    m1_p, p1, sw1 = _proj_kal(r1, m1, v1, _f(r1.get(f"kal_surf_{s_key}"), 0.0))
    m2_p, p2, sw2 = _proj_kal(r2, m2, v2, _f(r2.get(f"kal_surf_{s_key}"), 0.0))
    eta = (m1_p - m2_p) + 0.35 * (sw1 - sw2)
    atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * (p1 + p2))
    return float(max(-20.0, min(20.0, eta * atten)))


def compute_challenger_fatigue_logit_shift(
    r1: dict,
    r2: dict,
    tour: str = "atp",
    tourney_level: str = "A",
    match_date: str | pd.Timestamp | None = None,
) -> float:
    """Apply Tune-calibrated Exp A ATP-Challenger-only causal fatigue/layoff/decayed-retirement shift.

    Zero effect on Main Tour (tourney_level not in CHALLENGER_TOURNEY_LEVELS, where holdout lift
    was null p=0.34..0.81) and zero effect on WTA 125K/Quali (where fatigue regressed +0.00136 OOS).
    Decays `prev_retired` exponentially with `tau=30d` so old retirements cleanly fade to zero,
    and includes acute recent deciding-set load (`prev_match_3set` within 3 days).
    Guaranteed antisymmetric under P1 <-> P2 swap.
    """
    if str(tour or "").strip().lower() != "atp":
        return 0.0
    if str(tourney_level or "").strip().upper() not in CHALLENGER_TOURNEY_LEVELS:
        return 0.0

    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else pd.NaT
    if pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)

    def _extract(r: dict) -> tuple[float, float, float, float]:
        asof = pd.to_datetime(r.get("ratings_as_of"), errors="coerce")
        if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
            asof = asof.tz_localize(None)
        dt = max(0.0, float((m_ts - asof).days)) if (pd.notna(m_ts) and pd.notna(asof)) else 0.0

        raw_d = _f(r.get("days_since_last"), float("nan"))
        if math.isfinite(raw_d):
            d_last = min(365.0, max(0.0, raw_d) + dt)
        else:
            lm = pd.to_datetime(r.get("last_match_date"), errors="coerce")
            if pd.notna(lm) and getattr(lm, "tzinfo", None) is not None:
                lm = lm.tz_localize(None)
            if pd.notna(lm) and pd.notna(m_ts):
                d_last = min(365.0, max(0.0, float((m_ts - lm).days)))
            else:
                d_last = 21.0

        m7_raw = max(0.0, _f(r.get("matches_7d"), 0.0))
        m7 = 0.0 if dt > 7.0 else m7_raw
        prev_ret = 1.0 if _f(r.get("prev_retired"), 0.0) >= 0.5 else 0.0
        ret_dec = prev_ret * math.exp(-d_last / CHALL_RET_DECAY_TAU_DAYS) if d_last <= 180.0 else 0.0
        prev_3s = 1.0 if (_f(r.get("prev_match_3set"), 0.0) >= 0.5 and d_last <= 3.0) else 0.0
        return d_last, m7, ret_dec, prev_3s

    d1, m1, ret1, s3_1 = _extract(r1)
    d2, m2, ret2, s3_2 = _extract(r2)
    shift = (
        CHALL_FATIGUE_BETAS["log_days"] * (math.log1p(d1) - math.log1p(d2))
        + CHALL_FATIGUE_BETAS["matches_7d"] * (m1 - m2)
        + CHALL_FATIGUE_BETAS["ret_decay_30d"] * (ret1 - ret2)
        + CHALL_FATIGUE_BETAS["prev_3set_recent"] * (s3_1 - s3_2)
    )
    return float(max(-CHALL_FATIGUE_MAX_SHIFT, min(CHALL_FATIGUE_MAX_SHIFT, shift)))


def compute_atp_challenger_rf_logit_shift(
    r1: dict,
    r2: dict,
    tour: str = "atp",
    surface: str = "Hard",
    tourney_level: str = "A",
    best_of: int = 3,
    match_date: str | pd.Timestamp | None = None,
) -> float:
    """Apply D-71 strictly round-flushed ATP-Challenger-only offset (`RF_WT_GM_SRGM_DeL`).

    Combines within-tournament opponent-adjusted games dominance (`rf_wt_gm_res`, gated to
    the same event week `<= 10d`), Serve/Return 2D-GH vs Games-Kalman discrepancy (`srgm`),
    and TB+BP luck-excess regression (`rf_deluck_tb_bp`). Strictly zero on ATP Main Tour,
    WTA Main/125K, or legacy player dicts lacking `rf_*` columns. Guaranteed `< 1e-12`
    antisymmetric under P1 <-> P2 swap.
    """
    if str(tour or "").strip().lower() != "atp":
        return 0.0
    if str(tourney_level or "").strip().upper() not in CHALLENGER_TOURNEY_LEVELS:
        return 0.0
    if ("rf_gm_mu" not in r1) or ("rf_gm_mu" not in r2):
        return 0.0
    gm1_raw = _f(r1.get("rf_gm_mu"), float("nan"))
    gm2_raw = _f(r2.get("rf_gm_mu"), float("nan"))
    if not (math.isfinite(gm1_raw) and math.isfinite(gm2_raw)):
        return 0.0

    s_key = str(surface or "Hard").strip().lower()
    if s_key not in ("hard", "clay", "grass"):
        s_key = "hard"
    t0_ep = pd.Timestamp("1970-01-01")
    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else pd.NaT
    if pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)
    m_days = float((m_ts - t0_ep).days) if pd.notna(m_ts) else float("nan")

    def _proj(r: dict) -> tuple[float, float, float, float, float, float, float, float]:
        asof = pd.to_datetime(r.get("ratings_as_of"), errors="coerce")
        if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
            asof = asof.tz_localize(None)
        dt = max(0.0, float((m_ts - asof).days)) if (pd.notna(m_ts) and pd.notna(asof)) else 0.0
        dec_long = math.exp(-max(0.0, dt - 120.0) / (2.5 * 365.25))
        gm_m = _f(r.get("rf_gm_mu"), -0.02) * dec_long
        gm_v = min(0.030, max(0.0008, _f(r.get("rf_gm_var"), 0.015)) + 0.000018 * dt) + 0.0003
        sr_a = _f(r.get("rf_sr_a"), -0.02) * dec_long
        sr_av = min(0.16, max(0.003, _f(r.get("rf_sr_av"), 0.09)) + 0.00005 * dt)
        sr_b = _f(r.get("rf_sr_b"), 0.02) * dec_long
        sr_bv = min(0.16, max(0.003, _f(r.get("rf_sr_bv"), 0.09)) + 0.00005 * dt)
        deluck = _f(r.get("rf_deluck_tb_bp"), 0.0) * math.exp(-dt / CHALL_RF_DELUCK_DECAY_DAYS)
        wt_gm = _f(r.get("rf_wt_gm_res"), 0.0)
        wt_d = _f(r.get("rf_wt_days"), 0.0)
        if wt_gm != 0.0 and wt_d > 0.0:
            if math.isfinite(m_days):
                gap_wt = m_days - wt_d
                if gap_wt < -1.0 or gap_wt > CHALL_RF_WT_WINDOW_DAYS:
                    wt_gm = 0.0
            elif dt > CHALL_RF_WT_WINDOW_DAYS:
                wt_gm = 0.0
        else:
            wt_gm = 0.0
        return gm_m, gm_v, sr_a, sr_av, sr_b, sr_bv, deluck, wt_gm

    gm1, gv1, a1, av1, b1, bv1, dl1, wt1 = _proj(r1)
    gm2, gv2, a2, av2, b2, bv2, dl2, wt2 = _proj(r2)

    gm_lgt_cal = CHALL_RF_GM_SCALE * (gm1 - gm2) / math.sqrt(max(1e-4, gv1 + gv2 + 0.025))
    b0 = _logit(BASE_SPW_BY_TOUR_SURFACE.get(("atp", s_key), 0.642))
    d1m = b0 + a1 + b2
    d2m = b0 + a2 + b1
    d1v = av1 + bv2
    d2v = av2 + bv1
    bo_2 = np.array([int(best_of), int(best_of)], dtype=np.int64)
    pv = gh.p_match_gh_vec(
        np.array([d1m, d2m]), np.array([d1v, d2v]),
        np.array([d2m, d1m]), np.array([d2v, d1v]),
        bo_2, sigma_form=0.14, rho_form=0.85, n_quad=5,
    )
    sr_lgt_gh = 0.5 * (_logit(float(pv[0])) - _logit(float(pv[1])))
    srgm_diff = sr_lgt_gh - gm_lgt_cal

    shift = (
        CHALL_RF_BETAS["wt_gm"] * (wt1 - wt2)
        + CHALL_RF_BETAS["srgm"] * srgm_diff
        + CHALL_RF_BETAS["deluck"] * (dl1 - dl2)
    )
    return float(max(-CHALL_RF_MAX_SHIFT, min(CHALL_RF_MAX_SHIFT, shift)))


def compute_wta_lower_v5_logit(
    r1: dict,
    r2: dict,
    tour: str = "wta",
    surface: str = "Hard",
    tourney_level: str = "C",
    match_date: str | pd.Timestamp | None = None,
) -> float | None:
    """Compute D-79 WTA-125K/Quali-only v5 Ridge logit (exact < 1e-12 P1 <-> P2 antisymmetry).

    Active ONLY when `tour == 'wta'`, `tourney_level in WTA_LOWER_PRICING_LEVELS`, and both
    player dicts carry `ch5_has_state >= 0.5`. Returns `None` otherwise so callers fall back
    cleanly to D-66 WTA Kalman blend.
    """
    if str(tour or "").strip().lower() != "wta":
        return None
    if str(tourney_level or "").strip().upper() not in WTA_LOWER_PRICING_LEVELS:
        return None
    if _f(r1.get("ch5_has_state"), 0.0) < 0.5 or _f(r2.get("ch5_has_state"), 0.0) < 0.5:
        return None

    s_key = str(surface or "Hard").strip().lower()
    if s_key not in ("hard", "clay", "grass"):
        s_key = "hard"
    t0_ep = pd.Timestamp("1970-01-01")
    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else pd.NaT
    if pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)
    m_days = float((m_ts - t0_ep).days) if pd.notna(m_ts) else float("nan")

    def _p_state(r: dict) -> dict[str, float]:
        asof = pd.to_datetime(r.get("ratings_as_of"), errors="coerce")
        if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
            asof = asof.tz_localize(None)
        if pd.notna(m_ts) and pd.notna(asof):
            dt = max(0.0, float((m_ts - asof).days))
            ref_days = m_days
        elif pd.notna(asof):
            dt = 0.0
            ref_days = float((asof - t0_ep).days)
        else:
            dt = 0.0
            ref_days = float((pd.Timestamp.now() - t0_ep).days)

        dob_d = _f(r.get("ch5_dob_days"), float("nan"))
        if math.isfinite(dob_d) and dob_d > -10000.0:
            age_v = max(13.0, min(55.0, (ref_days - dob_d) / 365.25))
        else:
            age_v = max(13.0, min(55.0, _f(r.get("age"), 23.5)))

        mult_age = 2.3 if age_v < 20.0 else (1.4 if age_v < 22.5 else 1.0)
        k_mu = _f(r.get("kal_mu"), -0.25)
        k_smu = _f(r.get(f"kal_surf_{s_key}"), k_mu)
        ka_mu = _f(r.get("ch5_ka_mu"), k_mu)
        ka_smu = _f(r.get(f"ch5_ka_{s_key}"), ka_mu)
        ka_var = min(1.25, max(0.03, _f(r.get("ch5_ka_var"), 0.25)) + 0.00055 * mult_age * dt) + 0.008 * mult_age
        ks_mu = _f(r.get("ch5_ks_mu"), ka_mu)

        dec_long = math.exp(-max(0.0, dt - 120.0) / (2.5 * 365.25))
        gm_m = _f(r.get("rf_gm_mu"), -0.02) * dec_long
        wt_gm = _f(r.get("rf_wt_gm_res"), 0.0)
        wt_d = _f(r.get("rf_wt_days"), 0.0)
        if wt_gm != 0.0 and wt_d > 0.0:
            if math.isfinite(m_days):
                gap_wt = m_days - wt_d
                if gap_wt < -1.0 or gap_wt > CHALL_RF_WT_WINDOW_DAYS:
                    wt_gm = 0.0
            elif dt > CHALL_RF_WT_WINDOW_DAYS:
                wt_gm = 0.0
        else:
            wt_gm = 0.0

        lpts = max(0.0, _f(r.get("ch5_lpts"), 0.0))
        if lpts <= 0.0:
            rp_fb = _f(r.get("rank_points"), 0.0)
            if rp_fb > 0.0:
                lpts = math.log1p(rp_fb)
        rk_mom90 = _f(r.get("ch5_rk_mom90"), 0.0)
        rk_best = max(lpts, _f(r.get("ch5_rk_best"), lpts))
        n_pr = max(0.0, _f(r.get("ch5_n_prior"), _f(r.get("n_prior"), 0.0)))
        n_sf = max(0.0, _f(r.get(f"ch5_n_{s_key}"), 0.0))
        dsl = min(365.0, max(0.0, _f(r.get("days_since_last"), 14.0) + dt))
        prev_ret_raw = 1.0 if _f(r.get("ch5_prev_ret"), _f(r.get("prev_retired"), 0.0)) >= 0.5 else 0.0

        return {
            "k_mu": k_mu, "k_smu": k_smu,
            "ka_mu": ka_mu, "ka_smu": ka_smu, "ka_var": ka_var, "ks_mu": ks_mu,
            "gm_m": gm_m, "wt_gm": wt_gm,
            "lpts": lpts, "has_rk": 1.0 if lpts > 0.5 else 0.0, "rk_mom90": rk_mom90,
            "rk_best": rk_best, "rk_off": rk_best - lpts,
            "age": age_v, "y20": max(0.0, 20.0 - age_v), "o31": max(0.0, age_v - 31.0),
            "n_pr_log": math.log1p(n_pr), "n_sf_log": math.log1p(n_sf),
            "ld": math.log1p(dsl), "l60": 1.0 if dsl >= 60.0 else 0.0, "prev_ret": prev_ret_raw,
        }

    s1 = _p_state(r1)
    s2 = _p_state(r2)
    kal_lgt = 0.78 * (s1["k_mu"] - s2["k_mu"]) + 0.22 * (s1["k_smu"] - s2["k_smu"])
    ka_lgt = 0.78 * (s1["ka_mu"] - s2["ka_mu"]) + 0.22 * (s1["ka_smu"] - s2["ka_smu"])
    ks_lgt = s1["ks_mu"] - s2["ks_mu"]
    att = 1.0 / math.sqrt(1.0 + 0.8 * (s1["ka_var"] + s2["ka_var"]))
    hv = max(0.0, min(2.0, (s1["ka_var"] + s2["ka_var"]) - 0.35))
    lpts_diff = s1["lpts"] - s2["lpts"]
    y20_diff = s1["y20"] - s2["y20"]

    feats = {
        "kal_lgt": kal_lgt,
        "kal_surf": s1["k_smu"] - s2["k_smu"],
        "ka_lgt": ka_lgt,
        "ka_surf": s1["ka_smu"] - s2["ka_smu"],
        "ks_lgt": ks_lgt,
        "mom_kal": ka_lgt - ks_lgt,
        "gm_diff": s1["gm_m"] - s2["gm_m"],
        "wt_gm": s1["wt_gm"] - s2["wt_gm"],
        "lpts_diff": lpts_diff,
        "has_rk": s1["has_rk"] - s2["has_rk"],
        "rk_mom90": s1["rk_mom90"] - s2["rk_mom90"],
        "rk_best": s1["rk_best"] - s2["rk_best"],
        "rk_off": s1["rk_off"] - s2["rk_off"],
        "age_diff": s1["age"] - s2["age"],
        "y20_diff": y20_diff,
        "o31_diff": s1["o31"] - s2["o31"],
        "n_pr_log": s1["n_pr_log"] - s2["n_pr_log"],
        "n_sf_log": s1["n_sf_log"] - s2["n_sf_log"],
        "ld_diff": s1["ld"] - s2["ld"],
        "l60_diff": s1["l60"] - s2["l60"],
        "prev_ret": s1["prev_ret"] - s2["prev_ret"],
        "att_ka": ka_lgt * att,
        "att_kal": kal_lgt * att,
        "hv_lpts": lpts_diff * hv,
        "hv_y20": y20_diff * hv,
    }
    lgt = sum(WTA_V5_BETAS[k] * feats[k] for k in WTA_V5_BETAS)
    if not math.isfinite(lgt):
        return None
    return float(max(-9.0, min(9.0, lgt)))


def compute_atp_challenger_v5_logit(
    r1: dict,
    r2: dict,
    tour: str = "atp",
    surface: str = "Hard",
    tourney_level: str = "C",
    round_label: str = "R32",
    best_of: int = 3,
    match_date: str | pd.Timestamp | None = None,
) -> float | None:
    """Compute D-76 ATP-Challenger-only v5 Ridge logit (exact < 1e-12 P1 <-> P2 antisymmetry).

    Active ONLY when `tour == 'atp'`, `tourney_level in CHALLENGER_TOURNEY_LEVELS`, and both
    player dicts carry `ch5_has_state >= 0.5`. Returns `None` otherwise so callers fall back
    cleanly to D-75 (`RF_WT_GM_SRGM_DeL`).
    """
    if str(tour or "").strip().lower() != "atp":
        return None
    if str(tourney_level or "").strip().upper() not in CHALLENGER_TOURNEY_LEVELS:
        return None
    if _f(r1.get("ch5_has_state"), 0.0) < 0.5 or _f(r2.get("ch5_has_state"), 0.0) < 0.5:
        return None

    s_key = str(surface or "Hard").strip().lower()
    if s_key not in ("hard", "clay", "grass"):
        s_key = "hard"
    t0_ep = pd.Timestamp("1970-01-01")
    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else pd.NaT
    if pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)
    m_days = float((m_ts - t0_ep).days) if pd.notna(m_ts) else float("nan")

    def _p_state(r: dict) -> dict[str, float]:
        asof = pd.to_datetime(r.get("ratings_as_of"), errors="coerce")
        if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
            asof = asof.tz_localize(None)
        if pd.notna(m_ts) and pd.notna(asof):
            dt = max(0.0, float((m_ts - asof).days))
            ref_days = m_days
        elif pd.notna(asof):
            dt = 0.0
            ref_days = float((asof - t0_ep).days)
        else:
            dt = 0.0
            ref_days = float((pd.Timestamp.now() - t0_ep).days)

        dob_d = _f(r.get("ch5_dob_days"), float("nan"))
        if math.isfinite(dob_d) and dob_d > -10000.0:
            age_v = max(13.0, min(55.0, (ref_days - dob_d) / 365.25))
        else:
            age_v = max(13.0, min(55.0, _f(r.get("age"), 24.5)))

        mult_age = 2.3 if age_v < 20.5 else (1.4 if age_v < 23.0 else 1.0)
        k_mu = _f(r.get("kal_mu"), -0.25)
        k_smu = _f(r.get(f"kal_surf_{s_key}"), k_mu)
        ka_mu = _f(r.get("ch5_ka_mu"), k_mu)
        ka_smu = _f(r.get(f"ch5_ka_{s_key}"), ka_mu)
        ka_var = min(1.25, max(0.03, _f(r.get("ch5_ka_var"), 0.25)) + 0.00055 * mult_age * dt) + 0.008 * mult_age
        ks_mu = _f(r.get("ch5_ks_mu"), ka_mu)

        dec_long = math.exp(-max(0.0, dt - 120.0) / (2.5 * 365.25))
        gm_m = _f(r.get("rf_gm_mu"), -0.02) * dec_long
        gm_v = min(0.030, max(0.0008, _f(r.get("rf_gm_var"), 0.015)) + 0.000018 * dt) + 0.0003
        sr_a = _f(r.get("rf_sr_a"), -0.02) * dec_long
        sr_av = min(0.16, max(0.003, _f(r.get("rf_sr_av"), 0.09)) + 0.00005 * dt)
        sr_b = _f(r.get("rf_sr_b"), 0.02) * dec_long
        sr_bv = min(0.16, max(0.003, _f(r.get("rf_sr_bv"), 0.09)) + 0.00005 * dt)
        deluck = _f(r.get("rf_deluck_tb_bp"), 0.0) * math.exp(-dt / CHALL_RF_DELUCK_DECAY_DAYS)
        wt_gm = _f(r.get("rf_wt_gm_res"), 0.0)
        wt_d = _f(r.get("rf_wt_days"), 0.0)
        if wt_gm != 0.0 and wt_d > 0.0:
            if math.isfinite(m_days):
                gap_wt = m_days - wt_d
                if gap_wt < -1.0 or gap_wt > CHALL_RF_WT_WINDOW_DAYS:
                    wt_gm = 0.0
            elif dt > CHALL_RF_WT_WINDOW_DAYS:
                wt_gm = 0.0
        else:
            wt_gm = 0.0

        lpts = max(0.0, _f(r.get("ch5_lpts"), 0.0))
        if lpts <= 0.0:
            rp_fb = _f(r.get("rank_points"), 0.0)
            if rp_fb > 0.0:
                lpts = math.log1p(rp_fb)
        rk_mom90 = _f(r.get("ch5_rk_mom90"), 0.0)
        rk_best = max(lpts, _f(r.get("ch5_rk_best"), lpts))

        n_pr = max(0.0, _f(r.get("ch5_n_prior"), _f(r.get("n_prior"), 0.0)))
        n_sf = max(0.0, _f(r.get(f"ch5_n_{s_key}"), 0.0))

        dsl = min(365.0, max(0.0, _f(r.get("days_since_last"), 14.0) + dt))
        ld = math.log1p(dsl)
        l60 = 1.0 if dsl >= 60.0 else 0.0
        m7 = max(0.0, _f(r.get("matches_7d"), 0.0)) * max(0.0, 1.0 - dt / 7.0)
        m14 = max(0.0, _f(r.get("ch5_m14"), m7)) * max(0.0, 1.0 - dt / 14.0)
        prev_ret_raw = 1.0 if _f(r.get("ch5_prev_ret"), _f(r.get("prev_retired"), 0.0)) >= 0.5 else 0.0
        ret30 = math.exp(-dsl / 30.0) if (prev_ret_raw >= 0.5 and dsl <= 120.0) else 0.0
        p3s = 1.0 if (_f(r.get("prev_match_3set"), 0.0) >= 0.5 and dsl <= 3.0) else 0.0

        return {
            "k_mu": k_mu, "k_smu": k_smu,
            "ka_mu": ka_mu, "ka_smu": ka_smu, "ka_var": ka_var, "ks_mu": ks_mu,
            "gm_m": gm_m, "gm_v": gm_v, "sr_a": sr_a, "sr_av": sr_av, "sr_b": sr_b, "sr_bv": sr_bv,
            "deluck": deluck, "wt_gm": wt_gm,
            "lpts": lpts, "has_rank": 1.0 if lpts > 0.5 else 0.0, "rk_mom90": rk_mom90,
            "rk_best": rk_best, "rk_off_peak": rk_best - lpts,
            "age": age_v, "young_lt21": max(0.0, 21.0 - age_v), "old_gt31": max(0.0, age_v - 31.0),
            "n_prior_log": math.log1p(n_pr), "n_surf_log": math.log1p(n_sf),
            "ld": ld, "l60": l60, "m7": m7, "m14": m14, "ret30": ret30, "prev_ret": prev_ret_raw, "p3s": p3s,
        }

    s1 = _p_state(r1)
    s2 = _p_state(r2)

    kal_lgt = 0.78 * (s1["k_mu"] - s2["k_mu"]) + 0.22 * (s1["k_smu"] - s2["k_smu"])
    kal_surf_only = s1["k_smu"] - s2["k_smu"]
    ka_lgt = 0.78 * (s1["ka_mu"] - s2["ka_mu"]) + 0.22 * (s1["ka_smu"] - s2["ka_smu"])
    ka_surf_only = s1["ka_smu"] - s2["ka_smu"]
    ks_lgt = s1["ks_mu"] - s2["ks_mu"]
    mom_kal_diff = ka_lgt - ks_lgt

    gm_lgt_cal = CHALL_RF_GM_SCALE * (s1["gm_m"] - s2["gm_m"]) / math.sqrt(max(1e-4, s1["gm_v"] + s2["gm_v"] + 0.025))
    wt_gm_diff = s1["wt_gm"] - s2["wt_gm"]
    b0 = _logit(BASE_SPW_BY_TOUR_SURFACE.get(("atp", s_key), 0.642))
    d1m = b0 + s1["sr_a"] + s2["sr_b"]
    d2m = b0 + s2["sr_a"] + s1["sr_b"]
    d1v = s1["sr_av"] + s2["sr_bv"]
    d2v = s2["sr_av"] + s1["sr_bv"]
    bo_2 = np.array([int(best_of), int(best_of)], dtype=np.int64)
    pv = gh.p_match_gh_vec(
        np.array([d1m, d2m]), np.array([d1v, d2v]),
        np.array([d2m, d1m]), np.array([d2v, d1v]),
        bo_2, sigma_form=0.14, rho_form=0.85, n_quad=5,
    )
    sr_lgt_gh = 0.5 * (_logit(float(pv[0])) - _logit(float(pv[1])))
    srgm_diff = sr_lgt_gh - gm_lgt_cal
    deluck_diff = s1["deluck"] - s2["deluck"]

    ld_diff = s1["ld"] - s2["ld"]
    m7_diff = s1["m7"] - s2["m7"]
    ret30_diff = s1["ret30"] - s2["ret30"]
    p3s_diff = s1["p3s"] - s2["p3s"]
    fat_shift = (
        CHALL_FATIGUE_BETAS["log_days"] * ld_diff
        + CHALL_FATIGUE_BETAS["matches_7d"] * m7_diff
        + CHALL_FATIGUE_BETAS["ret_decay_30d"] * ret30_diff
        + CHALL_FATIGUE_BETAS["prev_3set_recent"] * p3s_diff
    )

    lpts_diff = s1["lpts"] - s2["lpts"]
    rk_mom90_diff = s1["rk_mom90"] - s2["rk_mom90"]
    young_lt21_diff = s1["young_lt21"] - s2["young_lt21"]

    ka_var_sum = s1["ka_var"] + s2["ka_var"]
    att_fac = 1.0 / math.sqrt(1.0 + 0.8 * ka_var_sum)
    hi_var = max(0.0, min(2.0, ka_var_sum - 0.35))
    is_quali = 1.0 if str(round_label or "").strip().upper() in ("Q1", "Q2", "Q3", "Q4") else 0.0
    is_grass = 1.0 if s_key == "grass" else 0.0

    feats = {
        "kal_lgt": kal_lgt,
        "kal_surf_only": kal_surf_only,
        "ka_lgt": ka_lgt,
        "ka_surf_only": ka_surf_only,
        "ks_lgt": ks_lgt,
        "mom_kal_diff": mom_kal_diff,
        "gm_lgt_cal": gm_lgt_cal,
        "wt_gm_diff": wt_gm_diff,
        "sr_lgt_gh": sr_lgt_gh,
        "srgm_diff": srgm_diff,
        "deluck_diff": deluck_diff,
        "fat_shift": fat_shift,
        "lpts_diff": lpts_diff,
        "has_rank_diff": s1["has_rank"] - s2["has_rank"],
        "rk_mom90_diff": rk_mom90_diff,
        "rk_best_diff": s1["rk_best"] - s2["rk_best"],
        "rk_off_peak_diff": s1["rk_off_peak"] - s2["rk_off_peak"],
        "age_diff": s1["age"] - s2["age"],
        "young_lt21_diff": young_lt21_diff,
        "old_gt31_diff": s1["old_gt31"] - s2["old_gt31"],
        "n_prior_log_diff": s1["n_prior_log"] - s2["n_prior_log"],
        "n_surf_log_diff": s1["n_surf_log"] - s2["n_surf_log"],
        "ld_diff": ld_diff,
        "l60_diff": s1["l60"] - s2["l60"],
        "m7_diff": m7_diff,
        "m14_diff": s1["m14"] - s2["m14"],
        "ret30_diff": ret30_diff,
        "prev_ret_diff": s1["prev_ret"] - s2["prev_ret"],
        "p3s_diff": p3s_diff,
        "att_ka_lgt": ka_lgt * att_fac,
        "att_kal_lgt": kal_lgt * att_fac,
        "hivar_lpts_diff": lpts_diff * hi_var,
        "hivar_young_lt21_diff": young_lt21_diff * hi_var,
        "hivar_rk_mom90_diff": rk_mom90_diff * hi_var,
        "att_sr_lgt_gh": sr_lgt_gh * att_fac,
        "att_gm_lgt_cal": gm_lgt_cal * att_fac,
        "quali_x_ka_lgt": ka_lgt * is_quali,
        "grass_x_ka_lgt": ka_lgt * is_grass,
    }
    eta = sum(CHALL_V5_BETAS[k] * feats[k] for k in CHALL_V5_BETAS)
    return float(max(-12.0, min(12.0, eta)))


def price_v7_matchup(
    r1: dict,
    r2: dict,
    tour: str = "wta",
    surface: str = "Hard",
    best_of: int = 3,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
    tourney_cpi_spw: float | None = None,
    match_date: str | pd.Timestamp | None = None,
    round_label: str = "R32",
    tourney_level: str = "A",
    h2h_diff: float = 0.0,
    tmin_diff: float = 0.0,
    is_indoor: bool = False,
    altitude_m: float = 0.0,
    tourney_cpi: float = 0.0,
    tourney_name: str | None = None,
    p1_entry: str = "",
    p2_entry: str = "",
    base_layer_model: dict[str, Any] | None = None,
) -> dict[str, float | str]:
    """Price exact antisymmetric v7.2 R1_L2_Offset_Lean (+ 64-feature B5 base layer) & 2D GH Set Betting.

    Uses frozen `R1_L2_Offset_Lean` booster bundle + `v7_base_layer_model.json` when available
    alongside rich player state in `v7_ratings.parquet`; falls back seamlessly to OOS-calibrated
    Ridge BT + fast-form differential if the bundle or Elo/Hier fields are absent.
    """
    t_key = str(tour or "wta").lower()
    s_key = str(surface or "Hard").lower()
    scol = SURF_COL.get(s_key, "ridge_bt_hard")

    eff_alt = float(altitude_m or 0.0)
    eff_indoor = bool(is_indoor)
    if tourney_name:
        env_alt, env_ind, _ = blm.lookup_venue_env(t_key, tourney_name, s_key)
        if eff_alt == 0.0:
            eff_alt = float(env_alt)
        if env_ind >= 0.5:
            eff_indoor = True

    var1 = max(0.0, _f(r1.get("ridge_bt_var"), 0.04))
    var2 = max(0.0, _f(r2.get("ridge_bt_var"), 0.04))

    both_have_bl = blm.has_base_layer_state(r1) and blm.has_base_layer_state(r2)
    bl_mod = (
        base_layer_model
        if base_layer_model is not None
        else (blm.load_base_layer_model() if both_have_bl else None)
    )

    bundle = _load_r1_lean_bundle()
    has_rich = (
        bundle is not None
        and r1.get("elo_overall") is not None and math.isfinite(_f(r1.get("elo_overall"), float("nan")))
        and r2.get("elo_overall") is not None and math.isfinite(_f(r2.get("elo_overall"), float("nan")))
    )
    bl_applied = False
    bl_logit_offset = 0.0
    if has_rich:
        p_win_1, bl_applied, bl_logit_offset = _score_r1_l2_lean(
            r1, r2, tour=t_key, surface=s_key, best_of=int(best_of),
            match_date=match_date, round_label=round_label, tourney_level=tourney_level,
            h2h_diff=h2h_diff, tmin_diff=tmin_diff, bundle=bundle,
            is_indoor=eff_indoor, altitude_m=eff_alt, tourney_cpi=float(tourney_cpi or 0.0),
            p1_entry=p1_entry, p2_entry=p2_entry, base_layer_model=bl_mod,
        )
        engine = "r1_l2_lean"
    else:
        theta1 = _f(r1.get("ridge_bt_overall"), 0.0) + _f(r1.get(scol), 0.0)
        theta2 = _f(r2.get("ridge_bt_overall"), 0.0) + _f(r2.get(scol), 0.0)
        fast1 = _f(r1.get("ridge_bt_fast_delta"), 0.0)
        fast2 = _f(r2.get("ridge_bt_fast_delta"), 0.0)
        b_tot = LOGIT_SCALE_BY_TOUR.get(t_key, 1.96)
        b_fast = FAST_DELTA_WEIGHT_BY_TOUR.get(t_key, 2.74)
        atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * (var1 + var2))
        eta = (b_tot * (theta1 - theta2) + b_fast * (fast1 - fast2)) * atten
        if bl_mod is not None and both_have_bl:
            bl_logit_offset = blm.predict_base_layer_logit_offset(
                r1,
                r2,
                surface=s_key,
                is_indoor=eff_indoor,
                altitude_m=eff_alt,
                tourney_cpi=float(tourney_cpi or 0.0),
                model_json=bl_mod,
                tour=t_key,
                best_of=int(best_of),
                match_date=match_date,
                p1_entry=p1_entry,
                p2_entry=p2_entry,
                mode="pure",
            )
            eta = eta + bl_logit_offset
            bl_applied = True
        p_win_1 = max(1e-4, min(1.0 - 1e-4, _sigmoid(eta)))
        engine = "ridge_bt_v71"

    wta_kal_blend_used = False
    atp_kal_blend_used = False
    kal_blend_weight = 0.0
    if t_key in ("wta", "atp"):
        tl_up = str(tourney_level or "").strip().upper()
        if t_key == "wta":
            if engine == "r1_l2_lean":
                w_k = WTA_LOWER_KALMAN_BLEND_WEIGHT if tl_up in LOWER_PRICING_LEVELS else WTA_MAIN_KALMAN_BLEND_WEIGHT
            else:
                w_k = WTA_FALLBACK_KALMAN_BLEND_WEIGHT
        else:
            if engine == "r1_l2_lean":
                w_k = ATP_LOWER_KALMAN_BLEND_WEIGHT if tl_up in LOWER_PRICING_LEVELS else ATP_MAIN_KALMAN_BLEND_WEIGHT
            else:
                w_k = ATP_FALLBACK_KALMAN_BLEND_WEIGHT
        if w_k > 0.0:
            kal_lgt = compute_kalman_win_logit(r1, r2, surface=s_key, match_date=match_date, tour=t_key)
            if kal_lgt is not None:
                p_win_1 = max(1e-4, min(1.0 - 1e-4, _sigmoid((1.0 - w_k) * _logit(p_win_1) + w_k * kal_lgt)))
                kal_blend_weight = float(w_k)
                if t_key == "wta":
                    wta_kal_blend_used = True
                else:
                    atp_kal_blend_used = True

    chall_fatigue_shift = compute_challenger_fatigue_logit_shift(
        r1, r2, tour=t_key, tourney_level=tourney_level, match_date=match_date
    )
    if chall_fatigue_shift != 0.0:
        p_win_1 = max(1e-4, min(1.0 - 1e-4, _sigmoid(_logit(p_win_1) + chall_fatigue_shift)))

    chall_rf_shift = compute_atp_challenger_rf_logit_shift(
        r1, r2, tour=t_key, surface=s_key, tourney_level=tourney_level, best_of=int(best_of), match_date=match_date
    )
    if chall_rf_shift != 0.0:
        p_win_1 = max(1e-4, min(1.0 - 1e-4, _sigmoid(_logit(p_win_1) + chall_rf_shift)))

    chall_v5_applied = False
    chall_v5_lgt = compute_atp_challenger_v5_logit(
        r1,
        r2,
        tour=t_key,
        surface=s_key,
        tourney_level=tourney_level,
        round_label=round_label,
        best_of=int(best_of),
        match_date=match_date,
    )
    if chall_v5_lgt is not None:
        p_win_1 = max(1e-4, min(1.0 - 1e-4, _sigmoid(chall_v5_lgt)))
        engine = "chall_v5_ridge"
        chall_v5_applied = True

    wta_v5_applied = False
    wta_v5_lgt = compute_wta_lower_v5_logit(
        r1,
        r2,
        tour=t_key,
        surface=s_key,
        tourney_level=tourney_level,
        match_date=match_date,
    )
    if wta_v5_lgt is not None:
        p_win_1 = max(1e-4, min(1.0 - 1e-4, _sigmoid(wta_v5_lgt)))
        engine = "wta_v5_ridge"
        wta_v5_applied = True

    base_spw = compute_matchup_base_spw(
        r1, r2, tour=t_key, surface=s_key, tourney_cpi_spw=tourney_cpi_spw, is_indoor=eff_indoor
    )
    sb = dmg.price_set_betting_from_match_prob(
        np.array([p_win_1]),
        base_spw=base_spw,
        # Calibrated per-point serve/return epistemic variance (0.04); do not pass
        # match-level ridge_bt_var sums which over-inflate straight-sets skew.
        epistemic_var=0.04,
        best_of=int(best_of),
        sigma_form=sigma_form,
        rho_form=rho_form,
    )
    out: dict[str, float | str] = {
        "engine": engine,
        "base_spw": float(base_spw),
        "p_win_1": float(p_win_1),
        "p_win_2": float(1.0 - p_win_1),
        "base_layer_applied": bool(bl_applied),
        "base_layer_logit_offset": float(bl_logit_offset),
        "wta_kalman_blend_applied": bool(wta_kal_blend_used),
        "atp_kalman_blend_applied": bool(atp_kal_blend_used),
        "kalman_blend_applied": bool(wta_kal_blend_used or atp_kal_blend_used),
        "kalman_blend_weight": float(kal_blend_weight),
        "challenger_fatigue_logit_shift": float(chall_fatigue_shift),
        "challenger_rf_logit_shift": float(chall_rf_shift),
        "challenger_v5_applied": bool(chall_v5_applied),
        "wta_v5_applied": bool(wta_v5_applied),
        "exp_total_games": float(sb["exp_total_games"].iloc[0]),
        "p_tiebreak_match": float(sb["p_tiebreak_match"].iloc[0]),
        "p_p1_wins_set": float(sb["p_p1_wins_set"].iloc[0]),
        "p_p2_wins_set": float(sb["p_p2_wins_set"].iloc[0]),
    }
    if int(best_of) == 3:
        p20 = float(sb["p_2_0"].iloc[0])
        p21 = float(sb["p_2_1"].iloc[0])
        p12 = float(sb["p_1_2"].iloc[0])
        p02 = float(sb["p_0_2"].iloc[0])
        out.update({
            "p_2_0": p20, "p_2_1": p21, "p_1_2": p12, "p_0_2": p02,
            "p_straight_sets": p20 + p02,
            "p_2_sets": float(sb["p_2_sets"].iloc[0]),
            "p_3_sets": float(sb["p_3_sets"].iloc[0]),
        })
    else:
        for k in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"):
            out[k] = float(sb[k].iloc[0])
        out["p_straight_sets"] = float(out["p_3_0"]) + float(out["p_0_3"])
        out["p_3_sets"] = float(sb["p_3_sets"].iloc[0])
        out["p_4_sets"] = float(sb["p_4_sets"].iloc[0])
        out["p_5_sets"] = float(sb["p_5_sets"].iloc[0])
    return out


def _load_player_bio_maps() -> tuple[dict[str, str], dict[str, tuple[float, pd.Timestamp]]]:
    """Extract latest known player hand ('R'/'L') and (age, ref_date) from frozen Sackmann (<=2025) + live TML (2026+)."""
    hand_map: dict[str, str] = {}
    age_ref_ns: dict[str, tuple[float, int]] = {}  # uid -> (age, timestamp_ns)

    def _update_bio_from_frame(
        uids_arr: np.ndarray,
        hand_col: pd.Series | None,
        age_col: pd.Series | None,
        dts_ns: np.ndarray,
    ) -> None:
        if hand_col is not None:
            h_vals = hand_col.to_numpy(dtype=object)
            mh = (h_vals == "R") | (h_vals == "L")
            if mh.any():
                hand_map.update(zip(uids_arr[mh].tolist(), h_vals[mh].tolist()))
        if age_col is not None:
            ages = pd.to_numeric(age_col, errors="coerce").to_numpy(dtype=np.float64)
            ma = np.isfinite(ages) & (ages >= 13.0) & (ages <= 55.0) & (dts_ns != np.iinfo(np.int64).min)
            if ma.any():
                u_v = uids_arr[ma].tolist()
                a_v = ages[ma].tolist()
                d_v = dts_ns[ma].tolist()
                for u, ag, dt_i in zip(u_v, a_v, d_v):
                    prev = age_ref_ns.get(u)
                    if prev is None or dt_i >= prev[1]:
                        age_ref_ns[u] = (ag, dt_i)

    raw_dir = DD / "raw" / "github"
    if raw_dir.exists():
        use_gh = {"tourney_date", "winner_id", "loser_id", "winner_hand", "loser_hand", "winner_age", "loser_age"}
        for tour in ("atp", "wta"):
            t_dir = raw_dir / tour
            search_dir = t_dir if t_dir.exists() else raw_dir
            files = sorted(search_dir.glob(f"{tour}_matches_*202*.csv")) + sorted(search_dir.glob(f"{tour}_matches_202*.csv"))
            files = list(dict.fromkeys(files))
            prefix = f"{tour}:"
            for fp in files:
                stem_yr = fp.stem.rsplit("_", 1)[-1]
                if stem_yr.isdigit() and int(stem_yr) >= bridge.FIRST_TML_SEASON:
                    continue  # Sackmann is strictly frozen historical archive (<= 2025)
                try:
                    d = pd.read_csv(fp, usecols=lambda c: c in use_gh, low_memory=False)
                except Exception:
                    continue
                if d.empty or "tourney_date" not in d.columns:
                    continue
                dts = pd.to_datetime(d["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
                dts_ns = dts.astype("datetime64[ns]").to_numpy(dtype=np.int64)
                for role in ("winner", "loser"):
                    idc = f"{role}_id"
                    if idc not in d.columns:
                        continue
                    uids_arr = (prefix + d[idc].astype(str).str.removesuffix(".0")).to_numpy(dtype=object)
                    _update_bio_from_frame(
                        uids_arr,
                        d[f"{role}_hand"] if f"{role}_hand" in d.columns else None,
                        d[f"{role}_age"] if f"{role}_age" in d.columns else None,
                        dts_ns,
                    )

    # Layer live 2026+ TennisMyLife CSVs (ATP Main/Challenger/Quali + WTA Main) for fresh hands & ages
    tml_dir = DD / "raw" / "tml"
    if tml_dir.exists():
        use_tml = {"tourney_date", "winner_name", "loser_name", "winner_hand", "loser_hand", "winner_age", "loser_age"}
        id_maps: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
        name_uid_cache: dict[tuple[str, Any], str] = {}
        for fp in sorted(tml_dir.glob("tml_*.csv")):
            tour = "wta" if fp.name.startswith("tml_wta") else "atp"
            try:
                d = pd.read_csv(fp, usecols=lambda c: c in use_tml, low_memory=False)
            except Exception:
                continue
            if d.empty or "tourney_date" not in d.columns:
                continue
            if tour not in id_maps:
                id_maps[tour] = (bridge.build_name_to_id(tour), bridge.build_loose_name_to_id(tour))
            n2i, loose = id_maps[tour]
            dts = pd.to_datetime(d["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
            dts_ns = dts.astype("datetime64[ns]").to_numpy(dtype=np.int64)
            for role in ("winner", "loser"):
                nc = f"{role}_name"
                if nc not in d.columns:
                    continue
                resolved_uids = []
                for nm in d[nc]:
                    ck = (tour, nm)
                    uid = name_uid_cache.get(ck)
                    if uid is None:
                        key = bridge.norm(nm)
                        pid = n2i.get(key)
                        if pid is None:
                            pid = next((loose[k] for k in bridge.loose_keys(nm) if k in loose), None)
                        if pid is None:
                            pid = bridge.synthetic_id(key)
                        uid = f"{tour}:{pid}"
                        name_uid_cache[ck] = uid
                    resolved_uids.append(uid)
                _update_bio_from_frame(
                    np.asarray(resolved_uids, dtype=object),
                    d[f"{role}_hand"] if f"{role}_hand" in d.columns else None,
                    d[f"{role}_age"] if f"{role}_age" in d.columns else None,
                    dts_ns,
                )

    age_ref: dict[str, tuple[float, pd.Timestamp]] = {
        u: (ag, pd.Timestamp(dt_i)) for u, (ag, dt_i) in age_ref_ns.items()
    }
    return hand_map, age_ref


def _compute_elo_state_snapshot_from_df(
    bridged_df: pd.DataFrame,
    dob_days: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Compute exact zero-drift M6_EloLag state snapshot on the fly from `bridged_df`.

    Excludes ATP `level_file == 'futures'` to stay 100% aligned with `elo_raw_ratings_for_xgb.py`
    (which includes Tour + Qual/Chall + WTA Qual/ITF).
    """
    if bridged_df is None or bridged_df.empty:
        return pd.DataFrame()
    req = {"date", "tour", "surface", "winner_uid", "loser_uid"}
    if not req.issubset(bridged_df.columns):
        return pd.DataFrame()
    sub = bridged_df.copy()
    if "level_file" in sub.columns:
        is_atp_fut = (
            (sub["tour"].astype(str).str.lower() == "atp")
            & (sub["level_file"].astype(str).str.lower() == "futures")
        )
        sub = sub[~is_atp_fut]
    if sub.empty:
        return pd.DataFrame()
    sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
    sub = sub.dropna(subset=["date"]).copy()
    if sub.empty:
        return pd.DataFrame()
    sub["surface"] = sub["surface"].astype(str).str.strip().str.title()
    sub.loc[~sub["surface"].isin(elo_xgb.SURFACES), "surface"] = "Unknown"
    if "round" in sub.columns:
        sub["_rr"] = (
            sub["round"].fillna("").astype(str).str.strip().str.upper()
            .map(elo_xgb.ROUND_RANK)
        )
        sub = sub.sort_values(["date", "_rr"], kind="mergesort", na_position="last").drop(columns=["_rr"])
    else:
        sub = sub.sort_values("date", kind="mergesort")
    sub = sub.reset_index(drop=True)
    _, state = elo_xgb.run_elo_raw(
        sub,
        blend=0.0,
        decay=ELO_LAYOFF_DECAY,
        dob_days=dob_days if dob_days is not None else {},
        mode=ELO_DECAY_MODE,
        alpha_lag=ELO_ELOLAG_ALPHA,
        return_state=True,
    )
    return elo_xgb.state_to_snapshot_df(state, max_date=str(sub["date"].max().date()))


def _load_rich_player_states(
    as_of_by_tour: dict[str, pd.Timestamp],
    dob_days: dict[str, int] | None = None,
    elo_fallback_df: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract latest per-player Elo, Set/Game Elo, Hier posterior, Playstyle & Creative states from local caches."""
    states: dict[str, dict[str, Any]] = {}

    def _st(uid: str) -> dict[str, Any]:
        return states.setdefault(uid, {})

    # 1. Elo overall + surface + n_prior + last_match_date + recent_load_tau21
    elo_p = SCRATCH_DIR / "elo_raw_ratings_full.parquet"
    if elo_p.exists():
        cut_elo = pd.Timestamp("2022-01-01")
        ed = _common.read_parquet_pushdown(
            elo_p,
            columns=["date", "tour", "surface", "winner_uid", "loser_uid", "ro_winner", "ro_loser", "rs_winner", "rs_loser", "n_all_winner", "n_all_loser"],
            filters=[("date", ">=", cut_elo)],
        )
        ed["date"] = pd.to_datetime(ed["date"], errors="coerce")
        ed = ed[ed["date"] >= cut_elo].sort_values("date")
        ed["_tour_l"] = ed["tour"].astype(str).str.lower()
        ed["_surf_l"] = ed["surface"].astype(str).str.lower()
        for role, u_c, ro_c, rs_c, n_c in (
            ("w", "winner_uid", "ro_winner", "rs_winner", "n_all_winner"),
            ("l", "loser_uid", "ro_loser", "rs_loser", "n_all_loser"),
        ):
            sub = ed[["date", "_tour_l", "_surf_l", u_c, ro_c, rs_c, n_c]].rename(
                columns={u_c: "uid", ro_c: "ro", rs_c: "rs", n_c: "n_all"}
            )
            # Latest overall Elo + n_prior + last_match_date
            last_all = sub.drop_duplicates("uid", keep="last")
            for uid, dt, ro, na in zip(last_all["uid"], last_all["date"], last_all["ro"], last_all["n_all"]):
                s = _st(uid)
                prev_dt = s.get("_last_dt")
                if prev_dt is None or dt >= prev_dt:
                    s["_last_dt"] = dt
                    s["last_match_date"] = dt.strftime("%Y-%m-%d")
                    s["elo_overall"] = round(float(ro), 2)
                    s["n_prior"] = int(na) + 1
            # Latest per-surface Elo
            for surf_l in ("hard", "clay", "grass"):
                ssub = sub[sub["_surf_l"] == surf_l].drop_duplicates("uid", keep="last")
                for uid, dt, rs in zip(ssub["uid"], ssub["date"], ssub["rs"]):
                    s = _st(uid)
                    pk = f"_dt_{surf_l}"
                    if s.get(pk) is None or dt >= s[pk]:
                        s[pk] = dt
                        s[f"elo_{surf_l}"] = round(float(rs), 2)
            # Decayed recent load (tau=21d) & surf30 (35d) at tour as_of_ts (vectorized groupby)
            for tour_k, asof_ts in as_of_by_tour.items():
                tsub = sub[(sub["_tour_l"] == tour_k) & (sub["date"] >= asof_ts - pd.Timedelta(days=120))]
                if tsub.empty:
                    continue
                days_ago = np.maximum(0.0, (asof_ts - tsub["date"]).dt.days.to_numpy(dtype=np.float64))
                loads = np.exp(-days_ago / 21.0)
                load_sum = pd.Series(loads, index=tsub["uid"]).groupby(level=0).sum()
                for uid, ld in load_sum.items():
                    s = _st(uid)
                    s["recent_load_tau21"] = s.get("recent_load_tau21", 0.0) + float(ld)
                s35 = tsub.loc[days_ago <= 35.0, ["uid", "_surf_l"]]
                s35 = s35[s35["_surf_l"].isin(("hard", "clay", "grass"))]
                if not s35.empty:
                    for (uid, sf), cnt in s35.groupby(["uid", "_surf_l"]).size().items():
                        s = _st(uid)
                        s[f"surf30_{sf}"] = s.get(f"surf30_{sf}", 0) + int(cnt)
            del sub
        del ed
        gc.collect()

    # 2. Set & Game Elo
    cut_sg = pd.Timestamp("2023-01-01")
    for fn, col_w, col_l, out_k in (
        ("set_elo_raw_ratings_full.parquet", "set_elo_winner", "set_elo_loser", "set_elo"),
        ("game_elo_raw_ratings_full.parquet", "game_elo_winner", "game_elo_loser", "game_elo"),
    ):
        p = SCRATCH_DIR / fn
        if p.exists():
            d = _common.read_parquet_pushdown(
                p,
                columns=["date", "winner_uid", "loser_uid", col_w, col_l],
                filters=[("date", ">=", cut_sg)],
            )
            d["date"] = pd.to_datetime(d["date"], errors="coerce")
            d = d[d["date"] >= cut_sg].sort_values("date")
            both = pd.concat([
                d[["date", "winner_uid", col_w]].rename(columns={"winner_uid": "uid", col_w: "val"}),
                d[["date", "loser_uid", col_l]].rename(columns={"loser_uid": "uid", col_l: "val"}),
            ], ignore_index=True).sort_values("date").drop_duplicates("uid", keep="last")
            for uid, dt, val in zip(both["uid"], both["date"], both["val"]):
                if pd.notna(val):
                    s = _st(uid)
                    s[out_k] = round(float(val), 2)
                    s[f"_dt_{out_k}"] = dt
            del d, both
            gc.collect()

    # 3. Creative state (rank_points, min_3d, min_14d, serve/return rolling form)
    cp = SCRATCH_DIR / "creative_tennis_features_2010_2026.parquet"
    if cp.exists():
        cut_cp = pd.Timestamp("2024-01-01")
        cd = _common.read_parquet_pushdown(
            cp,
            columns=["date", "winner_uid", "loser_uid", "winner_rank_points", "loser_rank_points", "min_3d_w", "min_3d_l", "min_14d_w", "min_14d_l", "s1_w", "s1_l", "s2_w", "s2_l"],
            filters=[("date", ">=", cut_cp)],
        )
        cd["date"] = pd.to_datetime(cd["date"], errors="coerce")
        cd = cd[cd["date"] >= cut_cp].sort_values("date")
        both = pd.concat([
            cd[["date", "winner_uid", "winner_rank_points", "min_3d_w", "min_14d_w", "s1_w", "s2_w"]].rename(
                columns={"winner_uid": "uid", "winner_rank_points": "rp", "min_3d_w": "m3", "min_14d_w": "m14", "s1_w": "s1", "s2_w": "s2"}
            ),
            cd[["date", "loser_uid", "loser_rank_points", "min_3d_l", "min_14d_l", "s1_l", "s2_l"]].rename(
                columns={"loser_uid": "uid", "loser_rank_points": "rp", "min_3d_l": "m3", "min_14d_l": "m14", "s1_l": "s1", "s2_l": "s2"}
            ),
        ], ignore_index=True).sort_values("date").drop_duplicates("uid", keep="last")
        for uid, rp, m3, m14, s1, s2 in zip(both["uid"], both["rp"], both["m3"], both["m14"], both["s1"], both["s2"]):
            s = _st(uid)
            if pd.notna(rp) and float(rp) > 0:
                s["rank_points"] = float(rp)
            if pd.notna(m3):
                s["min_3d_asof"] = round(float(m3), 2)
            if pd.notna(m14):
                s["min_14d_asof"] = round(float(m14), 2)
            if pd.notna(s1) and pd.notna(s2):
                s["serve_form"] = round(0.6 * float(s1) + 0.4 * float(s2), 4)
        del cd, both
        gc.collect()

    # Project Elo / Set-Elo / Game-Elo forward to tour as_of_ts via M6 hybrid layoff decay + concave age curve.
    # Layoff dt ALWAYS uses all-surface last match date (`_last_dt`) so active players' off-season
    # surfaces (e.g. Grass in winter) are never falsely decayed.
    t0_epoch = pd.Timestamp("1970-01-01")
    for uid, s in states.items():
        tour_k = uid.split(":", 1)[0].lower() if ":" in uid else ""
        asof_ts = as_of_by_tour.get(tour_k)
        if asof_ts is not None:
            all_surf_dt = s.get("_last_dt")
            dob_d = dob_days.get(uid) if dob_days else None
            asof_d = int((asof_ts - t0_epoch).days)
            age_now = (asof_d - dob_d) / adp.DAYS_PER_YEAR if dob_d is not None else None
            for val_k, dt_k in (
                ("elo_overall", "_last_dt"),
                ("elo_hard", "_dt_hard"),
                ("elo_clay", "_dt_clay"),
                ("elo_grass", "_dt_grass"),
                ("set_elo", "_dt_set_elo"),
                ("game_elo", "_dt_game_elo"),
            ):
                val = s.get(val_k)
                comp_dt = s.get(dt_k)
                # Use all-surface last match date so active players' off-season surfaces
                # (e.g. Grass in winter) are never falsely decayed. Only fall back to the
                # surface's own snapshot date when that surface row predates `_last_dt` by
                # >400 days (e.g. a multi-year comeback playing one Grass match after 2022 Hard).
                if pd.notna(all_surf_dt):
                    if pd.notna(comp_dt) and (all_surf_dt - comp_dt).days > 400:
                        ref_dt = comp_dt
                    else:
                        ref_dt = all_surf_dt
                else:
                    ref_dt = comp_dt
                if val is not None and pd.notna(ref_dt):
                    gap_d = max(0.0, float((asof_ts - ref_dt).days))
                    ref_d = int((ref_dt - t0_epoch).days)
                    age_last = (ref_d - dob_d) / adp.DAYS_PER_YEAR if dob_d is not None else None
                    s[val_k] = round(
                        adp.project_elo_as_of(
                            float(val),
                            gap_d,
                            tour=tour_k,
                            age_last=age_last,
                            age_now=age_now,
                            alpha_age=ELO_ELOLAG_ALPHA,
                            mode=ELO_DECAY_MODE,
                            zero_drift=True,
                        ),
                        2,
                    )

    # Overlay exact post-match zero-drift M6_EloLag state (`elo_state_*`) + `mu_bar_*` baselines.
    # Reads `elo_state_snapshot.parquet` written by `regen_elo_raw_with_bridge.py` when present and fresh;
    # otherwise computes on the fly from `elo_fallback_df` (excluding ATP futures).
    snap_df = pd.DataFrame()
    snap_p = SCRATCH_DIR / "elo_state_snapshot.parquet"
    max_asof_str = max((ts.strftime("%Y-%m-%d") for ts in as_of_by_tour.values()), default=None)
    if snap_p.exists():
        try:
            cand = pd.read_parquet(snap_p)
            snap_dt = str(cand["snapshot_max_date"].iloc[0]) if (not cand.empty and "snapshot_max_date" in cand.columns) else None
            if not cand.empty and (max_asof_str is None or (snap_dt is not None and snap_dt >= max_asof_str)):
                snap_df = cand
        except Exception:
            snap_df = pd.DataFrame()
    if snap_df.empty and elo_fallback_df is not None and not elo_fallback_df.empty:
        snap_df = _compute_elo_state_snapshot_from_df(elo_fallback_df, dob_days=dob_days)

    if not snap_df.empty:
        for row in snap_df.itertuples(index=False):
            uid = str(row.uid)
            tour_k = str(row.tour or (uid.split(":", 1)[0] if ":" in uid else "")).lower()
            asof_ts = as_of_by_tour.get(tour_k)
            if asof_ts is None:
                continue
            asof_d = int((asof_ts - t0_epoch).days)
            last_d = int(row.last_match_day)
            gap_d = max(0.0, float(asof_d - last_d))
            s = _st(uid)

            ro_st = round(adp.layoff_decay_only(float(row.elo_state_overall), gap_d, mode=ELO_DECAY_MODE), 4)
            s["elo_state_overall"] = ro_st
            for sf in ("hard", "clay", "grass"):
                raw_sv = getattr(row, f"elo_state_{sf}", float("nan"))
                if raw_sv is not None and math.isfinite(float(raw_sv)):
                    s[f"elo_state_{sf}"] = round(adp.layoff_decay_only(float(raw_sv), gap_d, mode=ELO_DECAY_MODE), 4)
                else:
                    s[f"elo_state_{sf}"] = ro_st

            mb_o_raw = getattr(row, "mu_bar_elo", float("nan"))
            mb_o = round(float(mb_o_raw), 4) if (mb_o_raw is not None and math.isfinite(float(mb_o_raw))) else None
            if mb_o is not None:
                s["mu_bar_elo"] = mb_o
            for sf in ("hard", "clay", "grass"):
                mb_s_raw = getattr(row, f"mu_bar_{sf}", float("nan"))
                if mb_s_raw is not None and math.isfinite(float(mb_s_raw)):
                    s[f"mu_bar_{sf}"] = round(float(mb_s_raw), 4)
                elif mb_o is not None:
                    s[f"mu_bar_{sf}"] = mb_o

            s["n_prior"] = int(row.n_prior)
            last_dt_str = (t0_epoch + pd.Timedelta(days=last_d)).strftime("%Y-%m-%d")
            prev_lmd = s.get("last_match_date")
            if prev_lmd is None or last_dt_str >= str(prev_lmd):
                s["last_match_date"] = last_dt_str

    # Clean internal temp keys
    for s in states.values():
        for k in [k for k in list(s.keys()) if k.startswith("_")]:
            del s[k]
    return states


def _kalman_ou_decay(
    mu: float,
    gap_days: float,
    mu0: float = KALMAN_OU_MU0,
    grace_days: float = KALMAN_OU_GRACE_DAYS,
    tau_yr: float = KALMAN_OU_TAU_YR,
    *,
    tour: str = "atp",
    age_last: float | None = None,
    age_now: float | None = None,
    zero_drift: bool = True,
) -> tuple[float, float]:
    """Ornstein-Uhlenbeck mean reversion + concave age curve delta on Kalman skill."""
    return adp.project_kalman_mu_as_of(
        float(mu),
        float(gap_days),
        tour=tour,
        age_last=age_last,
        age_now=age_now,
        mu0=float(mu0),
        grace_days=float(grace_days),
        tau_yr=float(tau_yr),
        zero_drift=zero_drift,
    )


def _compute_online_kalman_states(
    tour_df: pd.DataFrame,
    as_of_days: int,
    min_year: int = 2018,
    tour: str | None = None,
    dob_days: dict[str, int] | None = None,
) -> dict[str, dict[str, float]]:
    """Run strictly causal Online Adaptive Kalman filter (overall + surface) for one tour.

    Matches the OOS-verified layoff-adaptive EKF-Kalman recursion from
    `eval_kalman_and_itf_futures_oos.py` / `exp_c_wta_itf_kalman_export_audit.py`
    augmented with Tune-fitted longitudinal concave age curve deltas.
    Returns per-player state projected forward to `as_of_days`.
    """
    sub = tour_df[tour_df["date"] >= pd.Timestamp(f"{min_year}-01-01")].copy()
    if sub.empty:
        return {}
    t_key = str(tour or sub["tour"].iloc[0] if "tour" in sub.columns else "atp").lower()
    if "round" in sub.columns:
        sub["_ro"] = (
            sub["round"].fillna("").astype(str).str.strip().str.upper()
            .map(FATIGUE_ROUND_ORDER).fillna(35).astype(int)
        )
    else:
        sub["_ro"] = 35
    sub = sub.sort_values(["date", "_ro"], kind="mergesort")

    dts = (sub["date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int32).tolist()
    wu_raw = sub["winner_uid"].to_numpy()
    lu_raw = sub["loser_uid"].to_numpy()
    # Map surfaces to compact ints: 0=hard, 1=clay, 2=grass
    s_raw = sub["surface"].fillna("Hard").astype(str).str.lower()
    surf_i = np.where(s_raw.str.contains("clay", regex=False), 1, np.where(s_raw.str.contains("grass", regex=False), 2, 0)).tolist()
    if "level_file" in sub.columns:
        lf_s = sub["level_file"].fillna("lower").astype(str).str.lower()
        prior_arr = np.where(
            lf_s == "tour",
            KALMAN_PRIOR_BY_TIER["tour"],
            np.where(lf_s.isin(("lower", "qual_chall")), KALMAN_PRIOR_BY_TIER["lower"], KALMAN_PRIOR_BY_TIER["futures"]),
        ).tolist()
    else:
        prior_arr = [KALMAN_PRIOR_BY_TIER["lower"]] * len(sub)

    # Dense integer player indexing (0..P-1) avoids per-match string dict hashing & tuple allocations
    all_uids = pd.Index(pd.concat([sub["winner_uid"], sub["loser_uid"]], ignore_index=True).unique())
    n_p = len(all_uids)
    uid_to_idx = {u: idx for idx, u in enumerate(all_uids.tolist())}
    w_idx = [uid_to_idx[u] for u in wu_raw.tolist()]
    l_idx = [uid_to_idx[u] for u in lu_raw.tolist()]

    dob_map = dob_days or {}
    has_dob = [False] * n_p
    dob_arr = [0] * n_p
    for idx, u in enumerate(all_uids.tolist()):
        dv = dob_map.get(u)
        if dv is not None:
            has_dob[idx] = True
            dob_arr[idx] = int(dv)

    seen = [False] * n_p
    kal_mu = [0.0] * n_p
    kal_p = [0.0] * n_p
    kal_d = [0] * n_p
    kal_age = [-1.0] * n_p
    kal_smu = [0.0] * (n_p * 3)

    inv_year = 1.0 / adp.DAYS_PER_YEAR
    q_day = KALMAN_Q_DAY
    q_match = KALMAN_Q_MATCH
    p0_val = KALMAN_P0
    grace_d = float(KALMAN_OU_GRACE_DAYS)
    inv_tau_days = 1.0 / (float(KALMAN_OU_TAU_YR) * adp.DAYS_PER_YEAR)
    mu0_val = float(KALMAN_OU_MU0)
    mu_floor = float(adp.KALMAN_MU_FLOOR)
    alpha_age_elo_logit = float(adp.M6_PARAMS["alpha_age"]) * float(adp.ELO_TO_LOGIT)
    layoff_gate_d = float(adp.LAYOFF_AGE_GATE_DAYS)
    curve = adp.AGE_CURVES[adp._norm_tour(t_key)]
    curve_eval = curve.eval
    pi_over_8 = math.pi / 8.0
    exp_fn = math.exp
    sqrt_fn = math.sqrt

    for i in range(len(dts)):
        wi = w_idx[i]
        li = l_idx[i]
        si = surf_i[i]
        d = dts[i]
        prior = prior_arr[i]

        aw = (d - dob_arr[wi]) * inv_year if has_dob[wi] else -1.0
        al = (d - dob_arr[li]) * inv_year if has_dob[li] else -1.0

        if seen[wi]:
            gw = d - kal_d[wi]
            if gw < 0:
                gw = 0
            mw = kal_mu[wi]
            eff_w = gw - grace_d
            if eff_w > 0.0:
                dec_w = exp_fn(-eff_w * inv_tau_days)
                mw = mu0_val + (mw - mu0_val) * dec_w
            else:
                dec_w = 1.0
            a_prev_w = kal_age[wi]
            if 12.0 <= aw <= 90.0 and 12.0 <= a_prev_w <= 90.0 and aw > a_prev_w:
                d_mu = curve_eval(aw) - curve_eval(a_prev_w)
                if d_mu <= 0.0 or gw > layoff_gate_d:
                    mw = mw + d_mu * alpha_age_elo_logit
            if mw < mu_floor:
                mw = mu_floor
            pw_base = kal_p[wi] + q_day * gw
            pw = (1.20 if pw_base > 1.20 else pw_base) + q_match
        else:
            mw = prior
            dec_w = 1.0
            pw = p0_val

        if seen[li]:
            gl = d - kal_d[li]
            if gl < 0:
                gl = 0
            ml = kal_mu[li]
            eff_l = gl - grace_d
            if eff_l > 0.0:
                dec_l = exp_fn(-eff_l * inv_tau_days)
                ml = mu0_val + (ml - mu0_val) * dec_l
            else:
                dec_l = 1.0
            a_prev_l = kal_age[li]
            if 12.0 <= al <= 90.0 and 12.0 <= a_prev_l <= 90.0 and al > a_prev_l:
                d_mu = curve_eval(al) - curve_eval(a_prev_l)
                if d_mu <= 0.0 or gl > layoff_gate_d:
                    ml = ml + d_mu * alpha_age_elo_logit
            if ml < mu_floor:
                ml = mu_floor
            pl_base = kal_p[li] + q_day * gl
            pl = (1.20 if pl_base > 1.20 else pl_base) + q_match
        else:
            ml = prior
            dec_l = 1.0
            pl = p0_val

        ws = wi * 3 + si
        ls = li * 3 + si
        sw = kal_smu[ws] * dec_w
        sl = kal_smu[ls] * dec_l
        eta = (mw - ml) + 0.35 * (sw - sl)
        v_tot = pw + pl
        atten = 1.0 / sqrt_fn(1.0 + pi_over_8 * v_tot)
        z = eta * atten
        if z > 20.0:
            z = 20.0
        elif z < -20.0:
            z = -20.0
        pk = 1.0 / (1.0 + exp_fn(-z))

        info = pk * (1.0 - pk)
        if info < 0.05:
            info = 0.05
        denom = 1.0 + v_tot * info
        err = 1.0 - pk
        kal_mu[wi] = mw + (pw / denom) * err
        kal_mu[li] = ml - (pl / denom) * err
        npw = pw * (1.0 - (pw * info) / denom)
        npl = pl * (1.0 - (pl * info) / denom)
        kal_p[wi] = 0.015 if npw < 0.015 else npw
        kal_p[li] = 0.015 if npl < 0.015 else npl
        kal_d[wi] = d
        kal_d[li] = d
        seen[wi] = True
        seen[li] = True
        if has_dob[wi]:
            kal_age[wi] = aw
        if has_dob[li]:
            kal_age[li] = al
        kal_smu[ws] = 0.96 * sw + 0.12 * err
        kal_smu[ls] = 0.96 * sl - 0.12 * err

    out: dict[str, dict[str, float]] = {}
    asof_i = int(as_of_days)
    uid_list = all_uids.tolist()
    for idx in range(n_p):
        if not seen[idx]:
            continue
        uid = uid_list[idx]
        gap_asof = max(0, asof_i - kal_d[idx])
        age_asof = (asof_i - dob_arr[idx]) * inv_year if has_dob[idx] else None
        age_last_v = kal_age[idx] if kal_age[idx] >= 0.0 else None
        mu_asof, dec_asof = _kalman_ou_decay(
            kal_mu[idx], gap_asof, tour=t_key, age_last=age_last_v, age_now=age_asof
        )
        p_asof = min(1.20, kal_p[idx] + q_day * gap_asof)
        base3 = idx * 3
        out[uid] = {
            "kal_mu": round(float(mu_asof), 4),
            "kal_var": round(float(p_asof), 5),
            "kal_surf_hard": round(float(kal_smu[base3] * dec_asof), 4),
            "kal_surf_clay": round(float(kal_smu[base3 + 1] * dec_asof), 4),
            "kal_surf_grass": round(float(kal_smu[base3 + 2] * dec_asof), 4),
        }
    return out


def _compute_causal_fatigue_states(
    raw_df: pd.DataFrame,
    as_of_by_tour: dict[str, pd.Timestamp],
) -> dict[str, dict[str, float | int]]:
    """Extract strictly causal Exp A fatigue/layoff/retirement snapshot per player.

    Reads raw matches INCLUDING retirements and walkovers (which `hm.prepare()` drops)
    so `prev_retired` captures real injury-retirement carryover into the next match.
    """
    if raw_df is None or raw_df.empty:
        return {}
    df = raw_df.copy()
    if "date" in df.columns:
        df["_dt"] = pd.to_datetime(df["date"], errors="coerce")
    elif "tourney_date" in df.columns:
        df["_dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    else:
        return {}
    df = df.dropna(subset=["_dt"]).copy()
    if df.empty:
        return {}

    if "winner_uid" not in df.columns or "loser_uid" not in df.columns:
        if not {"tour", "winner_id", "loser_id"}.issubset(df.columns):
            return {}
        t_ser = df["tour"].astype(str).str.lower()
        df["winner_uid"] = t_ser + ":" + df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        df["loser_uid"] = t_ser + ":" + df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        df = df[~df["winner_uid"].str.contains("nan|<NA>|None", case=False, na=True)]
        df = df[~df["loser_uid"].str.contains("nan|<NA>|None", case=False, na=True)]

    if "round" in df.columns:
        df["_ro"] = (
            df["round"].fillna("").astype(str).str.strip().str.upper()
            .map(FATIGUE_ROUND_ORDER).fillna(35).astype(int)
        )
    else:
        df["_ro"] = 35

    states: dict[str, dict[str, float | int]] = {}
    for tour, asof_ts in as_of_by_tour.items():
        # Must cover >= the 545-day active-player export window so inactive players never fall back to a fabricated default
        cut = asof_ts - pd.Timedelta(days=600)
        sub = df[(df["tour"].astype(str).str.lower() == tour) & (df["_dt"] >= cut) & (df["_dt"] <= asof_ts)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["_dt", "_ro"], kind="mergesort")
        n_sub = len(sub)
        t0_ep = pd.Timestamp("1970-01-01")
        asof_days = int((asof_ts - t0_ep).days)
        dts = (sub["_dt"] - t0_ep).dt.days.to_numpy(dtype=np.int32)
        wu = sub["winner_uid"].to_numpy()
        lu = sub["loser_uid"].to_numpy()
        scores = sub["score"].fillna("").astype(str).str.upper().to_numpy() if "score" in sub.columns else np.full(n_sub, "", dtype=object)
        bos = pd.to_numeric(sub["best_of"], errors="coerce").fillna(3).to_numpy(dtype=np.int32) if "best_of" in sub.columns else np.full(n_sub, 3, dtype=np.int32)

        # 1. matches_7d: only scan the tiny 0..7d slice instead of all 600 days
        m7_cnt: dict[str, int] = {}
        gap_arr = asof_days - dts
        m7_mask = (gap_arr >= 0) & (gap_arr <= 7)
        if m7_mask.any():
            for w, l, s_up in zip(wu[m7_mask].tolist(), lu[m7_mask].tolist(), scores[m7_mask].tolist()):
                if not (("W/O" in s_up) or ("DEF" in s_up) or ("UNP" in s_up) or ("WALKOVER" in s_up)):
                    m7_cnt[w] = m7_cnt.get(w, 0) + 1
                    m7_cnt[l] = m7_cnt.get(l, 0) + 1

        # 2. last_d, prev_retired, prev_match_3set depend ONLY on each player's final match row
        # Encode exact loop precedence: row i loser (2*i+1) > row i winner (2*i) > earlier rows
        row_ord = np.arange(n_sub, dtype=np.int64)
        last_df = pd.DataFrame({
            "uid": np.concatenate([wu, lu]),
            "ord": np.concatenate([row_ord * 2, row_ord * 2 + 1]),
            "idx": np.concatenate([row_ord, row_ord]),
            "is_loser": np.concatenate([np.zeros(n_sub, dtype=np.int8), np.ones(n_sub, dtype=np.int8)]),
        })
        last_df = last_df.sort_values("ord", kind="mergesort").drop_duplicates("uid", keep="last")

        for uid, idx_i, is_l in zip(
            last_df["uid"].tolist(),
            last_df["idx"].tolist(),
            last_df["is_loser"].tolist(),
        ):
            ld = int(dts[idx_i])
            s_up = scores[idx_i]
            is_wo = ("W/O" in s_up) or ("DEF" in s_up) or ("UNP" in s_up) or ("WALKOVER" in s_up)
            is_ret = ("RET" in s_up) or ("ABD" in s_up)
            n_sets = sum(1 for tok in s_up.split() if "-" in tok and tok[0].isdigit())
            is_dec = (not is_wo) and (not is_ret) and ((bos[idx_i] == 5 and n_sets >= 5) or (bos[idx_i] != 5 and n_sets >= 3))
            last_dt_str = (t0_ep + pd.Timedelta(days=ld)).strftime("%Y-%m-%d")
            states[uid] = {
                "days_since_last": round(min(365.0, float(max(0, asof_days - ld))), 1),
                "matches_7d": int(m7_cnt.get(uid, 0)),
                "prev_retired": 1 if (is_l and (is_ret or is_wo)) else 0,
                "prev_match_3set": 1 if is_dec else 0,
                "last_match_date": last_dt_str,
            }
    return states


def _prepare_v7_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Memory-lean equivalent of `hm.prepare(raw)` for v7 ratings export.

    Avoids converting string columns to millions of fragmented Python `object` strings
    and keeps numeric stats in compact float32/int8 dtypes while preserving exact
    filtering, sorting, and `total_games_w`/`total_games_l` values needed by
    `ridge_tennis_ratings.prepare_ridge_archive()`.
    """
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    df["date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")
    df = df[df["date"].notna()]

    surf = df["surface"].astype(str).str.strip().str.title()
    df["surface"] = surf.where(surf.isin(hm.SURFACES), "Unknown")

    for side in ("winner", "loser"):
        df[f"{side}_uid"] = df["tour"].astype(str) + ":" + df[f"{side}_id"].astype("Int64").astype(str)
    bad_uid = df["winner_uid"].str.contains("<NA>", regex=False) | df["loser_uid"].str.contains("<NA>", regex=False)
    df = df[~bad_uid]

    sc = df["score"].astype(str)
    bad_sc = sc.str.contains(r"RET|W/O|DEF|ABD|Walkover|Def\.", case=False, na=False) | (sc.str.strip() == "")
    df = df[~bad_sc]

    bo = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(np.int8)
    bo = bo.where(bo.isin([3, 5]), np.int8(3))
    df["best_of"] = bo

    for col in ("w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    df["w_won"] = (df["w_1stWon"].fillna(0.0) + df["w_2ndWon"].fillna(0.0)).astype(np.float32)
    df["l_won"] = (df["l_1stWon"].fillna(0.0) + df["l_2ndWon"].fillna(0.0)).astype(np.float32)
    df["has_points"] = (
        df["w_svpt"].notna() & (df["w_svpt"] > 0) & df["l_svpt"].notna() & (df["l_svpt"] > 0)
    )

    parsed_games = df["score"].astype(str).map(hm.parse_score_games)
    df["total_games_w"] = np.fromiter((p[0] for p in parsed_games), dtype=np.float32, count=len(df))
    df["total_games_l"] = np.fromiter((p[1] for p in parsed_games), dtype=np.float32, count=len(df))
    del parsed_games

    df["_round_rank"] = hm.round_rank(df["round"])
    df = df.sort_values(["date", "_round_rank"], kind="mergesort", na_position="last").reset_index(drop=True)
    df = df.drop(columns=["_round_rank", "tourney_date", "winner_id", "loser_id", "w_1stWon", "w_2ndWon", "l_1stWon", "l_2ndWon"], errors="ignore")
    for cat_c in ("tour", "level_file", "surface", "tourney_level", "round"):
        if cat_c in df.columns:
            df[cat_c] = df[cat_c].astype("category")
    return df


def _default_rf_state() -> dict[str, float]:
    return {
        "rf_gm_mu": 0.0,
        "rf_gm_var": 0.015,
        "rf_sr_a": 0.0,
        "rf_sr_av": 0.09,
        "rf_sr_b": 0.0,
        "rf_sr_bv": 0.09,
        "rf_deluck_tb_bp": 0.0,
        "rf_wt_gm_res": 0.0,
        "rf_wt_days": 0.0,
        "ch5_has_state": 0.0,
        "ch5_ka_mu": 0.0,
        "ch5_ka_var": 0.65,
        "ch5_ka_hard": 0.0,
        "ch5_ka_clay": 0.0,
        "ch5_ka_grass": 0.0,
        "ch5_ks_mu": 0.0,
        "ch5_lpts": 0.0,
        "ch5_rk_mom90": 0.0,
        "ch5_rk_best": 0.0,
        "ch5_dob_days": -99999.0,
        "ch5_n_prior": 0.0,
        "ch5_n_hard": 0.0,
        "ch5_n_clay": 0.0,
        "ch5_n_grass": 0.0,
        "ch5_m14": 0.0,
        "ch5_prev_ret": 0.0,
    }


def _load_tour_dob_and_rankings_for_v5(
    tour: str = "atp",
    dd_root: Path = DD,
) -> tuple[dict[str, int], dict[str, tuple[list[int], list[float], list[float]]]]:
    """Load tour DOB epoch days (`{tour}_players.csv`) and causal rankings index (`{tour}_rankings_*.csv`)."""
    t_key = "wta" if str(tour or "atp").strip().lower() == "wta" else "atp"
    raw_dir = dd_root / "raw" / "github" / t_key
    dob_map: dict[str, int] = {}
    p_fp = raw_dir / f"{t_key}_players.csv"
    if p_fp.exists():
        try:
            pdf = pd.read_csv(p_fp, usecols=["player_id", "dob"], low_memory=False)
            dt = pd.to_datetime(
                pdf["dob"].astype(str).str.replace(r"\.0$", "", regex=True).str[:8],
                format="%Y%m%d",
                errors="coerce",
            )
            days = (dt - pd.Timestamp("1970-01-01")).dt.days
            pids = pdf["player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
            for pid, dv in zip(pids, days):
                if pd.notna(dv):
                    dob_map[f"{t_key}:{pid}"] = int(dv)
            del pdf, dt, days, pids
        except Exception:
            pass

    rk_idx: dict[str, tuple[list[int], list[float], list[float]]] = {}
    parts = []
    for fn in (f"{t_key}_rankings_10s.csv", f"{t_key}_rankings_20s.csv", f"{t_key}_rankings_current.csv"):
        fp = raw_dir / fn
        if fp.exists():
            try:
                parts.append(pd.read_csv(fp, usecols=["ranking_date", "player", "points"], low_memory=False))
            except Exception:
                continue
    if parts:
        rk = pd.concat(parts, ignore_index=True)
        dt = pd.to_datetime(rk["ranking_date"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
        rk["day"] = (dt - pd.Timestamp("1970-01-01")).dt.days
        rk["uid"] = f"{t_key}:" + rk["player"].astype(str).str.replace(r"\.0$", "", regex=True)
        rk["lpts"] = np.log1p(pd.to_numeric(rk["points"], errors="coerce").fillna(0.0).clip(lower=0.0))
        rk = rk[rk["day"].notna() & (rk["day"] >= 16436)].sort_values(["uid", "day"])
        rk = rk.drop_duplicates(subset=["uid", "day"], keep="last")
        for uid, g in rk.groupby("uid", sort=False):
            ds = g["day"].astype(int).tolist()
            lps = g["lpts"].astype(float).tolist()
            rmax = []
            mx = 0.0
            for v in lps:
                if v > mx:
                    mx = v
                rmax.append(mx)
            rk_idx[uid] = (ds, lps, rmax)
        del rk, parts
        gc.collect()
    return dob_map, rk_idx


def _load_atp_dob_and_rankings_for_v5(
    dd_root: Path = DD,
) -> tuple[dict[str, int], dict[str, tuple[list[int], list[float], list[float]]]]:
    """Backward-compatible wrapper for ATP DOB & rankings loader."""
    return _load_tour_dob_and_rankings_for_v5(tour="atp", dd_root=dd_root)


def _lookup_causal_rk(
    rk_idx: dict[str, tuple[list[int], list[float], list[float]]],
    uid: str,
    day: int,
) -> tuple[float, float, float]:
    rec = rk_idx.get(uid)
    if rec is None:
        return 0.0, 0.0, 0.0
    days, lpts, rmax = rec
    pos = bisect.bisect_right(days, day) - 1
    if pos < 0:
        return 0.0, 0.0, 0.0
    lp_now = lpts[pos]
    pos90 = bisect.bisect_right(days, day - 90) - 1
    lp_90 = lpts[pos90] if pos90 >= 0 else 0.0
    return lp_now, lp_now - lp_90, rmax[pos]


def _compute_tour_round_flushed_states(
    tour: str = "atp",
    as_of_days: int | None = None,
    min_year: int = 2018,
    dd_root: Path = DD,
) -> dict[str, dict[str, float]]:
    """Compute strictly round-flushed per-player states for D-71/D-76 (ATP) & D-79 (WTA v5).

    Uses `base_layer_model.load_all_tiers_live_archive(tour)` (all tiers: Main + Challengers/125K
    + Quali + Futures/ITF + live TML 2026+) and flushes games-Kalman, serve/return-Kalman,
    TB+BP luck excess, within-tournament games residual, and Age-Adaptive + Rank-Prior Kalman
    strictly per `(days, tkey, round_ord)`.
    """
    t_key = "wta" if str(tour or "atp").strip().lower() == "wta" else "atp"
    df = blm.load_all_tiers_live_archive(t_key, dd_root=dd_root, min_year=min_year)
    if df is None or df.empty:
        return {}
    if as_of_days is None:
        as_of_days = int(df["days"].max())
    sub = df if int(df["days"].max()) <= as_of_days else df[df["days"] <= as_of_days]
    if sub.empty:
        del df
        gc.collect()
        return {}

    prior_gm = (0.05, -0.02, -0.09)
    prior_sr = (0.06, -0.02, -0.10)
    obs_v_by_p = (0.022, 0.028, 0.042)
    b0_map = {
        "hard": _logit(BASE_SPW_BY_TOUR_SURFACE[(t_key, "hard")]),
        "clay": _logit(BASE_SPW_BY_TOUR_SURFACE[(t_key, "clay")]),
        "grass": _logit(BASE_SPW_BY_TOUR_SURFACE[(t_key, "grass")]),
    }

    gm_mu: dict[str, float] = {}
    gm_p: dict[str, float] = {}
    gm_d: dict[str, int] = {}
    sr_a: dict[str, float] = {}
    sr_av: dict[str, float] = {}
    sr_b: dict[str, float] = {}
    sr_bv: dict[str, float] = {}
    sr_d: dict[str, int] = {}
    deluck: dict[str, float] = {}
    deluck_d: dict[str, int] = {}
    wt_st: dict[str, list[Any]] = {}  # uid -> [tkey, d_start, ng, sum_res]

    # D-76 (ATP) / D-79 (WTA) v5 states tracked in the exact same single round-flushed pass
    dob_map, rk_idx = _load_tour_dob_and_rankings_for_v5(tour=t_key, dd_root=dd_root)
    young_cut1 = 20.0 if t_key == "wta" else 20.5
    young_cut2 = 22.5 if t_key == "wta" else 23.0
    default_age = 23.5 if t_key == "wta" else 24.5
    prior_ka_by_p = (0.40, -0.25, -0.95)
    ka_mu: dict[str, float] = {}
    ka_p: dict[str, float] = {}
    ka_d: dict[str, int] = {}
    ka_smu: dict[tuple[str, str], float] = {}
    ks_mu: dict[str, float] = {}
    ks_p: dict[str, float] = {}
    ks_d: dict[str, int] = {}
    ch5_n_all: dict[str, int] = {}
    ch5_n_surf: dict[tuple[str, str], int] = {}
    ch5_prev_ret: dict[str, float] = {}
    ch5_m_days: dict[str, list[int]] = {}

    days_arr = sub["days"].to_numpy(dtype=np.int32)
    tkeys = sub["tkey_norm"].to_numpy()
    rords = sub["round_ord"].to_numpy(dtype=np.int32)
    surfs = sub["surface_clean"].to_numpy()
    sprios = sub["src_prio"].to_numpy(dtype=np.int32)
    bos = sub["best_of_i"].to_numpy(dtype=np.int32)
    wu = sub["winner_uid"].to_numpy()
    lu = sub["loser_uid"].to_numpy()
    scores = sub["score"].to_numpy()
    w_svpt = sub["w_svpt"].to_numpy(dtype=np.float64)
    l_svpt = sub["l_svpt"].to_numpy(dtype=np.float64)
    w_1w = sub["w_1stWon"].to_numpy(dtype=np.float64)
    l_1w = sub["l_1stWon"].to_numpy(dtype=np.float64)
    w_2w = sub["w_2ndWon"].to_numpy(dtype=np.float64)
    l_2w = sub["l_2ndWon"].to_numpy(dtype=np.float64)
    w_bps = sub["w_bpSaved"].to_numpy(dtype=np.float64)
    l_bps = sub["l_bpSaved"].to_numpy(dtype=np.float64)
    w_bpf = sub["w_bpFaced"].to_numpy(dtype=np.float64)
    l_bpf = sub["l_bpFaced"].to_numpy(dtype=np.float64)

    def _pg(u: str, d: int, pi: int) -> tuple[float, float]:
        if u in gm_mu:
            gap = max(0, d - gm_d[u])
            return (
                gm_mu[u] * math.exp(-max(0.0, gap - 120.0) / (2.5 * 365.25)),
                min(0.030, gm_p[u] + 0.000018 * gap) + 0.0003,
            )
        return prior_gm[pi], 0.015

    def _ps(u: str, d: int, pi: int) -> tuple[float, float, float, float]:
        if u in sr_a:
            gap = max(0, d - sr_d[u])
            dec = math.exp(-max(0.0, gap - 120.0) / (2.5 * 365.25))
            return (
                sr_a[u] * dec,
                min(0.16, sr_av[u] + 0.00005 * gap),
                sr_b[u] * dec,
                min(0.16, sr_bv[u] + 0.00005 * gap),
            )
        ps_v = prior_sr[pi]
        return ps_v, 0.09, -ps_v, 0.09

    def _age_at(u: str, d: int) -> float:
        dob = dob_map.get(u)
        if dob is not None:
            a = (d - dob) / 365.25
            if 13.0 <= a <= 55.0:
                return a
        return default_age

    def _p_ka(u: str, d: int, pi: int, sf: str) -> tuple[float, float, float]:
        age_v = _age_at(u, d)
        mult = 2.3 if age_v < young_cut1 else (1.4 if age_v < young_cut2 else 1.0)
        if u in ka_mu:
            m = ka_mu[u]
            pv = min(1.25, ka_p[u] + 0.00055 * mult * max(0, d - ka_d[u])) + 0.008 * mult
        else:
            lp_u, _, _ = _lookup_causal_rk(rk_idx, u, d)
            if lp_u > 0.5:
                m = -0.95 + 0.26 * lp_u
            else:
                m = prior_ka_by_p[pi] + (0.25 if age_v < young_cut1 and pi == 1 else 0.0)
            pv = 0.65
        return m, pv, ka_smu.get((u, sf), m)

    def _p_ks(u: str, d: int, pi: int) -> tuple[float, float]:
        if u in ks_mu:
            return ks_mu[u], min(1.25, ks_p[u] + 0.00014 * max(0, d - ks_d[u])) + 0.0025
        return prior_ka_by_p[pi], 0.55

    pending: list[int] = []

    def _flush() -> None:
        nonlocal pending
        for idx in pending:
            d = int(days_arr[idx])
            tk = str(tkeys[idx])
            sf_raw = str(surfs[idx]).lower()
            sf = "clay" if "clay" in sf_raw else ("grass" if "grass" in sf_raw else "hard")
            pi = int(sprios[idx])
            if pi < 0 or pi > 2:
                pi = 1
            w = str(wu[idx])
            l = str(lu[idx])
            _, wg, lg, ntb_tot, _, iret, iwo = blm.parse_score_full(scores[idx], int(bos[idx]))
            if iwo:
                continue

            # D-76 Age-Adaptive + Rank-Prior Kalman & Slow Ceiling Kalman updates
            maw, paw, msaw = _p_ka(w, d, pi, sf)
            mal, pal, msal = _p_ka(l, d, pi, sf)
            da = 0.78 * (maw - mal) + 0.22 * (msaw - msal)
            pa_pred = _sigmoid(da)
            ra = 1.0 / max(pa_pred * (1.0 - pa_pred), 0.04)
            sa_tot = paw + pal + ra
            kaw, kal_g = paw / sa_tot, pal / sa_tot
            ea = 1.0 - pa_pred
            ka_mu[w] = maw + kaw * ea * ra
            ka_mu[l] = mal - kal_g * ea * ra
            ka_p[w] = max(0.03, (1.0 - kaw) * paw)
            ka_p[l] = max(0.03, (1.0 - kal_g) * pal)
            ka_d[w] = d
            ka_d[l] = d
            ka_smu[(w, sf)] = msaw + 0.60 * kaw * ea * ra
            ka_smu[(l, sf)] = msal - 0.60 * kal_g * ea * ra

            msw0, psw0 = _p_ks(w, d, pi)
            msl0, psl0 = _p_ks(l, d, pi)
            ps_pred = _sigmoid(msw0 - msl0)
            rs = 1.0 / max(ps_pred * (1.0 - ps_pred), 0.04)
            ss_t = psw0 + psl0 + rs
            kws, kls = psw0 / ss_t, psl0 / ss_t
            ks_mu[w] = msw0 + kws * (1.0 - ps_pred) * rs
            ks_mu[l] = msl0 - kls * (1.0 - ps_pred) * rs
            ks_p[w] = max(0.02, (1.0 - kws) * psw0)
            ks_p[l] = max(0.02, (1.0 - kls) * psl0)
            ks_d[w] = d
            ks_d[l] = d

            ch5_n_all[w] = ch5_n_all.get(w, 0) + 1
            ch5_n_all[l] = ch5_n_all.get(l, 0) + 1
            ch5_n_surf[(w, sf)] = ch5_n_surf.get((w, sf), 0) + 1
            ch5_n_surf[(l, sf)] = ch5_n_surf.get((l, sf), 0) + 1
            ch5_prev_ret[w] = 0.0
            ch5_prev_ret[l] = 1.0 if iret else 0.0
            hw = ch5_m_days.setdefault(w, [])
            hw.append(d)
            if len(hw) > 25:
                del hw[:-25]
            hl = ch5_m_days.setdefault(l, [])
            hl.append(d)
            if len(hl) > 25:
                del hl[:-25]
            tot_g = wg + lg
            if tot_g >= 4:
                g_sh = wg / float(tot_g)
                gmw, vgw = _pg(w, d, pi)
                gml, vgl = _pg(l, d, pi)
                pred_g = max(0.15, min(0.85, 0.50 + gmw - gml))
                err_g = g_sh - pred_g
                ov = obs_v_by_p[pi] * (2.5 if iret else 1.0)
                tv = vgw + vgl + ov
                gm_mu[w] = gmw + (vgw / tv) * err_g
                gm_mu[l] = gml - (vgl / tv) * err_g
                gm_p[w] = max(0.0008, vgw * (1.0 - vgw / tv))
                gm_p[l] = max(0.0008, vgl * (1.0 - vgl / tv))
                gm_d[w] = d
                gm_d[l] = d
                if not iret:
                    for u, rg in ((w, err_g), (l, -err_g)):
                        st = wt_st.get(u)
                        if st is None or st[0] != tk:
                            wt_st[u] = [tk, d, 1, rg]
                        else:
                            st[2] += 1
                            st[3] += rg

            wsv, lsv = w_svpt[idx], l_svpt[idx]
            if (
                not iret
                and math.isfinite(wsv) and wsv >= 15.0
                and math.isfinite(lsv) and lsv >= 15.0
                and math.isfinite(w_1w[idx]) and math.isfinite(w_2w[idx])
                and math.isfinite(l_1w[idx]) and math.isfinite(l_2w[idx])
            ):
                b0 = b0_map[sf]
                aw, avw, bw, bvw = _ps(w, d, pi)
                al, avl, bl, bvl = _ps(l, d, pi)
                spw_w = (w_1w[idx] + w_2w[idx]) / wsv
                spw_l = (l_1w[idx] + l_2w[idx]) / lsv
                p1 = _sigmoid(b0 + aw + bl)
                n1 = min(wsv, 150.0) / 18.0
                v1 = avw + bvl
                info1 = n1 * max(0.05, p1 * (1.0 - p1))
                den1 = 1.0 + v1 * info1
                e1 = n1 * (spw_w - p1)
                sr_a[w] = aw + (avw / den1) * e1
                sr_b[l] = bl + (bvl / den1) * e1
                sr_av[w] = max(0.003, avw * (1.0 - (avw * info1) / den1))
                sr_bv[l] = max(0.003, bvl * (1.0 - (bvl * info1) / den1))

                p2 = _sigmoid(b0 + al + bw)
                n2 = min(lsv, 150.0) / 18.0
                v2 = avl + bvw
                info2 = n2 * max(0.05, p2 * (1.0 - p2))
                den2 = 1.0 + v2 * info2
                e2 = n2 * (spw_l - p2)
                sr_a[l] = al + (avl / den2) * e2
                sr_b[w] = bw + (bvw / den2) * e2
                sr_av[l] = max(0.003, avl * (1.0 - (avl * info2) / den2))
                sr_bv[w] = max(0.003, bvw * (1.0 - (bvw * info2) / den2))
                sr_d[w] = d
                sr_d[l] = d

                # TB + BP luck excess
                tb_w = tb_l = 0
                if ntb_tot > 0 and isinstance(scores[idx], str):
                    for tok in scores[idx].split():
                        if tok.startswith("7-6"):
                            tb_w += 1
                        elif tok.startswith("6-7"):
                            tb_l += 1
                tb_tot = tb_w + tb_l
                tb_ex = ((tb_w - tb_l) / float(tb_tot)) - (spw_w - spw_l) * 3.0 if tb_tot > 0 else 0.0
                bp_ex = 0.0
                bp_n = 0.0
                if math.isfinite(w_bpf[idx]) and w_bpf[idx] > 0 and math.isfinite(w_bps[idx]):
                    bp_ex += (w_bps[idx] / w_bpf[idx]) - spw_w
                    bp_n += 1.0
                if math.isfinite(l_bpf[idx]) and l_bpf[idx] > 0 and math.isfinite(l_bps[idx]):
                    bp_ex += (1.0 - l_bps[idx] / l_bpf[idx]) - (1.0 - spw_l)
                    bp_n += 1.0
                if bp_n > 0:
                    bp_ex /= bp_n
                luck_w = 0.65 * bp_ex + 0.35 * max(-0.5, min(0.5, tb_ex))
                deluck[w] = 0.88 * deluck.get(w, 0.0) + 0.12 * luck_w
                deluck[l] = 0.88 * deluck.get(l, 0.0) - 0.12 * luck_w
                deluck_d[w] = d
                deluck_d[l] = d
        pending = []

    prev_k: tuple[int, str, int] | None = None
    for i in range(len(sub)):
        ck = (int(days_arr[i]), str(tkeys[i]), int(rords[i]))
        if prev_k is not None and ck != prev_k:
            _flush()
        prev_k = ck
        pending.append(i)
    _flush()

    asof_i = int(as_of_days)
    all_uids = set(gm_mu) | set(sr_a) | set(deluck) | set(wt_st) | set(ka_mu)
    out: dict[str, dict[str, float]] = {}
    for u in all_uids:
        gm_m, gm_v = _pg(u, asof_i, 1)
        a_v, av_v, b_v, bv_v = _ps(u, asof_i, 1)
        dl_raw = deluck.get(u, 0.0)
        dl_gap = max(0, asof_i - deluck_d.get(u, asof_i))
        dl_asof = dl_raw * math.exp(-dl_gap / CHALL_RF_DELUCK_DECAY_DAYS)
        ws = wt_st.get(u)
        if ws is not None and ws[2] > 0:
            wt_res = ws[3] / (ws[2] + 1.5)
            wt_day = float(ws[1])
        else:
            wt_res = 0.0
            wt_day = 0.0

        has_ch5 = 1.0 if u in ka_mu else 0.0
        ka_m_asof, ka_v_asof, ka_h_asof = _p_ka(u, asof_i, 1, "hard")
        ka_c_asof = ka_smu.get((u, "clay"), ka_m_asof)
        ka_g_asof = ka_smu.get((u, "grass"), ka_m_asof)
        ks_m_asof = ks_mu.get(u, ka_m_asof)
        lp_u, mom90_u, best_u = _lookup_causal_rk(rk_idx, u, asof_i)
        dob_u = float(dob_map[u]) if u in dob_map else -99999.0
        m14_cnt = 0
        for dd in reversed(ch5_m_days.get(u, ())):
            if asof_i - dd <= 14:
                m14_cnt += 1
            else:
                break

        out[u] = {
            "rf_gm_mu": round(float(gm_m), 5),
            "rf_gm_var": round(float(gm_v), 5),
            "rf_sr_a": round(float(a_v), 5),
            "rf_sr_av": round(float(av_v), 5),
            "rf_sr_b": round(float(b_v), 5),
            "rf_sr_bv": round(float(bv_v), 5),
            "rf_deluck_tb_bp": round(float(dl_asof), 5),
            "rf_wt_gm_res": round(float(wt_res), 5),
            "rf_wt_days": float(wt_day),
            "ch5_has_state": has_ch5,
            "ch5_ka_mu": round(float(ka_m_asof), 5),
            "ch5_ka_var": round(float(ka_v_asof), 5),
            "ch5_ka_hard": round(float(ka_h_asof), 5),
            "ch5_ka_clay": round(float(ka_c_asof), 5),
            "ch5_ka_grass": round(float(ka_g_asof), 5),
            "ch5_ks_mu": round(float(ks_m_asof), 5),
            "ch5_lpts": round(float(lp_u), 5),
            "ch5_rk_mom90": round(float(mom90_u), 5),
            "ch5_rk_best": round(float(best_u), 5),
            "ch5_dob_days": dob_u,
            "ch5_n_prior": float(ch5_n_all.get(u, 0)),
            "ch5_n_hard": float(ch5_n_surf.get((u, "hard"), 0)),
            "ch5_n_clay": float(ch5_n_surf.get((u, "clay"), 0)),
            "ch5_n_grass": float(ch5_n_surf.get((u, "grass"), 0)),
            "ch5_m14": float(m14_cnt),
            "ch5_prev_ret": float(ch5_prev_ret.get(u, 0.0)),
        }

    del df, sub, dob_map, rk_idx, ch5_m_days
    gc.collect()
    return out


def _compute_atp_round_flushed_states(
    as_of_days: int | None = None,
    min_year: int = 2018,
    dd_root: Path = DD,
) -> dict[str, dict[str, float]]:
    """Backward-compatible wrapper for ATP round-flushed states."""
    return _compute_tour_round_flushed_states(tour="atp", as_of_days=as_of_days, min_year=min_year, dd_root=dd_root)


def build_v7_ratings_table(
    bridged_df: pd.DataFrame,
    raw_matches: pd.DataFrame | None = None,
    *,
    fatigue_states_precomputed: dict[str, dict[str, float | int]] | None = None,
    freshness_precomputed: dict[str, Any] | None = None,
    bl_states_precomputed: tuple[dict[str, dict[str, float]], dict[str, dict[str, dict[str, float]]]] | None = None,
    rf_states_precomputed: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Fit latest-date Two-Horizon Ridge BT + Ridge Serve/Return + Online Kalman + Exp A Fatigue + Rich State."""
    updated_at = datetime.now(timezone.utc).isoformat()
    hand_map, age_ref = _load_player_bio_maps()
    dob_days = adp.load_dob_days_map(DD / "raw" / "github", extra_age_ref=age_ref)
    if freshness_precomputed is not None:
        freshness = freshness_precomputed
    else:
        freshness_src = raw_matches if raw_matches is not None else bridged_df
        freshness = bridge.compute_feed_freshness(freshness_src)
    data_freshness_json = json.dumps(
        {
            "archive_cutoff": freshness["archive_cutoff"],
            "atp_tour": freshness["max_dates"].get("atp_tour"),
            "atp_lower": freshness["max_dates"].get("atp_lower"),
            "wta_tour": freshness["max_dates"].get("wta_tour"),
            "wta_lower": freshness["max_dates"].get("wta_lower"),
            "sources": "tml+wta_api(2026+),sackmann(<=2025)",
        },
        separators=(",", ":"),
    )
    max_dt_all = pd.Timestamp(bridged_df["date"].max()) if not bridged_df.empty else pd.Timestamp.now()
    rec_nm = bridged_df[bridged_df["date"] >= max_dt_all - pd.Timedelta(days=620)]
    nm_w = rec_nm[["date", "winner_uid", "winner_name"]].rename(columns={"winner_uid": "uid", "winner_name": "name"})
    nm_l = rec_nm[["date", "loser_uid", "loser_name"]].rename(columns={"loser_uid": "uid", "loser_name": "name"})
    nm_all = pd.concat([nm_w, nm_l], ignore_index=True).sort_values("date")
    uid2name = nm_all.drop_duplicates("uid", keep="last").set_index("uid")["name"].to_dict()
    del rec_nm, nm_w, nm_l, nm_all

    as_of_by_tour: dict[str, pd.Timestamp] = {}
    for tour in ("atp", "wta"):
        sub_t = bridged_df[bridged_df["tour"] == tour]
        if not sub_t.empty:
            as_of_by_tour[tour] = pd.Timestamp(sub_t["date"].max())
    rich_states = _load_rich_player_states(as_of_by_tour, dob_days=dob_days, elo_fallback_df=bridged_df)
    if fatigue_states_precomputed is not None:
        fatigue_states = fatigue_states_precomputed
    else:
        fatigue_states = _compute_causal_fatigue_states(
            raw_matches if raw_matches is not None else bridged_df,
            as_of_by_tour,
        )
    global _LAST_BL_SF_BASES
    if bl_states_precomputed is not None:
        bl_states, _bl_sf_bases = bl_states_precomputed
    else:
        bl_states, _bl_sf_bases = blm.compute_live_base_layer_states(
            raw_matches=raw_matches if raw_matches is not None else bridged_df,
            as_of_by_tour=as_of_by_tour,
            dd_root=DD,
        )
    _LAST_BL_SF_BASES = _bl_sf_bases
    if rf_states_precomputed is not None:
        rf_states = rf_states_precomputed
    else:
        rf_states = {}
        for t_rf in ("atp", "wta"):
            if t_rf in as_of_by_tour:
                t_asof_d = int((as_of_by_tour[t_rf] - pd.Timestamp("1970-01-01")).days)
                rf_states.update(
                    _compute_tour_round_flushed_states(tour=t_rf, as_of_days=t_asof_d, min_year=2018, dd_root=DD)
                )
    gc.collect()

    rows = []
    for tour in ("atp", "wta"):
        sub = bridged_df[bridged_df["tour"] == tour].copy()
        if sub.empty:
            continue
        prep = rtr.prepare_ridge_archive(sub)
        as_of_days = int(prep["days"].max())
        as_of_ts = pd.Timestamp(sub["date"].max())
        as_of_dt = as_of_ts.strftime("%Y-%m-%d")
        kal_states = _compute_online_kalman_states(
            sub, as_of_days=as_of_days, min_year=2018, tour=tour, dob_days=dob_days
        )
        snap = rtr.fit_ridge_bt_snapshot(prep, as_of_days=as_of_days)
        if not snap:
            continue
        prep_pts = prep[prep["has_srv_pts"]].reset_index(drop=True) if "has_srv_pts" in prep.columns else prep
        sr_snap = rtr.fit_ridge_serve_return_snapshot(prep_pts, as_of_days=as_of_days) or {}
        sr_p2i = sr_snap.get("p2i") or {}
        sr_beta = sr_snap.get("beta_s")

        cut_dt = as_of_ts - pd.Timedelta(days=545)
        rec = sub[sub["date"] >= cut_dt]
        active = set(rec["winner_uid"]) | set(rec["loser_uid"])
        p2i = snap["p2i"]
        ov = snap["overall"]
        ov_v = snap["overall_var"]
        fd = snap["fast_delta"]
        sv = snap["surf"]
        sv_v = snap["surf_var"]
        em = snap["eff_matches"]
        base_spw = BASE_SPW_BY_TOUR[tour]

        for uid, idx in p2i.items():
            if uid not in active:
                continue
            ar = age_ref.get(uid)
            if ar is not None:
                p_age = round(ar[0] + max(0.0, (as_of_ts - ar[1]).days / adp.DAYS_PER_YEAR), 2)
            elif uid in dob_days:
                p_age = round((as_of_days - dob_days[uid]) / adp.DAYS_PER_YEAR, 2)
            else:
                p_age = None
            rs = rich_states.get(uid) or {}
            ks = kal_states.get(uid) or {}
            fs = fatigue_states.get(uid) or {}
            si = sr_p2i.get(uid)
            last_dt_resolved = max(
                [d for d in (rs.get("last_match_date"), fs.get("last_match_date")) if isinstance(d, str)],
                default=None,
            )
            if "days_since_last" in fs:
                dsl_val = float(fs["days_since_last"])
            elif last_dt_resolved is not None:
                lmd_ts = pd.to_datetime(last_dt_resolved, errors="coerce")
                dsl_val = round(min(365.0, max(0.0, float((as_of_ts - lmd_ts).days))), 1) if pd.notna(lmd_ts) else 365.0
            else:
                dsl_val = 365.0
            # Exact zero-drift M6_EloLag state & mu_bar_elo baselines, guaranteeing dt_d == 0 exact identity
            has_dob = p_age is not None and math.isfinite(float(p_age))
            if has_dob:
                mb_o_val = rs.get("mu_bar_elo")
                mb_o = float(mb_o_val) if (mb_o_val is not None and math.isfinite(float(mb_o_val))) else round(float(adp.eval_age_curve(tour, float(p_age))), 4)
                mb_hard = float(rs["mu_bar_hard"]) if (rs.get("mu_bar_hard") is not None and math.isfinite(float(rs["mu_bar_hard"]))) else mb_o
                mb_clay = float(rs["mu_bar_clay"]) if (rs.get("mu_bar_clay") is not None and math.isfinite(float(rs["mu_bar_clay"]))) else mb_o
                mb_grass = float(rs["mu_bar_grass"]) if (rs.get("mu_bar_grass") is not None and math.isfinite(float(rs["mu_bar_grass"]))) else mb_o
            else:
                mb_o = mb_hard = mb_clay = mb_grass = None

            st_o_raw = rs.get("elo_state_overall")
            if st_o_raw is not None and math.isfinite(float(st_o_raw)):
                st_o = float(st_o_raw)
                st_hard = float(rs.get("elo_state_hard", st_o))
                st_clay = float(rs.get("elo_state_clay", st_o))
                st_grass = float(rs.get("elo_state_grass", st_o))
                age_arg = float(p_age) if has_dob else None
                elo_o = adp.project_elo_lag_as_of(st_o, 0.0, tour=tour, age_now=age_arg, mu_bar_elo=mb_o, alpha_lag=ELO_ELOLAG_ALPHA, mode=ELO_DECAY_MODE)
                elo_hard = adp.project_elo_lag_as_of(st_hard, 0.0, tour=tour, age_now=age_arg, mu_bar_elo=mb_hard, alpha_lag=ELO_ELOLAG_ALPHA, mode=ELO_DECAY_MODE)
                elo_clay = adp.project_elo_lag_as_of(st_clay, 0.0, tour=tour, age_now=age_arg, mu_bar_elo=mb_clay, alpha_lag=ELO_ELOLAG_ALPHA, mode=ELO_DECAY_MODE)
                elo_grass = adp.project_elo_lag_as_of(st_grass, 0.0, tour=tour, age_now=age_arg, mu_bar_elo=mb_grass, alpha_lag=ELO_ELOLAG_ALPHA, mode=ELO_DECAY_MODE)
            else:
                st_o = st_hard = st_clay = st_grass = None
                elo_o = rs.get("elo_overall")
                elo_hard = rs.get("elo_hard", elo_o)
                elo_clay = rs.get("elo_clay", elo_o)
                elo_grass = rs.get("elo_grass", elo_o)

            rec_out: dict[str, Any] = {
                "player_id": uid,
                "player_name": uid2name.get(uid, uid),
                "tour": tour,
                "player_hand": hand_map.get(uid),
                "player_age": p_age,
                "ridge_bt_overall": round(float(ov[idx]), 4),
                "ridge_bt_hard": round(float(sv[0, idx]), 4),
                "ridge_bt_clay": round(float(sv[1, idx]), 4),
                "ridge_bt_grass": round(float(sv[2, idx]), 4),
                "ridge_bt_fast_delta": round(float(fd[idx]), 4),
                "ridge_bt_var": round(float(ov_v[idx]), 5),
                "ridge_bt_surf_var_hard": round(float(sv_v[0, idx]), 5),
                "ridge_bt_surf_var_clay": round(float(sv_v[1, idx]), 5),
                "ridge_bt_surf_var_grass": round(float(sv_v[2, idx]), 5),
                "eff_matches": round(float(em[idx]), 2),
                "base_spw": base_spw,
                # Strictly causal Online Adaptive Kalman ratings (incl. ATP & WTA ITF coverage)
                "kal_mu": float(ks.get("kal_mu", 0.0)),
                "kal_var": float(ks.get("kal_var", KALMAN_P0)),
                "kal_surf_hard": float(ks.get("kal_surf_hard", 0.0)),
                "kal_surf_clay": float(ks.get("kal_surf_clay", 0.0)),
                "kal_surf_grass": float(ks.get("kal_surf_grass", 0.0)),
                # Exp A / AO27 strictly causal fatigue/layoff/retirement state (never fabricated to 21.0)
                "days_since_last": dsl_val,
                "matches_7d": int(fs.get("matches_7d", 0)),
                "prev_retired": int(fs.get("prev_retired", 0)),
                "prev_match_3set": int(fs.get("prev_match_3set", 0)),
                # Rich R1_L2_Offset_Lean player state
                "elo_overall": elo_o,
                "elo_hard": elo_hard,
                "elo_clay": elo_clay,
                "elo_grass": elo_grass,
                "set_elo": rs.get("set_elo"),
                "game_elo": rs.get("game_elo"),
                "n_prior": rs.get("n_prior"),
                "last_match_date": last_dt_resolved,
                "recent_load_tau21": round(float(rs.get("recent_load_tau21", 0.0)), 3),
                "serve_form": rs.get("serve_form"),
                "return_form": rs.get("return_form"),
                "rank_points": rs.get("rank_points"),
                "min_3d_asof": rs.get("min_3d_asof", 0.0),
                "min_14d_asof": rs.get("min_14d_asof", 0.0),
                "surf30_hard": int(rs.get("surf30_hard", 0)),
                "surf30_clay": int(rs.get("surf30_clay", 0)),
                "surf30_grass": int(rs.get("surf30_grass", 0)),
                # Ridge Serve/Return posterior
                "rsr_beta_hard": round(float(sr_beta[0]), 4) if sr_beta is not None else None,
                "rsr_beta_clay": round(float(sr_beta[1]), 4) if sr_beta is not None else None,
                "rsr_beta_grass": round(float(sr_beta[2]), 4) if sr_beta is not None else None,
                "rsr_a": round(float(sr_snap["a"][si]), 4) if si is not None else 0.0,
                "rsr_av": round(float(sr_snap["a_var"][si]), 5) if si is not None else 0.04,
                "rsr_b": round(float(sr_snap["b"][si]), 4) if si is not None else 0.0,
                "rsr_bv": round(float(sr_snap["b_var"][si]), 5) if si is not None else 0.04,
                "rsr_as_hard": round(float(sr_snap["a_s"][0, si]), 4) if si is not None else 0.0,
                "rsr_as_clay": round(float(sr_snap["a_s"][1, si]), 4) if si is not None else 0.0,
                "rsr_as_grass": round(float(sr_snap["a_s"][2, si]), 4) if si is not None else 0.0,
                "rsr_asv_hard": round(float(sr_snap["a_s_var"][0, si]), 5) if si is not None else 0.02,
                "rsr_asv_clay": round(float(sr_snap["a_s_var"][1, si]), 5) if si is not None else 0.02,
                "rsr_asv_grass": round(float(sr_snap["a_s_var"][2, si]), 5) if si is not None else 0.02,
                "rsr_bs_hard": round(float(sr_snap["b_s"][0, si]), 4) if si is not None else 0.0,
                "rsr_bs_clay": round(float(sr_snap["b_s"][1, si]), 4) if si is not None else 0.0,
                "rsr_bs_grass": round(float(sr_snap["b_s"][2, si]), 4) if si is not None else 0.0,
                "rsr_bsv_hard": round(float(sr_snap["b_s_var"][0, si]), 5) if si is not None else 0.02,
                "rsr_bsv_clay": round(float(sr_snap["b_s_var"][1, si]), 5) if si is not None else 0.02,
                "rsr_bsv_grass": round(float(sr_snap["b_s_var"][2, si]), 5) if si is not None else 0.02,
                "model_version": "v7.2_r1_lean",
                "ratings_as_of": as_of_dt,
                "data_freshness": data_freshness_json,
                "updated_at": updated_at,
                # Exact zero-drift M6_EloLag state & age-curve lag baselines (for future-date projection)
                "elo_state_overall": st_o,
                "elo_state_hard": st_hard,
                "elo_state_clay": st_clay,
                "elo_state_grass": st_grass,
                "mu_bar_elo": mb_o,
                "mu_bar_hard": mb_hard,
                "mu_bar_clay": mb_clay,
                "mu_bar_grass": mb_grass,
            }
            bls = bl_states.get(uid) or blm.default_player_base_layer_state(tour)
            for bl_col in blm.BL_PLAYER_STATE_COLS:
                rec_out[bl_col] = float(bls[bl_col])
            rfs = rf_states.get(uid)
            if rfs is None:
                rfs = _default_rf_state()
            for rf_col in RF_PLAYER_STATE_COLS:
                rec_out[rf_col] = float(rfs[rf_col])
            for ch5_col in CHALL_V5_PLAYER_STATE_COLS:
                rec_out[ch5_col] = float(rfs[ch5_col])
            rows.append(rec_out)
        del sub, prep, prep_pts, snap, sr_snap, kal_states, rec
        gc.collect()

    df_out = pd.DataFrame(rows).sort_values(["tour", "ridge_bt_overall"], ascending=[True, False]).reset_index(drop=True)
    return df_out


def build_tourney_cpi_table(prior_matches: float = 40.0) -> pd.DataFrame:
    """Build empirical tournament court-speed (SPW CPI + B4 composite CPI/env) table from 2015+ matches."""
    cpi_use = {
        "tourney_name", "surface", "score", "best_of",
        "w_svpt", "w_ace", "w_1stWon", "w_2ndWon",
        "l_svpt", "l_ace", "l_1stWon", "l_2ndWon",
    }

    def _extract_cpi_frame(d: pd.DataFrame, tour: str) -> pd.DataFrame:
        if d.empty or "w_svpt" not in d.columns:
            return pd.DataFrame()
        for col in ("w_svpt", "w_ace", "w_1stWon", "w_2ndWon", "l_svpt", "l_ace", "l_1stWon", "l_2ndWon"):
            d[col] = pd.to_numeric(d.get(col), errors="coerce") if col in d.columns else np.nan
        tot_pt = d["w_svpt"] + d["l_svpt"]
        tot_w = d["w_1stWon"] + d["w_2ndWon"] + d["l_1stWon"] + d["l_2ndWon"]
        tot_ace = d["w_ace"].fillna(0.0) + d["l_ace"].fillna(0.0)
        d["m_spw"] = np.where(tot_pt >= 40, tot_w / tot_pt, np.nan)
        d["svpt_tot"] = np.where(tot_pt >= 30, tot_pt, 0.0)
        d["won_tot"] = np.where(tot_pt >= 30, tot_w, 0.0)
        d["ace_tot"] = np.where(tot_pt >= 30, tot_ace, 0.0)
        n_sets = np.zeros(len(d), dtype=np.float64)
        n_tbs = np.zeros(len(d), dtype=np.float64)
        if "score" in d.columns:
            bos = pd.to_numeric(d.get("best_of"), errors="coerce").fillna(3).to_numpy(dtype=np.int32)
            for idx_s, (sc, bo) in enumerate(zip(d["score"].values, bos)):
                ns, _, _, ntb, _, iret, iwo = blm.parse_score_full(sc, int(bo))
                if not iwo and not iret and ns > 0:
                    n_sets[idx_s] = float(ns)
                    n_tbs[idx_s] = float(ntb)
        d["sets_tot"] = n_sets
        d["tbs_tot"] = n_tbs
        d["tour"] = tour
        clean = d[["tour", "tourney_name", "surface", "m_spw", "svpt_tot", "won_tot", "ace_tot", "sets_tot", "tbs_tot"]].dropna(
            subset=["tourney_name", "surface", "m_spw"]
        )
        if clean.empty:
            return pd.DataFrame()
        clean["surface_l"] = clean["surface"].astype(str).str.lower()
        return clean.groupby(["tour", "tourney_name", "surface_l"], as_index=False).agg(
            n_matches=("m_spw", "count"),
            sum_spw=("m_spw", "sum"),
            svpt_tot=("svpt_tot", "sum"),
            won_tot=("won_tot", "sum"),
            ace_tot=("ace_tot", "sum"),
            sets_tot=("sets_tot", "sum"),
            tbs_tot=("tbs_tot", "sum"),
        )

    parts = []
    raw_dir = DD / "raw" / "github"
    if raw_dir.exists():
        for tour in ("atp", "wta"):
            t_dir = raw_dir / tour
            search_dir = t_dir if t_dir.exists() else raw_dir
            for fp in sorted(search_dir.glob(f"{tour}_matches_20*.csv")):
                stem_yr = fp.stem.rsplit("_", 1)[-1]
                if not (stem_yr.isdigit() and 2015 <= int(stem_yr) < bridge.FIRST_TML_SEASON):
                    continue
                try:
                    d = pd.read_csv(fp, usecols=lambda c: c in cpi_use, low_memory=False)
                except Exception:
                    continue
                ext = _extract_cpi_frame(d, tour)
                if not ext.empty:
                    parts.append(ext)

    tml_dir = DD / "raw" / "tml"
    if tml_dir.exists():
        for tour, pat in (("atp", "tml_atp_20*.csv"), ("wta", "tml_wta_20*.csv")):
            for fp in sorted(tml_dir.glob(pat)):
                try:
                    d = pd.read_csv(fp, usecols=lambda c: c in cpi_use, low_memory=False)
                except Exception:
                    continue
                ext = _extract_cpi_frame(d, tour)
                if not ext.empty:
                    parts.append(ext)

    if not parts:
        return pd.DataFrame(
            columns=["tour", "tourney_name", "surface", "n_matches", "cpi_spw_eb", "cpi_spw_delta", "bl_tourney_cpi", "altitude_m", "is_indoor"]
        )
    df = pd.concat(parts, ignore_index=True)
    del parts
    sf_tot = df.groupby(["tour", "surface_l"], as_index=False)[["svpt_tot", "won_tot", "ace_tot", "sets_tot", "tbs_tot"]].sum()
    sf_tot["sf_ace"] = np.where(sf_tot["svpt_tot"] > 100, sf_tot["ace_tot"] / sf_tot["svpt_tot"], 0.065)
    sf_tot["sf_spw"] = np.where(sf_tot["svpt_tot"] > 100, sf_tot["won_tot"] / sf_tot["svpt_tot"], 0.61)
    sf_tot["sf_tb"] = np.where(sf_tot["sets_tot"] > 20, sf_tot["tbs_tot"] / sf_tot["sets_tot"], 0.16)

    agg = df.groupby(["tour", "tourney_name", "surface_l"], as_index=False).agg(
        n_matches=("n_matches", "sum"),
        sum_spw=("sum_spw", "sum"),
        svpt_tot=("svpt_tot", "sum"),
        won_tot=("won_tot", "sum"),
        ace_tot=("ace_tot", "sum"),
        sets_tot=("sets_tot", "sum"),
        tbs_tot=("tbs_tot", "sum"),
    )
    agg = agg.merge(sf_tot[["tour", "surface_l", "sf_ace", "sf_spw", "sf_tb"]], on=["tour", "surface_l"], how="left")
    agg["base_spw"] = [
        BASE_SPW_BY_TOUR_SURFACE.get((t, s), BASE_SPW_BY_TOUR.get(t, 0.600))
        for t, s in zip(agg["tour"], agg["surface_l"])
    ]
    agg["cpi_spw_eb"] = ((agg["sum_spw"] + prior_matches * agg["base_spw"]) / (agg["n_matches"] + prior_matches)).round(4)
    agg["cpi_spw_delta"] = (agg["cpi_spw_eb"] - agg["base_spw"]).round(4)

    pseudo_pts = 3500.0
    pseudo_sets = 80.0
    ace_idx = (agg["ace_tot"] + pseudo_pts * agg["sf_ace"]) / (agg["svpt_tot"] + pseudo_pts)
    spw_idx = (agg["won_tot"] + pseudo_pts * agg["sf_spw"]) / (agg["svpt_tot"] + pseudo_pts)
    tb_idx = (agg["tbs_tot"] + pseudo_sets * agg["sf_tb"]) / (agg["sets_tot"] + pseudo_sets)
    agg["bl_tourney_cpi"] = (
        (ace_idx - agg["sf_ace"]) * 18.0
        + (spw_idx - agg["sf_spw"]) * 10.0
        + (tb_idx - agg["sf_tb"]) * 4.0
    ).round(4)
    envs = [blm.lookup_venue_env(t, tn, s) for t, tn, s in zip(agg["tour"], agg["tourney_name"], agg["surface_l"])]
    agg["altitude_m"] = [round(e[0], 1) for e in envs]
    agg["is_indoor"] = [int(e[1] >= 0.5) for e in envs]

    return agg[
        ["tour", "tourney_name", "surface_l", "n_matches", "cpi_spw_eb", "cpi_spw_delta", "bl_tourney_cpi", "altitude_m", "is_indoor"]
    ].rename(columns={"surface_l": "surface"}).sort_values(["tour", "n_matches"], ascending=[True, False]).reset_index(drop=True)


def _load_atp_futures_matches(min_year: int = 2019, max_year: int = 2025) -> pd.DataFrame:
    """Load frozen historical Sackmann ATP ITF Futures CSVs (`atp_matches_futures_*.csv`, <= 2025).

    Guarded by directory existence so offline CI runs without raw archives never fail.
    Tagged with `level_file='futures'` so `ridge_tennis_ratings.prepare_ridge_archive`
    applies the lower ITF tier weight (0.30) and prior (-0.90).
    """
    cols = [
        "tourney_date", "tourney_level", "surface", "score", "best_of", "round",
        "winner_id", "loser_id", "winner_name", "loser_name",
        "w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon",
    ]
    col_set = set(cols)
    stat_cols = ("w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon")
    fut_dir = DD / "raw" / "github" / "atp"
    if not fut_dir.exists():
        return pd.DataFrame(columns=cols + ["tour", "level_file"])
    frames = []
    for fp in sorted(fut_dir.glob("atp_matches_futures_[0-9]*.csv")):
        stem_yr = fp.stem.rsplit("_", 1)[-1]
        if not (stem_yr.isdigit() and min_year <= int(stem_yr) <= max_year):
            continue
        try:
            d = pd.read_csv(fp, usecols=lambda c: c in col_set, low_memory=False)
        except Exception:
            continue
        if d.empty:
            continue
        for c in cols:
            if c not in d.columns:
                d[c] = np.nan
        for sc in stat_cols:
            d[sc] = pd.to_numeric(d[sc], errors="coerce").astype(np.float32)
        d["tour"] = "atp"
        d["level_file"] = "futures"
        frames.append(d[cols + ["tour", "level_file"]])
    if not frames:
        return pd.DataFrame(columns=cols + ["tour", "level_file"])
    return pd.concat(frames, ignore_index=True)


def _load_wta_itf_matches(min_year: int = 2019, max_year: int = 2025) -> pd.DataFrame:
    """Load frozen historical Sackmann WTA Quali/125/ITF CSVs (`wta_matches_qual_itf_*.csv`, <= 2025).

    Guarded by directory existence so offline CI runs without raw archives never fail.
    Tags WTA 125 ('C') and Tour Qualifiers ('I','G','P','PM','W') as `level_file='lower'`
    and all WTA ITF Futures levels ('10'..'100') as `level_file='futures'`.
    """
    cols = [
        "tourney_date", "tourney_level", "surface", "score", "best_of", "round",
        "winner_id", "loser_id", "winner_name", "loser_name",
        "w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon",
    ]
    col_set = set(cols)
    stat_cols = ("w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon")
    wta_dir = DD / "raw" / "github" / "wta"
    if not wta_dir.exists():
        return pd.DataFrame(columns=cols + ["tour", "level_file"])
    frames = []
    for fp in sorted(wta_dir.glob("wta_matches_qual_itf_[0-9]*.csv")):
        stem_yr = fp.stem.rsplit("_", 1)[-1]
        if not (stem_yr.isdigit() and min_year <= int(stem_yr) <= max_year):
            continue
        try:
            d = pd.read_csv(fp, usecols=lambda c: c in col_set, low_memory=False)
        except Exception:
            continue
        if d.empty:
            continue
        for c in cols:
            if c not in d.columns:
                d[c] = np.nan
        for sc in stat_cols:
            d[sc] = pd.to_numeric(d[sc], errors="coerce").astype(np.float32)
        lv = d["tourney_level"].fillna("").astype(str).str.strip().str.upper()
        d["tour"] = "wta"
        d["level_file"] = np.where(lv.isin(WTA_CHALL_QUALI_LEVELS), "lower", "futures")
        frames.append(d[cols + ["tour", "level_file"]])
    if not frames:
        return pd.DataFrame(columns=cols + ["tour", "level_file"])
    return pd.concat(frames, ignore_index=True)


def _normalize_wta_itf_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """Re-tag WTA ITF rows loaded as `level_file='lower'` to `level_file='futures'`."""
    if df.empty or "tour" not in df.columns or "level_file" not in df.columns or "tourney_level" not in df.columns:
        return df
    out = df.copy()
    lv = out["tourney_level"].fillna("").astype(str).str.strip().str.upper()
    is_wta_itf = (out["tour"].astype(str).str.lower() == "wta") & (out["level_file"].astype(str).str.lower() == "lower") & (~lv.isin(WTA_CHALL_QUALI_LEVELS))
    if bool(is_wta_itf.any()):
        out.loc[is_wta_itf, "level_file"] = "futures"
    return out


def _is_valid_tour_surface_baselines(sf_bases: Any) -> bool:
    if not isinstance(sf_bases, dict):
        return False
    for tour in ("atp", "wta"):
        tmap = sf_bases.get(tour)
        if not isinstance(tmap, dict):
            return False
        for surf in ("hard", "clay", "grass"):
            smap = tmap.get(surf)
            if not isinstance(smap, dict):
                return False
            for k in ("s1_in", "s1_won", "s2_won", "spw"):
                v = smap.get(k)
                if v is None or not math.isfinite(float(v)):
                    return False
    return True


def ensure_base_layer_model_json(
    out_path: Path | None = None,
    sf_bases: dict[str, dict[str, dict[str, float]]] | None = None,
    *,
    allow_remote: bool = True,
) -> dict[str, Any]:
    """Ensure `v7_base_layer_model.json` is materialized, schema-verified, and synced with live baselines.

    On local dev runs with training parquets, fits if absent; on fresh GHA runners without
    local tune_scratch parquets, fetches the canonical frozen weights from R2, refreshes
    `tour_surface_baselines` from the just-computed live state machine, validates all 64
    features and finite head weights, and writes `out_path` ready for R2 upload.
    """
    target = out_path or blm.BASE_LAYER_MODEL_PATH
    model_json: dict[str, Any] | None = None

    if target.exists():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and len(loaded.get("feature_names") or []) == len(blm.EXT_FEATURE_NAMES):
                model_json = loaded
        except Exception:
            model_json = None

    if model_json is None and allow_remote:
        model_json = blm.load_base_layer_model(model_path=target, allow_remote=True)

    if model_json is None:
        wf_p = SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet"
        bl_p = SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet"
        if wf_p.exists() and bl_p.exists():
            model_json = blm.fit_and_verify_base_layer_model(
                wf_path=wf_p,
                feat_path=bl_p,
                tour_surface_baselines=sf_bases,
                verify_oos=True,
            )

    if not isinstance(model_json, dict):
        raise SystemExit(
            f"v7_base_layer_model.json could not be loaded or built at {target} "
            "(remote R2 copy unavailable and local training parquets absent)"
        )

    out_obj = json.loads(json.dumps(model_json))
    if _is_valid_tour_surface_baselines(sf_bases):
        out_obj["tour_surface_baselines"] = sf_bases
    out_obj["updated_at"] = datetime.now(timezone.utc).isoformat()

    # Strict schema and finiteness verification before writing
    n_ext = len(blm.EXT_FEATURE_NAMES)
    if list(out_obj.get("feature_names") or []) != list(blm.EXT_FEATURE_NAMES):
        raise SystemExit(f"v7_base_layer_model.json feature_names mismatch (expected {n_ext} features)")
    sd_ext = np.asarray(out_obj.get("sd_ext") or [], dtype=np.float64)
    if len(sd_ext) != n_ext or not np.all(np.isfinite(sd_ext)):
        raise SystemExit("v7_base_layer_model.json invalid or non-finite sd_ext")
    for head_key in ("joint_head", "scaled_offset_head", "pure_offset_head"):
        head = out_obj.get(head_key) or {}
        w_ext = np.asarray(head.get("w_ext") or [], dtype=np.float64)
        if len(w_ext) != n_ext or not np.all(np.isfinite(w_ext)):
            raise SystemExit(f"v7_base_layer_model.json invalid or non-finite {head_key}.w_ext")
    w_base = np.asarray((out_obj.get("joint_head") or {}).get("w_base") or [], dtype=np.float64)
    if len(w_base) != 2 + len(blm.AUX_LEAN) or not np.all(np.isfinite(w_base)):
        raise SystemExit("v7_base_layer_model.json invalid or non-finite joint_head.w_base")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    return out_obj


def ensure_deriv_dispersion_model_json(
    out_path: Path | None = None,
    *,
    allow_remote: bool = True,
) -> dict[str, Any]:
    """Ensure `v7_deriv_dispersion_model.json` is materialized and schema-verified.

    On local dev runs with training parquets, fits if absent; on fresh GHA runners without
    local tune_scratch parquets, fetches the canonical frozen weights from R2, validates
    all 3 tour/format dispersion groups and 16 B1/B2/B3 dispersion weights, refreshes
    `updated_at`, and writes `out_path` ready for R2 upload.
    """
    target = Path(out_path) if out_path is not None else ddm.DERIV_DISP_MODEL_PATH
    model_json: dict[str, Any] | None = None

    if target.exists():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            ddm.validate_deriv_dispersion_model_json(loaded)
            model_json = loaded
        except Exception:
            model_json = None

    if model_json is None and allow_remote:
        model_json = ddm.load_deriv_dispersion_model(model_path=target, allow_remote=True)

    if model_json is None:
        wf_p = SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet"
        elo_p = SCRATCH_DIR / "elo_raw_ratings_full.parquet"
        bl_p = SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet"
        dv_p = SCRATCH_DIR / "base_layer_deriv_features_2019_2026.parquet"
        if wf_p.exists() and elo_p.exists() and bl_p.exists() and dv_p.exists():
            model_json = ddm.fit_deriv_dispersion_model(
                wf_path=wf_p,
                elo_path=elo_p,
                bl_feat_path=bl_p,
                deriv_feat_path=dv_p,
                verify_oos=True,
            )

    if not isinstance(model_json, dict):
        raise SystemExit(
            f"v7_deriv_dispersion_model.json could not be loaded or built at {target} "
            "(remote R2 copy unavailable and local training parquets absent)"
        )

    out_obj = json.loads(json.dumps(model_json))
    if "surface_groups" not in out_obj:
        out_obj["surface_groups"] = {k: dict(v) for k, v in ddm.DEFAULT_SURFACE_GROUPS.items()}
    ma_g = out_obj.get("market_anchored_groups")
    if not isinstance(ma_g, dict):
        out_obj["market_anchored_groups"] = {k: dict(v) for k, v in ddm.DEFAULT_MARKET_ANCHORED_GROUPS.items()}
    else:
        for k, v in ddm.DEFAULT_MARKET_ANCHORED_GROUPS.items():
            if k not in ma_g:
                ma_g[k] = dict(v)
    if "tier_groups" not in out_obj:
        out_obj["tier_groups"] = {k: dict(v) for k, v in ddm.DEFAULT_TIER_GROUPS.items()}
    if "base_spw_challenger" not in out_obj:
        out_obj["base_spw_challenger"] = {
            f"{t}_{s}": float(v) for (t, s), v in ddm.BASE_SPW_BY_TOUR_SURFACE_CHALLENGER.items()
        }
    if "indoor_hard_venue_spw" not in out_obj:
        out_obj["indoor_hard_venue_spw"] = dict(ddm.DEFAULT_INDOOR_HARD_VENUE_SPW)
    if "clay_venue_spw" not in out_obj:
        out_obj["clay_venue_spw"] = {t: dict(m) for t, m in ddm.DEFAULT_CLAY_VENUE_SPW.items()}
    if "clay_weather_spw_weights" not in out_obj:
        out_obj["clay_weather_spw_weights"] = {t: dict(m) for t, m in ddm.DEFAULT_CLAY_WEATHER_SPW_WEIGHTS.items()}
    out_obj["updated_at"] = datetime.now(timezone.utc).isoformat()
    try:
        ddm.validate_deriv_dispersion_model_json(out_obj)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    ddm.write_deriv_dispersion_model_json(out_obj, out_path=target)
    return out_obj


def main() -> None:
    t0 = time.time()
    print("=== Building Dropshotverse v7.2 R1_L2_Offset_Lean Ratings (ATP + WTA) ===", flush=True)
    # Run base-layer & ATP+WTA round-flushed state machines FIRST while RAM is clean (frees
    # ~350MB archive per tour before bridged_raw is loaded, keeping PeakRSS ~500-650MB).
    bl_pre = blm.compute_live_base_layer_states(raw_matches=None, as_of_by_tour=None, dd_root=DD)
    gc.collect()
    rf_pre = _compute_tour_round_flushed_states(tour="atp", as_of_days=None, min_year=2018, dd_root=DD)
    gc.collect()
    rf_pre.update(_compute_tour_round_flushed_states(tour="wta", as_of_days=None, min_year=2018, dd_root=DD))
    gc.collect()

    # When elo_state_snapshot.parquet already exists (standard daily pipeline after regen_elo_raw_with_bridge.py),
    # v7_ratings only needs matches from 2018+ (Kalman min_year=2018, Ridge 5yr window, Fatigue 600d, active 545d),
    # cutting archive rows ~4x and peak RSS ~5-8x with exact numerical parity.
    snap_p = SCRATCH_DIR / "elo_state_snapshot.parquet"
    load_min_year: int | None = 2018 if snap_p.exists() else None
    try:
        bridged_raw = bridge.load_matches_with_bridge(hm, min_year=load_min_year)
    except Exception as exc:
        print(f"  WARN: tennismylife bridge fetch unavailable ({exc}); using local cached archive", flush=True)
        bridged_raw = hm.load_matches(min_year=load_min_year)
    bridged_raw = _normalize_wta_itf_tiers(bridged_raw)
    has_wta_fut = bool(
        "tour" in bridged_raw.columns
        and "level_file" in bridged_raw.columns
        and ((bridged_raw["tour"].astype(str).str.lower() == "wta") & (bridged_raw["level_file"].astype(str).str.lower() == "futures")).any()
    )
    extra_parts: list[pd.DataFrame] = [bridged_raw]
    if not has_wta_fut:
        wta_itf = _load_wta_itf_matches(min_year=2019)
        if not wta_itf.empty:
            print(f"  Appended {len(wta_itf):,} WTA Quali/125/ITF rows (2019+) for lower-tier coverage", flush=True)
            extra_parts.append(wta_itf)
    atp_fut = _load_atp_futures_matches(min_year=2019)
    if not atp_fut.empty:
        print(f"  Appended {len(atp_fut):,} ATP ITF Futures rows (2019+) for lower-tier coverage", flush=True)
        extra_parts.append(atp_fut)
    if len(extra_parts) > 1:
        bridged_raw = pd.concat(extra_parts, ignore_index=True)
    del extra_parts
    gc.collect()

    freshness = bridge.compute_feed_freshness(bridged_raw)
    print(f"  [FRESHNESS] max_dates={freshness['max_dates']} rows_2026+={freshness['rows_2026_plus']}", flush=True)
    for tier_key in ("atp_tour", "atp_lower", "wta_tour", "wta_lower"):
        md = freshness["max_dates"].get(tier_key)
        if md is None or md <= "2026-06-05":
            print(f"  WARN: feed {tier_key} appears stale (max_date={md}); check live TML / WTA API feeds", flush=True)

    # Compute causal fatigue states (needs raw RETs/WOs) BEFORE filtering and freeing bridged_raw
    as_of_raw: dict[str, pd.Timestamp] = {}
    for tour in ("atp", "wta"):
        m_dt = pd.to_datetime(
            bridged_raw.loc[bridged_raw["tour"].astype(str).str.lower() == tour, "tourney_date"].astype(str).str.slice(0, 8),
            format="%Y%m%d",
            errors="coerce",
        ).max()
        if pd.notna(m_dt):
            as_of_raw[tour] = pd.Timestamp(m_dt)
    fatigue_states = _compute_causal_fatigue_states(bridged_raw, as_of_raw)

    bridged_df = _prepare_v7_matches(bridged_raw)
    del bridged_raw
    gc.collect()

    v7_df = build_v7_ratings_table(
        bridged_df,
        raw_matches=None,
        fatigue_states_precomputed=fatigue_states,
        freshness_precomputed=freshness,
        bl_states_precomputed=bl_pre,
        rf_states_precomputed=rf_pre,
    )
    del bridged_df, fatigue_states, bl_pre, rf_pre
    gc.collect()

    for tour in ("atp", "wta"):
        sub = v7_df[v7_df["tour"] == tour]
        if len(sub) < 150:
            raise SystemExit(f"v7_ratings anchor FAIL: {tour} only has {len(sub)} rows")
        elo_cov = sub["elo_overall"].notna().mean()
        kal_nan = int(sub["kal_mu"].isna().sum() + sub["kal_var"].isna().sum())
        fat_nan = int(sub["days_since_last"].isna().sum() + sub["matches_7d"].isna().sum() + sub["prev_retired"].isna().sum())
        if kal_nan > 0 or fat_nan > 0:
            raise SystemExit(f"v7_ratings NaN FAIL: {tour} kal_nan={kal_nan}, fat_nan={fat_nan}")
        bl_bad = int(sum((~np.isfinite(sub[c].to_numpy(dtype=float))).sum() for c in blm.BL_PLAYER_STATE_COLS))
        bl_cov = float((sub["bl_has_state"] >= 0.5).mean())
        if bl_bad > 0:
            raise SystemExit(f"v7_ratings base-layer NaN/Inf FAIL: {tour} bl_bad={bl_bad}")
        rf_bad = int(sum((~np.isfinite(sub[c].to_numpy(dtype=float))).sum() for c in RF_PLAYER_STATE_COLS))
        if rf_bad > 0:
            raise SystemExit(f"v7_ratings D-71 RF NaN/Inf FAIL: {tour} rf_bad={rf_bad}")
        if bl_cov < 0.85:
            raise SystemExit(f"v7_ratings base-layer coverage FAIL: {tour} bl_cov={100*bl_cov:.1f}% < 85%")
        asof_s = pd.to_datetime(sub["ratings_as_of"], errors="coerce")
        lmd_s = pd.to_datetime(sub["last_match_date"], errors="coerce")
        real_dsl = (asof_s - lmd_s).dt.days
        stale_fab = int(((sub["days_since_last"] < 30.0) & (real_dsl > 45)).sum())
        if stale_fab > 0:
            raise SystemExit(f"v7_ratings days_since_last fabrication FAIL: {tour} stale_fab={stale_fab}")
        with_dob = sub[sub["player_age"].notna()]
        mb_bad = int((~np.isfinite(with_dob["mu_bar_elo"].to_numpy(dtype=float))).sum()) if not with_dob.empty else 0
        if mb_bad > 0:
            raise SystemExit(f"v7_ratings mu_bar_elo NaN/Inf FAIL: {tour} mb_bad={mb_bad}")
        with_elo = sub[sub["elo_overall"].notna()]
        st_bad = int((~np.isfinite(with_elo["elo_state_overall"].to_numpy(dtype=float))).sum()) if not with_elo.empty else 0
        if st_bad > 0:
            raise SystemExit(f"v7_ratings elo_state_overall NaN/Inf FAIL: {tour} st_bad={st_bad}")
        max_dt0_err = max(
            (
                abs(
                    project_v7_elo_rating(
                        float(r.elo_overall),
                        0.0,
                        tour=tour,
                        age_last=(float(r.player_age) if pd.notna(r.player_age) else None),
                        age_now=(float(r.player_age) if pd.notna(r.player_age) else None),
                        elo_state=float(r.elo_state_overall),
                        mu_bar_elo=(float(r.mu_bar_elo) if pd.notna(r.mu_bar_elo) else None),
                    )
                    - float(r.elo_overall)
                )
                for r in with_elo.itertuples(index=False)
            ),
            default=0.0,
        )
        if max_dt0_err >= 1e-6:
            raise SystemExit(f"v7_ratings M6_EloLag dt=0 identity FAIL: {tour} max_err={max_dt0_err:.3e}")
        print(f"  [{tour.upper()}] {len(sub):,} active players (as of {sub['ratings_as_of'].iloc[0]}, Elo cov={100*elo_cov:.1f}%, BL cov={100*bl_cov:.1f}%, bl_bad=0, mu_bar_bad=0, dt0_err={max_dt0_err:.2e}, kal_nan=0, fat_nan=0, stale_fab=0). Top 5:")
        print(sub[["player_name", "ridge_bt_overall", "kal_mu", "elo_overall", "bl_kal_s", "bl_kal_r", "bl_kal_g", "bl_rank_mom_180d", "bl_height_cm"]].head(5).to_string(index=False))

    _common.write_snappy_parquet(v7_df, OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(v7_df):,} rows, {len(v7_df.columns)} cols) in {time.time() - t0:.1f}s")
    cpi_df = build_tourney_cpi_table()
    if not cpi_df.empty:
        _common.write_snappy_parquet(cpi_df, CPI_OUT_PATH, index=False)
        print(f"Wrote {CPI_OUT_PATH} ({len(cpi_df):,} tour-tournaments)")
    bl_model = ensure_base_layer_model_json(
        out_path=blm.BASE_LAYER_MODEL_PATH,
        sf_bases=_LAST_BL_SF_BASES,
        allow_remote=True,
    )
    print(
        f"Wrote {blm.BASE_LAYER_MODEL_PATH} ({blm.BASE_LAYER_MODEL_PATH.stat().st_size:,} bytes, "
        f"{len(bl_model['feature_names'])} features)"
    )
    dd_model = ensure_deriv_dispersion_model_json(
        out_path=ddm.DERIV_DISP_MODEL_PATH,
        allow_remote=True,
    )
    print(
        f"Wrote {ddm.DERIV_DISP_MODEL_PATH} ({ddm.DERIV_DISP_MODEL_PATH.stat().st_size:,} bytes, "
        f"{len(dd_model['feature_names'])} features)"
    )


if __name__ == "__main__":
    main()
