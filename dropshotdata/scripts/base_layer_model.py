"""Production 64-Feature Causal Base-Layer Tennis Model (dropshotverse#91).

Promotes the OOS-validated B5 Combined Base-Layer Orthogonal Head
(`base_b5_combined_ridge_all64`: locked 2025-2026 OOS n=6,495, LL 0.590036 -> 0.588879,
-0.001157 LL, p=0.0145, 12/12 subgroups improved) into live Dropshotverse production.

Provides:
  1. Single-pass strictly causal all-tier (ATP+WTA Main/Chall/Quali/Futures/ITF)
     state machine producing per-player B1-B4 live state snapshots as of latest match date
     (keeping retirements & walkovers and fusing frozen Sackmann <=2025 + live TML/WTA 2026+).
  2. Exact 2x P1/P2 mirrored L2 logistic Ridge fitter (lam_ext=2000.0) with bit-for-bit
     locked 2025-2026 OOS parity verification and lightweight JSON export
     (`dropshotdata/blog/v7_base_layer_model.json` -> R2 `tennis/v7_base_layer_model.json`).
  3. Clean reusable live inference helper `predict_base_layer_logit_offset(...)` with
     exact antisymmetry (`offset(A, B) == -offset(B, A)`), zero NaNs, and graceful
     fallback to `0.0` if any player is unseen.
"""
from __future__ import annotations

import argparse
import gc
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

SCRIPTS_DIR = Path(__file__).resolve().parent
DD = SCRIPTS_DIR.parent
BLOG_DIR = DD / "blog"
SCRATCH_DIR = DD / "tune_scratch"

BASE_LAYER_MODEL_FILENAME = "v7_base_layer_model.json"
BASE_LAYER_MODEL_PATH = BLOG_DIR / BASE_LAYER_MODEL_FILENAME
BASE_LAYER_MODEL_R2_URL = "https://data.inthegame.blog/tennis/v7_base_layer_model.json"

AUX_LEAN: list[str] = [
    "ridge_bt_tot_diff",
    "log_rank_pts_diff",
    "min_3d_diff",
    "tmin_diff",
    "surf30_diff",
    "first_surf_diff",
]

B1_COLS: list[str] = [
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

B2_COLS: list[str] = [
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

B3_COLS: list[str] = [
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

B4_COLS: list[str] = [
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

ALL_RAW_DIFF_COLS: list[str] = B1_COLS + B2_COLS + B3_COLS + B4_COLS
WTA_INTERACTION_COLS: list[str] = [
    "wta_x_b3_break_prob_skill_diff",
    "wta_x_b3_alltier_game_kalman_diff",
]
EXT_FEATURE_NAMES: list[str] = ALL_RAW_DIFF_COLS + WTA_INTERACTION_COLS

BL_PLAYER_STATE_COLS: tuple[str, ...] = (
    "bl_has_state",
    "bl_days_since_last_comp",
    "bl_first_back_ret",
    "bl_days_since_self_ret",
    "bl_ret_decay_10d",
    "bl_ret_decay_21d",
    "bl_ret_decay_60d",
    "bl_mins_3d",
    "bl_mins_7d",
    "bl_sets_3d",
    "bl_sets_7d",
    "bl_games_3d",
    "bl_games_7d",
    "bl_prior_5set_tb",
    "bl_prior_heavy_min",
    "bl_prev_wk_deep",
    "bl_ewm_s1_in",
    "bl_ewm_s1_won",
    "bl_ewm_s2_won",
    "bl_ewm_ace_rate",
    "bl_ewm_df_rate",
    "bl_ewm_rpw",
    "bl_ewm_r1_won",
    "bl_ewm_r2_won",
    "bl_bp_saved_num",
    "bl_bp_saved_den",
    "bl_bp_conv_num",
    "bl_bp_conv_den",
    "bl_kal_s",
    "bl_kal_r",
    "bl_kal_s_hard",
    "bl_kal_s_clay",
    "bl_kal_s_grass",
    "bl_kal_r_hard",
    "bl_kal_r_clay",
    "bl_kal_r_grass",
    "bl_kal_s1",
    "bl_kal_r1",
    "bl_kal_s2",
    "bl_kal_r2",
    "bl_kal_g",
    "bl_rank_mom_90d",
    "bl_rank_mom_180d",
    "bl_career_best_lpts",
    "bl_off_career_peak",
    "bl_height_cm",
    "bl_indoor_perf",
    "bl_alt_perf",
)

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

# Curated static venue altitude (meters above sea level) for venues >= 350m.
VENUE_ALTITUDE_M: dict[str, float] = {
    "quito": 2850.0,
    "bogota": 2640.0,
    "copa colsanitas": 2640.0,
    "mexico city": 2240.0,
    "cdmx": 2240.0,
    "aguascalientes": 1888.0,
    "san luis potosi": 1860.0,
    "leon": 1815.0,
    "johannesburg": 1753.0,
    "guadalajara": 1566.0,
    "morelos": 1510.0,
    "cuernavaca": 1510.0,
    "medellin": 1495.0,
    "gstaad": 1050.0,
    "swiss open": 1050.0,
    "calgary": 1045.0,
    "almaty": 850.0,
    "kitzbuhel": 762.0,
    "kitzbuehel": 762.0,
    "sao paulo": 760.0,
    "madrid": 655.0,
    "santiago": 570.0,
    "pune": 560.0,
    "bengaluru": 920.0,
    "monterrey": 540.0,
    "munich": 519.0,
    "bmw open": 519.0,
    "chengdu": 500.0,
    "lausanne": 495.0,
    "tashkent": 455.0,
    "cordoba": 430.0,
    "geneva": 375.0,
    "zurich": 408.0,
    "astana": 347.0,
    "nur-sultan": 347.0,
}

INDOOR_SUBSTRINGS: tuple[str, ...] = (
    "paris masters",
    "rolex paris",
    "bercy",
    "rotterdam",
    "vienna",
    "basel",
    "montpellier",
    "marseille",
    "metz",
    "antwerp",
    "stockholm",
    "dallas",
    "sofia",
    "astana",
    "nur-sultan",
    "almaty",
    "moscow",
    "kremlin",
    "st. petersburg",
    "st petersburg",
    "tour finals",
    "atp finals",
    "wta finals",
    "nextgen finals",
    "next gen finals",
    "laver cup",
    "linz",
    "ostrava",
    "cluj-napoca",
    "cluj napoca",
    "transylvania",
    "luxembourg",
    "rouen",
    "courmayeur",
    "tallinn",
    "new york open",
    "angers",
    "limoges",
    "bjk cup finals",
    "billie jean king cup finals",
    "davis cup finals",
    "chicago 1",
    "pau",
    "bergamo",
    "quimper",
    "cherbourg",
    "lille",
    "orleans",
    "mouilleron",
    "brest",
    "roanne",
    "helsinki",
    "eckental",
    "ortisei",
    "kobe",
    "drummondville",
    "champaign",
    "knoxville",
    "charlottesville",
)

INDOOR_TOUR_SURF_EXACT: set[tuple[str, str, str]] = {
    ("wta", "stuttgart", "clay"),
    ("wta", "lyon", "hard"),
    ("atp", "new york", "hard"),
}

DEFAULT_TOUR_SURFACE_BASELINES: dict[str, dict[str, dict[str, float]]] = {
    "atp": {
        "hard": {"s1_in": 0.620, "s1_won": 0.730, "s2_won": 0.518, "ace": 0.088, "df": 0.041, "spw": 0.648},
        "clay": {"s1_in": 0.630, "s1_won": 0.695, "s2_won": 0.505, "ace": 0.055, "df": 0.039, "spw": 0.622},
        "grass": {"s1_in": 0.625, "s1_won": 0.758, "s2_won": 0.530, "ace": 0.112, "df": 0.041, "spw": 0.672},
    },
    "wta": {
        "hard": {"s1_in": 0.615, "s1_won": 0.658, "s2_won": 0.468, "ace": 0.046, "df": 0.053, "spw": 0.578},
        "clay": {"s1_in": 0.630, "s1_won": 0.625, "s2_won": 0.452, "ace": 0.028, "df": 0.048, "spw": 0.552},
        "grass": {"s1_in": 0.622, "s1_won": 0.688, "s2_won": 0.482, "ace": 0.056, "df": 0.052, "spw": 0.602},
    },
}

_ALT_ITEMS = sorted(VENUE_ALTITUDE_M.items(), key=lambda kv: -len(kv[0]))
_SET_RE = re.compile(r"^(\d+)-(\d+)(?:\((\d+)\))?$")

_MODEL_CACHE: dict[str, Any] | None = None
_MODEL_CHECKED = False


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


def _sig_vec(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def lookup_venue_env(tour: str, tourney_name: str, surface: str) -> tuple[float, float, float]:
    """Return (elevation_m, is_indoor, carry_index_excess)."""
    s = str(tourney_name or "").strip().lower()
    sf = str(surface or "").strip().lower()
    t = str(tour or "").strip().lower()

    elev = 0.0
    for k, v in _ALT_ITEMS:
        if k in s:
            elev = v
            break

    indoor = 0.0
    if any(k in s for k in INDOOR_SUBSTRINGS):
        indoor = 1.0
    elif (t, s, sf) in INDOOR_TOUR_SURF_EXACT:
        indoor = 1.0
    elif "indoor" in s or "carpet" in sf:
        indoor = 1.0

    p_ratio = (1.0 - 2.25577e-5 * max(0.0, elev)) ** 5.25588
    carry_ex = (1.0 / max(p_ratio, 0.5)) - 1.0
    return elev, indoor, carry_ex


def parse_score_full(score: Any, best_of: int) -> tuple[int, int, int, int, bool, bool, bool]:
    """Parse tennis score string.

    Returns:
      (n_sets, w_games, l_games, n_tiebreaks, is_deciding_or_marathon, is_ret, is_wo)
    """
    if not isinstance(score, str) or not score.strip():
        return 2, 12, 8, 0, False, False, False
    s_up = score.upper().strip()
    is_wo = ("W/O" in s_up) or ("DEF" in s_up) or ("UNP" in s_up) or ("WALKOVER" in s_up)
    is_ret = ("RET" in s_up) or ("ABD" in s_up)
    if is_wo:
        return 0, 0, 0, 0, False, False, True

    n_sets = 0
    w_games = 0
    l_games = 0
    n_tb = 0
    for tok in s_up.split():
        m = _SET_RE.match(tok)
        if not m:
            continue
        gw = int(m.group(1))
        gl = int(m.group(2))
        if max(gw, gl) >= 10 and abs(gw - gl) <= 4 and n_sets >= 2:
            w_games += 1 if gw > gl else 0
            l_games += 1 if gl > gw else 0
            n_tb += 1
        else:
            w_games += gw
            l_games += gl
            if m.group(3) is not None or (max(gw, gl) == 7 and min(gw, gl) == 6):
                n_tb += 1
        n_sets += 1

    if n_sets == 0:
        n_sets = 1 if is_ret else 2
        w_games = 6 if is_ret else 12
        l_games = 4 if is_ret else 8

    tot_games = w_games + l_games
    is_dec = (not is_ret) and (
        (best_of == 5 and (n_sets >= 5 or tot_games >= 42))
        or (best_of != 5 and (n_sets >= 3 or n_tb >= 2 or tot_games >= 28))
    )
    return n_sets, w_games, l_games, n_tb, is_dec, is_ret, False


def p_hold_exact(p: float) -> float:
    """Exact Barnett-Clarke probability server holds a service game given point-win prob p."""
    p = max(0.05, min(0.95, float(p)))
    q = 1.0 - p
    p4 = p * p * p * p
    deuce_win = (p * p) / max(p * p + q * q, 1e-12)
    return p4 * (1.0 + 4.0 * q + 10.0 * q * q) + 20.0 * (p * p * p) * (q * q * q) * deuce_win


def p_tiebreak_exact(p_a: float, p_b: float, target: int = 7) -> float:
    """Exact DP probability Player A wins a tiebreak (serving first, alternating 1-2-2-2...)."""
    pa = max(0.05, min(0.95, float(p_a)))
    pb = max(0.05, min(0.95, float(p_b)))
    dp = np.zeros((target + 1, target + 1), dtype=np.float64)
    p_win2 = pa * (1.0 - pb)
    p_lose2 = (1.0 - pa) * pb
    p_deuce = p_win2 / max(p_win2 + p_lose2, 1e-12)

    for i in range(target - 1, -1, -1):
        for j in range(target - 1, -1, -1):
            if i == target - 1 and j == target - 1:
                dp[i, j] = p_deuce
                continue
            k = i + j
            a_serves = (((k + 1) // 2) % 2) == 0
            p_pt = pa if a_serves else (1.0 - pb)
            wi = 1.0 if (i + 1 == target) else dp[i + 1, j]
            wj = 0.0 if (j + 1 == target) else dp[i, j + 1]
            dp[i, j] = p_pt * wi + (1.0 - p_pt) * wj
    return float(dp[0, 0])


def p_set_exact(p_a: float, p_b: float) -> float:
    """Exact DP probability Player A wins a standard tiebreak set."""
    ha = p_hold_exact(p_a)
    hb = p_hold_exact(p_b)
    p_tb = p_tiebreak_exact(p_a, p_b, target=7)

    def _solve(first_a: bool) -> float:
        dp = np.zeros((7, 7), dtype=np.float64)
        dp[6, 6] = p_tb
        for gsum in range(11, -1, -1):
            for i in range(max(0, gsum - 6), min(6, gsum) + 1):
                j = gsum - i
                if i == 6 and j <= 4:
                    dp[i, j] = 1.0
                    continue
                if j == 6 and i <= 4:
                    dp[i, j] = 0.0
                    continue
                if i == 6 and j == 5:
                    a_s = ((i + j) % 2 == 0) if first_a else ((i + j) % 2 == 1)
                    pg = ha if a_s else (1.0 - hb)
                    dp[i, j] = pg * 1.0 + (1.0 - pg) * dp[6, 6]
                    continue
                if i == 5 and j == 6:
                    a_s = ((i + j) % 2 == 0) if first_a else ((i + j) % 2 == 1)
                    pg = ha if a_s else (1.0 - hb)
                    dp[i, j] = pg * dp[6, 6]
                    continue
                a_s = ((i + j) % 2 == 0) if first_a else ((i + j) % 2 == 1)
                pg = ha if a_s else (1.0 - hb)
                wi = 1.0 if (i + 1 == 6 and j <= 4) else dp[i + 1, j]
                wj = 0.0 if (j + 1 == 6 and i <= 4) else dp[i, j + 1]
                dp[i, j] = pg * wi + (1.0 - pg) * wj
        return float(dp[0, 0])

    return 0.5 * (_solve(True) + _solve(False))


def p_match_logit_exact(p_a: float, p_b: float, best_of: int) -> float:
    """Exact match-win logit from server point-win probs (p_a, p_b) and best_of."""
    ps = p_set_exact(p_a, p_b)
    qs = 1.0 - ps
    if best_of >= 5:
        pm = (ps ** 3) * (1.0 + 3.0 * qs + 6.0 * qs * qs)
    else:
        pm = (ps ** 2) * (1.0 + 2.0 * qs)
    pm = max(1e-5, min(1.0 - 1e-5, pm))
    return math.log(pm / (1.0 - pm))


def _norm_tkey(tourney_name: str, date_str: str) -> str:
    s = str(tourney_name or "").strip().lower()
    s = re.sub(r"\s+(q|qual|qualifying)$", "", s).strip()
    return f"{s}|{date_str}"


def default_player_base_layer_state(tour: str = "atp") -> dict[str, float]:
    """Zero-NaN default base-layer state for players unseen in all-tier history."""
    ht_med = 186.0 if str(tour or "atp").lower() == "atp" else 173.0
    out = {c: 0.0 for c in BL_PLAYER_STATE_COLS}
    out["bl_has_state"] = 0.0
    out["bl_days_since_last_comp"] = 14.0
    out["bl_days_since_self_ret"] = 999.0
    out["bl_height_cm"] = ht_med
    return out


def has_base_layer_state(state: dict[str, Any] | None) -> bool:
    """Return True if a player state dict carries valid causal base-layer signals."""
    if not isinstance(state, dict) or not state:
        return False
    if "bl_has_state" in state:
        return _f(state.get("bl_has_state"), 0.0) >= 0.5
    # Allow explicit synthetic test dicts that supply bl_kal_s & bl_kal_g directly
    return (
        state.get("bl_kal_s") is not None
        and state.get("bl_kal_g") is not None
        and math.isfinite(_f(state.get("bl_kal_s"), float("nan")))
        and math.isfinite(_f(state.get("bl_kal_g"), float("nan")))
    )


def _load_player_height_map(tour: str, dd_root: Path) -> dict[str, float]:
    """Load static player heights (cm) from frozen Sackmann player master CSVs."""
    fp = dd_root / "raw" / "github" / tour / f"{tour}_players.csv"
    if not fp.exists():
        return {}
    try:
        df = pd.read_csv(fp, usecols=lambda c: c in {"player_id", "height"}, low_memory=False)
    except Exception:
        return {}
    if df.empty or "player_id" not in df.columns or "height" not in df.columns:
        return {}
    ht = pd.to_numeric(df["height"], errors="coerce")
    ok = ht.notna() & (ht >= 145.0) & (ht <= 220.0)
    if not ok.any():
        return {}
    uids = tour + ":" + df.loc[ok, "player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    return dict(zip(uids.tolist(), ht.loc[ok].astype(float).tolist()))


def _load_live_ranking_lookup(
    tour: str,
    dd_root: Path,
    match_df: pd.DataFrame | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load official weekly rankings (2000-2026) augmented with live 2026+ match rank points.

    Uses integer player IDs (avoiding millions of per-row string objects) and restricts
    to players appearing in `match_df` when provided, cutting peak RAM ~10x with exact parity.
    """
    tdir = dd_root / "raw" / "github" / tour
    files = [
        tdir / f"{tour}_rankings_00s.csv",
        tdir / f"{tour}_rankings_10s.csv",
        tdir / f"{tour}_rankings_20s.csv",
        tdir / f"{tour}_rankings_current.csv",
    ]
    prefix = f"{tour}:"
    active_pids: set[int] | None = None
    if match_df is not None and not match_df.empty and {"winner_uid", "loser_uid"}.issubset(match_df.columns):
        ap: set[int] = set()
        for col in ("winner_uid", "loser_uid"):
            for u in match_df[col].dropna().unique():
                us = str(u)
                if us.startswith(prefix):
                    tail = us[len(prefix):]
                    if tail.isdigit():
                        ap.add(int(tail))
        if ap:
            active_pids = ap

    pid_chunks: list[np.ndarray] = []
    day_chunks: list[np.ndarray] = []
    pts_chunks: list[np.ndarray] = []
    max_rk_day = -1

    for fp in files:
        if not fp.exists():
            continue
        try:
            d = pd.read_csv(fp, usecols=["ranking_date", "player", "points"], low_memory=False)
        except Exception:
            continue
        if d.empty:
            continue
        pids = pd.to_numeric(d["player"], errors="coerce")
        pts = pd.to_numeric(d["points"], errors="coerce")
        dt = pd.to_datetime(d["ranking_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        ok = dt.notna() & pids.notna() & pts.notna() & (pts > 0.0)
        if ok.any():
            days_all = (dt.loc[ok] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int32)
            file_max = int(days_all.max())
            if file_max > max_rk_day:
                max_rk_day = file_max
            p_arr = pids.loc[ok].to_numpy(dtype=np.int64)
            pt_arr = pts.loc[ok].to_numpy(dtype=np.float32)
            if active_pids is not None:
                keep = np.isin(p_arr, list(active_pids))
                if not keep.any():
                    continue
                p_arr = p_arr[keep]
                days_all = days_all[keep]
                pt_arr = pt_arr[keep]
            pid_chunks.append(p_arr)
            day_chunks.append(days_all)
            pts_chunks.append(pt_arr)

    # Augment post-Sackmann-freeze rankings from live 2026+ match winner/loser rank_points
    extra_str_rows: list[tuple[str, int, float]] = []
    if match_df is not None and not match_df.empty:
        days_m = match_df["days"].to_numpy(dtype=np.int32)
        for uid_c, pts_c in (("winner_uid", "winner_rank_points"), ("loser_uid", "loser_rank_points")):
            if uid_c not in match_df.columns or pts_c not in match_df.columns:
                continue
            pts = pd.to_numeric(match_df[pts_c], errors="coerce")
            ok = pts.notna() & (pts > 0.0) & (days_m > max_rk_day)
            if ok.any():
                ok_np = ok.to_numpy()
                uids_ok = match_df.loc[ok, uid_c].astype(str).tolist()
                days_ok = days_m[ok_np].tolist()
                pts_ok = pts.loc[ok].to_numpy(dtype=np.float32).tolist()
                ep_l: list[int] = []
                ed_l: list[int] = []
                ept_l: list[float] = []
                for us, dv, pv in zip(uids_ok, days_ok, pts_ok):
                    if us.startswith(prefix) and us[len(prefix):].isdigit():
                        ep_l.append(int(us[len(prefix):]))
                        ed_l.append(int(dv))
                        ept_l.append(float(pv))
                    else:
                        extra_str_rows.append((us, int(dv), float(pv)))
                if ep_l:
                    pid_chunks.append(np.asarray(ep_l, dtype=np.int64))
                    day_chunks.append(np.asarray(ed_l, dtype=np.int32))
                    pts_chunks.append(np.asarray(ept_l, dtype=np.float32))

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if pid_chunks:
        all_p = np.concatenate(pid_chunks)
        all_d = np.concatenate(day_chunks)
        all_pts = np.concatenate(pts_chunks)
        del pid_chunks, day_chunks, pts_chunks
        # Stable sort by (pid, days) keeping last duplicate per (pid, days)
        order = np.lexsort((all_d, all_p))
        all_p = all_p[order]
        all_d = all_d[order]
        all_pts = all_pts[order]
        del order
        # Keep last occurrence of each (pid, day)
        n_tot = len(all_p)
        if n_tot > 1:
            is_last = np.empty(n_tot, dtype=bool)
            is_last[:-1] = (all_p[:-1] != all_p[1:]) | (all_d[:-1] != all_d[1:])
            is_last[-1] = True
            if not is_last.all():
                all_p = all_p[is_last]
                all_d = all_d[is_last]
                all_pts = all_pts[is_last]
        # Slice per unique pid
        if len(all_p):
            split_idx = np.flatnonzero(all_p[1:] != all_p[:-1]) + 1
            starts = np.concatenate(([0], split_idx))
            ends = np.concatenate((split_idx, [len(all_p)]))
            for st, en in zip(starts.tolist(), ends.tolist()):
                pid_i = int(all_p[st])
                lp = np.log1p(all_pts[st:en].astype(np.float64)).astype(np.float32)
                cmax = np.maximum.accumulate(lp).astype(np.float32)
                out[f"{prefix}{pid_i}"] = (all_d[st:en].copy(), lp, cmax)
        del all_p, all_d, all_pts

    if extra_str_rows:
        edf = pd.DataFrame(extra_str_rows, columns=["uid", "days", "pts"])
        edf = edf.sort_values(["uid", "days"], kind="mergesort").drop_duplicates(["uid", "days"], keep="last")
        for uid, grp in edf.groupby("uid", sort=False):
            lp = np.log1p(grp["pts"].to_numpy(dtype=np.float64)).astype(np.float32)
            cmax = np.maximum.accumulate(lp).astype(np.float32)
            out[str(uid)] = (grp["days"].to_numpy(dtype=np.int32), lp, cmax)

    return out


def query_rank_momentum(
    rk_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    uid: str,
    cur_day: int,
) -> tuple[float, float, float, float, float, float]:
    """Strictly causal (< cur_day) ranking trajectory & career-peak features."""
    rec = rk_map.get(uid)
    if rec is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    days_arr, lpts_arr, cmax_arr = rec
    idx_cur = int(np.searchsorted(days_arr, cur_day, side="left")) - 1
    if idx_cur < 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    cur_lp = float(lpts_arr[idx_cur])
    cb_lp = float(cmax_arr[idx_cur])

    idx_90 = int(np.searchsorted(days_arr, cur_day - 90, side="left")) - 1
    mom_90 = (cur_lp - float(lpts_arr[idx_90])) if idx_90 >= 0 else 0.0

    idx_180 = int(np.searchsorted(days_arr, cur_day - 180, side="left")) - 1
    mom_180 = (cur_lp - float(lpts_arr[idx_180])) if idx_180 >= 0 else 0.0

    idx_365 = int(np.searchsorted(days_arr, cur_day - 365, side="left"))
    if idx_365 <= idx_cur:
        peak_365 = float(np.max(lpts_arr[idx_365 : idx_cur + 1]))
        off_peak_365 = cur_lp - peak_365
    else:
        off_peak_365 = 0.0

    idx_730 = int(np.searchsorted(days_arr, cur_day - 730, side="left"))
    peak_2yr = float(np.max(lpts_arr[idx_730 : idx_cur + 1])) if idx_730 <= idx_cur else cur_lp

    return mom_90, mom_180, off_peak_365, cb_lp, cur_lp - cb_lp, peak_2yr


def _resolve_live_frame_uids(
    df: pd.DataFrame,
    tour: str,
    name_to_id: dict[str, int],
    loose: dict[str, int],
    bridge_mod: Any,
) -> pd.DataFrame:
    """Resolve live TML / WTA API player names onto frozen Sackmann IDs (matching bridge_tennismylife)."""
    if df.empty:
        return df
    work = df.copy()
    for side in ("winner", "loser"):
        name_col = f"{side}_name"
        if name_col not in work.columns:
            continue
        ids = []
        for name in work[name_col]:
            key = bridge_mod.norm(name)
            if key in name_to_id:
                ids.append(name_to_id[key])
                continue
            hit = next((loose[k] for k in bridge_mod.loose_keys(name) if k in loose), None)
            if hit is not None:
                ids.append(hit)
            else:
                ids.append(bridge_mod.synthetic_id(key))
        work[f"{side}_id"] = ids
    return work


def _normalize_match_frame(df: pd.DataFrame, tour: str) -> pd.DataFrame:
    """Normalize raw all-tier match frame for the single-pass causal state machine."""
    if df.empty:
        return pd.DataFrame()
    work = df.copy()
    work["tour"] = tour
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
    elif "tourney_date" in work.columns:
        work["date"] = pd.to_datetime(work["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    else:
        return pd.DataFrame()

    if "winner_uid" not in work.columns or "loser_uid" not in work.columns:
        work = work.dropna(subset=["date", "winner_id", "loser_id"]).copy()
        w_id = work["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        l_id = work["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        work["winner_uid"] = tour + ":" + w_id
        work["loser_uid"] = tour + ":" + l_id
    else:
        work = work.dropna(subset=["date", "winner_uid", "loser_uid"]).copy()
        work["winner_uid"] = work["winner_uid"].astype(str)
        work["loser_uid"] = work["loser_uid"].astype(str)

    if work.empty:
        return work

    work["year"] = work["date"].dt.year.astype(int)
    work["days"] = (work["date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    work["date_str"] = work["date"].dt.strftime("%Y-%m-%d")

    surf_s = work["surface"] if "surface" in work.columns else pd.Series("Hard", index=work.index)
    work["surface_clean"] = surf_s.fillna("Hard").astype(str).str.strip().str.title()
    work.loc[~work["surface_clean"].isin(["Hard", "Clay", "Grass", "Carpet"]), "surface_clean"] = "Hard"

    round_s = work["round"] if "round" in work.columns else pd.Series("", index=work.index)
    work["round_str"] = round_s.fillna("").astype(str).str.strip().str.upper()
    work["round_ord"] = work["round_str"].map(ROUND_ORDER).fillna(35).astype(np.int32)

    work["mnum"] = pd.to_numeric(work.get("match_num"), errors="coerce").fillna(0).astype(np.int32) if "match_num" in work.columns else np.zeros(len(work), dtype=np.int32)
    work["best_of_i"] = pd.to_numeric(work.get("best_of"), errors="coerce").fillna(3).astype(np.int32) if "best_of" in work.columns else np.full(len(work), 3, dtype=np.int32)
    work["minutes_f"] = pd.to_numeric(work.get("minutes"), errors="coerce") if "minutes" in work.columns else np.full(len(work), np.nan)

    tname_s = work["tourney_name"] if "tourney_name" in work.columns else pd.Series("", index=work.index)
    work["tourney_name_s"] = tname_s.fillna("").astype(str)
    work["tkey_norm"] = [_norm_tkey(n, ds) for n, ds in zip(work["tourney_name_s"], work["date_str"])]

    if "src_prio" not in work.columns:
        if "level_file" in work.columns:
            lf = work["level_file"].fillna("tour").astype(str).str.lower()
            work["src_prio"] = np.where(lf.isin(["tour", "main"]), 0, np.where(lf == "futures", 2, 1)).astype(np.int32)
        else:
            work["src_prio"] = np.zeros(len(work), dtype=np.int32)
    else:
        work["src_prio"] = pd.to_numeric(work["src_prio"], errors="coerce").fillna(0).astype(np.int32)

    for col in (
        "winner_ht", "loser_ht", "winner_rank_points", "loser_rank_points",
        "w_svpt", "l_svpt", "w_ace", "l_ace", "w_df", "l_df",
        "w_1stIn", "l_1stIn", "w_1stWon", "l_1stWon", "w_2ndWon", "l_2ndWon",
        "w_bpSaved", "l_bpSaved", "w_bpFaced", "l_bpFaced",
    ):
        if col not in work.columns:
            work[col] = np.float32(np.nan)
        else:
            work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float32)
    if "score" not in work.columns:
        work["score"] = ""

    keep_cols = [
        "days", "tkey_norm", "tourney_name_s", "surface_clean", "round_str", "round_ord",
        "mnum", "best_of_i", "src_prio", "minutes_f", "winner_uid", "loser_uid", "score",
        "winner_ht", "loser_ht", "winner_rank_points", "loser_rank_points",
        "w_svpt", "l_svpt", "w_ace", "l_ace", "w_df", "l_df",
        "w_1stIn", "l_1stIn", "w_1stWon", "l_1stWon", "w_2ndWon", "l_2ndWon",
        "w_bpSaved", "l_bpSaved", "w_bpFaced", "l_bpFaced",
    ]
    if "indoor" in work.columns:
        keep_cols.append("indoor")
    work = work[keep_cols]
    work = work.sort_values(["days", "tkey_norm", "round_ord", "mnum", "src_prio"], kind="mergesort")
    work = work.drop_duplicates(subset=["days", "winner_uid", "loser_uid", "round_str"], keep="first")
    work = work.sort_values(["days", "tkey_norm", "round_ord", "mnum"], kind="mergesort").reset_index(drop=True)
    return work


def load_all_tiers_live_archive(
    tour: str,
    dd_root: Path = DD,
    min_year: int = 2015,
) -> pd.DataFrame:
    """Load frozen Sackmann (2015-2025) + live TML/WTA API (2026+) all-tier matches, keeping RET & W/O."""
    use_cols = {
        "tourney_name", "surface", "tourney_date",
        "match_num", "round", "score", "best_of", "minutes", "indoor",
        "winner_id", "winner_name", "winner_ht", "winner_rank_points",
        "loser_id", "loser_name", "loser_ht", "loser_rank_points",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
    }
    tdir = dd_root / "raw" / "github" / tour
    if not tdir.exists():
        return pd.DataFrame()

    parts: list[pd.DataFrame] = []
    # 1. Frozen Sackmann historical archive strictly <= 2025
    for yr in range(min_year, 2026):
        pats = (
            [
                (f"atp_matches_{yr}.csv", 0),
                (f"atp_matches_qual_chall_{yr}.csv", 1),
                (f"atp_matches_futures_{yr}.csv", 2),
            ]
            if tour == "atp"
            else [
                (f"wta_matches_{yr}.csv", 0),
                (f"wta_matches_qual_itf_{yr}.csv", 1),
            ]
        )
        for pat, prio in pats:
            fp = tdir / pat
            if not fp.exists():
                continue
            try:
                d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
            except Exception:
                continue
            if d.empty:
                continue
            d["src_prio"] = prio
            parts.append(d)

    # 2. Live 2026+ TML & WTA API feeds with exact bridge_tennismylife ID crosswalk
    tml_dir = dd_root / "raw" / "tml"
    wta_api_dir = dd_root / "raw" / "wta_api"
    live_specs: list[tuple[Path, int]] = []
    if tml_dir.exists():
        if tour == "atp":
            for fp in sorted(tml_dir.glob("tml_atp_20*.csv")):
                live_specs.append((fp, 0))
            if (tml_dir / "tml_atp_ongoing.csv").exists():
                live_specs.append((tml_dir / "tml_atp_ongoing.csv", 0))
            for fp in sorted(tml_dir.glob("tml_atp_challenger_20*.csv")):
                live_specs.append((fp, 1))
            if (tml_dir / "tml_atp_challenger_ongoing.csv").exists():
                live_specs.append((tml_dir / "tml_atp_challenger_ongoing.csv", 1))
            for fp in sorted(tml_dir.glob("tml_atp_quali_20*.csv")):
                live_specs.append((fp, 1))
        else:
            for fp in sorted(tml_dir.glob("tml_wta_20*.csv")):
                live_specs.append((fp, 0))
            if (tml_dir / "tml_wta_ongoing.csv").exists():
                live_specs.append((tml_dir / "tml_wta_ongoing.csv", 0))
    if tour == "wta" and wta_api_dir.exists():
        for fp in sorted(wta_api_dir.glob("wta_lower_20*.csv")):
            live_specs.append((fp, 1))

    if live_specs:
        import bridge_tennismylife as bridge

        old_dd = bridge.DD
        try:
            bridge.DD = dd_root
            name_to_id = bridge.build_name_to_id(tour)
            loose = bridge.build_loose_name_to_id(tour)
            for fp, prio in live_specs:
                try:
                    d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
                except Exception:
                    continue
                if d.empty:
                    continue
                d = _resolve_live_frame_uids(d, tour, name_to_id, loose, bridge)
                d["src_prio"] = prio
                parts.append(d)
        finally:
            bridge.DD = old_dd

    if not parts:
        return pd.DataFrame()
    raw = pd.concat(parts, ignore_index=True)
    del parts
    out = _normalize_match_frame(raw, tour)
    del raw
    gc.collect()
    return out


def _run_tour_state_machine(
    df: pd.DataFrame,
    tour: str,
    as_of_days: int,
    rk_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    static_ht: dict[str, float],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Run strictly causal single-pass state machine through as_of_days and emit final player states."""
    ht_med = 186.0 if tour == "atp" else 173.0
    base_s1_in_def = 0.62 if tour == "atp" else 0.615
    base_s1_won_def = 0.725 if tour == "atp" else 0.655
    base_s2_won_def = 0.515 if tour == "atp" else 0.465
    base_ace_def = 0.080 if tour == "atp" else 0.042
    base_df_def = 0.040 if tour == "atp" else 0.052
    base_spw_def = 0.640 if tour == "atp" else 0.575

    if len(df) == 0:
        return {}, {k: dict(v) for k, v in DEFAULT_TOUR_SURFACE_BASELINES[tour].items()}
    sub = df if int(df["days"].max()) <= as_of_days else df[df["days"] <= as_of_days].reset_index(drop=True)
    n = len(sub)
    if n == 0:
        return {}, {k: dict(v) for k, v in DEFAULT_TOUR_SURFACE_BASELINES[tour].items()}

    days = sub["days"].to_numpy(dtype=np.int32)
    tkeys = sub["tkey_norm"].to_numpy()
    tnames = sub["tourney_name_s"].to_numpy()
    surfs = sub["surface_clean"].to_numpy()
    rords = sub["round_ord"].to_numpy(dtype=np.int32)
    bos = sub["best_of_i"].to_numpy(dtype=np.int32)
    sprios = sub["src_prio"].to_numpy(dtype=np.int32)
    mins = sub["minutes_f"].to_numpy(dtype=np.float64)
    wu = sub["winner_uid"].to_numpy()
    lu = sub["loser_uid"].to_numpy()
    wht = pd.to_numeric(sub["winner_ht"], errors="coerce").to_numpy(dtype=np.float64)
    lht = pd.to_numeric(sub["loser_ht"], errors="coerce").to_numpy(dtype=np.float64)
    scores = sub["score"].to_numpy()

    w_svpt = pd.to_numeric(sub["w_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    l_svpt = pd.to_numeric(sub["l_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    w_ace = pd.to_numeric(sub["w_ace"], errors="coerce").to_numpy(dtype=np.float64)
    l_ace = pd.to_numeric(sub["l_ace"], errors="coerce").to_numpy(dtype=np.float64)
    w_df = pd.to_numeric(sub["w_df"], errors="coerce").to_numpy(dtype=np.float64)
    l_df = pd.to_numeric(sub["l_df"], errors="coerce").to_numpy(dtype=np.float64)
    w_1in = pd.to_numeric(sub["w_1stIn"], errors="coerce").to_numpy(dtype=np.float64)
    l_1in = pd.to_numeric(sub["l_1stIn"], errors="coerce").to_numpy(dtype=np.float64)
    w_1w = pd.to_numeric(sub["w_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_1w = pd.to_numeric(sub["l_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    w_2w = pd.to_numeric(sub["w_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_2w = pd.to_numeric(sub["l_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    w_bps = pd.to_numeric(sub["w_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    l_bps = pd.to_numeric(sub["l_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    w_bpf = pd.to_numeric(sub["w_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)
    l_bpf = pd.to_numeric(sub["l_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)

    has_indoor_col = "indoor" in sub.columns
    indoor_col_vals = sub["indoor"].to_numpy() if has_indoor_col else None

    elev_arr = np.zeros(n, dtype=np.float64)
    indoor_arr = np.zeros(n, dtype=np.float64)
    env_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
    for i in range(n):
        key_e = (str(tnames[i]), str(surfs[i]))
        ev = env_cache.get(key_e)
        if ev is None:
            ev = lookup_venue_env(tour, key_e[0], key_e[1])
            env_cache[key_e] = ev
        elev_arr[i] = ev[0]
        ind_v = ev[1]
        if has_indoor_col and indoor_col_vals is not None:
            raw_ind = str(indoor_col_vals[i] or "").strip().upper()
            if raw_ind in ("I", "1", "TRUE", "YES"):
                ind_v = 1.0
            elif raw_ind in ("O", "0", "FALSE", "NO") and ind_v == 0.0:
                ind_v = 0.0
        indoor_arr[i] = ind_v

    sf_stats: dict[str, list[float]] = {}

    def _get_sf_base(sf: str) -> tuple[float, float, float, float, float, float]:
        st = sf_stats.get(sf)
        if st is None or st[0] < 30.0:
            return base_s1_in_def, base_s1_won_def, base_s2_won_def, base_ace_def, base_df_def, base_spw_def
        cnt = st[0]
        return st[1] / cnt, st[2] / cnt, st[3] / cnt, st[4] / cnt, st[5] / cnt, st[6] / cnt

    prior_hist: dict[str, list[tuple[int, int, int, float, bool, bool, bool, bool, int, bool, str]]] = {}
    last_comp_d: dict[str, int] = {}
    last_self_ret_d: dict[str, int] = {}
    last_was_self_ret: dict[str, bool] = {}
    last_was_self_wo: dict[str, bool] = {}
    player_ht: dict[str, float] = dict(static_ht)
    seen_uids: set[str] = set()

    ewm_s1in: dict[str, float] = {}
    ewm_s1w: dict[str, float] = {}
    ewm_s2w: dict[str, float] = {}
    ewm_ace: dict[str, float] = {}
    ewm_df: dict[str, float] = {}
    ewm_rpw: dict[str, float] = {}
    ewm_r1w: dict[str, float] = {}
    ewm_r2w: dict[str, float] = {}
    ewm_cnt: dict[str, int] = {}
    bp_saved_num: dict[str, float] = {}
    bp_saved_den: dict[str, float] = {}
    bp_conv_num: dict[str, float] = {}
    bp_conv_den: dict[str, float] = {}

    kal_S: dict[str, list[float]] = {}
    kal_R: dict[str, list[float]] = {}
    kal_S_sf: dict[tuple[str, str], float] = {}
    kal_R_sf: dict[tuple[str, str], float] = {}
    kal_S1: dict[str, float] = {}
    kal_R1: dict[str, float] = {}
    kal_S2: dict[str, float] = {}
    kal_R2: dict[str, float] = {}
    kal_G: dict[str, list[float]] = {}

    env_ind_perf: dict[str, list[float]] = {}
    env_out_perf: dict[str, list[float]] = {}
    env_alt_perf: dict[str, list[float]] = {}
    env_sea_perf: dict[str, list[float]] = {}

    pending_date_matches: list[dict[str, Any]] = []

    def _get_kal(
        store: dict[str, list[float]], uid: str, cur_d: int, init_var: float, q_per_yr: float, init_mu: float = 0.0
    ) -> tuple[float, float]:
        rec = store.get(uid)
        if rec is None:
            return init_mu, init_var
        dt_yr = max(0.0, (cur_d - rec[2]) / 365.25)
        return rec[0], min(init_var * 2.0, rec[1] + q_per_yr * dt_yr)

    def _flush_date() -> None:
        nonlocal pending_date_matches
        for rec in pending_date_matches:
            d_p = rec["d"]
            sf = rec["sf"]
            w = rec["w"]
            l = rec["l"]
            ns = rec["ns"]
            gm = rec["gm"]
            mv = rec["mv"]
            idec = rec["idec"]
            iret = rec["iret"]
            iwo = rec["iwo"]
            ro = rec["ro"]
            tk = rec["tk"]
            prio = rec["prio"]
            is_ind = rec["is_ind"]
            is_alt = rec["is_alt"]

            seen_uids.add(w)
            seen_uids.add(l)

            for uid, is_w in ((w, True), (l, False)):
                self_ret = (not is_w) and iret
                self_wo = (not is_w) and iwo
                opp_ret = is_w and (iret or iwo)
                lst = prior_hist.get(uid)
                item = (d_p, ns, gm, mv, idec, self_ret, self_wo, opp_ret, ro, is_w, tk)
                if lst is None:
                    prior_hist[uid] = [item]
                else:
                    lst.append(item)
                    if len(lst) > 45 and lst[0][0] < d_p - 210:
                        prior_hist[uid] = [x for x in lst if x[0] >= d_p - 210]
                if not iwo:
                    last_comp_d[uid] = d_p
                last_was_self_ret[uid] = self_ret
                last_was_self_wo[uid] = self_wo
                if self_ret or self_wo:
                    last_self_ret_d[uid] = d_p

            if not iwo and gm >= 4:
                tier_init_g = 0.0 if prio == 0 else (-0.045 if prio == 1 else -0.095)
                gw_share = rec["wg"] / max(float(gm), 1.0)
                mu_w, var_w = _get_kal(kal_G, w, d_p, init_var=0.015, q_per_yr=0.004, init_mu=tier_init_g)
                mu_l, var_l = _get_kal(kal_G, l, d_p, init_var=0.015, q_per_yr=0.004, init_mu=tier_init_g)
                pred_g = max(0.15, min(0.85, 0.50 + mu_w - mu_l))
                err_g = gw_share - pred_g
                tier_obs_var = 0.022 if prio == 0 else (0.030 if prio == 1 else 0.045)
                if iret:
                    tier_obs_var *= 2.5
                tot_v = var_w + var_l + tier_obs_var
                kw = var_w / tot_v
                kl = var_l / tot_v
                kal_G[w] = [mu_w + kw * err_g, max(0.0008, var_w * (1.0 - kw)), float(d_p)]
                kal_G[l] = [mu_l - kl * err_g, max(0.0008, var_l * (1.0 - kl)), float(d_p)]

                if prio <= 1 and not iret:
                    for uid, ex_val in ((w, err_g), (l, -err_g)):
                        store_e = env_ind_perf if is_ind >= 0.5 else env_out_perf
                        ev_p = store_e.get(uid)
                        if ev_p is None:
                            store_e[uid] = [ex_val, 1.0]
                        else:
                            ev_p[0] = 0.96 * ev_p[0] + ex_val
                            ev_p[1] = 0.96 * ev_p[1] + 1.0
                        store_a = env_alt_perf if is_alt >= 0.5 else env_sea_perf
                        av_p = store_a.get(uid)
                        if av_p is None:
                            store_a[uid] = [ex_val, 1.0]
                        else:
                            av_p[0] = 0.96 * av_p[0] + ex_val
                            av_p[1] = 0.96 * av_p[1] + 1.0

            sv_pairs = rec["sv_pairs"]
            if sv_pairs is not None:
                b_s1in, b_s1w, b_s2w, b_ace, b_df, b_spw = _get_sf_base(sf)
                s_w_mu, s_w_var = _get_kal(kal_S, w, d_p, init_var=0.0036, q_per_yr=0.0012)
                r_w_mu, r_w_var = _get_kal(kal_R, w, d_p, init_var=0.0036, q_per_yr=0.0012)
                s_l_mu, s_l_var = _get_kal(kal_S, l, d_p, init_var=0.0036, q_per_yr=0.0012)
                r_l_mu, r_l_var = _get_kal(kal_R, l, d_p, init_var=0.0036, q_per_yr=0.0012)

                new_s = {w: [s_w_mu, s_w_var, float(d_p)], l: [s_l_mu, s_l_var, float(d_p)]}
                new_r = {w: [r_w_mu, r_w_var, float(d_p)], l: [r_l_mu, r_l_var, float(d_p)]}

                for srv_u, ret_u, sv, ac, dfv, i1, w1, w2, bps, bpf in sv_pairs:
                    spw = (w1 + w2) / sv
                    s1in = i1 / sv if (np.isfinite(i1) and 0.0 <= i1 <= sv) else np.nan
                    s1w = w1 / i1 if (np.isfinite(i1) and i1 >= 5.0) else np.nan
                    sv2 = sv - i1 if np.isfinite(i1) else np.nan
                    s2w = w2 / sv2 if (np.isfinite(sv2) and sv2 >= 5.0) else np.nan
                    ar = ac / sv if np.isfinite(ac) else np.nan
                    dr = dfv / sv if np.isfinite(dfv) else np.nan

                    if prio == 0 and np.isfinite(s1in) and np.isfinite(s1w) and np.isfinite(s2w) and np.isfinite(ar) and np.isfinite(dr):
                        st_sf = sf_stats.get(sf)
                        if st_sf is None:
                            sf_stats[sf] = [1.0, s1in, s1w, s2w, ar, dr, spw]
                        else:
                            st_sf[0] += 1.0
                            st_sf[1] += s1in
                            st_sf[2] += s1w
                            st_sf[3] += s2w
                            st_sf[4] += ar
                            st_sf[5] += dr
                            st_sf[6] += spw

                    n_srv = ewm_cnt.get(srv_u, 0)
                    a_s = 1.0 / (n_srv + 2.0) if n_srv < 10 else 0.08
                    if prio > 0:
                        a_s *= 0.65
                    if np.isfinite(s1in):
                        ewm_s1in[srv_u] = (1.0 - a_s) * ewm_s1in.get(srv_u, 0.0) + a_s * (s1in - b_s1in)
                    if np.isfinite(s1w):
                        ewm_s1w[srv_u] = (1.0 - a_s) * ewm_s1w.get(srv_u, 0.0) + a_s * (s1w - b_s1w)
                    if np.isfinite(s2w):
                        ewm_s2w[srv_u] = (1.0 - a_s) * ewm_s2w.get(srv_u, 0.0) + a_s * (s2w - b_s2w)
                    if np.isfinite(ar):
                        ewm_ace[srv_u] = (1.0 - a_s) * ewm_ace.get(srv_u, 0.0) + a_s * (ar - b_ace)
                    if np.isfinite(dr):
                        ewm_df[srv_u] = (1.0 - a_s) * ewm_df.get(srv_u, 0.0) + a_s * (dr - b_df)
                    ewm_cnt[srv_u] = n_srv + 1

                    n_ret = ewm_cnt.get(ret_u, 0)
                    a_r = 1.0 / (n_ret + 2.0) if n_ret < 10 else 0.08
                    if prio > 0:
                        a_r *= 0.65
                    ewm_rpw[ret_u] = (1.0 - a_r) * ewm_rpw.get(ret_u, 0.0) + a_r * ((1.0 - spw) - (1.0 - b_spw))
                    if np.isfinite(s1w):
                        ewm_r1w[ret_u] = (1.0 - a_r) * ewm_r1w.get(ret_u, 0.0) + a_r * ((1.0 - s1w) - (1.0 - b_s1w))
                    if np.isfinite(s2w):
                        ewm_r2w[ret_u] = (1.0 - a_r) * ewm_r2w.get(ret_u, 0.0) + a_r * ((1.0 - s2w) - (1.0 - b_s2w))

                    if np.isfinite(bpf) and bpf >= 1.0 and np.isfinite(bps):
                        bp_saved_num[srv_u] = 0.94 * bp_saved_num.get(srv_u, 0.0) + bps
                        bp_saved_den[srv_u] = 0.94 * bp_saved_den.get(srv_u, 0.0) + bpf
                        bp_conv_num[ret_u] = 0.94 * bp_conv_num.get(ret_u, 0.0) + (bpf - bps)
                        bp_conv_den[ret_u] = 0.94 * bp_conv_den.get(ret_u, 0.0) + bpf

                    s_mu_0, s_var_0 = new_s[srv_u][0], new_s[srv_u][1]
                    r_mu_0, r_var_0 = new_r[ret_u][0], new_r[ret_u][1]
                    s_sf_0 = kal_S_sf.get((srv_u, sf), 0.0)
                    r_sf_0 = kal_R_sf.get((ret_u, sf), 0.0)
                    pred_spw = max(0.25, min(0.90, b_spw + s_mu_0 + 0.5 * s_sf_0 - r_mu_0 - 0.5 * r_sf_0))
                    err_spw = spw - pred_spw
                    obs_v = (pred_spw * (1.0 - pred_spw)) / max(sv, 15.0) + 0.0045
                    if prio > 0:
                        obs_v *= 1.8
                    denom_v = s_var_0 + r_var_0 + obs_v
                    k_s = s_var_0 / denom_v
                    k_r = r_var_0 / denom_v
                    new_s[srv_u][0] = max(-0.22, min(0.22, s_mu_0 + k_s * err_spw))
                    new_s[srv_u][1] = max(0.00025, s_var_0 * (1.0 - k_s))
                    new_r[ret_u][0] = max(-0.22, min(0.22, r_mu_0 - k_r * err_spw))
                    new_r[ret_u][1] = max(0.00025, r_var_0 * (1.0 - k_r))

                    kal_S_sf[(srv_u, sf)] = max(-0.12, min(0.12, 0.94 * s_sf_0 + 0.06 * err_spw))
                    kal_R_sf[(ret_u, sf)] = max(-0.12, min(0.12, 0.94 * r_sf_0 - 0.06 * err_spw))

                    if np.isfinite(s1w):
                        s1_0 = kal_S1.get(srv_u, 0.0)
                        r1_0 = kal_R1.get(ret_u, 0.0)
                        e1 = s1w - max(0.25, min(0.92, b_s1w + s1_0 - r1_0))
                        g1 = 0.09 if prio == 0 else 0.05
                        kal_S1[srv_u] = max(-0.22, min(0.22, 0.99 * s1_0 + g1 * e1))
                        kal_R1[ret_u] = max(-0.22, min(0.22, 0.99 * r1_0 - g1 * e1))
                    if np.isfinite(s2w):
                        s2_0 = kal_S2.get(srv_u, 0.0)
                        r2_0 = kal_R2.get(ret_u, 0.0)
                        e2 = s2w - max(0.20, min(0.85, b_s2w + s2_0 - r2_0))
                        g2 = 0.08 if prio == 0 else 0.045
                        kal_S2[srv_u] = max(-0.22, min(0.22, 0.99 * s2_0 + g2 * e2))
                        kal_R2[ret_u] = max(-0.22, min(0.22, 0.99 * r2_0 - g2 * e2))

                kal_S[w], kal_S[l] = new_s[w], new_s[l]
                kal_R[w], kal_R[l] = new_r[w], new_r[l]

        pending_date_matches = []

    prev_d = -1
    for i in range(n):
        d = int(days[i])
        if i > 0 and d != prev_d:
            _flush_date()
        prev_d = d

        w = str(wu[i])
        l = str(lu[i])
        if np.isfinite(wht[i]) and 145.0 <= wht[i] <= 220.0:
            player_ht[w] = float(wht[i])
        if np.isfinite(lht[i]) and 145.0 <= lht[i] <= 220.0:
            player_ht[l] = float(lht[i])

        bo = int(bos[i])
        ns, wg, lg, _ntb, idec, iret, iwo = parse_score_full(scores[i], bo)
        tot_gm = wg + lg
        if iwo:
            mv = 0.0
        elif np.isfinite(mins[i]) and 10.0 <= mins[i] <= 480.0:
            mv = float(mins[i])
        else:
            mv = max(25.0, 4.3 * tot_gm) if tot_gm > 0 else (45.0 * max(ns, 1))

        sv_pairs = None
        if (
            not iwo
            and np.isfinite(w_svpt[i]) and w_svpt[i] >= 15.0
            and np.isfinite(l_svpt[i]) and l_svpt[i] >= 15.0
            and np.isfinite(w_1w[i]) and np.isfinite(w_2w[i])
            and np.isfinite(l_1w[i]) and np.isfinite(l_2w[i])
        ):
            sv_pairs = (
                (w, l, w_svpt[i], w_ace[i], w_df[i], w_1in[i], w_1w[i], w_2w[i], w_bps[i], w_bpf[i]),
                (l, w, l_svpt[i], l_ace[i], l_df[i], l_1in[i], l_1w[i], l_2w[i], l_bps[i], l_bpf[i]),
            )

        pending_date_matches.append({
            "d": d, "sf": str(surfs[i]), "w": w, "l": l, "ns": ns, "gm": tot_gm, "wg": wg,
            "mv": mv, "idec": idec, "iret": iret, "iwo": iwo, "ro": int(rords[i]), "tk": str(tkeys[i]),
            "prio": int(sprios[i]), "is_ind": float(indoor_arr[i]),
            "is_alt": 1.0 if elev_arr[i] >= 500.0 else 0.0,
            "sv_pairs": sv_pairs,
        })

    _flush_date()

    # Export final tour-surface baselines
    tour_sf_base: dict[str, dict[str, float]] = {}
    for sf_cap, sf_low in (("Hard", "hard"), ("Clay", "clay"), ("Grass", "grass")):
        b1i, b1w, b2w, bac, bdf, bspw = _get_sf_base(sf_cap)
        tour_sf_base[sf_low] = {
            "s1_in": round(float(b1i), 6),
            "s1_won": round(float(b1w), 6),
            "s2_won": round(float(b2w), 6),
            "ace": round(float(bac), 6),
            "df": round(float(bdf), 6),
            "spw": round(float(bspw), 6),
        }

    # Emit strictly causal as-of snapshot for every seen player (evaluating at as_of_days + 0)
    out_states: dict[str, dict[str, float]] = {}
    for uid in seen_uids:
        hist = prior_hist.get(uid) or []
        m3d_min = 0.0
        m7d_min = 0.0
        s3d = 0.0
        s7d = 0.0
        g3d = 0.0
        g7d = 0.0
        recent_dec = 0.0
        recent_heavy_min = 0.0
        prev_wk_m_cnt = 0
        prev_wk_sf_f = False

        for (dp, nsp, gmp, mvp, idecp, _sretp, _swop, _oppretp, rop, _iswp, _tkp) in reversed(hist):
            gap = as_of_days - dp
            if gap < 0:
                continue
            if gap > 14:
                break
            if gap <= 7:
                m7d_min += mvp
                s7d += float(nsp)
                g7d += float(gmp)
            if gap <= 3:
                m3d_min += mvp * math.exp(-max(0, gap) / 3.0)
                s3d += float(nsp)
                g3d += float(gmp)
                if idecp:
                    recent_dec = 1.0
                if mvp > 120.0:
                    recent_heavy_min = max(recent_heavy_min, (mvp - 120.0) / 60.0)
            if 4 <= gap <= 10:
                prev_wk_m_cnt += 1
                if rop >= 60:
                    prev_wk_sf_f = True
        prev_wk_deep = 1.0 if (prev_wk_sf_f or prev_wk_m_cnt >= 4) else 0.0

        lc = last_comp_d.get(uid)
        days_since_last_comp = min(365.0, float(max(0, as_of_days - lc))) if lc is not None else 14.0
        first_back_ret = 1.0 if (last_was_self_ret.get(uid, False) or last_was_self_wo.get(uid, False)) else 0.0

        lr_d = last_self_ret_d.get(uid)
        if lr_d is not None and 0 <= (as_of_days - lr_d) <= 365:
            days_since_self_ret = float(as_of_days - lr_d)
            gap_r = max(1.0, days_since_self_ret)
            ret_d10 = math.exp(-gap_r / 10.0)
            ret_d21 = math.exp(-gap_r / 21.0)
            ret_d60 = math.exp(-gap_r / 60.0)
        else:
            days_since_self_ret = 999.0
            ret_d10 = 0.0
            ret_d21 = 0.0
            ret_d60 = 0.0

        s_mu, _ = _get_kal(kal_S, uid, as_of_days, init_var=0.0036, q_per_yr=0.0012)
        r_mu, _ = _get_kal(kal_R, uid, as_of_days, init_var=0.0036, q_per_yr=0.0012)
        g_mu, _ = _get_kal(kal_G, uid, as_of_days, init_var=0.015, q_per_yr=0.004)
        mom90, mom180, _off_peak, cb_lpts, off_cb, _peak_2yr = query_rank_momentum(rk_map, uid, as_of_days + 1)

        ind_p = env_ind_perf.get(uid)
        out_p = env_out_perf.get(uid)
        ind_mean = (ind_p[0] / (ind_p[1] + 10.0)) if ind_p else 0.0
        out_mean = (out_p[0] / (out_p[1] + 10.0)) if out_p else 0.0
        alt_p = env_alt_perf.get(uid)
        sea_p = env_sea_perf.get(uid)
        alt_mean = (alt_p[0] / (alt_p[1] + 8.0)) if alt_p else 0.0
        sea_mean = (sea_p[0] / (sea_p[1] + 8.0)) if sea_p else 0.0

        st_row: dict[str, float] = {
            "bl_has_state": 1.0,
            "bl_days_since_last_comp": round(days_since_last_comp, 1),
            "bl_first_back_ret": first_back_ret,
            "bl_days_since_self_ret": round(days_since_self_ret, 1),
            "bl_ret_decay_10d": round(ret_d10, 6),
            "bl_ret_decay_21d": round(ret_d21, 6),
            "bl_ret_decay_60d": round(ret_d60, 6),
            "bl_mins_3d": round(m3d_min, 2),
            "bl_mins_7d": round(m7d_min, 2),
            "bl_sets_3d": round(s3d, 2),
            "bl_sets_7d": round(s7d, 2),
            "bl_games_3d": round(g3d, 2),
            "bl_games_7d": round(g7d, 2),
            "bl_prior_5set_tb": recent_dec,
            "bl_prior_heavy_min": round(recent_heavy_min, 4),
            "bl_prev_wk_deep": prev_wk_deep,
            "bl_ewm_s1_in": round(float(ewm_s1in.get(uid, 0.0)), 6),
            "bl_ewm_s1_won": round(float(ewm_s1w.get(uid, 0.0)), 6),
            "bl_ewm_s2_won": round(float(ewm_s2w.get(uid, 0.0)), 6),
            "bl_ewm_ace_rate": round(float(ewm_ace.get(uid, 0.0)), 6),
            "bl_ewm_df_rate": round(float(ewm_df.get(uid, 0.0)), 6),
            "bl_ewm_rpw": round(float(ewm_rpw.get(uid, 0.0)), 6),
            "bl_ewm_r1_won": round(float(ewm_r1w.get(uid, 0.0)), 6),
            "bl_ewm_r2_won": round(float(ewm_r2w.get(uid, 0.0)), 6),
            "bl_bp_saved_num": round(float(bp_saved_num.get(uid, 0.0)), 4),
            "bl_bp_saved_den": round(float(bp_saved_den.get(uid, 0.0)), 4),
            "bl_bp_conv_num": round(float(bp_conv_num.get(uid, 0.0)), 4),
            "bl_bp_conv_den": round(float(bp_conv_den.get(uid, 0.0)), 4),
            "bl_kal_s": round(float(s_mu), 6),
            "bl_kal_r": round(float(r_mu), 6),
            "bl_kal_s_hard": round(float(kal_S_sf.get((uid, "Hard"), 0.0)), 6),
            "bl_kal_s_clay": round(float(kal_S_sf.get((uid, "Clay"), 0.0)), 6),
            "bl_kal_s_grass": round(float(kal_S_sf.get((uid, "Grass"), 0.0)), 6),
            "bl_kal_r_hard": round(float(kal_R_sf.get((uid, "Hard"), 0.0)), 6),
            "bl_kal_r_clay": round(float(kal_R_sf.get((uid, "Clay"), 0.0)), 6),
            "bl_kal_r_grass": round(float(kal_R_sf.get((uid, "Grass"), 0.0)), 6),
            "bl_kal_s1": round(float(kal_S1.get(uid, 0.0)), 6),
            "bl_kal_r1": round(float(kal_R1.get(uid, 0.0)), 6),
            "bl_kal_s2": round(float(kal_S2.get(uid, 0.0)), 6),
            "bl_kal_r2": round(float(kal_R2.get(uid, 0.0)), 6),
            "bl_kal_g": round(float(g_mu), 6),
            "bl_rank_mom_90d": round(float(mom90), 5),
            "bl_rank_mom_180d": round(float(mom180), 5),
            "bl_career_best_lpts": round(float(cb_lpts), 5),
            "bl_off_career_peak": round(float(off_cb), 5),
            "bl_height_cm": round(float(player_ht.get(uid, ht_med)), 1),
            "bl_indoor_perf": round(float(ind_mean - out_mean), 6),
            "bl_alt_perf": round(float(alt_mean - sea_mean), 6),
        }
        out_states[uid] = st_row

    return out_states, tour_sf_base


def compute_live_base_layer_states(
    raw_matches: pd.DataFrame | None = None,
    as_of_by_tour: dict[str, pd.Timestamp] | None = None,
    dd_root: Path = DD,
    min_year: int = 2015,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, dict[str, float]]]]:
    """Compute latest strictly causal as-of B1-B4 base-layer states across ATP + WTA."""
    all_states: dict[str, dict[str, float]] = {}
    baselines: dict[str, dict[str, dict[str, float]]] = {}

    for tour in ("atp", "wta"):
        df_tour = load_all_tiers_live_archive(tour, dd_root=dd_root, min_year=min_year)
        if df_tour.empty and raw_matches is not None and not raw_matches.empty:
            if "tour" in raw_matches.columns:
                sub_raw = raw_matches[raw_matches["tour"].astype(str).str.lower() == tour]
            else:
                sub_raw = raw_matches
            df_tour = _normalize_match_frame(sub_raw, tour)

        if df_tour.empty:
            baselines[tour] = {k: dict(v) for k, v in DEFAULT_TOUR_SURFACE_BASELINES[tour].items()}
            continue

        if as_of_by_tour and tour in as_of_by_tour and pd.notna(as_of_by_tour[tour]):
            as_of_ts = pd.Timestamp(as_of_by_tour[tour])
            if getattr(as_of_ts, "tzinfo", None) is not None:
                as_of_ts = as_of_ts.tz_localize(None)
            as_of_days = int((as_of_ts - pd.Timestamp("1970-01-01")).days)
        else:
            as_of_days = int(df_tour["days"].max())

        rk_map = _load_live_ranking_lookup(tour, dd_root=dd_root, match_df=df_tour)
        static_ht = _load_player_height_map(tour, dd_root=dd_root)
        tour_states, tour_sf_base = _run_tour_state_machine(
            df_tour, tour=tour, as_of_days=as_of_days, rk_map=rk_map, static_ht=static_ht
        )
        all_states.update(tour_states)
        baselines[tour] = tour_sf_base
        del df_tour, rk_map, static_ht, tour_states
        gc.collect()

    return all_states, baselines


# ---------------------------------------------------------------------------
# Exact 2x P1/P2 Mirrored Ridge Fitting & Locked OOS Parity Verification
# ---------------------------------------------------------------------------

def fit_mirrored_ridge_joint(
    X_base: np.ndarray,
    X_ext: np.ndarray,
    y: np.ndarray,
    lam_ext: float = 2000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2x P1/P2 mirrored L2 logistic Ridge matching candidate.py bit-for-bit."""
    sd_b = np.maximum(X_base[:, 2:].std(axis=0), 1e-6)
    sd_e = np.maximum(X_ext.std(axis=0), 1e-6)
    X = np.column_stack([X_base[:, :2], X_base[:, 2:] / sd_b, X_ext / sd_e])
    Xm = np.vstack([X, -X])
    ym = np.concatenate([y, 1.0 - y])

    w0 = np.zeros(X.shape[1], dtype=np.float64)
    w0[0], w0[1] = 0.75, 0.25
    pen = np.empty(X.shape[1], dtype=np.float64)
    pen[:2] = 2.0
    pen[2 : X_base.shape[1]] = 40.0
    pen[X_base.shape[1] :] = float(lam_ext)
    n_eff = float(len(y))
    n_m = float(len(ym))

    def obj(w: np.ndarray) -> float:
        p = _sig_vec(Xm @ w)
        return float(_ll_vec(ym, p).mean() + 0.5 / n_eff * np.sum(pen * (w - w0) ** 2))

    def grad(w: np.ndarray) -> np.ndarray:
        p = _sig_vec(Xm @ w)
        return (Xm.T @ (p - ym)) / n_m + (pen * (w - w0)) / n_eff

    res = minimize(obj, w0, jac=grad, method="BFGS")
    return res.x.astype(np.float64), sd_b.astype(np.float64), sd_e.astype(np.float64)


def fit_baseline_r1_lean(X_base: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit locked baseline R1_v7_Lean weights (used to generate L_base for offset heads)."""
    sd_b = np.maximum(X_base[:, 2:].std(axis=0), 1e-6)
    X = np.column_stack([X_base[:, :2], X_base[:, 2:] / sd_b])
    w0 = np.zeros(X.shape[1], dtype=np.float64)
    w0[0], w0[1] = 0.75, 0.25
    pen = np.ones(X.shape[1], dtype=np.float64)
    pen[:2] = 0.05

    def obj(w: np.ndarray) -> float:
        return float(_ll_vec(y, _sig_vec(X @ w)).mean() + 0.5 * 40.0 / len(y) * np.sum(pen * (w - w0) ** 2))

    res = minimize(obj, w0, method="BFGS")
    return res.x.astype(np.float64), sd_b.astype(np.float64)


def fit_scaled_offset_head(
    L_base: np.ndarray,
    X_ext: np.ndarray,
    sd_e: np.ndarray,
    y: np.ndarray,
    lam_ext: float = 2000.0,
) -> tuple[float, np.ndarray]:
    """Fit 2x mirrored scalar-scaled offset head: alpha_base * L_base + (X_ext / sd_e) @ w_ext."""
    X = np.column_stack([L_base, X_ext / sd_e])
    Xm = np.vstack([X, -X])
    ym = np.concatenate([y, 1.0 - y])
    w0 = np.zeros(X.shape[1], dtype=np.float64)
    w0[0] = 1.0
    pen = np.full(X.shape[1], float(lam_ext), dtype=np.float64)
    pen[0] = 2.0
    n_eff = float(len(y))
    n_m = float(len(ym))

    def obj(w: np.ndarray) -> float:
        p = _sig_vec(Xm @ w)
        return float(_ll_vec(ym, p).mean() + 0.5 / n_eff * np.sum(pen * (w - w0) ** 2))

    def grad(w: np.ndarray) -> np.ndarray:
        p = _sig_vec(Xm @ w)
        return (Xm.T @ (p - ym)) / n_m + (pen * (w - w0)) / n_eff

    res = minimize(obj, w0, jac=grad, method="BFGS")
    return float(res.x[0]), res.x[1:].astype(np.float64)


def fit_pure_offset_head(
    L_base: np.ndarray,
    X_ext: np.ndarray,
    sd_e: np.ndarray,
    y: np.ndarray,
    lam_ext: float = 2000.0,
) -> np.ndarray:
    """Fit 2x mirrored pure additive residual head: 1.0 * L_base + (X_ext / sd_e) @ w_ext."""
    Xs = X_ext / sd_e
    Xm = np.vstack([Xs, -Xs])
    bm = np.concatenate([L_base, -L_base])
    ym = np.concatenate([y, 1.0 - y])
    pen = np.full(Xs.shape[1], float(lam_ext), dtype=np.float64)
    n_eff = float(len(y))
    n_m = float(len(ym))

    def obj(w: np.ndarray) -> float:
        p = _sig_vec(bm + Xm @ w)
        return float(_ll_vec(ym, p).mean() + 0.5 / n_eff * np.sum(pen * w * w))

    def grad(w: np.ndarray) -> np.ndarray:
        p = _sig_vec(bm + Xm @ w)
        return (Xm.T @ (p - ym)) / n_m + (pen * w) / n_eff

    res = minimize(obj, np.zeros(Xs.shape[1], dtype=np.float64), jac=grad, method="BFGS")
    return res.x.astype(np.float64)


def _load_training_matrices(
    wf_path: Path | None = None,
    feat_path: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load 2019-2026 oriented WF table and 64-feature base-layer matrix matching candidate.py."""
    wf_p = wf_path or (SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    bl_p = feat_path or (SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet")
    raw = pd.read_parquet(wf_p)
    raw = raw[raw["year"].between(2019, 2026)].copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values(["date", "tour", "winner_uid", "loser_uid"]).reset_index(drop=True)

    y = raw["y"].to_numpy(dtype=np.float64)
    u1 = np.where(y == 1.0, raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    u2 = np.where(y == 1.0, raw["loser_uid"].astype(str), raw["winner_uid"].astype(str))
    u_lo = np.minimum(u1, u2)
    u_hi = np.maximum(u1, u2)
    orient = np.where(u1 < u2, 1.0, -1.0)[:, None]
    d_str = raw["date"].dt.strftime("%Y-%m-%d").to_numpy()
    t_str = raw["tour"].astype(str).to_numpy()
    pair_keys = pd.Index(d_str + "|" + t_str + "|" + u_lo + "|" + u_hi)

    tbl = pd.read_parquet(bl_p).set_index("pair_key")
    sub = tbl.reindex(pair_keys)[ALL_RAW_DIFF_COLS].fillna(0.0).to_numpy(dtype=np.float64) * orient
    is_wta = (raw["tour"].astype(str).str.lower() == "wta").to_numpy(dtype=np.float64)[:, None]
    idx_brk = ALL_RAW_DIFF_COLS.index("b3_break_prob_skill_diff")
    idx_gkal = ALL_RAW_DIFF_COLS.index("b3_alltier_game_kalman_diff")
    X_ext = np.hstack([sub, is_wta * sub[:, idx_brk : idx_brk + 1], is_wta * sub[:, idx_gkal : idx_gkal + 1]])

    X_base = np.column_stack([
        raw["L_v6"].to_numpy(dtype=np.float64),
        raw["L_m3"].to_numpy(dtype=np.float64),
        raw[AUX_LEAN].fillna(0.0).to_numpy(dtype=np.float64),
    ])
    return raw, X_base, X_ext, y


def fit_and_verify_base_layer_model(
    wf_path: Path | None = None,
    feat_path: Path | None = None,
    lam_ext: float = 2000.0,
    tour_surface_baselines: dict[str, dict[str, dict[str, float]]] | None = None,
    verify_oos: bool = True,
) -> dict[str, Any]:
    """Verify locked 2025-2026 OOS parity (0.588879) then fit full 2019-2026 production JSON."""
    raw, X_base, X_ext, y = _load_training_matrices(wf_path=wf_path, feat_path=feat_path)
    years = raw["year"].to_numpy(dtype=np.int32)

    oos_report: dict[str, Any] = {}
    if verify_oos:
        tr_m = years <= 2024
        ho_m = (years == 2025) | (years == 2026)

        w_b0, sd_b0 = fit_baseline_r1_lean(X_base[tr_m], y[tr_m])
        L_tr_base = np.column_stack([X_base[tr_m, :2], X_base[tr_m, 2:] / sd_b0]) @ w_b0
        L_ho_base = np.column_stack([X_base[ho_m, :2], X_base[ho_m, 2:] / sd_b0]) @ w_b0
        base_ll = float(_ll_vec(y[ho_m], _sig_vec(L_ho_base)).mean())

        w_j, sd_bj, sd_ej = fit_mirrored_ridge_joint(X_base[tr_m], X_ext[tr_m], y[tr_m], lam_ext=lam_ext)
        L_ho_j = np.column_stack([X_base[ho_m, :2], X_base[ho_m, 2:] / sd_bj, X_ext[ho_m] / sd_ej]) @ w_j
        joint_ll = float(_ll_vec(y[ho_m], _sig_vec(L_ho_j)).mean())

        if abs(joint_ll - 0.588879) > 2e-6:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED: got {joint_ll:.6f}, expected 0.588879"
            )

        alpha_s, w_s = fit_scaled_offset_head(L_tr_base, X_ext[tr_m], sd_ej, y[tr_m], lam_ext=lam_ext)
        L_ho_s = alpha_s * L_ho_base + (X_ext[ho_m] / sd_ej) @ w_s
        scaled_ll = float(_ll_vec(y[ho_m], _sig_vec(L_ho_s)).mean())

        w_p = fit_pure_offset_head(L_tr_base, X_ext[tr_m], sd_ej, y[tr_m], lam_ext=lam_ext)
        L_ho_p = L_ho_base + (X_ext[ho_m] / sd_ej) @ w_p
        pure_ll = float(_ll_vec(y[ho_m], _sig_vec(L_ho_p)).mean())

        oos_report = {
            "n_oos": int(ho_m.sum()),
            "baseline_ll": round(base_ll, 6),
            "joint_oos_ll": round(joint_ll, 6),
            "delta_ll": round(joint_ll - base_ll, 6),
            "scaled_offset_oos_ll": round(scaled_ll, 6),
            "scaled_offset_alpha_oos": round(alpha_s, 6),
            "pure_offset_oos_ll": round(pure_ll, 6),
        }

    # Production fit on FULL 2019-2026 matches (lam_ext = 2000.0, exact 2x mirrored Ridge)
    w_full, sd_b_full, sd_e_full = fit_mirrored_ridge_joint(X_base, X_ext, y, lam_ext=lam_ext)
    w_b0_full, sd_b0_full = fit_baseline_r1_lean(X_base, y)
    L_all_base = np.column_stack([X_base[:, :2], X_base[:, 2:] / sd_b0_full]) @ w_b0_full
    alpha_full, w_scaled_full = fit_scaled_offset_head(L_all_base, X_ext, sd_e_full, y, lam_ext=lam_ext)
    w_pure_full = fit_pure_offset_head(L_all_base, X_ext, sd_e_full, y, lam_ext=lam_ext)

    sf_bases = tour_surface_baselines or DEFAULT_TOUR_SURFACE_BASELINES
    model_json: dict[str, Any] = {
        "model_version": "v7.2_base_layer_b5_all64",
        "source_pr": "dropshotverse#91",
        "trained_years": f"{int(years.min())}-{int(years.max())}",
        "n_train_matches": int(len(y)),
        "lam_ext": float(lam_ext),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "locked_oos_2025_2026_verification": oos_report,
        "aux_lean_cols": list(AUX_LEAN),
        "feature_names": list(EXT_FEATURE_NAMES),
        "sd_base": [float(v) for v in sd_b_full],
        "sd_ext": [float(v) for v in sd_e_full],
        "joint_head": {
            "w_base": [float(v) for v in w_full[: X_base.shape[1]]],
            "w_ext": [float(v) for v in w_full[X_base.shape[1] :]],
        },
        "scaled_offset_head": {
            "alpha_base": float(alpha_full),
            "w_ext": [float(v) for v in w_scaled_full],
        },
        "pure_offset_head": {
            "w_ext": [float(v) for v in w_pure_full],
        },
        "tour_surface_baselines": sf_bases,
        "venue_altitude_m": dict(VENUE_ALTITUDE_M),
        "indoor_substrings": list(INDOOR_SUBSTRINGS),
    }
    return model_json


def load_base_layer_model(
    model_path: Path | None = None,
    allow_remote: bool = True,
) -> dict[str, Any] | None:
    """Lazy-load v7_base_layer_model.json (auto-fetching from R2 if absent locally)."""
    global _MODEL_CACHE, _MODEL_CHECKED
    if model_path is None and _MODEL_CHECKED:
        return _MODEL_CACHE

    p = model_path or BASE_LAYER_MODEL_PATH
    if not p.exists() and allow_remote:
        try:
            req = urllib.request.Request(BASE_LAYER_MODEL_R2_URL, headers={"User-Agent": "dropshotverse-v72/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_txt = resp.read().decode("utf-8")
            obj = json.loads(raw_txt)
            if isinstance(obj, dict) and "feature_names" in obj:
                try:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(raw_txt, encoding="utf-8")
                except Exception:
                    pass
                if model_path is None:
                    _MODEL_CACHE = obj
                    _MODEL_CHECKED = True
                return obj
        except Exception:
            if model_path is None:
                _MODEL_CHECKED = True
            return None

    if not p.exists():
        if model_path is None:
            _MODEL_CHECKED = True
        return None

    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or "feature_names" not in obj:
            obj = None
    except Exception:
        obj = None

    if model_path is None:
        _MODEL_CACHE = obj
        _MODEL_CHECKED = True
    return obj


# ---------------------------------------------------------------------------
# Reusable Antisymmetric Matchup Feature Builder & Inference Helper
# ---------------------------------------------------------------------------

def _extract_single_player_eval_state(
    state: dict[str, Any],
    tour: str,
    surf_low: str,
    b_s1in: float,
    b_s2w: float,
    b_spw: float,
    match_ts: pd.Timestamp | None,
    entry_str: str,
) -> dict[str, float]:
    ht_med = 186.0 if tour == "atp" else 173.0
    asof = pd.to_datetime(state.get("ratings_as_of"), errors="coerce")
    if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
        asof = asof.tz_localize(None)
    dt_d = max(0.0, float((match_ts - asof).days)) if (match_ts is not None and pd.notna(match_ts) and pd.notna(asof)) else 0.0

    # B1: layoff, retirement decay, age, entry
    raw_dsl = _f(state.get("bl_days_since_last_comp"), float("nan"))
    if not math.isfinite(raw_dsl):
        raw_dsl = _f(state.get("days_since_last"), 14.0)
    days_off = min(365.0, max(1.0, raw_dsl + dt_d))
    log_days_off = math.log1p(days_off)
    lay60 = 1.0 if days_off > 60.0 else 0.0
    lay120 = 1.0 if days_off > 120.0 else 0.0
    lay_ex = math.log1p(max(0.0, days_off - 35.0))

    first_back_ret = 1.0 if _f(state.get("bl_first_back_ret"), 0.0) >= 0.5 else 0.0
    ds_ret = _f(state.get("bl_days_since_self_ret"), 999.0)
    if dt_d == 0.0 and ("bl_ret_decay_10d" in state) and ("bl_ret_decay_21d" in state) and ("bl_ret_decay_60d" in state):
        ret_d10 = _f(state.get("bl_ret_decay_10d"), 0.0)
        ret_d21 = _f(state.get("bl_ret_decay_21d"), 0.0)
        ret_d60 = _f(state.get("bl_ret_decay_60d"), 0.0)
    else:
        gap_r = ds_ret + dt_d
        if gap_r <= 365.0:
            gr = max(1.0, gap_r)
            ret_d10 = math.exp(-gr / 10.0)
            ret_d21 = math.exp(-gr / 21.0)
            ret_d60 = math.exp(-gr / 60.0)
        else:
            ret_d10 = ret_d21 = ret_d60 = 0.0

    age_raw = _f(state.get("player_age"), float("nan"))
    age_clean = (age_raw + dt_d / 365.25) if math.isfinite(age_raw) else 25.5
    age_z = (age_clean - 26.0) / 5.0

    ent_up = str(entry_str or "").strip().upper()
    entry_pr = 1.0 if ent_up in ("PR", "SR") else 0.0
    entry_wc = 1.0 if ent_up == "WC" else 0.0
    entry_ll = 1.0 if ent_up == "LL" else 0.0
    q_rounds = 2.0 if ent_up == "Q" else 0.0

    # B2: short-window fatigue (decays smoothly to 0 beyond window)
    w3 = math.exp(-dt_d / 3.0) if dt_d <= 3.0 else 0.0
    w3_lin = max(0.0, 1.0 - dt_d / 3.0) if dt_d <= 3.0 else 0.0
    w7_lin = max(0.0, 1.0 - dt_d / 7.0) if dt_d <= 7.0 else 0.0
    min_3d = _f(state.get("bl_mins_3d"), 0.0) * w3
    min_7d = _f(state.get("bl_mins_7d"), 0.0) * w7_lin
    sets_3d = _f(state.get("bl_sets_3d"), 0.0) * w3_lin
    sets_7d = _f(state.get("bl_sets_7d"), 0.0) * w7_lin
    games_7d = _f(state.get("bl_games_7d"), 0.0) * w7_lin
    prior_5set_tb = _f(state.get("bl_prior_5set_tb"), 0.0) if dt_d <= 3.0 else 0.0
    prior_heavy_min = _f(state.get("bl_prior_heavy_min"), 0.0) if dt_d <= 3.0 else 0.0
    prev_wk_deep = _f(state.get("bl_prev_wk_deep"), 0.0) if dt_d <= 10.0 else 0.0
    st_sets = _f(state.get("bl_st_sets"), 0.0) if dt_d <= 5.0 else 0.0
    st_min = _f(state.get("bl_st_min"), 0.0) if dt_d <= 5.0 else 0.0

    # B3: serve/return EWM + coupled Kalman + all-tier game Kalman + rank momentum
    s1_in = _f(state.get("bl_ewm_s1_in"), 0.0)
    s1_won = _f(state.get("bl_ewm_s1_won"), 0.0)
    s2_won = _f(state.get("bl_ewm_s2_won"), 0.0)
    ace_rate = _f(state.get("bl_ewm_ace_rate"), 0.0)
    df_rate = _f(state.get("bl_ewm_df_rate"), 0.0)
    rpw = _f(state.get("bl_ewm_rpw"), 0.0)
    r1_won = _f(state.get("bl_ewm_r1_won"), 0.0)
    r2_won = _f(state.get("bl_ewm_r2_won"), 0.0)

    bps_n = _f(state.get("bl_bp_saved_num"), 0.0)
    bps_d = _f(state.get("bl_bp_saved_den"), 0.0)
    bpc_n = _f(state.get("bl_bp_conv_num"), 0.0)
    bpc_d = _f(state.get("bl_bp_conv_den"), 0.0)
    bp_saved = (bps_n + 12.0 * b_spw) / (bps_d + 12.0) - b_spw
    bp_conv = (bpc_n + 12.0 * (1.0 - b_spw)) / (bpc_d + 12.0) - (1.0 - b_spw)

    kal_s = _f(state.get("bl_kal_s"), 0.0) + 0.5 * _f(state.get(f"bl_kal_s_{surf_low}"), 0.0)
    kal_r = _f(state.get("bl_kal_r"), 0.0) + 0.5 * _f(state.get(f"bl_kal_r_{surf_low}"), 0.0)
    kal_s1 = _f(state.get("bl_kal_s1"), 0.0)
    kal_r1 = _f(state.get("bl_kal_r1"), 0.0)
    kal_s2 = _f(state.get("bl_kal_s2"), 0.0)
    kal_r2 = _f(state.get("bl_kal_r2"), 0.0)

    hold_prob = p_hold_exact(b_spw + kal_s)
    break_prob = 1.0 - p_hold_exact(b_spw - kal_r)
    serve_dom = kal_s + kal_r

    s1_in_abs = max(0.40, min(0.82, b_s1in + s1_in))
    s2w_abs = max(0.30, min(0.70, b_s2w + s2_won))
    sec_vuln = (1.0 - s1_in_abs) * (1.0 - s2w_abs)

    ht_raw = _f(state.get("bl_height_cm"), float("nan"))
    ht_clean = ht_raw if (math.isfinite(ht_raw) and 145.0 <= ht_raw <= 220.0) else ht_med

    return {
        "first_back_ret": first_back_ret,
        "ret_d10": ret_d10,
        "ret_d21": ret_d21,
        "ret_d60": ret_d60,
        "log_days_off": log_days_off,
        "lay60": lay60,
        "lay120": lay120,
        "lay_ex": lay_ex,
        "lay60_x_age": lay60 * age_z,
        "lay120_x_age": lay120 * age_z,
        "log_days_off_x_age": (log_days_off - 2.3) * age_z,
        "age": age_clean,
        "entry_pr": entry_pr,
        "entry_wc": entry_wc,
        "entry_ll": entry_ll,
        "min_3d": min_3d,
        "min_7d": min_7d,
        "sets_3d": sets_3d,
        "sets_7d": sets_7d,
        "games_7d": games_7d,
        "prior_5set_tb": prior_5set_tb,
        "prior_heavy_min": prior_heavy_min,
        "q_rounds": q_rounds,
        "st_sets": st_sets,
        "st_min": st_min,
        "prev_wk_deep": prev_wk_deep,
        "s1_in": s1_in,
        "s1_won": s1_won,
        "s2_won": s2_won,
        "ace_rate": ace_rate,
        "df_rate": df_rate,
        "bp_saved": bp_saved,
        "rpw": rpw,
        "r1_won": r1_won,
        "r2_won": r2_won,
        "bp_conv": bp_conv,
        "kal_S": kal_s,
        "kal_R": kal_r,
        "kal_S1": kal_s1,
        "kal_R1": kal_r1,
        "kal_S2": kal_s2,
        "kal_R2": kal_r2,
        "hold_prob": hold_prob,
        "break_prob": break_prob,
        "serve_dom": serve_dom,
        "sec_vuln": sec_vuln,
        "s1_in_abs": s1_in_abs,
        "kal_G": _f(state.get("bl_kal_g"), 0.0),
        "rank_mom_90d": _f(state.get("bl_rank_mom_90d"), 0.0),
        "rank_mom_180d": _f(state.get("bl_rank_mom_180d"), 0.0),
        "career_best_lpts": _f(state.get("bl_career_best_lpts"), 0.0),
        "off_career_peak": _f(state.get("bl_off_career_peak"), 0.0),
        "ht": ht_clean,
        "indoor_perf": _f(state.get("bl_indoor_perf"), 0.0),
        "alt_perf": _f(state.get("bl_alt_perf"), 0.0),
    }


def build_matchup_base_layer_features(
    p1_state: dict[str, Any],
    p2_state: dict[str, Any],
    surface: str = "Hard",
    is_indoor: bool | float = False,
    altitude_m: float = 0.0,
    tourney_cpi: float = 0.0,
    *,
    tour: str | None = None,
    best_of: int = 3,
    match_date: str | pd.Timestamp | None = None,
    p1_entry: str = "",
    p2_entry: str = "",
    tour_surface_baselines: dict[str, dict[str, dict[str, float]]] | None = None,
) -> np.ndarray:
    """Build exact 64-element antisymmetric B1-B4 feature vector aligned to EXT_FEATURE_NAMES."""
    t_key = str(tour or p1_state.get("tour") or p2_state.get("tour") or "atp").strip().lower()
    if t_key not in ("atp", "wta"):
        t_key = "atp"
    s_low = str(surface or "Hard").strip().lower()
    if s_low not in ("hard", "clay", "grass"):
        s_low = "hard"

    sf_bases = tour_surface_baselines or DEFAULT_TOUR_SURFACE_BASELINES
    b_map = (sf_bases.get(t_key) or DEFAULT_TOUR_SURFACE_BASELINES[t_key]).get(
        s_low, DEFAULT_TOUR_SURFACE_BASELINES[t_key]["hard"]
    )
    b_s1in = _f(b_map.get("s1_in"), 0.62)
    b_s1w = _f(b_map.get("s1_won"), 0.725 if t_key == "atp" else 0.655)
    b_s2w = _f(b_map.get("s2_won"), 0.515 if t_key == "atp" else 0.465)
    b_spw = _f(b_map.get("spw"), 0.640 if t_key == "atp" else 0.575)

    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else None
    if m_ts is not None and pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)

    s1 = _extract_single_player_eval_state(p1_state, t_key, s_low, b_s1in, b_s2w, b_spw, m_ts, p1_entry)
    s2 = _extract_single_player_eval_state(p2_state, t_key, s_low, b_s1in, b_s2w, b_spw, m_ts, p2_entry)

    p_spw_1_vs_2 = (
        s1["s1_in_abs"] * max(0.25, min(0.92, b_s1w + s1["kal_S1"] - s2["kal_R1"]))
        + (1.0 - s1["s1_in_abs"]) * max(0.20, min(0.85, b_s2w + s1["kal_S2"] - s2["kal_R2"]))
    )
    p_spw_2_vs_1 = (
        s2["s1_in_abs"] * max(0.25, min(0.92, b_s1w + s2["kal_S1"] - s1["kal_R1"]))
        + (1.0 - s2["s1_in_abs"]) * max(0.20, min(0.85, b_s2w + s2["kal_S2"] - s1["kal_R2"]))
    )
    p_1_blend = 0.5 * p_spw_1_vs_2 + 0.5 * max(0.25, min(0.90, b_spw + s1["kal_S"] - s2["kal_R"]))
    p_2_blend = 0.5 * p_spw_2_vs_1 + 0.5 * max(0.25, min(0.90, b_spw + s2["kal_S"] - s1["kal_R"]))

    matchup_spw_diff = p_1_blend - p_2_blend
    matchup_logit = p_match_logit_exact(p_1_blend, p_2_blend, int(best_of))
    sec_matchup_diff = (1.0 - s2["s1_in_abs"]) * s1["r2_won"] - (1.0 - s1["s1_in_abs"]) * s2["r2_won"]

    elev_m = max(0.0, _f(altitude_m, 0.0))
    elev_km = elev_m / 1000.0
    high_alt = 1.0 if elev_m >= 500.0 else 0.0
    is_ind = 1.0 if (bool(is_indoor) if isinstance(is_indoor, bool) else _f(is_indoor, 0.0) >= 0.5) else 0.0
    t_cpi = _f(tourney_cpi, 0.0)

    kal_s_diff = s1["kal_S"] - s2["kal_S"]
    kal_r_diff = s1["kal_R"] - s2["kal_R"]
    ace_diff = s1["ace_rate"] - s2["ace_rate"]
    hold_diff = s1["hold_prob"] - s2["hold_prob"]
    break_diff = s1["break_prob"] - s2["break_prob"]
    gkal_diff = s1["kal_G"] - s2["kal_G"]
    ht_diff = (s1["ht"] - s2["ht"]) / 10.0
    is_wta = 1.0 if t_key == "wta" else 0.0

    vals = [
        # B1 (15)
        s1["first_back_ret"] - s2["first_back_ret"],
        s1["ret_d10"] - s2["ret_d10"],
        s1["ret_d21"] - s2["ret_d21"],
        s1["ret_d60"] - s2["ret_d60"],
        s1["log_days_off"] - s2["log_days_off"],
        s1["lay60"] - s2["lay60"],
        s1["lay120"] - s2["lay120"],
        s1["lay_ex"] - s2["lay_ex"],
        s1["lay60_x_age"] - s2["lay60_x_age"],
        s1["lay120_x_age"] - s2["lay120_x_age"],
        s1["log_days_off_x_age"] - s2["log_days_off_x_age"],
        s1["age"] - s2["age"],
        s1["entry_pr"] - s2["entry_pr"],
        s1["entry_wc"] - s2["entry_wc"],
        s1["entry_ll"] - s2["entry_ll"],
        # B2 (11)
        s1["min_3d"] - s2["min_3d"],
        s1["min_7d"] - s2["min_7d"],
        s1["sets_3d"] - s2["sets_3d"],
        s1["sets_7d"] - s2["sets_7d"],
        s1["games_7d"] - s2["games_7d"],
        s1["prior_5set_tb"] - s2["prior_5set_tb"],
        s1["prior_heavy_min"] - s2["prior_heavy_min"],
        s1["q_rounds"] - s2["q_rounds"],
        s1["st_sets"] - s2["st_sets"],
        s1["st_min"] - s2["st_min"],
        s1["prev_wk_deep"] - s2["prev_wk_deep"],
        # B3 (22)
        s1["s1_in"] - s2["s1_in"],
        s1["s1_won"] - s2["s1_won"],
        s1["s2_won"] - s2["s2_won"],
        ace_diff,
        s1["df_rate"] - s2["df_rate"],
        s1["bp_saved"] - s2["bp_saved"],
        s1["rpw"] - s2["rpw"],
        s1["r1_won"] - s2["r1_won"],
        s1["r2_won"] - s2["r2_won"],
        s1["bp_conv"] - s2["bp_conv"],
        hold_diff,
        break_diff,
        s1["serve_dom"] - s2["serve_dom"],
        s1["sec_vuln"] - s2["sec_vuln"],
        sec_matchup_diff,
        matchup_spw_diff,
        matchup_logit,
        gkal_diff,
        s1["rank_mom_90d"] - s2["rank_mom_90d"],
        s1["rank_mom_180d"] - s2["rank_mom_180d"],
        s1["career_best_lpts"] - s2["career_best_lpts"],
        s1["off_career_peak"] - s2["off_career_peak"],
        # B4 (14)
        ht_diff,
        kal_s_diff * is_ind,
        ace_diff * is_ind,
        hold_diff * is_ind,
        kal_s_diff * high_alt,
        ace_diff * elev_km,
        kal_s_diff * t_cpi,
        ace_diff * t_cpi,
        kal_r_diff * t_cpi,
        ht_diff * is_ind,
        ht_diff * high_alt,
        ht_diff * t_cpi,
        (s1["indoor_perf"] - s2["indoor_perf"]) * is_ind,
        (s1["alt_perf"] - s2["alt_perf"]) * high_alt,
        # WTA interactions (2)
        is_wta * break_diff,
        is_wta * gkal_diff,
    ]
    arr = np.asarray(vals, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr


def predict_base_layer_logit_offset(
    p1_state: dict[str, Any] | None,
    p2_state: dict[str, Any] | None,
    surface: str = "Hard",
    is_indoor: bool | float = False,
    altitude_m: float = 0.0,
    tourney_cpi: float = 0.0,
    model_json: dict[str, Any] | None = None,
    *,
    tour: str | None = None,
    best_of: int = 3,
    match_date: str | pd.Timestamp | None = None,
    p1_entry: str = "",
    p2_entry: str = "",
    base_logit: float | None = None,
    mode: str = "auto",
) -> float:
    """Compute exact antisymmetric 64-feature base-layer logit offset.

    Guarantees:
      - Exact antisymmetry: offset(A, B) == -offset(B, A) to machine precision.
      - Zero NaNs: all missing/non-finite inputs safely imputed.
      - Graceful fallback to 0.0 if model_json is None or either player is unseen.

    Modes:
      - 'joint_ext': raw 64-feature dot product `(x_ext / sd_ext) @ joint_head.w_ext`
                     (for callers applying `joint_head.w_base` on `[L_v6, L_m3, AUX_LEAN]`).
      - 'scaled'   : `(alpha_base - 1.0) * base_logit + (x_ext / sd_ext) @ scaled_offset_head.w_ext`
                     (so `base_logit + offset` matches the joint model to 0.00001 LL).
      - 'pure'     : `(x_ext / sd_ext) @ pure_offset_head.w_ext` (pure additive offset onto 1.0 * base_logit).
      - 'auto'     : 'scaled' when finite `base_logit` is supplied, else 'pure'.
    """
    if not isinstance(model_json, dict):
        return 0.0
    if not has_base_layer_state(p1_state) or not has_base_layer_state(p2_state):
        return 0.0
    assert p1_state is not None and p2_state is not None

    sd_ext = np.asarray(model_json.get("sd_ext") or [], dtype=np.float64)
    if len(sd_ext) != len(EXT_FEATURE_NAMES):
        return 0.0
    sd_ext = np.maximum(sd_ext, 1e-6)

    x_ext = build_matchup_base_layer_features(
        p1_state,
        p2_state,
        surface=surface,
        is_indoor=is_indoor,
        altitude_m=altitude_m,
        tourney_cpi=tourney_cpi,
        tour=tour,
        best_of=best_of,
        match_date=match_date,
        p1_entry=p1_entry,
        p2_entry=p2_entry,
        tour_surface_baselines=model_json.get("tour_surface_baselines"),
    )
    x_std = x_ext / sd_ext

    eff_mode = mode
    if eff_mode == "auto":
        eff_mode = "scaled" if (base_logit is not None and math.isfinite(float(base_logit))) else "pure"

    if eff_mode == "joint_ext":
        w_ext = np.asarray((model_json.get("joint_head") or {}).get("w_ext") or [], dtype=np.float64)
        if len(w_ext) != len(EXT_FEATURE_NAMES):
            return 0.0
        out = float(np.dot(x_std, w_ext))
    elif eff_mode == "scaled":
        sh = model_json.get("scaled_offset_head") or {}
        w_ext = np.asarray(sh.get("w_ext") or [], dtype=np.float64)
        alpha = _f(sh.get("alpha_base"), 1.0)
        if len(w_ext) != len(EXT_FEATURE_NAMES):
            return 0.0
        bl_v = _f(base_logit, 0.0)
        out = (alpha - 1.0) * bl_v + float(np.dot(x_std, w_ext))
    else:
        w_ext = np.asarray((model_json.get("pure_offset_head") or {}).get("w_ext") or [], dtype=np.float64)
        if len(w_ext) != len(EXT_FEATURE_NAMES):
            return 0.0
        out = float(np.dot(x_std, w_ext))

    if not math.isfinite(out):
        return 0.0
    return float(max(-2.5, min(2.5, out)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit, verify, and export v7_base_layer_model.json.")
    ap.add_argument("--no-verify-oos", action="store_true", help="Skip locked 2025-2026 OOS parity verification.")
    ap.add_argument("--lam-ext", type=float, default=2000.0)
    ap.add_argument("--out", type=Path, default=BASE_LAYER_MODEL_PATH)
    args = ap.parse_args()

    t0 = time.time()
    print("=== Fitting & Verifying Dropshotverse 64-Feature Causal Base-Layer Model ===", flush=True)
    _, sf_bases = compute_live_base_layer_states(dd_root=DD)
    model_json = fit_and_verify_base_layer_model(
        lam_ext=args.lam_ext,
        tour_surface_baselines=sf_bases,
        verify_oos=not args.no_verify_oos,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    ver = model_json.get("locked_oos_2025_2026_verification") or {}
    print(f"  Verified locked 2025-2026 OOS: {ver}", flush=True)
    print(
        f"  Wrote {args.out} ({args.out.stat().st_size:,} bytes, "
        f"{len(model_json['feature_names'])} features, n_train={model_json['n_train_matches']:,}) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
