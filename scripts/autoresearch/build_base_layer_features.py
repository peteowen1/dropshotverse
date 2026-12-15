#!/usr/bin/env python3
"""Strictly Causal Base-Layer Tennis Feature Builder (2015-2026 -> 2019-2026 output).

Builds four orthogonal upstream base-layer signal families from the FULL multi-tier
raw Sackmann ATP + WTA archive (Main + Qual/Chall + Futures + WTA Qual/ITF,
KEEPING retirements and walkovers!) plus official weekly ATP/WTA rankings:

  B1 - Injury / Retirement-Return Layoff, Age Curves & Entry Status
  B2 - Intra-Tournament & Short-Window Fatigue (All Tiers, Sets/Games/Marathons/Qualies)
  B3 - Serve / Return Quality Coupled Kalman & Surface-Adjusted EWM Decomposition
       + All-Tier Game-Share Kalman + Official Ranking Momentum
  B4 - Venue Environment (Altitude, Indoor/Outdoor, Prior-Year CPI) & Style Interactions

Strict Anti-Leakage Guarantees:
  1. Cross-tournament state flushes ONLY when `date` strictly advances (`d > prev_d`).
  2. Intra-tournament state (including Q1..Q5 -> main draw) flushes ONLY when
     `round_ord` strictly advances (`ro > prev_ro`) within the same `(d, tkey_norm)`.
  3. Tournament CPI uses strictly prior calendar years (`prev_year < cur_year`).
  4. Weekly ranking momentum uses strictly prior ranking snapshots (`rank_date < match_date`).
  5. Output is stored strictly outcome-blind, keyed by unordered pair
     `pair_key = f"{date_str}|{tour}|{min_uid}|{max_uid}"` with ZERO winner/loser
     columns. Every diff feature equals `state(uid_lo) - state(uid_hi)`, so orienting
     to Side A vs Side B in `candidate.py` multiplies by `+1` if `uA < uB` else `-1`.
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = REPO_ROOT / "dropshotdata" / "raw" / "github"
SCRATCH_DIR = REPO_ROOT / "dropshotdata" / "tune_scratch"
OUT_PATH = SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet"

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

# Curated static venue altitude (meters above sea level) for venues >= 350m.
# Keys are lowercase substrings matched longest-first against tourney_name.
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

# Curated static indoor tournament substrings (strictly pre-match venue metadata).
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

# Extra tour+surface indoor cases: Stuttgart WTA (Indoor Clay), Lyon WTA (Indoor Hard)
INDOOR_TOUR_SURF_EXACT: set[tuple[str, str, str]] = {
    ("wta", "stuttgart", "clay"),
    ("wta", "lyon", "hard"),
    ("atp", "new york", "hard"),
}

_ALT_ITEMS = sorted(VENUE_ALTITUDE_M.items(), key=lambda kv: -len(kv[0]))
_SET_RE = re.compile(r"^(\d+)-(\d+)(?:\((\d+)\))?$")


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

    # Standard-atmosphere air density carry excess: 1.225 / rho(elev) - 1.0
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
        # Handle super-tiebreak set like [10-8] or 10-8 as 1 game each for game counts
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
    # Win in 4, 5, or 6 points + reach deuce (3-3) and win from deuce
    deuce_win = (p * p) / max(p * p + q * q, 1e-12)
    return p4 * (1.0 + 4.0 * q + 10.0 * q * q) + 20.0 * (p * p * p) * (q * q * q) * deuce_win


def p_tiebreak_exact(p_a: float, p_b: float, target: int = 7) -> float:
    """Exact DP probability Player A wins a tiebreak (serving first, alternating 1-2-2-2...)."""
    pa = max(0.05, min(0.95, float(p_a)))
    pb = max(0.05, min(0.95, float(p_b)))
    # Serve schedule: point k (0-indexed): A serves if ((k + 1) // 2) % 2 == 0
    dp = np.zeros((target + 1, target + 1), dtype=np.float64)
    # From (target-1, target-1) deuce (2-point mini-cycle: 1 serve each)
    # Probability A wins a 2-point block (A serves 1, B serves 1):
    # A wins both = pa * (1 - pb); B wins both = (1 - pa) * pb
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
    # DP over games (i, j) up to 6-6; server alternates every game (symmetrize over who serves first)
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


def load_ranking_lookup(tour: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load official weekly ATP/WTA rankings (2000-2026) into per-uid sorted arrays.

    Returns dict[uid -> (days_arr_int32, log_pts_arr_float32, cummax_lpts_float32)].
    """
    tdir = RAW_DIR / tour
    files = [
        tdir / f"{tour}_rankings_00s.csv",
        tdir / f"{tour}_rankings_10s.csv",
        tdir / f"{tour}_rankings_20s.csv",
        tdir / f"{tour}_rankings_current.csv",
    ]
    parts = []
    for fp in files:
        if not fp.exists():
            continue
        d = pd.read_csv(fp, usecols=["ranking_date", "player", "points"], low_memory=False)
        parts.append(d)
    if not parts:
        return {}
    rk = pd.concat(parts, ignore_index=True)
    rk["dt"] = pd.to_datetime(rk["ranking_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    rk["pts"] = pd.to_numeric(rk["points"], errors="coerce")
    rk = rk.dropna(subset=["dt", "player", "pts"]).copy()
    rk = rk[rk["pts"] > 0].copy()
    rk["days"] = (rk["dt"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    rk["uid"] = tour + ":" + rk["player"].astype(str).str.replace(r"\.0$", "", regex=True)
    rk = rk.sort_values(["uid", "days"]).drop_duplicates(["uid", "days"], keep="last")

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for uid, grp in rk.groupby("uid", sort=False):
        lp = np.log1p(grp["pts"].to_numpy(dtype=np.float64)).astype(np.float32)
        cmax = np.maximum.accumulate(lp).astype(np.float32)
        out[str(uid)] = (
            grp["days"].to_numpy(dtype=np.int32),
            lp,
            cmax,
        )
    return out


def query_rank_momentum(
    rk_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    uid: str,
    cur_day: int,
) -> tuple[float, float, float, float, float, float]:
    """Strictly causal (< cur_day) ranking trajectory & career-peak features.

    Returns (mom_90d, mom_180d, off_peak_365d, career_best_lpts, off_career_peak, peak_2yr_lpts).
    """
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


def load_all_tiers_tour(tour: str, min_year: int = 2015, max_year: int = 2026) -> pd.DataFrame:
    """Load ALL tiers for a tour (Main + Qual/Chall + Futures / WTA Qual/ITF), keeping RET & W/O."""
    use_cols = {
        "tourney_id", "tourney_name", "surface", "tourney_level", "tourney_date",
        "match_num", "round", "score", "best_of", "minutes",
        "winner_id", "winner_entry", "winner_age", "winner_ht", "winner_hand",
        "winner_rank", "winner_rank_points",
        "loser_id", "loser_entry", "loser_age", "loser_ht", "loser_hand",
        "loser_rank", "loser_rank_points",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    }
    tdir = RAW_DIR / tour
    parts: list[pd.DataFrame] = []
    for yr in range(min_year, max_year + 1):
        pats = (
            [(f"atp_matches_{yr}.csv", "main", 0),
             (f"atp_matches_qual_chall_{yr}.csv", "chall", 1),
             (f"atp_matches_futures_{yr}.csv", "futures", 2)]
            if tour == "atp"
            else [(f"wta_matches_{yr}.csv", "main", 0),
                  (f"wta_matches_qual_itf_{yr}.csv", "lower", 1)]
        )
        for pat, tier, prio in pats:
            fp = tdir / pat
            if not fp.exists():
                continue
            d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
            if d.empty:
                continue
            d["src_tier"] = tier
            d["src_prio"] = prio
            parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df["tour"] = tour
    df["date"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date", "winner_id", "loser_id"]).copy()
    df["year"] = df["date"].dt.year.astype(int)
    df["days"] = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")

    df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["winner_uid"] = tour + ":" + df["w_id"]
    df["loser_uid"] = tour + ":" + df["l_id"]

    df["surface_clean"] = df["surface"].fillna("Hard").astype(str).str.strip().str.title()
    df.loc[~df["surface_clean"].isin(["Hard", "Clay", "Grass", "Carpet"]), "surface_clean"] = "Hard"
    df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper().replace({"F": "F"})
    df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(np.int32)
    df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(np.int32)
    df["best_of_i"] = pd.to_numeric(df.get("best_of"), errors="coerce").fillna(3).astype(np.int32)
    df["minutes_f"] = pd.to_numeric(df.get("minutes"), errors="coerce")

    df["tname_clean"] = df["tourney_name"].fillna("").astype(str).str.strip().str.lower()
    df["tkey_norm"] = [_norm_tkey(n, ds) for n, ds in zip(df["tourney_name"], df["date_str"])]
    df["tname_base"] = [re.sub(r"\s+(q|qual|qualifying)$", "", s).strip() for s in df["tname_clean"]]

    df["w_entry"] = df.get("winner_entry", pd.Series("", index=df.index)).fillna("").astype(str).str.strip().str.upper()
    df["l_entry"] = df.get("loser_entry", pd.Series("", index=df.index)).fillna("").astype(str).str.strip().str.upper()
    df["w_age"] = pd.to_numeric(df.get("winner_age"), errors="coerce")
    df["l_age"] = pd.to_numeric(df.get("loser_age"), errors="coerce")
    df["w_ht"] = pd.to_numeric(df.get("winner_ht"), errors="coerce")
    df["l_ht"] = pd.to_numeric(df.get("loser_ht"), errors="coerce")
    df["w_hand"] = df.get("winner_hand", pd.Series("R", index=df.index)).fillna("R").astype(str).str.strip().str.upper()
    df["l_hand"] = df.get("loser_hand", pd.Series("R", index=df.index)).fillna("R").astype(str).str.strip().str.upper()

    # Deduplicate cross-file duplicates (prefer main > chall/lower > futures)
    df = df.sort_values(["days", "tkey_norm", "round_ord", "mnum", "src_prio"], kind="mergesort")
    df = df.drop_duplicates(subset=["days", "winner_uid", "loser_uid", "round_str"], keep="first")
    # Strict chronological sort for single-pass state machine
    df = df.sort_values(["days", "tkey_norm", "round_ord", "mnum"], kind="mergesort").reset_index(drop=True)
    return df


def compute_prior_year_cpi(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly prior-year-only Tournament CPI (ace + spw + tb_rate shrunk to surface prior).

    Returns (tourney_cpi, surf_base_spw) arrays aligned to `df`.
    """
    main_mask = (df["src_prio"] == 0).to_numpy()
    w_sv = pd.to_numeric(df["w_svpt"], errors="coerce").fillna(0.0).to_numpy()
    l_sv = pd.to_numeric(df["l_svpt"], errors="coerce").fillna(0.0).to_numpy()
    w_ac = pd.to_numeric(df["w_ace"], errors="coerce").fillna(0.0).to_numpy()
    l_ac = pd.to_numeric(df["l_ace"], errors="coerce").fillna(0.0).to_numpy()
    w_wn = (
        pd.to_numeric(df["w_1stWon"], errors="coerce").fillna(0.0).to_numpy()
        + pd.to_numeric(df["w_2ndWon"], errors="coerce").fillna(0.0).to_numpy()
    )
    l_wn = (
        pd.to_numeric(df["l_1stWon"], errors="coerce").fillna(0.0).to_numpy()
        + pd.to_numeric(df["l_2ndWon"], errors="coerce").fillna(0.0).to_numpy()
    )
    has_sv = main_mask & (w_sv >= 15.0) & (l_sv >= 15.0)

    # Parse tiebreak counts & sets for CPI tiebreak rate
    n_sets = np.zeros(len(df), dtype=np.float64)
    n_tbs = np.zeros(len(df), dtype=np.float64)
    for i, (sc, bo) in enumerate(zip(df["score"].values, df["best_of_i"].values)):
        if main_mask[i]:
            ns, _, _, ntb, _, iret, iwo = parse_score_full(sc, int(bo))
            if not iwo and not iret and ns > 0:
                n_sets[i] = float(ns)
                n_tbs[i] = float(ntb)

    tmp = pd.DataFrame({
        "tname_base": df["tname_base"].values,
        "surface": df["surface_clean"].values,
        "year": df["year"].values,
        "svpt": np.where(has_sv, w_sv + l_sv, 0.0),
        "ace": np.where(has_sv, w_ac + l_ac, 0.0),
        "won": np.where(has_sv, w_wn + l_wn, 0.0),
        "sets": n_sets,
        "tbs": n_tbs,
    })

    # Surface-level strictly prior years
    sf_yr = tmp.groupby(["surface", "year"], as_index=False)[["svpt", "ace", "won", "sets", "tbs"]].sum()
    sf_yr = sf_yr.sort_values(["surface", "year"])
    for c in ("svpt", "ace", "won", "sets", "tbs"):
        sf_yr[f"c_{c}"] = sf_yr.groupby("surface")[c].cumsum() - sf_yr[c]
    sf_yr["sf_ace"] = np.where(sf_yr["c_svpt"] > 100, sf_yr["c_ace"] / sf_yr["c_svpt"], 0.065)
    sf_yr["sf_spw"] = np.where(sf_yr["c_svpt"] > 100, sf_yr["c_won"] / sf_yr["c_svpt"], 0.61)
    sf_yr["sf_tb"] = np.where(sf_yr["c_sets"] > 20, sf_yr["c_tbs"] / sf_yr["c_sets"], 0.16)

    # Tournament-level strictly prior years
    tn_yr = tmp.groupby(["tname_base", "surface", "year"], as_index=False)[["svpt", "ace", "won", "sets", "tbs"]].sum()
    tn_yr = tn_yr.sort_values(["tname_base", "surface", "year"])
    for c in ("svpt", "ace", "won", "sets", "tbs"):
        tn_yr[f"t_{c}"] = tn_yr.groupby(["tname_base", "surface"])[c].cumsum() - tn_yr[c]
    tn_yr = tn_yr.merge(sf_yr[["surface", "year", "sf_ace", "sf_spw", "sf_tb"]], on=["surface", "year"], how="left")

    pseudo_pts = 3500.0
    pseudo_sets = 80.0
    ace_idx = (tn_yr["t_ace"] + pseudo_pts * tn_yr["sf_ace"]) / (tn_yr["t_svpt"] + pseudo_pts)
    spw_idx = (tn_yr["t_won"] + pseudo_pts * tn_yr["sf_spw"]) / (tn_yr["t_svpt"] + pseudo_pts)
    tb_idx = (tn_yr["t_tbs"] + pseudo_sets * tn_yr["sf_tb"]) / (tn_yr["t_sets"] + pseudo_sets)

    # Composite Court Pace Index (standardized excess over tour-surface baseline)
    tn_yr["tourney_cpi"] = (
        (ace_idx - tn_yr["sf_ace"]) * 18.0
        + (spw_idx - tn_yr["sf_spw"]) * 10.0
        + (tb_idx - tn_yr["sf_tb"]) * 4.0
    )

    m = tmp[["tname_base", "surface", "year"]].merge(
        tn_yr[["tname_base", "surface", "year", "tourney_cpi", "sf_spw"]].drop_duplicates(["tname_base", "surface", "year"]),
        on=["tname_base", "surface", "year"],
        how="left",
    )
    return (
        m["tourney_cpi"].fillna(0.0).to_numpy(dtype=np.float64),
        m["sf_spw"].fillna(0.61).to_numpy(dtype=np.float64),
    )


def build_tour_causal_features(tour: str, wf_keys: set[str]) -> pd.DataFrame:
    """Run single-pass strictly causal state machine for one tour (ATP or WTA)."""
    t0 = time.time()
    print(f"[{tour.upper()}] Loading all-tier match history (2015-2026) & weekly rankings...", flush=True)
    df = load_all_tiers_tour(tour, min_year=2015, max_year=2026)
    rk_map = load_ranking_lookup(tour)
    cpi_arr, sf_spw_arr = compute_prior_year_cpi(df)
    n = len(df)
    print(f"[{tour.upper()}] Loaded {n:,} total matches across all tiers ({(df['src_prio']==0).sum():,} main).", flush=True)

    # Tour defaults for height & serve baselines
    ht_med = 186.0 if tour == "atp" else 173.0
    base_s1_in_def = 0.62 if tour == "atp" else 0.615
    base_s1_won_def = 0.725 if tour == "atp" else 0.655
    base_s2_won_def = 0.515 if tour == "atp" else 0.465
    base_ace_def = 0.080 if tour == "atp" else 0.042
    base_df_def = 0.040 if tour == "atp" else 0.052
    base_spw_def = 0.640 if tour == "atp" else 0.575

    # Pre-extract numpy arrays for fast inner loop
    days = df["days"].to_numpy(dtype=np.int32)
    years = df["year"].to_numpy(dtype=np.int32)
    date_strs = df["date_str"].to_numpy()
    tkeys = df["tkey_norm"].to_numpy()
    tnames = df["tourney_name"].to_numpy()
    surfs = df["surface_clean"].to_numpy()
    rords = df["round_ord"].to_numpy(dtype=np.int32)
    bos = df["best_of_i"].to_numpy(dtype=np.int32)
    sprios = df["src_prio"].to_numpy(dtype=np.int32)
    mins = df["minutes_f"].to_numpy(dtype=np.float64)
    wu = df["winner_uid"].to_numpy()
    lu = df["loser_uid"].to_numpy()
    went = df["w_entry"].to_numpy()
    lent = df["l_entry"].to_numpy()
    wage = df["w_age"].to_numpy(dtype=np.float64)
    lage = df["l_age"].to_numpy(dtype=np.float64)
    wht = df["w_ht"].to_numpy(dtype=np.float64)
    lht = df["l_ht"].to_numpy(dtype=np.float64)
    whand = df["w_hand"].to_numpy()
    lhand = df["l_hand"].to_numpy()
    scores = df["score"].to_numpy()

    w_svpt = pd.to_numeric(df["w_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    l_svpt = pd.to_numeric(df["l_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    w_ace = pd.to_numeric(df["w_ace"], errors="coerce").to_numpy(dtype=np.float64)
    l_ace = pd.to_numeric(df["l_ace"], errors="coerce").to_numpy(dtype=np.float64)
    w_df = pd.to_numeric(df["w_df"], errors="coerce").to_numpy(dtype=np.float64)
    l_df = pd.to_numeric(df["l_df"], errors="coerce").to_numpy(dtype=np.float64)
    w_1in = pd.to_numeric(df["w_1stIn"], errors="coerce").to_numpy(dtype=np.float64)
    l_1in = pd.to_numeric(df["l_1stIn"], errors="coerce").to_numpy(dtype=np.float64)
    w_1w = pd.to_numeric(df["w_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_1w = pd.to_numeric(df["l_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    w_2w = pd.to_numeric(df["w_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_2w = pd.to_numeric(df["l_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    w_bps = pd.to_numeric(df["w_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    l_bps = pd.to_numeric(df["l_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    w_bpf = pd.to_numeric(df["w_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)
    l_bpf = pd.to_numeric(df["l_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)

    # Venue env pre-lookup
    elev_arr = np.zeros(n, dtype=np.float64)
    indoor_arr = np.zeros(n, dtype=np.float64)
    carry_arr = np.zeros(n, dtype=np.float64)
    env_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
    for i in range(n):
        key_e = (str(tnames[i]), str(surfs[i]))
        ev = env_cache.get(key_e)
        if ev is None:
            ev = lookup_venue_env(tour, key_e[0], key_e[1])
            env_cache[key_e] = ev
        elev_arr[i], indoor_arr[i], carry_arr[i] = ev

    # Strictly causal expanding tour-surface stat baselines (updated only on date flush)
    # sf_stats[surf] = [n_obs, sum_s1in, sum_s1w, sum_s2w, sum_ace, sum_df, sum_spw]
    sf_stats: dict[str, list[float]] = {}

    def _get_sf_base(sf: str) -> tuple[float, float, float, float, float, float]:
        st = sf_stats.get(sf)
        if st is None or st[0] < 30.0:
            return base_s1_in_def, base_s1_won_def, base_s2_won_def, base_ace_def, base_df_def, base_spw_def
        cnt = st[0]
        return st[1] / cnt, st[2] / cnt, st[3] / cnt, st[4] / cnt, st[5] / cnt, st[6] / cnt

    # --- Cross-tournament player states (flushed ONLY when d > prev_d) ---
    # prior_hist[uid] = list of (day, sets, games, mins, is_dec, self_ret, self_wo, opp_ret, rord, is_win, tkey)
    prior_hist: dict[str, list[tuple[int, int, int, float, bool, bool, bool, bool, int, bool, str]]] = {}
    last_comp_d: dict[str, int] = {}
    last_any_d: dict[str, int] = {}
    last_self_ret_d: dict[str, int] = {}
    last_was_self_ret: dict[str, bool] = {}
    last_was_self_wo: dict[str, bool] = {}
    last_was_opp_ret: dict[str, bool] = {}

    # Surface-adjusted EWM serve & return components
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

    # Coupled Opponent-Adjusted Kalman ratings:
    # General serve/return (mean, var, last_day)
    kal_S: dict[str, list[float]] = {}       # [mean, var, last_d]
    kal_R: dict[str, list[float]] = {}
    kal_S_sf: dict[tuple[str, str], float] = {}
    kal_R_sf: dict[tuple[str, str], float] = {}
    # 1st-serve / 2nd-serve coupled Kalman
    kal_S1: dict[str, float] = {}
    kal_R1: dict[str, float] = {}
    kal_S2: dict[str, float] = {}
    kal_R2: dict[str, float] = {}

    # All-tier opponent-adjusted game-share & win-logit Kalman (tier-calibrated debut priors!)
    kal_G: dict[str, list[float]] = {}       # [mean, var, last_d]
    kal_W: dict[str, list[float]] = {}       # [logit_mean, var, last_d]
    kal_W_sf: dict[tuple[str, str], float] = {}
    ewm_gdom_fast: dict[str, float] = {}     # fast 30d/recent game-share excess

    # Indoor & Altitude overperformance trackers: [sum_excess, count]
    env_ind_perf: dict[str, list[float]] = {}
    env_out_perf: dict[str, list[float]] = {}
    env_alt_perf: dict[str, list[float]] = {}
    env_sea_perf: dict[str, list[float]] = {}

    # --- Intra-tournament state (flushed ONLY when round_ord > prev_ro within same (d, tkey)) ---
    # st_state[(uid, tkey)] = [matches, sets, games, mins, qual_m, prev_dec, prev_min, last_rord]
    st_state: dict[tuple[str, str], list[float]] = {}

    pending_round: list[tuple[str, str, int, int, float, bool, bool, int]] = []
    pending_date_matches: list[dict[str, Any]] = []

    def _flush_round() -> None:
        nonlocal pending_round
        for uid, tk, ns, gm, mv, idec, is_q, ro in pending_round:
            st = st_state.get((uid, tk))
            if st is None:
                st_state[(uid, tk)] = [1.0, float(ns), float(gm), mv, 1.0 if is_q else 0.0, 1.0 if idec else 0.0, mv, float(ro)]
            else:
                st[0] += 1.0
                st[1] += float(ns)
                st[2] += float(gm)
                st[3] += mv
                if is_q:
                    st[4] += 1.0
                st[5] = 1.0 if idec else 0.0
                st[6] = mv
                st[7] = float(ro)
        pending_round = []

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
        # Update all cross-tournament states from matches on the completed date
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

            # 1. History & retirement/layoff ledgers (KEEPING RET & W/O!)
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
                last_any_d[uid] = d_p
                if not iwo:
                    last_comp_d[uid] = d_p
                last_was_self_ret[uid] = self_ret
                last_was_self_wo[uid] = self_wo
                last_was_opp_ret[uid] = opp_ret
                if self_ret or self_wo:
                    last_self_ret_d[uid] = d_p

            # 2. All-tier Game-Share & Win-Logit Coupled Kalman with tier-calibrated debut priors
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

                # Coupled All-Tier Win-Logit Kalman (Laplace-style online update, fast adaptation)
                if not iret:
                    tier_init_w = 0.0 if prio == 0 else (-1.20 if prio == 1 else -2.30)
                    mw_0, vw_0 = _get_kal(kal_W, w, d_p, init_var=0.80, q_per_yr=0.22, init_mu=tier_init_w)
                    ml_0, vl_0 = _get_kal(kal_W, l, d_p, init_var=0.80, q_per_yr=0.22, init_mu=tier_init_w)
                    wsf_0 = kal_W_sf.get((w, sf), 0.0)
                    lsf_0 = kal_W_sf.get((l, sf), 0.0)
                    eta_w = max(-10.0, min(10.0, (mw_0 + 0.35 * wsf_0) - (ml_0 + 0.35 * lsf_0)))
                    p_hat = 1.0 / (1.0 + math.exp(-eta_w))
                    info = max(0.05, p_hat * (1.0 - p_hat))
                    # Tier observation noise scale
                    w_scale = 1.0 if prio == 0 else (0.80 if prio == 1 else 0.55)
                    eff_info = info * w_scale
                    denom_w = 1.0 + eff_info * (vw_0 + vl_0)
                    grad_w = (1.0 - p_hat) * w_scale
                    kal_W[w] = [mw_0 + (vw_0 / denom_w) * grad_w, max(0.04, vw_0 * (1.0 - (eff_info * vw_0) / denom_w)), float(d_p)]
                    kal_W[l] = [ml_0 - (vl_0 / denom_w) * grad_w, max(0.04, vl_0 * (1.0 - (eff_info * vl_0) / denom_w)), float(d_p)]
                    kal_W_sf[(w, sf)] = max(-2.5, min(2.5, 0.96 * wsf_0 + 0.14 * grad_w))
                    kal_W_sf[(l, sf)] = max(-2.5, min(2.5, 0.96 * lsf_0 - 0.14 * grad_w))

                # Fast recent game-dominance EWM
                ewm_gdom_fast[w] = 0.78 * ewm_gdom_fast.get(w, 0.0) + 0.22 * err_g
                ewm_gdom_fast[l] = 0.78 * ewm_gdom_fast.get(l, 0.0) - 0.22 * err_g

                # Indoor / Altitude excess performance tracking (main + chall)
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

            # 3. Serve / Return Quality Coupled Kalman & Surface-Adjusted EWM
            sv_pairs = rec["sv_pairs"]
            if sv_pairs is not None:
                b_s1in, b_s1w, b_s2w, b_ace, b_df, b_spw = _get_sf_base(sf)
                # Update both sides simultaneously from pre-match values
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

                    # Update expanding surface baseline (main tour only for clean tour baseline)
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

                    # Surface-adjusted EWM updates (alpha=0.08, faster cold-start)
                    n_srv = ewm_cnt.get(srv_u, 0)
                    a_s = 1.0 / (n_srv + 2.0) if n_srv < 10 else 0.08
                    if prio > 0:
                        a_s *= 0.65  # downweight lower-tier raw stats slightly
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

                    # Returner EWM updates (from server's points lost!)
                    n_ret = ewm_cnt.get(ret_u, 0)
                    a_r = 1.0 / (n_ret + 2.0) if n_ret < 10 else 0.08
                    if prio > 0:
                        a_r *= 0.65
                    ewm_rpw[ret_u] = (1.0 - a_r) * ewm_rpw.get(ret_u, 0.0) + a_r * ((1.0 - spw) - (1.0 - b_spw))
                    if np.isfinite(s1w):
                        ewm_r1w[ret_u] = (1.0 - a_r) * ewm_r1w.get(ret_u, 0.0) + a_r * ((1.0 - s1w) - (1.0 - b_s1w))
                    if np.isfinite(s2w):
                        ewm_r2w[ret_u] = (1.0 - a_r) * ewm_r2w.get(ret_u, 0.0) + a_r * ((1.0 - s2w) - (1.0 - b_s2w))

                    # Break-point saved / converted decayed counts
                    if np.isfinite(bpf) and bpf >= 1.0 and np.isfinite(bps):
                        bp_saved_num[srv_u] = 0.94 * bp_saved_num.get(srv_u, 0.0) + bps
                        bp_saved_den[srv_u] = 0.94 * bp_saved_den.get(srv_u, 0.0) + bpf
                        bp_conv_num[ret_u] = 0.94 * bp_conv_num.get(ret_u, 0.0) + (bpf - bps)
                        bp_conv_den[ret_u] = 0.94 * bp_conv_den.get(ret_u, 0.0) + bpf

                    # Coupled Opponent-Adjusted Serve/Return Kalman update
                    s_mu_0, s_var_0 = new_s[srv_u][0], new_s[srv_u][1]
                    r_mu_0, r_var_0 = new_r[ret_u][0], new_r[ret_u][1]
                    s_sf_0 = kal_S_sf.get((srv_u, sf), 0.0)
                    r_sf_0 = kal_R_sf.get((ret_u, sf), 0.0)
                    pred_spw = max(0.25, min(0.90, b_spw + s_mu_0 + 0.5 * s_sf_0 - r_mu_0 - 0.5 * r_sf_0))
                    err_spw = spw - pred_spw
                    # Observation variance = binomial variance + match-to-match form variance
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

                    # Surface-specific residual adaptation (shrunk)
                    kal_S_sf[(srv_u, sf)] = max(-0.12, min(0.12, 0.94 * s_sf_0 + 0.06 * err_spw))
                    kal_R_sf[(ret_u, sf)] = max(-0.12, min(0.12, 0.94 * r_sf_0 - 0.06 * err_spw))

                    # 1st-serve and 2nd-serve coupled online ratings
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

    def _read_player_state(
        uid: str, d: int, tk: str, sf: str, ro: int, entry_s: str, age_v: float, ht_v: float, hand_s: str
    ) -> dict[str, float]:
        # Intra-tournament strictly prior rounds
        st = st_state.get((uid, tk))
        if st is not None:
            assert st[7] < ro, f"Causality violation: st_rord={st[7]} >= cur_rord={ro}"
            st_m, st_s, st_g, st_min, st_q, st_prev_dec, st_prev_min = st[0], st[1], st[2], st[3], st[4], st[5], st[6]
        else:
            st_m = st_s = st_g = st_min = st_q = st_prev_dec = st_prev_min = 0.0

        # Cross-tournament strictly prior dates (< d)
        hist = prior_hist.get(uid)
        m3d_min = st_min
        m7d_min = st_min
        m14d_min = st_min
        s3d = st_s
        s7d = st_s
        g3d = st_g
        g7d = st_g
        m21d = st_m
        m45d = st_m
        ret_180d = 0.0
        prev_wk_deep = 0.0
        recent_dec = st_prev_dec
        recent_heavy_min = max(0.0, st_prev_min - 120.0) / 60.0 if st_m > 0 else 0.0

        if hist:
            prev_wk_m_cnt = 0
            prev_wk_sf_f = False
            for (dp, nsp, gmp, mvp, idecp, sretp, swop, oppretp, rop, iswp, tkp) in reversed(hist):
                gap = d - dp
                if gap <= 0:
                    continue
                if gap > 180:
                    break
                if sretp or swop:
                    ret_180d += 1.0
                if gap <= 45 and not swop:
                    m45d += 1.0
                if gap <= 21:
                    m21d += 1.0
                if gap <= 14:
                    m14d_min += mvp
                if gap <= 7:
                    m7d_min += mvp
                    s7d += float(nsp)
                    g7d += float(gmp)
                if gap <= 3:
                    m3d_min += mvp * math.exp(-gap / 3.0)
                    s3d += float(nsp)
                    g3d += float(gmp)
                    if st_m == 0 and idecp:
                        recent_dec = 1.0
                    if st_m == 0 and mvp > 120.0:
                        recent_heavy_min = max(recent_heavy_min, (mvp - 120.0) / 60.0)
                if 4 <= gap <= 10 and tkp != tk:
                    prev_wk_m_cnt += 1
                    if rop >= 60:  # SF or F in previous week
                        prev_wk_sf_f = True
            if prev_wk_sf_f or prev_wk_m_cnt >= 4:
                prev_wk_deep = 1.0

        # Days off since last completed match
        lc = last_comp_d.get(uid)
        days_off = float(min(365, max(1, d - lc))) if lc is not None else 14.0
        log_days_off = math.log1p(days_off)
        lay60 = 1.0 if days_off > 60.0 else 0.0
        lay120 = 1.0 if days_off > 120.0 else 0.0
        lay_ex = math.log1p(max(0.0, days_off - 35.0))

        # Retirement / W/O return signals (only on first match back = st_m == 0 for first_back)
        first_back_ret = 1.0 if (st_m == 0.0 and (last_was_self_ret.get(uid, False) or last_was_self_wo.get(uid, False))) else 0.0
        prev_self_ret = 1.0 if (st_m == 0.0 and last_was_self_ret.get(uid, False)) else 0.0
        prev_self_wo = 1.0 if (st_m == 0.0 and last_was_self_wo.get(uid, False)) else 0.0
        prev_opp_ret = 1.0 if (st_m == 0.0 and last_was_opp_ret.get(uid, False)) else 0.0

        lr_d = last_self_ret_d.get(uid)
        if lr_d is not None and (d - lr_d) <= 365:
            gap_r = max(1.0, float(d - lr_d))
            ret_d10 = math.exp(-gap_r / 10.0)
            ret_d21 = math.exp(-gap_r / 21.0)
            ret_d60 = math.exp(-gap_r / 60.0)
        else:
            ret_d10 = 0.0
            ret_d21 = 0.0
            ret_d60 = 0.0

        # Qualifier rounds played (actual Q rounds or entry=='Q' fallback)
        q_rounds = st_q if st_q > 0 else (2.0 if entry_s == "Q" else 0.0)

        # Age, Height, Hand, Entry
        age_clean = float(age_v) if np.isfinite(age_v) else 25.5
        age_z = (age_clean - 26.0) / 5.0
        ht_clean = float(ht_v) if (np.isfinite(ht_v) and 145.0 <= ht_v <= 220.0) else ht_med

        # Serve/Return Kalman & EWM states
        b_s1in, b_s1w, b_s2w, b_ace, b_df, b_spw = _get_sf_base(sf)
        s_mu, s_var = _get_kal(kal_S, uid, d, init_var=0.0036, q_per_yr=0.0012)
        r_mu, r_var = _get_kal(kal_R, uid, d, init_var=0.0036, q_per_yr=0.0012)
        s_tot = s_mu + 0.5 * kal_S_sf.get((uid, sf), 0.0)
        r_tot = r_mu + 0.5 * kal_R_sf.get((uid, sf), 0.0)

        g_mu, g_var = _get_kal(kal_G, uid, d, init_var=0.015, q_per_yr=0.004)
        w_mu, w_var = _get_kal(kal_W, uid, d, init_var=0.80, q_per_yr=0.22)
        w_tot = w_mu + 0.35 * kal_W_sf.get((uid, sf), 0.0)
        mom90, mom180, off_peak, cb_lpts, off_cb, peak_2yr = query_rank_momentum(rk_map, uid, d)

        # BP saved & converted (EB shrunk with 12 pseudo-break-points)
        bps_rate = (bp_saved_num.get(uid, 0.0) + 12.0 * b_spw) / (bp_saved_den.get(uid, 0.0) + 12.0) - b_spw
        bpc_rate = (bp_conv_num.get(uid, 0.0) + 12.0 * (1.0 - b_spw)) / (bp_conv_den.get(uid, 0.0) + 12.0) - (1.0 - b_spw)

        s1in_v = ewm_s1in.get(uid, 0.0)
        s1w_v = ewm_s1w.get(uid, 0.0)
        s2w_v = ewm_s2w.get(uid, 0.0)
        s1in_abs = max(0.40, min(0.82, b_s1in + s1in_v))
        s2w_abs = max(0.30, min(0.70, b_s2w + s2w_v))
        sec_vuln = (1.0 - s1in_abs) * (1.0 - s2w_abs)

        # Indoor & Altitude overperformance (EB shrunk)
        ind_p = env_ind_perf.get(uid)
        out_p = env_out_perf.get(uid)
        ind_mean = (ind_p[0] / (ind_p[1] + 10.0)) if ind_p else 0.0
        out_mean = (out_p[0] / (out_p[1] + 10.0)) if out_p else 0.0
        alt_p = env_alt_perf.get(uid)
        sea_p = env_sea_perf.get(uid)
        alt_mean = (alt_p[0] / (alt_p[1] + 8.0)) if alt_p else 0.0
        sea_mean = (sea_p[0] / (sea_p[1] + 8.0)) if sea_p else 0.0

        return {
            # B1
            "first_back_ret": first_back_ret,
            "prev_self_ret": prev_self_ret,
            "prev_self_wo": prev_self_wo,
            "prev_opp_ret": prev_opp_ret,
            "ret_d10": ret_d10,
            "ret_d21": ret_d21,
            "ret_d60": ret_d60,
            "ret_180d": ret_180d,
            "log_days_off": log_days_off,
            "log_m45d": math.log1p(m45d),
            "lay60": lay60,
            "lay120": lay120,
            "lay_ex": lay_ex,
            "lay60_x_age": lay60 * age_z,
            "lay120_x_age": lay120 * age_z,
            "log_days_off_x_age": (log_days_off - 2.3) * age_z,
            "age": age_clean,
            "age_peak": ((age_clean - 25.0) / 5.0) ** 2,
            "age_young": max(0.0, 22.0 - age_clean),
            "age_old": max(0.0, age_clean - 30.0),
            "entry_pr": 1.0 if entry_s in ("PR", "SR") else 0.0,
            "entry_wc": 1.0 if entry_s == "WC" else 0.0,
            "entry_ll": 1.0 if entry_s == "LL" else 0.0,
            "entry_se": 1.0 if entry_s == "SE" else 0.0,
            # B2
            "min_3d": m3d_min,
            "min_7d": m7d_min,
            "min_14d": m14d_min,
            "sets_3d": s3d,
            "sets_7d": s7d,
            "games_3d": g3d,
            "games_7d": g7d,
            "prior_5set_tb": recent_dec,
            "prior_heavy_min": recent_heavy_min,
            "q_rounds": q_rounds,
            "st_sets": st_s,
            "st_games": st_g,
            "st_min": st_min,
            "prev_wk_deep": prev_wk_deep,
            "m21d": m21d,
            # B3
            "s1_in": s1in_v,
            "s1_won": s1w_v,
            "s2_won": s2w_v,
            "ace_rate": ewm_ace.get(uid, 0.0),
            "df_rate": ewm_df.get(uid, 0.0),
            "bp_saved": bps_rate,
            "rpw": ewm_rpw.get(uid, 0.0),
            "r1_won": ewm_r1w.get(uid, 0.0),
            "r2_won": ewm_r2w.get(uid, 0.0),
            "bp_conv": bpc_rate,
            "kal_S": s_tot,
            "kal_R": r_tot,
            "kal_S1": kal_S1.get(uid, 0.0),
            "kal_R1": kal_R1.get(uid, 0.0),
            "kal_S2": kal_S2.get(uid, 0.0),
            "kal_R2": kal_R2.get(uid, 0.0),
            "hold_prob": p_hold_exact(b_spw + s_tot),
            "break_prob": 1.0 - p_hold_exact(b_spw - r_tot),
            "serve_dom": s_tot + r_tot,
            "sec_vuln": sec_vuln,
            "s1_in_abs": s1in_abs,
            "kal_unc": math.sqrt(s_var + r_var),
            "kal_G": g_mu,
            "kal_W": w_tot,
            "kal_W_unc": math.sqrt(w_var),
            "gdom_fast": ewm_gdom_fast.get(uid, 0.0),
            "rank_mom_90d": mom90,
            "rank_mom_180d": mom180,
            "rank_off_peak": off_peak,
            "career_best_lpts": cb_lpts,
            "off_career_peak": off_cb,
            "peak_2yr_lpts": peak_2yr,
            # B4
            "ht": ht_clean,
            "lefty": 1.0 if hand_s == "L" else 0.0,
            "indoor_perf": ind_mean - out_mean,
            "alt_perf": alt_mean - sea_mean,
        }

    # Main single-pass chronological loop
    out_rows: list[dict[str, Any]] = []
    seen_pair_keys: set[str] = set()
    prev_d = -1
    prev_tk = ""
    prev_ro = -1

    for i in range(n):
        d = int(days[i])
        tk = tkeys[i]
        ro = int(rords[i])

        if i > 0 and (d != prev_d or tk != prev_tk or ro != prev_ro):
            _flush_round()
        if i > 0 and d != prev_d:
            assert d > prev_d, "Non-monotonic date ordering!"
            _flush_date()
            st_state.clear()

        prev_d, prev_tk, prev_ro = d, tk, ro

        w = str(wu[i])
        l = str(lu[i])
        sf = str(surfs[i])
        bo = int(bos[i])
        prio = int(sprios[i])

        # Only emit rows for matches in wf_keys (2019-2026 main tour)
        if years[i] >= 2019 and prio == 0:
            u_lo, u_hi = (w, l) if w < l else (l, w)
            pkey = f"{date_strs[i]}|{tour}|{u_lo}|{u_hi}"
            if pkey in wf_keys and pkey not in seen_pair_keys:
                seen_pair_keys.add(pkey)
                sw = _read_player_state(w, d, tk, sf, ro, str(went[i]), wage[i], wht[i], str(whand[i]))
                sl = _read_player_state(l, d, tk, sf, ro, str(lent[i]), lage[i], lht[i], str(lhand[i]))

                # Strictly outcome-blind orientation: lo minus hi!
                s_lo, s_hi = (sw, sl) if w < l else (sl, sw)

                # Explicit 1st/2nd-serve matchup physics for (lo vs hi)
                _, b_s1w, b_s2w, _, _, b_spw = _get_sf_base(sf)
                p_spw_lo_vs_hi = (
                    s_lo["s1_in_abs"] * max(0.25, min(0.92, b_s1w + s_lo["kal_S1"] - s_hi["kal_R1"]))
                    + (1.0 - s_lo["s1_in_abs"]) * max(0.20, min(0.85, b_s2w + s_lo["kal_S2"] - s_hi["kal_R2"]))
                )
                p_spw_hi_vs_lo = (
                    s_hi["s1_in_abs"] * max(0.25, min(0.92, b_s1w + s_hi["kal_S1"] - s_lo["kal_R1"]))
                    + (1.0 - s_hi["s1_in_abs"]) * max(0.20, min(0.85, b_s2w + s_hi["kal_S2"] - s_lo["kal_R2"]))
                )
                # Blend with overall coupled Kalman SPW for stability
                p_lo_blend = 0.5 * p_spw_lo_vs_hi + 0.5 * max(0.25, min(0.90, b_spw + s_lo["kal_S"] - s_hi["kal_R"]))
                p_hi_blend = 0.5 * p_spw_hi_vs_lo + 0.5 * max(0.25, min(0.90, b_spw + s_hi["kal_S"] - s_lo["kal_R"]))

                matchup_spw_diff = p_lo_blend - p_hi_blend
                matchup_logit = p_match_logit_exact(p_lo_blend, p_hi_blend, bo)
                sec_matchup_diff = (
                    (1.0 - s_hi["s1_in_abs"]) * s_lo["r2_won"] - (1.0 - s_lo["s1_in_abs"]) * s_hi["r2_won"]
                )

                elev_m = float(elev_arr[i])
                elev_km = elev_m / 1000.0
                high_alt = 1.0 if elev_m >= 500.0 else 0.0
                is_ind = float(indoor_arr[i])
                carry_ex = float(carry_arr[i])
                t_cpi = float(cpi_arr[i])

                kal_s_diff = s_lo["kal_S"] - s_hi["kal_S"]
                kal_r_diff = s_lo["kal_R"] - s_hi["kal_R"]
                ace_diff = s_lo["ace_rate"] - s_hi["ace_rate"]
                hold_diff = s_lo["hold_prob"] - s_hi["hold_prob"]
                ht_diff = (s_lo["ht"] - s_hi["ht"]) / 10.0

                row: dict[str, Any] = {
                    "pair_key": pkey,
                    # B1 diffs (lo - hi)
                    "b1_first_back_ret_diff": s_lo["first_back_ret"] - s_hi["first_back_ret"],
                    "b1_prev_self_ret_diff": s_lo["prev_self_ret"] - s_hi["prev_self_ret"],
                    "b1_prev_self_wo_diff": s_lo["prev_self_wo"] - s_hi["prev_self_wo"],
                    "b1_prev_opp_ret_diff": s_lo["prev_opp_ret"] - s_hi["prev_opp_ret"],
                    "b1_ret_decay_10d_diff": s_lo["ret_d10"] - s_hi["ret_d10"],
                    "b1_ret_decay_21d_diff": s_lo["ret_d21"] - s_hi["ret_d21"],
                    "b1_ret_decay_60d_diff": s_lo["ret_d60"] - s_hi["ret_d60"],
                    "b1_self_ret_180d_diff": s_lo["ret_180d"] - s_hi["ret_180d"],
                    "b1_log_days_off_diff": s_lo["log_days_off"] - s_hi["log_days_off"],
                    "b1_log_m45d_diff": s_lo["log_m45d"] - s_hi["log_m45d"],
                    "b1_layoff_60d_diff": s_lo["lay60"] - s_hi["lay60"],
                    "b1_layoff_120d_diff": s_lo["lay120"] - s_hi["lay120"],
                    "b1_layoff_excess_diff": s_lo["lay_ex"] - s_hi["lay_ex"],
                    "b1_layoff60_x_age_diff": s_lo["lay60_x_age"] - s_hi["lay60_x_age"],
                    "b1_layoff120_x_age_diff": s_lo["lay120_x_age"] - s_hi["lay120_x_age"],
                    "b1_log_days_off_x_age_diff": s_lo["log_days_off_x_age"] - s_hi["log_days_off_x_age"],
                    "b1_age_diff": s_lo["age"] - s_hi["age"],
                    "b1_age_peak_diff": s_lo["age_peak"] - s_hi["age_peak"],
                    "b1_age_young_diff": s_lo["age_young"] - s_hi["age_young"],
                    "b1_age_old_diff": s_lo["age_old"] - s_hi["age_old"],
                    "b1_entry_pr_diff": s_lo["entry_pr"] - s_hi["entry_pr"],
                    "b1_entry_wc_diff": s_lo["entry_wc"] - s_hi["entry_wc"],
                    "b1_entry_ll_diff": s_lo["entry_ll"] - s_hi["entry_ll"],
                    "b1_entry_se_diff": s_lo["entry_se"] - s_hi["entry_se"],
                    # B2 diffs (lo - hi)
                    "b2_fatigue_min_3d_diff": s_lo["min_3d"] - s_hi["min_3d"],
                    "b2_fatigue_min_7d_diff": s_lo["min_7d"] - s_hi["min_7d"],
                    "b2_fatigue_min_14d_diff": s_lo["min_14d"] - s_hi["min_14d"],
                    "b2_fatigue_sets_3d_diff": s_lo["sets_3d"] - s_hi["sets_3d"],
                    "b2_fatigue_sets_7d_diff": s_lo["sets_7d"] - s_hi["sets_7d"],
                    "b2_fatigue_games_3d_diff": s_lo["games_3d"] - s_hi["games_3d"],
                    "b2_fatigue_games_7d_diff": s_lo["games_7d"] - s_hi["games_7d"],
                    "b2_prior_5set_tb_diff": s_lo["prior_5set_tb"] - s_hi["prior_5set_tb"],
                    "b2_prior_heavy_min_diff": s_lo["prior_heavy_min"] - s_hi["prior_heavy_min"],
                    "b2_qualifier_rounds_diff": s_lo["q_rounds"] - s_hi["q_rounds"],
                    "b2_st_sets_diff": s_lo["st_sets"] - s_hi["st_sets"],
                    "b2_st_games_diff": s_lo["st_games"] - s_hi["st_games"],
                    "b2_st_min_diff": s_lo["st_min"] - s_hi["st_min"],
                    "b2_prev_wk_deep_diff": s_lo["prev_wk_deep"] - s_hi["prev_wk_deep"],
                    "b2_matches_21d_diff": s_lo["m21d"] - s_hi["m21d"],
                    # B3 diffs (lo - hi)
                    "b3_s1_in_diff": s_lo["s1_in"] - s_hi["s1_in"],
                    "b3_s1_won_diff": s_lo["s1_won"] - s_hi["s1_won"],
                    "b3_s2_won_diff": s_lo["s2_won"] - s_hi["s2_won"],
                    "b3_ace_rate_diff": ace_diff,
                    "b3_df_rate_diff": s_lo["df_rate"] - s_hi["df_rate"],
                    "b3_bp_saved_diff": s_lo["bp_saved"] - s_hi["bp_saved"],
                    "b3_rpw_diff": s_lo["rpw"] - s_hi["rpw"],
                    "b3_r1_won_diff": s_lo["r1_won"] - s_hi["r1_won"],
                    "b3_r2_won_diff": s_lo["r2_won"] - s_hi["r2_won"],
                    "b3_bp_conv_diff": s_lo["bp_conv"] - s_hi["bp_conv"],
                    "b3_kalman_serve_diff": kal_s_diff,
                    "b3_kalman_return_diff": kal_r_diff,
                    "b3_hold_prob_skill_diff": hold_diff,
                    "b3_break_prob_skill_diff": s_lo["break_prob"] - s_hi["break_prob"],
                    "b3_serve_dominance_diff": s_lo["serve_dom"] - s_hi["serve_dom"],
                    "b3_second_serve_vuln_diff": s_lo["sec_vuln"] - s_hi["sec_vuln"],
                    "b3_sec_matchup_diff": sec_matchup_diff,
                    "b3_matchup_spw_diff": matchup_spw_diff,
                    "b3_matchup_logit": matchup_logit,
                    "b3_alltier_game_kalman_diff": s_lo["kal_G"] - s_hi["kal_G"],
                    "b3_alltier_win_kalman_diff": s_lo["kal_W"] - s_hi["kal_W"],
                    "b3_alltier_gdom_fast_diff": s_lo["gdom_fast"] - s_hi["gdom_fast"],
                    "b3_rank_mom_90d_diff": s_lo["rank_mom_90d"] - s_hi["rank_mom_90d"],
                    "b3_rank_mom_180d_diff": s_lo["rank_mom_180d"] - s_hi["rank_mom_180d"],
                    "b3_rank_off_peak_diff": s_lo["rank_off_peak"] - s_hi["rank_off_peak"],
                    "b3_career_best_lpts_diff": s_lo["career_best_lpts"] - s_hi["career_best_lpts"],
                    "b3_off_career_peak_diff": s_lo["off_career_peak"] - s_hi["off_career_peak"],
                    "b3_peak_2yr_lpts_diff": s_lo["peak_2yr_lpts"] - s_hi["peak_2yr_lpts"],
                    # B4 symmetric venue context + antisymmetric interactions
                    "b4_is_indoor": is_ind,
                    "b4_elevation_km": elev_km,
                    "b4_high_altitude": high_alt,
                    "b4_carry_index": carry_ex,
                    "b4_tourney_cpi": t_cpi,
                    "b4_kal_unc_sum": s_lo["kal_unc"] + s_hi["kal_unc"],
                    "b4_height_diff": ht_diff,
                    "b4_lefty_diff": s_lo["lefty"] - s_hi["lefty"],
                    "b4_sdom_x_indoor_diff": kal_s_diff * is_ind,
                    "b4_ace_x_indoor_diff": ace_diff * is_ind,
                    "b4_hold_x_indoor_diff": hold_diff * is_ind,
                    "b4_sdom_x_alt_diff": kal_s_diff * high_alt,
                    "b4_ace_x_alt_km_diff": ace_diff * elev_km,
                    "b4_sdom_x_cpi_diff": kal_s_diff * t_cpi,
                    "b4_ace_x_cpi_diff": ace_diff * t_cpi,
                    "b4_rpw_x_cpi_diff": kal_r_diff * t_cpi,
                    "b4_ht_x_indoor_diff": ht_diff * is_ind,
                    "b4_ht_x_alt_diff": ht_diff * high_alt,
                    "b4_ht_x_cpi_diff": ht_diff * t_cpi,
                    "b4_indoor_perf_diff": (s_lo["indoor_perf"] - s_hi["indoor_perf"]) * is_ind,
                    "b4_alt_perf_diff": (s_lo["alt_perf"] - s_hi["alt_perf"]) * high_alt,
                }
                out_rows.append(row)

        # --- Queue post-match state updates (NOT visible until round/date advances!) ---
        ns, wg, lg, ntb, idec, iret, iwo = parse_score_full(scores[i], bo)
        tot_gm = wg + lg
        if iwo:
            mv = 0.0
        elif np.isfinite(mins[i]) and 10.0 <= mins[i] <= 480.0:
            mv = float(mins[i])
        else:
            # Impute from games played (~4.3 min/game) or sets
            mv = max(25.0, 4.3 * tot_gm) if tot_gm > 0 else (45.0 * max(ns, 1))

        is_q = ro <= 5
        pending_round.append((w, tk, ns, tot_gm, mv, idec, is_q, ro))
        pending_round.append((l, tk, ns, tot_gm, mv, idec, is_q, ro))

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
            "d": d, "sf": sf, "w": w, "l": l, "ns": ns, "gm": tot_gm, "wg": wg,
            "mv": mv, "idec": idec, "iret": iret, "iwo": iwo, "ro": ro, "tk": tk,
            "prio": prio, "is_ind": indoor_arr[i], "is_alt": 1.0 if elev_arr[i] >= 500.0 else 0.0,
            "sv_pairs": sv_pairs,
        })

    _flush_round()
    _flush_date()
    out_df = pd.DataFrame(out_rows)
    print(f"[{tour.upper()}] Emitted {len(out_df):,} matched base-layer rows in {time.time() - t0:.1f}s", flush=True)
    return out_df


def main() -> None:
    t0 = time.time()
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf = wf[wf["year"].between(2019, 2026)].copy()
    wf["date_str"] = pd.to_datetime(wf["date"]).dt.strftime("%Y-%m-%d")
    u_lo = np.minimum(wf["winner_uid"].astype(str), wf["loser_uid"].astype(str))
    u_hi = np.maximum(wf["winner_uid"].astype(str), wf["loser_uid"].astype(str))
    wf_keys = set(wf["date_str"] + "|" + wf["tour"].astype(str) + "|" + u_lo + "|" + u_hi)
    print(f"Target wf_v7 unique unordered match keys (2019-2026): {len(wf_keys):,}", flush=True)

    frames = []
    for tour in ("atp", "wta"):
        frames.append(build_tour_causal_features(tour, wf_keys))

    full = pd.concat(frames, ignore_index=True)
    full = full.drop_duplicates(subset=["pair_key"], keep="first").reset_index(drop=True)

    # Strict validation checks
    cov = len(full) / len(wf_keys)
    num_cols = [c for c in full.columns if c != "pair_key"]
    n_bad = int((~np.isfinite(full[num_cols].to_numpy(dtype=np.float64))).sum())
    print(f"Final base-layer table: {len(full):,} / {len(wf_keys):,} ({cov:.4%}) | {len(num_cols)} features | non-finite={n_bad}", flush=True)
    assert len(full) == len(wf_keys), f"Missing {len(wf_keys) - len(full)} keys!"
    assert n_bad == 0, f"Found {n_bad} non-finite entries!"

    # Ensure ZERO forbidden column substrings
    for c in full.columns:
        cl = c.lower()
        for pat in ("winner", "loser", "odds", "mkt", "market", "p_bf", "o_bf"):
            assert pat not in cl, f"Forbidden column name: {c}"
        assert not cl.endswith("_w") and not cl.endswith("_l"), f"Forbidden suffix: {c}"

    full.to_parquet(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
