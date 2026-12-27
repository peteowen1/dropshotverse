"""Strictly Causal Pre-Match Feature Engine for Task 2 (Pre-Slam Rotation, Fatigue/Travel, Dual-Track Serve/Return Clutch).

All features are computed strictly chronologically (``date < match_date`` or completed
earlier rounds of the same tournament) with ZERO market inputs and a hard
``date < 2027-01-01`` guard keeping the 2027 ATP/WTA season 100% frozen.

Three orthogonal strictly-causal feature groups:
  1. **Look-Ahead Slam Rotation / Tanking Risk (Playbook Principle 6):**
     Deterministic pre-match calendar distance to the next Grand Slam (AO/RG/Wimb/USO)
     interacted with top-32 / top-16 seed status, lower-ranked / qualifier motivation,
     warm-up late rounds (QF/SF/F), post-warmup Slam R1/R2 hangover, and pre-Masters-1000
     250 warm-up sandwiches.
  2. **Cumulative Fatigue, Back-to-Back 3/5-Setters & Travel/Surface Transition:**
     Exact 7d/14d sets, games, minutes, acute-vs-chronic court load, consecutive
     deciding-set marathons (back-to-back 3-setters in Bo3 / 5-setters in Bo5),
     intercontinental travel jetlag, decayed timezone shift, and heavy surface-switch shock.
  3. **Causal Serve-vs-Return Surface & Clutch Quality (Anchored on Track A ``p_point_geo``):**
     Opponent-adjusted surface serve/return skill above ``p_point_geo`` baseline via
     ``point_win_dual_track.CausalServeReturnTracker``, exact 2D Gauss-Hermite matchup
     logit, Empirical Bayes shrunk break-point save & conversion clutch excess, and
     tiebreak win-rate clutch excess.
"""
from __future__ import annotations

import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import _common
import point_win_dual_track as pwdt
import tennis_physics_gh as gh
from wp_neutral import resolve_neutral_serve_prob

RAW_DIR = _common.RAW / "github"
SCRATCH_DIR = _common.SCRATCH

ROUND_ORD: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

# Approximate (continent_code, utc_offset_hours) by tournament venue keyword.
# Deterministic static geography (zero leakage).
_VENUE_GEO: tuple[tuple[str, str, float], ...] = (
    # Australia / NZ (APAC)
    ("australian open", "OC", 11.0), ("melbourne", "OC", 11.0), ("sydney", "OC", 11.0),
    ("brisbane", "OC", 10.0), ("adelaide", "OC", 10.5), ("hobart", "OC", 11.0),
    ("perth", "OC", 8.0), ("canberra", "OC", 11.0), ("auckland", "OC", 13.0),
    ("united cup", "OC", 10.5), ("atp cup", "OC", 11.0),
    # East / SE Asia
    ("tokyo", "AS", 9.0), ("osaka", "AS", 9.0), ("seoul", "AS", 9.0),
    ("beijing", "AS", 8.0), ("shanghai", "AS", 8.0), ("wuhan", "AS", 8.0),
    ("shenzhen", "AS", 8.0), ("guangzhou", "AS", 8.0), ("chengdu", "AS", 8.0),
    ("zhuhai", "AS", 8.0), ("ningbo", "AS", 8.0), ("hangzhou", "AS", 8.0),
    ("hong kong", "AS", 8.0), ("nanchang", "AS", 8.0), ("tianjin", "AS", 8.0),
    ("zhengzhou", "AS", 8.0), ("jiujiang", "AS", 8.0), ("singapore", "AS", 8.0),
    ("hua hin", "AS", 7.0), ("bangkok", "AS", 7.0), ("chennai", "AS", 5.5),
    ("pune", "AS", 5.5), ("mumbai", "AS", 5.5), ("almaty", "AS", 5.0),
    ("astana", "AS", 5.0), ("nur-sultan", "AS", 5.0), ("tashkent", "AS", 5.0),
    # Middle East
    ("dubai", "ME", 4.0), ("abu dhabi", "ME", 4.0), ("doha", "ME", 3.0),
    ("riyadh", "ME", 3.0), ("tel aviv", "ME", 2.0),
    # Europe
    ("roland garros", "EU", 2.0), ("french open", "EU", 2.0), ("paris", "EU", 2.0),
    ("wimbledon", "EU", 1.0), ("london", "EU", 1.0), ("queen", "EU", 1.0),
    ("eastbourne", "EU", 1.0), ("nottingham", "EU", 1.0), ("birmingham", "EU", 1.0),
    ("madrid", "EU", 2.0), ("barcelona", "EU", 2.0), ("mallorca", "EU", 2.0),
    ("rome", "EU", 2.0), ("milan", "EU", 2.0), ("turin", "EU", 1.0),
    ("palermo", "EU", 2.0), ("parma", "EU", 2.0), ("florence", "EU", 2.0),
    ("naples", "EU", 2.0), ("sardinia", "EU", 2.0), ("monte carlo", "EU", 2.0),
    ("lyon", "EU", 2.0), ("marseille", "EU", 1.0), ("montpellier", "EU", 1.0),
    ("metz", "EU", 1.0), ("strasbourg", "EU", 2.0), ("rouen", "EU", 2.0),
    ("rotterdam", "EU", 1.0), ("hertogenbosch", "EU", 2.0), ("antwerp", "EU", 1.0),
    ("brussels", "EU", 2.0), ("munich", "EU", 2.0), ("hamburg", "EU", 2.0),
    ("halle", "EU", 2.0), ("stuttgart", "EU", 2.0), ("berlin", "EU", 2.0),
    ("bad homburg", "EU", 2.0), ("cologne", "EU", 1.0), ("vienna", "EU", 1.0),
    ("kitzbuhel", "EU", 2.0), ("kitzbuehel", "EU", 2.0), ("linz", "EU", 1.0),
    ("basel", "EU", 1.0), ("geneva", "EU", 2.0), ("gstaad", "EU", 2.0),
    ("lausanne", "EU", 2.0), ("zurich", "EU", 1.0), ("bastad", "EU", 2.0),
    ("stockholm", "EU", 1.0), ("umag", "EU", 2.0), ("belgrade", "EU", 2.0),
    ("banja luka", "EU", 2.0), ("prague", "EU", 2.0), ("ostrava", "EU", 2.0),
    ("warsaw", "EU", 2.0), ("budapest", "EU", 2.0), ("bucharest", "EU", 3.0),
    ("cluj", "EU", 2.0), ("iasi", "EU", 3.0), ("sofia", "EU", 2.0),
    ("estoril", "EU", 1.0), ("athens", "EU", 3.0), ("istanbul", "EU", 3.0),
    ("antalya", "EU", 3.0), ("moscow", "EU", 3.0), ("petersburg", "EU", 3.0),
    ("luxembourg", "EU", 2.0), ("portoroz", "EU", 2.0), ("gijon", "EU", 2.0),
    ("marbella", "EU", 2.0), ("cagliari", "EU", 2.0), ("hertogenbosch", "EU", 2.0),
    # Africa
    ("marrakech", "AF", 1.0), ("rabat", "AF", 1.0), ("casablanca", "AF", 1.0),
    ("monastir", "AF", 1.0),
    # North America
    ("us open", "NA", -4.0), ("new york", "NA", -4.0), ("indian wells", "NA", -7.0),
    ("miami", "NA", -4.0), ("cincinnati", "NA", -4.0), ("washington", "NA", -4.0),
    ("atlanta", "NA", -4.0), ("winston-salem", "NA", -4.0), ("winston salem", "NA", -4.0),
    ("charleston", "NA", -4.0), ("delray beach", "NA", -5.0), ("dallas", "NA", -6.0),
    ("houston", "NA", -5.0), ("austin", "NA", -6.0), ("newport", "NA", -4.0),
    ("san diego", "NA", -7.0), ("san jose", "NA", -7.0), ("cleveland", "NA", -4.0),
    ("chicago", "NA", -5.0), ("lexington", "NA", -4.0), ("fort worth", "NA", -6.0),
    ("canada", "NA", -4.0), ("montreal", "NA", -4.0), ("toronto", "NA", -4.0),
    ("acapulco", "NA", -6.0), ("los cabos", "NA", -7.0), ("monterrey", "NA", -6.0),
    ("guadalajara", "NA", -6.0), ("merida", "NA", -6.0), ("cancun", "NA", -5.0),
    ("mexico", "NA", -6.0),
    # South America
    ("buenos aires", "SA", -3.0), ("cordoba", "SA", -3.0), ("rio", "SA", -3.0),
    ("sao paulo", "SA", -3.0), ("santiago", "SA", -3.0), ("bogota", "SA", -5.0),
    ("quito", "SA", -5.0), ("florianopolis", "SA", -3.0),
)


def lookup_venue_geo(tourney_name: str | None) -> tuple[str, float]:
    """Return deterministic ``(continent, utc_offset_hours)`` for a tournament name."""
    s = str(tourney_name or "").strip().lower()
    for kw, cont, tz in _VENUE_GEO:
        if kw in s:
            return cont, tz
    return "UNK", np.nan


_SET_RE = re.compile(r"^(\d+)-(\d+)(?:\((\d+)\))?$")


def parse_score_details(score: str | None, best_of: int) -> dict[str, Any]:
    """Parse tennis score string into sets, games, decider flag, and tiebreak tallies."""
    s = str(score or "").strip()
    if not s or "W/O" in s.upper() or "DEF" in s.upper():
        return {
            "sets_w": 0, "sets_l": 0, "total_sets": 0,
            "games_w": 0, "games_l": 0, "total_games": 0,
            "went_distance": 0, "is_5setter": 0,
            "tb_won_w": 0, "tb_won_l": 0, "is_ret": 1 if "RET" in s.upper() else 0,
            "is_wo": 1 if ("W/O" in s.upper() or "DEF" in s.upper()) else 0,
        }
    is_ret = 1 if "RET" in s.upper() else 0
    sets_w = sets_l = games_w = games_l = tb_w = tb_l = 0
    for tok in s.split():
        m = _SET_RE.match(tok)
        if not m:
            continue
        gw, gl = int(m.group(1)), int(m.group(2))
        games_w += gw
        games_l += gl
        if gw > gl:
            sets_w += 1
            if gw == 7 and gl == 6:
                tb_w += 1
        elif gl > gw:
            sets_l += 1
            if gl == 7 and gw == 6:
                tb_l += 1
    tot_sets = sets_w + sets_l
    bo = 5 if int(best_of) >= 5 else 3
    went_distance = 1 if (not is_ret and tot_sets == bo) else 0
    is_5setter = 1 if (not is_ret and bo == 5 and tot_sets == 5) else 0
    return {
        "sets_w": sets_w, "sets_l": sets_l, "total_sets": tot_sets,
        "games_w": games_w, "games_l": games_l, "total_games": games_w + games_l,
        "went_distance": went_distance, "is_5setter": is_5setter,
        "tb_won_w": tb_w, "tb_won_l": tb_l, "is_ret": is_ret, "is_wo": 0,
    }


GROUP_SLAM_LOOKAHEAD_COLS: tuple[str, ...] = (
    "pre_slam_top32_diff",
    "pre_slam_top16_diff",
    "pre_slam_rank_motiv_diff",
    "pre_slam_late_top32_diff",
    "pre_slam_qual_fight_diff",
    "slam_r1_after_warmup_deep_diff",
    "pre_m1000_top20_diff",
)

GROUP_FATIGUE_TRAVEL_COLS: tuple[str, ...] = (
    "sets_7d_diff",
    "sets_14d_diff",
    "games_7d_diff",
    "games_14d_diff",
    "mins_7d_diff",
    "mins_14d_diff",
    "acute_chronic_min_diff",
    "b2b_decider_diff",
    "prev_decider_same_tourn_diff",
    "prev_5setter_diff",
    "travel_continent_jump_diff",
    "travel_tz_shift_diff",
    "surf_switch_heavy_diff",
)

GROUP_DUAL_TRACK_SR_COLS: tuple[str, ...] = (
    "dt_srv_surf_diff",
    "dt_ret_surf_diff",
    "dt_srv_ov_diff",
    "dt_ret_ov_diff",
    "dt_matchup_spw_diff",
    "dt_matchup_gh_logit",
    "dt_bp_save_clutch_diff",
    "dt_bp_conv_clutch_diff",
    "dt_tb_clutch_diff",
    "dt_srv_ret_dom_diff",
    "dt_srv_x_bo5_diff",
    "dt_srv_x_grass_diff",
    "dt_ret_x_wta_diff",
)

ALL_TASK2_NEW_COLS: tuple[str, ...] = (
    GROUP_SLAM_LOOKAHEAD_COLS + GROUP_FATIGUE_TRAVEL_COLS + GROUP_DUAL_TRACK_SR_COLS
)


def build_task2_causal_features(
    raw_dir: Path | None = None,
    start_year: int = 2015,
    end_year: int = 2026,
) -> pd.DataFrame:
    """Build all 3 strictly causal Task 2 feature families across ATP+WTA tour matches.

    Hard-guarded to ``date < 2027-01-01`` (2027 frozen holdout untouched).
    Returns one row per match keyed by ``(date, tour, winner_uid, loser_uid)`` with
    symmetric winner-vs-loser raw pairs (converted cleanly to Side-A minus Side-B
    using ``sgn = +1 if y==1 else -1`` at evaluation time).
    """
    if end_year >= 2027:
        raise ValueError("2027 frozen holdout must remain untouched!")
    t0 = time.time()
    root = raw_dir or RAW_DIR
    usecols = [
        "tourney_id", "tourney_name", "surface", "tourney_level", "tourney_date",
        "round", "best_of", "score", "minutes",
        "winner_id", "loser_id", "winner_name", "loser_name",
        "winner_rank", "loser_rank", "winner_entry", "loser_entry",
        "w_svpt", "w_1stWon", "w_2ndWon", "w_bpSaved", "w_bpFaced",
        "l_svpt", "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
    ]
    parts: list[pd.DataFrame] = []
    for tour in ("atp", "wta"):
        for yr in range(start_year - 3, end_year + 1):
            fp = root / tour / f"{tour}_matches_{yr}.csv"
            if not fp.exists():
                continue
            d = pd.read_csv(fp, usecols=lambda c: c in usecols, low_memory=False)
            d["tour"] = tour
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date", "winner_id", "loser_id"]).copy()
    df = df[df["date"] < pd.Timestamp("2027-01-01")].copy()
    df["year"] = df["date"].dt.year.astype(int)
    df["days"] = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    df["winner_uid"] = df["tour"] + ":" + df["winner_id"].astype("Int64").astype(str)
    df["loser_uid"] = df["tour"] + ":" + df["loser_id"].astype("Int64").astype(str)
    df["surface_norm"] = df["surface"].map(pwdt._norm_surface)
    df["round_str"] = df["round"].astype(str).str.strip().replace({"f": "F"})
    df["round_ord"] = df["round_str"].map(ROUND_ORD).fillna(99).astype(np.int32)
    df["best_of"] = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(np.int32)
    df = df.sort_values(["days", "tourney_id", "round_ord"], kind="mergesort").reset_index(drop=True)
    n = len(df)

    # 1. Deterministic published Grand Slam & Masters-1000 calendar start days (known a year in advance!)
    slam_days_by_tour: dict[str, np.ndarray] = {}
    m1000_days_by_tour: dict[str, np.ndarray] = {}
    for tour in ("atp", "wta"):
        sub_t = df[df["tour"] == tour]
        sl_days = sorted(sub_t[sub_t["tourney_level"] == "G"]["days"].unique().tolist())
        # Collapse tournament days within 20 days to a single Slam start Monday
        sl_starts: list[int] = []
        for d_val in sl_days:
            if not sl_starts or d_val - sl_starts[-1] > 20:
                sl_starts.append(int(d_val))
        slam_days_by_tour[tour] = np.array(sl_starts, dtype=np.int32)

        m_lvls = ("M",) if tour == "atp" else ("PM",)
        m_days = sorted(sub_t[sub_t["tourney_level"].isin(m_lvls)]["days"].unique().tolist())
        m_starts: list[int] = []
        for d_val in m_days:
            if not m_starts or d_val - m_starts[-1] > 10:
                m_starts.append(int(d_val))
        m1000_days_by_tour[tour] = np.array(m_starts, dtype=np.int32)

    # Precompute venue geography
    geo_cont = np.empty(n, dtype=object)
    geo_tz = np.full(n, np.nan, dtype=np.float64)
    tn_arr = df["tourney_name"].astype(str).to_numpy()
    geo_cache: dict[str, tuple[str, float]] = {}
    for i in range(n):
        res_g = geo_cache.get(tn_arr[i])
        if res_g is None:
            res_g = lookup_venue_geo(tn_arr[i])
            geo_cache[tn_arr[i]] = res_g
        geo_cont[i], geo_tz[i] = res_g

    # Pre-allocate output feature arrays (winner minus loser orientation; flipped via sgn at eval!)
    out_w_minus_l: dict[str, np.ndarray] = {c: np.zeros(n, dtype=np.float64) for c in ALL_TASK2_NEW_COLS}
    dt_p1_srv = np.full(n, np.nan, dtype=np.float64)
    dt_p2_srv = np.full(n, np.nan, dtype=np.float64)
    dt_v1 = np.full(n, 0.04, dtype=np.float64)
    dt_v2 = np.full(n, 0.04, dtype=np.float64)

    # Causal state structures (updated strictly AFTER reading pre-match features!)
    # Per-player recent match history deque: (day, sets, games, mins, went_dist, is_5set, surface, cont, tz, tid, is_pre_slam_late)
    hist: dict[str, deque[tuple[Any, ...]]] = {}
    # Tiebreak clutch tracker: uid -> (tb_excess_sum, tb_n, last_day)
    tb_state: dict[str, tuple[float, float, int]] = {}
    # Dual-track causal serve/return tracker anchored on Track A p_point_geo
    sr_tracker = pwdt.CausalServeReturnTracker(
        hl_days=365.0, prior_arc_ov=320.0, prior_arc_sf=240.0, prior_bp=40.0
    )

    tours = df["tour"].to_numpy()
    days = df["days"].to_numpy()
    tids = df["tourney_id"].astype(str).to_numpy()
    tlvl = df["tourney_level"].astype(str).to_numpy()
    surfs = df["surface_norm"].to_numpy()
    rstr = df["round_str"].to_numpy()
    rord = df["round_ord"].to_numpy()
    bos = df["best_of"].to_numpy()
    wu = df["winner_uid"].to_numpy()
    lu = df["loser_uid"].to_numpy()
    wr = pd.to_numeric(df["winner_rank"], errors="coerce").to_numpy(dtype=np.float64)
    lr = pd.to_numeric(df["loser_rank"], errors="coerce").to_numpy(dtype=np.float64)
    we = df["winner_entry"].fillna("").astype(str).str.upper().to_numpy()
    le = df["loser_entry"].fillna("").astype(str).str.upper().to_numpy()
    scores = df["score"].astype(str).to_numpy()
    mins_raw = pd.to_numeric(df["minutes"], errors="coerce").to_numpy(dtype=np.float64)

    w_svpt = pd.to_numeric(df["w_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    w_svwon = (
        pd.to_numeric(df["w_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
        + pd.to_numeric(df["w_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    )
    l_svpt = pd.to_numeric(df["l_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    l_svwon = (
        pd.to_numeric(df["l_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
        + pd.to_numeric(df["l_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    )
    w_bps = pd.to_numeric(df["w_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    w_bpf = pd.to_numeric(df["w_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)
    l_bps = pd.to_numeric(df["l_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    l_bpf = pd.to_numeric(df["l_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)

    def _next_event_gap(arr: np.ndarray, cur_d: int) -> int:
        pos = int(np.searchsorted(arr, cur_d + 1, side="left"))
        if pos < len(arr):
            return int(arr[pos] - cur_d)
        return 999

    def _read_player_fatigue(uid: str, cur_d: int, cur_sf: str, cur_cont: str, cur_tz: float, cur_tid: str) -> dict[str, float]:
        dq = hist.get(uid)
        if not dq:
            return {
                "sets_7d": 0.0, "sets_14d": 0.0, "games_7d": 0.0, "games_14d": 0.0,
                "mins_7d": 0.0, "mins_14d": 0.0, "acute_chronic": 0.0,
                "b2b_decider": 0.0, "prev_decider_st": 0.0, "prev_5set": 0.0,
                "cont_jump": 0.0, "tz_shift": 0.0, "surf_switch_heavy": 0.0,
                "warmup_deep_10d": 0.0,
            }
        s7 = s14 = g7 = g14 = m7 = m14 = m28 = 0.0
        other_sf_g14 = 0.0
        same_sf_14 = 0
        warmup_deep = 0.0
        recent_deciders: list[tuple[int, int, str]] = []
        last_rec = None
        for rec in dq:
            d_p, st_p, gm_p, mn_p, wd_p, is5_p, sf_p, ct_p, tz_p, tid_p, wdeep_p = rec
            dt = cur_d - d_p
            if dt > 35:
                continue
            if dt <= 28:
                m28 += mn_p
            if dt <= 14:
                s14 += st_p
                g14 += gm_p
                m14 += mn_p
                if sf_p != cur_sf:
                    other_sf_g14 += gm_p
                else:
                    same_sf_14 += 1
            if dt <= 10 and wdeep_p > 0.5 and tid_p != cur_tid:
                warmup_deep = 1.0
            if dt <= 7:
                s7 += st_p
                g7 += gm_p
                m7 += mn_p
            if dt <= 6:
                recent_deciders.append((dt, wd_p, tid_p))
            last_rec = rec

        # Back-to-back deciding-set matches (at least 2 of last 2 matches in <= 6d went distance)
        b2b_dec = 1.0 if (len(recent_deciders) >= 2 and recent_deciders[-1][1] == 1 and recent_deciders[-2][1] == 1) else 0.0
        prev_dec_st = 0.0
        prev_5s = 0.0
        cont_jump = 0.0
        tz_shift = 0.0
        if last_rec is not None:
            d_p, _, _, _, wd_p, is5_p, _, ct_p, tz_p, tid_p, _ = last_rec
            dt_last = max(0, cur_d - d_p)
            if tid_p == cur_tid and wd_p == 1:
                prev_dec_st = 1.0
            if dt_last <= 5 and is5_p == 1:
                prev_5s = 1.0
            if dt_last <= 10 and cur_cont != "UNK" and ct_p != "UNK" and cur_cont != ct_p:
                cont_jump = math.exp(-dt_last / 6.0)
            if dt_last <= 12 and np.isfinite(cur_tz) and np.isfinite(tz_p):
                dz = abs(cur_tz - tz_p)
                if dz > 12.0:
                    dz = 24.0 - dz
                tz_shift = (dz / 12.0) * math.exp(-dt_last / 5.0)

        surf_sw_heavy = (other_sf_g14 / 30.0) if (same_sf_14 == 0 and other_sf_g14 > 0.0) else 0.0
        ac_ratio = m7 / (m28 / 4.0 + 75.0)
        return {
            "sets_7d": s7, "sets_14d": s14, "games_7d": g7, "games_14d": g14,
            "mins_7d": m7, "mins_14d": m14, "acute_chronic": ac_ratio,
            "b2b_decider": b2b_dec, "prev_decider_st": prev_dec_st, "prev_5set": prev_5s,
            "cont_jump": cont_jump, "tz_shift": tz_shift, "surf_switch_heavy": surf_sw_heavy,
            "warmup_deep_10d": warmup_deep,
        }

    def _read_tb_clutch(uid: str, cur_d: int) -> float:
        st = tb_state.get(uid)
        if st is None:
            return 0.0
        ex_sum, tb_n, ld = st
        g = math.pow(0.5, max(0, cur_d - ld) / 540.0)
        return (ex_sum * g) / (tb_n * g + 25.0)

    def _update_tb(uid: str, cur_d: int, won_tb: int, lost_tb: int) -> None:
        tot = won_tb + lost_tb
        if tot <= 0:
            return
        ex_sum, tb_n, ld = tb_state.get(uid, (0.0, 0.0, cur_d))
        g = math.pow(0.5, max(0, cur_d - ld) / 540.0)
        ex_sum = ex_sum * g + (won_tb - 0.5 * tot)
        tb_n = tb_n * g + float(tot)
        tb_state[uid] = (ex_sum, tb_n, cur_d)

    # Process strictly in chronological (days, tourney_id, round_ord) order.
    # For same-day different-tournament matches or same-round matches, batch updates per (days, round_ord)
    # so NO match in the same round can ever see another same-day/same-round outcome!
    grp_keys = days.astype(np.int64) * 1000 + rord.astype(np.int64)
    boundaries = np.flatnonzero(np.concatenate([[True], grp_keys[1:] != grp_keys[:-1], [True]]))

    for bi in range(len(boundaries) - 1):
        s_i, e_i = int(boundaries[bi]), int(boundaries[bi + 1])

        # PHASE A: Read ALL pre-match features for matches in [s_i, e_i)
        pending_updates: list[tuple[int, dict[str, Any]]] = []
        for i in range(s_i, e_i):
            t_i = tours[i]
            d_i = int(days[i])
            sf_i = surfs[i]
            tid_i = tids[i]
            lvl_i = tlvl[i]
            r_i = rstr[i]
            bo_i = int(bos[i])
            w_u, l_u = wu[i], lu[i]

            # --- Family 1: Look-Ahead Slam Rotation / Tanking Risk ---
            gap_slam = _next_event_gap(slam_days_by_tour[t_i], d_i)
            gap_m1000 = _next_event_gap(m1000_days_by_tour[t_i], d_i)
            is_warmup_lvl = lvl_i in ("A", "P", "I", "250", "500")
            is_pre_slam = 1.0 if (is_warmup_lvl and 1 <= gap_slam <= 10) else 0.0
            is_pre_m1000 = 1.0 if (is_warmup_lvl and 1 <= gap_m1000 <= 10 and lvl_i not in ("M", "PM", "G")) else 0.0
            is_late_rd = 1.0 if r_i in ("QF", "SF", "F") else 0.0
            is_slam_early = 1.0 if (lvl_i == "G" and r_i in ("R128", "R64")) else 0.0

            rw_v, rl_v = wr[i], lr[i]
            ok_r = np.isfinite(rw_v) and np.isfinite(rl_v) and rw_v > 0 and rl_v > 0
            w_t32 = 1.0 if (ok_r and rw_v <= 32.0) else 0.0
            l_t32 = 1.0 if (ok_r and rl_v <= 32.0) else 0.0
            w_t16 = 1.0 if (ok_r and rw_v <= 16.0) else 0.0
            l_t16 = 1.0 if (ok_r and rl_v <= 16.0) else 0.0
            w_t20 = 1.0 if (ok_r and rw_v <= 20.0) else 0.0
            l_t20 = 1.0 if (ok_r and rl_v <= 20.0) else 0.0
            w_qfight = 1.0 if ((ok_r and rw_v > 60.0) or we[i] in ("Q", "LL")) else 0.0
            l_qfight = 1.0 if ((ok_r and rl_v > 60.0) or le[i] in ("Q", "LL")) else 0.0
            log_r_motiv = (math.log1p(rw_v) - math.log1p(rl_v)) if ok_r else 0.0

            fw = _read_player_fatigue(w_u, d_i, sf_i, geo_cont[i], geo_tz[i], tid_i)
            fl = _read_player_fatigue(l_u, d_i, sf_i, geo_cont[i], geo_tz[i], tid_i)

            out_w_minus_l["pre_slam_top32_diff"][i] = is_pre_slam * (w_t32 - l_t32)
            out_w_minus_l["pre_slam_top16_diff"][i] = is_pre_slam * (w_t16 - l_t16)
            out_w_minus_l["pre_slam_rank_motiv_diff"][i] = is_pre_slam * log_r_motiv
            out_w_minus_l["pre_slam_late_top32_diff"][i] = is_pre_slam * is_late_rd * (w_t32 - l_t32)
            out_w_minus_l["pre_slam_qual_fight_diff"][i] = is_pre_slam * (w_qfight - l_qfight)
            out_w_minus_l["slam_r1_after_warmup_deep_diff"][i] = is_slam_early * (fw["warmup_deep_10d"] - fl["warmup_deep_10d"])
            out_w_minus_l["pre_m1000_top20_diff"][i] = is_pre_m1000 * (w_t20 - l_t20)

            # --- Family 2: Cumulative Fatigue, Back-to-Back 3/5-Setters & Travel ---
            out_w_minus_l["sets_7d_diff"][i] = fw["sets_7d"] - fl["sets_7d"]
            out_w_minus_l["sets_14d_diff"][i] = fw["sets_14d"] - fl["sets_14d"]
            out_w_minus_l["games_7d_diff"][i] = fw["games_7d"] - fl["games_7d"]
            out_w_minus_l["games_14d_diff"][i] = fw["games_14d"] - fl["games_14d"]
            out_w_minus_l["mins_7d_diff"][i] = fw["mins_7d"] - fl["mins_7d"]
            out_w_minus_l["mins_14d_diff"][i] = fw["mins_14d"] - fl["mins_14d"]
            out_w_minus_l["acute_chronic_min_diff"][i] = fw["acute_chronic"] - fl["acute_chronic"]
            out_w_minus_l["b2b_decider_diff"][i] = fw["b2b_decider"] - fl["b2b_decider"]
            out_w_minus_l["prev_decider_same_tourn_diff"][i] = fw["prev_decider_st"] - fl["prev_decider_st"]
            out_w_minus_l["prev_5setter_diff"][i] = fw["prev_5set"] - fl["prev_5set"]
            out_w_minus_l["travel_continent_jump_diff"][i] = fw["cont_jump"] - fl["cont_jump"]
            out_w_minus_l["travel_tz_shift_diff"][i] = fw["tz_shift"] - fl["tz_shift"]
            out_w_minus_l["surf_switch_heavy_diff"][i] = fw["surf_switch_heavy"] - fl["surf_switch_heavy"]

            # --- Family 3: Dual-Track Causal Serve/Return Surface & Clutch Quality ---
            sk_w = sr_tracker.get_player_skill(t_i, w_u, sf_i, d_i)
            sk_l = sr_tracker.get_player_skill(t_i, l_u, sf_i, d_i)
            p_base = resolve_neutral_serve_prob(tour=t_i, surface=sf_i)

            p_w_vs_l = float(np.clip(p_base + sk_w["srv_sf"] - sk_l["ret_sf"], 0.25, 0.90))
            p_l_vs_w = float(np.clip(p_base + sk_l["srv_sf"] - sk_w["ret_sf"], 0.25, 0.90))
            dt_p1_srv[i] = p_w_vs_l
            dt_p2_srv[i] = p_l_vs_w
            # Approximate point-logit epistemic variance
            dt_v1[i] = 1.0 / (sk_w["eff_srv_pts"] / 35.0 + 10.0) + 1.0 / (sk_l["eff_ret_pts"] / 35.0 + 10.0)
            dt_v2[i] = 1.0 / (sk_l["eff_srv_pts"] / 35.0 + 10.0) + 1.0 / (sk_w["eff_ret_pts"] / 35.0 + 10.0)

            srv_sf_diff = sk_w["srv_sf"] - sk_l["srv_sf"]
            ret_sf_diff = sk_w["ret_sf"] - sk_l["ret_sf"]
            out_w_minus_l["dt_srv_surf_diff"][i] = srv_sf_diff
            out_w_minus_l["dt_ret_surf_diff"][i] = ret_sf_diff
            out_w_minus_l["dt_srv_ov_diff"][i] = sk_w["srv_ov"] - sk_l["srv_ov"]
            out_w_minus_l["dt_ret_ov_diff"][i] = sk_w["ret_ov"] - sk_l["ret_ov"]
            out_w_minus_l["dt_matchup_spw_diff"][i] = p_w_vs_l - p_l_vs_w
            out_w_minus_l["dt_bp_save_clutch_diff"][i] = sk_w["bp_srv"] - sk_l["bp_srv"]
            out_w_minus_l["dt_bp_conv_clutch_diff"][i] = sk_w["bp_ret"] - sk_l["bp_ret"]
            out_w_minus_l["dt_tb_clutch_diff"][i] = _read_tb_clutch(w_u, d_i) - _read_tb_clutch(l_u, d_i)
            out_w_minus_l["dt_srv_ret_dom_diff"][i] = (sk_w["srv_sf"] + sk_w["ret_sf"]) - (sk_l["srv_sf"] + sk_l["ret_sf"])
            out_w_minus_l["dt_srv_x_bo5_diff"][i] = srv_sf_diff * (1.0 if bo_i >= 5 else 0.0)
            out_w_minus_l["dt_srv_x_grass_diff"][i] = srv_sf_diff * (1.0 if sf_i == "grass" else 0.0)
            out_w_minus_l["dt_ret_x_wta_diff"][i] = ret_sf_diff * (1.0 if t_i == "wta" else 0.0)

            sc = parse_score_details(scores[i], bo_i)
            sc["is_pre_slam_late"] = 1.0 if (is_pre_slam > 0.5 and is_late_rd > 0.5) else 0.0
            pending_updates.append((i, sc))

        # PHASE B: Apply ALL post-match updates strictly AFTER reading all pre-match features in batch
        for i, sc in pending_updates:
            if sc["is_wo"]:
                continue
            t_i = tours[i]
            d_i = int(days[i])
            sf_i = surfs[i]
            tid_i = tids[i]
            bo_i = int(bos[i])
            w_u, l_u = wu[i], lu[i]
            m_val = float(mins_raw[i]) if (np.isfinite(mins_raw[i]) and 15.0 <= mins_raw[i] <= 480.0) else (
                145.0 if bo_i >= 5 else 95.0
            )
            rec_tuple = (
                d_i, float(sc["total_sets"]), float(sc["total_games"]), m_val,
                int(sc["went_distance"]), int(sc["is_5setter"]),
                sf_i, geo_cont[i], float(geo_tz[i]), tid_i, float(sc["is_pre_slam_late"]),
            )
            for u_k in (w_u, l_u):
                dq = hist.get(u_k)
                if dq is None:
                    dq = deque(maxlen=30)
                    hist[u_k] = dq
                dq.append(rec_tuple)

            _update_tb(w_u, d_i, sc["tb_won_w"], sc["tb_won_l"])
            _update_tb(l_u, d_i, sc["tb_won_l"], sc["tb_won_w"])

            sr_tracker.update_from_match_boxscore(
                tour=t_i,
                surface=sf_i,
                day=d_i,
                p1_key=w_u,
                p2_key=l_u,
                p1_svpt=w_svpt[i],
                p1_svwon=w_svwon[i],
                p2_svpt=l_svpt[i],
                p2_svwon=l_svwon[i],
                p1_bp_saved=w_bps[i],
                p1_bp_faced=w_bpf[i],
                p2_bp_saved=l_bps[i],
                p2_bp_faced=l_bpf[i],
            )

    # Vectorized exact 2D Gauss-Hermite physics match logit from Dual-Track serve/return!
    d1_logit = pwdt._logit(dt_p1_srv)
    d2_logit = pwdt._logit(dt_p2_srv)
    is_slam_22 = (tlvl == "G") & (df["year"].to_numpy() >= 2022)
    p_gh = gh.p_match_gh_vec(
        d1_logit, dt_v1, d2_logit, dt_v2, bos,
        sigma_form=0.14, rho_form=0.85, epistemic_scale=1.0,
        n_quad=5, deciding_tb_10=is_slam_22,
    )
    out_w_minus_l["dt_matchup_gh_logit"] = pwdt._logit(p_gh)

    out = pd.DataFrame({
        "date": df["date"].to_numpy(),
        "tour": tours,
        "winner_uid": wu,
        "loser_uid": lu,
        "tourney_level_raw": tlvl,
        "tourney_name_raw": tn_arr,
        **out_w_minus_l,
    })
    out = out[out["date"].dt.year >= start_year].drop_duplicates(
        subset=["date", "tour", "winner_uid", "loser_uid"], keep="first"
    ).reset_index(drop=True)
    print(f"Built Task 2 causal features ({len(out):,} rows, {len(ALL_TASK2_NEW_COLS)} features, {start_year}-{end_year}) in {time.time()-t0:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    df_out = build_task2_causal_features(start_year=2019, end_year=2026)
    out_p = SCRATCH_DIR / "task2_causal_features_2019_2026.parquet"
    df_out.to_parquet(out_p, index=False)
    print(f"Saved -> {out_p} ({len(df_out):,} rows)")
