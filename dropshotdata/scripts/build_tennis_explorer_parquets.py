#!/usr/bin/env python3
"""Build 3 browser-safe Snappy Parquets for the Tennis Stathead Match, Set & Tiebreak Explorer.

Outputs (all STRICTLY zero int64/uint64, zero NaN/Inf, Snappy compressed, <= 2.5 MB each):
  1. tennis_explorer_matches.parquet  (~15,000 2024-2026 ATP & WTA Tour + Grand Slam matches)
  2. tennis_explorer_sets.parquet     (~36,000 per-set rows with exact Markov Set WPA)
  3. tennis_explorer_players.parquet  (~500-900 ATP & WTA players with >= 10 tour matches)

Strictly leak-free modeling:
  - Uses pre-match overall & surface Elo ratings (`ro_winner`, `ro_loser`, `rs_winner`, `rs_loser`)
    from `dropshotdata/tune_scratch/elo_raw_ratings_full.parquet` (strictly chronological replay
    updating ratings ONLY after each match concludes, with M6_EloLag layoff decay and
    surface-own-expectation).
  - Calibrates single-set win probability `p_set = sigmoid(beta_ro * dro + beta_rs * w_surf * drs)`
    per (tour, surface) by minimizing exact Markov Best-of-3 / Best-of-5 match-outcome log-loss
    strictly on historical 2015-2023 tour matches (< 2024-01-01; zero overlap with 2024-2026).
  - Exact Markov set-state match Win Probability V(s_w, s_l | p_set, best_of) yields:
      * 0 negative set_wpa_pp for any set winner
      * wp_before, wp_after, winner_pre_wp, min_winner_wp strictly in [0, 1]
      * Exact telescopic identity across 100% of completed matches:
            sum(set_winner_sign * set_wpa_pp) == (1 - winner_pre_wp) * 100
        to < 1e-12 in float64 and < 1e-4 after float32 Parquet round-trip.

Usage:
  python dropshotdata/scripts/build_tennis_explorer_parquets.py
  python dropshotdata/scripts/build_tennis_explorer_parquets.py --upload
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

import _common
import bridge_tennismylife as bridge

DEFAULT_OUT_DIR = _common.BLOG / "tennis_explorer"
ELO_RAW_PATH = _common.SCRATCH / "elo_raw_ratings_full.parquet"
ELO_SNAP_PATH = _common.SCRATCH / "elo_state_snapshot.parquet"
TD_ODDS_DIR = _common.RAW / "odds"
BF_ODDS_PATHS = (
    Path("C:/dev/local_odds_cache/betfair/betfair_tennis_2023_2025_closing.parquet"),
    Path("C:/dev/local_odds_cache/betfair/betfair_tennis_2026_closing.parquet"),
)

R2_BUCKET = "inthegame-data"
R2_PREFIX = "tennis"
R2_PUBLIC_BASE = "https://data.inthegame.blog/tennis"
R2_CACHE_CONTROL = "public, max-age=300"

TRAIN_START_DATE = "2015-01-01"
TRAIN_CUTOFF_DATE = "2024-01-01"
TARGET_SEASONS = (2024, 2025, 2026)
MIN_PLAYER_MATCHES = 10
SURF_K0 = 15.0

ALLOWED_SURFACES = frozenset({"Hard", "Clay", "Grass"})
ALLOWED_ROUNDS = frozenset({"F", "SF", "QF", "R16", "R32", "R64", "R128", "RR"})
ALLOWED_LEVELS = frozenset({
    "Grand Slam",
    "Tour Finals",
    "Masters 1000",
    "ATP/WTA 500",
    "ATP/WTA 250",
})

# Non-standard/incomplete score regex (retirements, walkovers, defaults, abandoned)
NON_COMPLETED_RE = re.compile(
    r"RET|W/O|DEF|ABD|Walkover|Def\.|Unfinished|Played|ABN",
    flags=re.IGNORECASE,
)
SET_TOKEN_RE = re.compile(r"^(\d+)-(\d+)(?:\((\d+)\))?$")

# Canonical tournament display-name normalization across Sackmann (2024-25) and TML (2026)
TOURNEY_NAME_MAP: Dict[str, str] = {
    "Us Open": "US Open",
    "Rio De Janeiro": "Rio de Janeiro",
    "Monte Carlo": "Monte Carlo Masters",
    "Shanghai": "Shanghai Masters",
    "Tour Finals": "ATP Finals",
    "Riyadh Finals": "WTA Finals",
    "s Hertogenbosch": "'s-Hertogenbosch",
    "s-Hertogenbosch": "'s-Hertogenbosch",
}

# Official ATP 500 events (Sackmann labels both ATP 500 & ATP 250 as 'A')
ATP_500_BASE = frozenset({
    "Rotterdam",
    "Rio de Janeiro",
    "Acapulco",
    "Dubai",
    "Barcelona",
    "Halle",
    "Queen's Club",
    "Hamburg",
    "Washington",
    "Beijing",
    "Tokyo",
    "Vienna",
    "Basel",
})
# Dallas, Doha, and Munich were upgraded from ATP 250 to ATP 500 starting in 2025
ATP_500_2025_PLUS = ATP_500_BASE | frozenset({"Dallas", "Doha", "Munich"})

# Doha & Dubai became permanent WTA 1000 events starting in 2024 (Sackmann 2024 still tagged them 'P')
WTA_1000_NAMES = frozenset({
    "Doha",
    "Dubai",
    "Indian Wells",
    "Miami",
    "Madrid",
    "Rome",
    "Toronto",
    "Montreal",
    "Cincinnati",
    "Beijing",
    "Wuhan",
})

# Float columns that MUST preserve full float32 precision so exact telescoping holds after round-trip
FULL_PRECISION_FLOAT_COLS = frozenset({
    "winner_pre_wp",
    "min_winner_wp",
    "comeback_pp",
    "max_set_wpa_pp",
    "total_abs_wpa_pp",
    "wp_before",
    "wp_after",
    "set_wpa_pp",
})


# Float columns rounded to 2 decimals for compact storage
TWO_DEC_FLOAT_COLS = frozenset({
    "w_mkt_odds",
    "l_mkt_odds",
    "fav_exp_wins",
    "dog_exp_wins",
    "dog_overperf",
})


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(s or ""))
        if not unicodedata.combining(c)
    )


def _clean_name_tokens(s: str) -> List[str]:
    n = _strip_accents(s).lower().strip().replace("'", "").replace("\u2019", "")
    n = re.sub(r"[^a-z\s]", " ", n)
    return [p for p in n.split() if p]


def _odds_key_full(name: str) -> str:
    """'Felix Auger-Aliassime' -> 'auger aliassime f'."""
    parts = _clean_name_tokens(name)
    if len(parts) < 2:
        return " ".join(parts)
    return f"{' '.join(parts[1:])} {parts[0][0]}"


def _odds_key_full_last(name: str) -> str:
    """'Tomas Martin Etcheverry' -> 'etcheverry t'."""
    parts = _clean_name_tokens(name)
    if len(parts) < 2:
        return " ".join(parts)
    return f"{parts[-1]} {parts[0][0]}"


def _odds_key_short(name: str) -> str:
    """'Fernandez L.A.' -> 'fernandez l' | 'Auger-Aliassime F.' -> 'auger aliassime f'."""
    raw = _strip_accents(name).strip().replace("'", "").replace("\u2019", "")
    toks = [t for t in re.split(r"[\s\-]+", raw) if t]
    if len(toks) < 2:
        return " ".join(_clean_name_tokens(raw))
    init_idx = len(toks)
    for i in range(len(toks) - 1, 0, -1):
        t = toks[i]
        alpha = re.sub(r"[^A-Za-z]", "", t)
        if "." in t or len(alpha) == 1:
            init_idx = i
        else:
            break
    if init_idx == len(toks):
        init_idx = len(toks) - 1
    sur_toks = [re.sub(r"[^a-z]", "", t.lower()) for t in toks[:init_idx]]
    sur = " ".join(t for t in sur_toks if t)
    first_init = re.sub(r"[^a-z]", "", toks[init_idx].lower())
    init_ch = first_init[0] if first_init else ""
    return f"{sur} {init_ch}".strip()


def _odds_key_short_last(name: str) -> str:
    k = _odds_key_short(name)
    parts = k.split()
    if len(parts) < 2:
        return k
    return f"{parts[-2]} {parts[-1]}"


def _devig_power(o_w: np.ndarray, o_l: np.ndarray) -> np.ndarray:
    """Power-method de-vigging (Clarke, Kovalchik & Ingram 2017): solve (1/o_w)^k + (1/o_l)^k = 1."""
    pw = np.full(len(o_w), np.nan, dtype=np.float64)
    raw_w = 1.0 / o_w
    raw_l = 1.0 / o_l
    for i in range(len(o_w)):
        a, b = float(raw_w[i]), float(raw_l[i])
        if not (np.isfinite(a) and np.isfinite(b)) or a <= 0.0 or b <= 0.0:
            continue
        lo, hi = 0.5, 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (a ** mid) + (b ** mid) > 1.0:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        pw[i] = min(1.0 - 1e-6, max(1e-6, a ** k))
    return pw


def join_historical_market_odds(matches_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Join real pre-match closing market odds onto 2024-2026 matches.

    Priority order: Pinnacle (tennis-data PSW/PSL) -> Betfair Exchange closing ->
    tennis-data Consensus Avg -> Bet365. Unmatched rows get 0.0 / '' (zero NaN/Inf).
    """
    t0 = time.time()
    m = matches_df[["match_id", "match_date", "season", "tour", "winner_name", "loser_name"]].copy()
    m["date_dt"] = pd.to_datetime(m["match_date"], errors="coerce")
    m["tour_l"] = m["tour"].astype(str).str.lower()
    m["kw1"] = m["winner_name"].map(_odds_key_full)
    m["kl1"] = m["loser_name"].map(_odds_key_full)
    m["kw2"] = m["winner_name"].map(_odds_key_full_last)
    m["kl2"] = m["loser_name"].map(_odds_key_full_last)

    # 1. Load tennis-data.co.uk workbooks (2024-2026 ATP & WTA)
    td_frames: List[pd.DataFrame] = []
    for tour in ("atp", "wta"):
        for yr in TARGET_SEASONS:
            fpath = TD_ODDS_DIR / tour / f"{yr}.xlsx"
            if not fpath.exists():
                continue
            df_o = pd.read_excel(fpath)
            df_o.columns = [str(c).strip() for c in df_o.columns]
            df_o["tour"] = tour
            td_frames.append(df_o)

    if td_frames:
        td = pd.concat(td_frames, ignore_index=True)
        td = td.dropna(subset=["Winner", "Loser", "Date"]).copy()
        td["date_o"] = pd.to_datetime(td["Date"], errors="coerce")
        td = td.dropna(subset=["date_o"]).copy()
        for col in ("PSW", "PSL", "AvgW", "AvgL", "B365W", "B365L"):
            if col not in td.columns:
                td[col] = np.nan
            td[col] = pd.to_numeric(td[col], errors="coerce")
        has_ps = (td["PSW"] > 1.0) & (td["PSL"] > 1.0) & (td["PSW"] <= 200.0) & (td["PSL"] <= 200.0)
        has_avg = (td["AvgW"] > 1.0) & (td["AvgL"] > 1.0) & (td["AvgW"] <= 200.0) & (td["AvgL"] <= 200.0)
        has_b365 = (td["B365W"] > 1.0) & (td["B365L"] > 1.0) & (td["B365W"] <= 200.0) & (td["B365L"] <= 200.0)
        td["td_w"] = np.where(has_ps, td["PSW"], np.where(has_avg, td["AvgW"], np.where(has_b365, td["B365W"], np.nan)))
        td["td_l"] = np.where(has_ps, td["PSL"], np.where(has_avg, td["AvgL"], np.where(has_b365, td["B365L"], np.nan)))
        td["td_src"] = np.where(has_ps, "Pinnacle", np.where(has_avg, "Avg", np.where(has_b365, "B365", "")))
        td = td[td["td_w"].notna() & td["td_l"].notna()].copy()
        td["kw1"] = td["Winner"].map(_odds_key_short)
        td["kl1"] = td["Loser"].map(_odds_key_short)
        td["kw2"] = td["Winner"].map(_odds_key_short_last)
        td["kl2"] = td["Loser"].map(_odds_key_short_last)

        j1 = m[["match_id", "tour_l", "date_dt", "kw1", "kl1"]].merge(
            td[["tour", "date_o", "kw1", "kl1", "td_w", "td_l", "td_src"]],
            left_on=["tour_l", "kw1", "kl1"], right_on=["tour", "kw1", "kl1"], how="inner",
        )
        j1["gap"] = (j1["date_o"] - j1["date_dt"]).dt.days
        j1 = j1[(j1["gap"] >= -3) & (j1["gap"] <= 21)].copy()
        j1["abs_gap"] = j1["gap"].abs()
        j1 = j1.sort_values("abs_gap").drop_duplicates(subset=["match_id"], keep="first")

        rem = m[~m["match_id"].isin(j1["match_id"])]
        j2 = rem[["match_id", "tour_l", "date_dt", "kw2", "kl2"]].merge(
            td[["tour", "date_o", "kw2", "kl2", "td_w", "td_l", "td_src"]],
            left_on=["tour_l", "kw2", "kl2"], right_on=["tour", "kw2", "kl2"], how="inner",
        )
        j2["gap"] = (j2["date_o"] - j2["date_dt"]).dt.days
        j2 = j2[(j2["gap"] >= -3) & (j2["gap"] <= 21)].copy()
        j2["abs_gap"] = j2["gap"].abs()
        j2 = j2.sort_values("abs_gap").drop_duplicates(subset=["match_id"], keep="first")
        j_td = pd.concat(
            [j1[["match_id", "td_w", "td_l", "td_src"]], j2[["match_id", "td_w", "td_l", "td_src"]]],
            ignore_index=True,
        )
    else:
        j_td = pd.DataFrame(columns=["match_id", "td_w", "td_l", "td_src"])

    # 2. Load Betfair Exchange closing odds cache (2023-2026) when available locally
    bf_frames: List[pd.DataFrame] = []
    for bf_path in BF_ODDS_PATHS:
        if bf_path.exists():
            bf_frames.append(pd.read_parquet(bf_path))

    if bf_frames:
        bf = pd.concat(bf_frames, ignore_index=True)
        mo = bf[
            (bf["market_type"] == "MATCH_ODDS")
            & bf["closing_fair_p"].notna()
            & (bf["closing_ltp"] > 1.0)
            & (bf["closing_ltp"] <= 200.0)
            & (bf["overround"].between(0.95, 1.15))
        ].copy()
        mo["bf_date"] = pd.to_datetime(mo["open_date"].astype(str).str.slice(0, 10), errors="coerce")
        mo = mo[mo["bf_date"] >= "2023-12-25"].copy()
        cnt = mo.groupby("market_id").size()
        mo = mo[mo["market_id"].isin(cnt[cnt == 2].index)].copy()
        mo["k1"] = mo["runner_name"].map(_odds_key_full)
        mo["k2"] = mo["runner_name"].map(_odds_key_full_last)
        g = mo.sort_values(["market_id", "runner_id"]).groupby("market_id")
        r0 = g.nth(0).reset_index()
        r1 = g.nth(1).reset_index()
        m_bf = pd.DataFrame({
            "bf_date": r0["bf_date"],
            "kw1": r0["k1"], "kl1": r1["k1"], "kw2": r0["k2"], "kl2": r1["k2"],
            "bf_w": r0["closing_ltp"].values, "bf_l": r1["closing_ltp"].values,
            "bf_pw": r0["closing_fair_p"].values, "bf_pl": r1["closing_fair_p"].values,
            "s_w": r0["status"].values, "s_l": r1["status"].values,
        })
        bf_both = pd.concat([
            m_bf,
            m_bf.rename(columns={
                "kw1": "kl1", "kl1": "kw1", "kw2": "kl2", "kl2": "kw2",
                "bf_w": "bf_l", "bf_l": "bf_w", "bf_pw": "bf_pl", "bf_pl": "bf_pw",
                "s_w": "s_l", "s_l": "s_w",
            }),
        ], ignore_index=True)
        bf_both = bf_both[(bf_both["s_w"] == "WINNER") & (bf_both["s_l"] == "LOSER")].copy()

        jb1 = m[["match_id", "date_dt", "kw1", "kl1"]].merge(
            bf_both[["bf_date", "kw1", "kl1", "bf_w", "bf_l", "bf_pw"]],
            on=["kw1", "kl1"], how="inner",
        )
        jb1["gap"] = (jb1["bf_date"] - jb1["date_dt"]).dt.days
        jb1 = jb1[(jb1["gap"] >= -3) & (jb1["gap"] <= 21)].copy()
        jb1["abs_gap"] = jb1["gap"].abs()
        jb1 = jb1.sort_values("abs_gap").drop_duplicates(subset=["match_id"], keep="first")

        rem_b = m[~m["match_id"].isin(jb1["match_id"])]
        jb2 = rem_b[["match_id", "date_dt", "kw2", "kl2"]].merge(
            bf_both[["bf_date", "kw2", "kl2", "bf_w", "bf_l", "bf_pw"]],
            on=["kw2", "kl2"], how="inner",
        )
        jb2["gap"] = (jb2["bf_date"] - jb2["date_dt"]).dt.days
        jb2 = jb2[(jb2["gap"] >= -3) & (jb2["gap"] <= 21)].copy()
        jb2["abs_gap"] = jb2["gap"].abs()
        jb2 = jb2.sort_values("abs_gap").drop_duplicates(subset=["match_id"], keep="first")
        j_bf = pd.concat(
            [jb1[["match_id", "bf_w", "bf_l", "bf_pw"]], jb2[["match_id", "bf_w", "bf_l", "bf_pw"]]],
            ignore_index=True,
        )
    else:
        j_bf = pd.DataFrame(columns=["match_id", "bf_w", "bf_l", "bf_pw"])

    # 3. Combine with priority: Pinnacle -> Betfair -> tennis-data Avg -> Bet365
    comb = m[["match_id", "season", "tour"]].merge(j_td, on="match_id", how="left").merge(j_bf, on="match_id", how="left")
    has_ps_td = comb["td_src"] == "Pinnacle"
    has_bf = comb["bf_w"].notna() & comb["bf_l"].notna()
    has_td = comb["td_w"].notna() & comb["td_l"].notna()

    w_odds = np.where(has_ps_td, comb["td_w"], np.where(has_bf, comb["bf_w"], np.where(has_td, comb["td_w"], np.nan)))
    l_odds = np.where(has_ps_td, comb["td_l"], np.where(has_bf, comb["bf_l"], np.where(has_td, comb["td_l"], np.nan)))
    mkt_src = np.where(has_ps_td, "Pinnacle", np.where(has_bf, "Betfair", np.where(has_td, comb["td_src"].fillna(""), "")))

    valid = np.isfinite(w_odds) & np.isfinite(l_odds) & (w_odds > 1.0) & (l_odds > 1.0)
    mkt_wp = np.zeros(len(comb), dtype=np.float64)
    mkt_wp[valid] = _devig_power(w_odds[valid], l_odds[valid])
    use_bf = (~has_ps_td) & has_bf & valid
    mkt_wp[use_bf] = np.clip(comb.loc[use_bf, "bf_pw"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)

    out = pd.DataFrame({
        "match_id": comb["match_id"].values,
        "w_mkt_odds": np.where(valid, w_odds, 0.0).astype(np.float64),
        "l_mkt_odds": np.where(valid, l_odds, 0.0).astype(np.float64),
        "mkt_wp_w": np.where(valid, mkt_wp, 0.0).astype(np.float64),
        "mkt_src": np.where(valid, mkt_src, ""),
    })

    cov_by_season = {}
    for yr in TARGET_SEASONS:
        s_mask = comb["season"] == yr
        n_s = int(s_mask.sum())
        n_v = int((s_mask & valid).sum())
        cov_by_season[str(yr)] = {"matched": n_v, "total": n_s, "pct": round(100.0 * n_v / max(n_s, 1), 2)}

    src_counts = pd.Series(out.loc[valid, "mkt_src"]).value_counts().to_dict()
    stats = {
        "matched": int(valid.sum()),
        "total": int(len(comb)),
        "coverage_pct": round(100.0 * float(valid.mean()), 2),
        "by_source": {str(k): int(v) for k, v in src_counts.items()},
        "by_season": cov_by_season,
    }
    print(
        f"      Historical market closing odds joined: {stats['matched']:,}/{stats['total']:,} "
        f"({stats['coverage_pct']:.2f}%) in {time.time() - t0:.2f}s | sources={stats['by_source']}"
    )
    return out, stats


def _norm_tourney_name(name: str) -> str:
    s = str(name or "").strip()
    return TOURNEY_NAME_MAP.get(s, s)


def _classify_tourney_level(tour: str, season: int, raw_level: str, tourney_name: str) -> str | None:
    """Map raw Sackmann/TML tourney_level + tournament name to the 5 canonical Tour+Slam tiers."""
    lvl = str(raw_level or "").strip()
    tname = tourney_name.strip()

    # Exclude team cups, Olympics, ITF/125K, exhibitions, and Next Gen 4-game format
    if lvl in ("D", "O", "W", "35+H", "50+H", "C"):
        return None
    low = tname.lower()
    if "next gen" in low or "laver cup" in low or "davis cup" in low or "bjk" in low or "billie jean" in low:
        return None

    if lvl == "G":
        return "Grand Slam"
    if lvl == "F":
        return "Tour Finals"

    if tour == "ATP":
        if lvl in ("M", "1000"):
            return "Masters 1000"
        if lvl == "500":
            return "ATP/WTA 500"
        if lvl == "250":
            return "ATP/WTA 250"
        if lvl == "A":
            if tname == "United Cup":
                return "ATP/WTA 500"
            atp500 = ATP_500_2025_PLUS if season >= 2025 else ATP_500_BASE
            return "ATP/WTA 500" if tname in atp500 else "ATP/WTA 250"
        return None

    # WTA
    if lvl in ("PM", "1000"):
        return "Masters 1000"
    if tname in WTA_1000_NAMES and lvl in ("P", "PM", "1000"):
        return "Masters 1000"
    if lvl in ("P", "500"):
        return "ATP/WTA 500"
    if lvl in ("I", "250"):
        if tname == "United Cup":
            return "ATP/WTA 500"
        return "ATP/WTA 250"
    return None


def _surf_weight(ns_w: np.ndarray, ns_l: np.ndarray) -> np.ndarray:
    """Smooth surface experience weight in [0, 1) based on min prior surface matches."""
    n_eff = np.minimum(ns_w, ns_l).astype(np.float64)
    return n_eff / (n_eff + SURF_K0)


def markov_match_wp(s_a: int, s_b: int, p_set: float, best_of: int) -> float:
    """Exact Markov match win probability for player A at set score (s_a, s_b).

    Satisfies:
      V(n_req, s_b) = 1.0
      V(s_a, n_req) = 0.0
      V(s_a, s_b)   = p_set * V(s_a + 1, s_b) + (1 - p_set) * V(s_a, s_b + 1)
      V(s_a, s_b | p_set) + V(s_b, s_a | 1 - p_set) = 1.0
    """
    n_req = (int(best_of) + 1) // 2
    if s_a >= n_req:
        return 1.0
    if s_b >= n_req:
        return 0.0
    a = n_req - s_a
    b = n_req - s_b
    p = float(p_set)
    q = 1.0 - p
    # Exact Pascal / Negative Binomial probability player A reaches a more sets before B reaches b
    total = 0.0
    p_pow = p ** a
    for k in range(b):
        total += math.comb(a + k - 1, k) * p_pow * (q ** k)
    return min(1.0, max(0.0, total))


def _p_match_vec(p_s: np.ndarray, bo: np.ndarray) -> np.ndarray:
    """Vectorized pre-match (0, 0) Markov match WP for Best-of-3 and Best-of-5."""
    p3 = (p_s ** 2) * (3.0 - 2.0 * p_s)
    p5 = (p_s ** 3) * (10.0 - 15.0 * p_s + 6.0 * (p_s ** 2))
    return np.where(bo == 5, p5, p3)


def fit_leak_free_markov_calibration(elo_df: pd.DataFrame) -> Tuple[Dict[Tuple[str, str], Tuple[float, float]], dict]:
    """Fit (beta_ro, beta_rs) per (tour, surface) strictly on 2015-2023 tour matches (< 2024-01-01)."""
    t0 = time.time()
    tr = elo_df[
        (elo_df["level_file"] == "tour")
        & (elo_df["date"] >= TRAIN_START_DATE)
        & (elo_df["date"] < TRAIN_CUTOFF_DATE)
        & (elo_df["surface"].isin(ALLOWED_SURFACES))
        & (elo_df["best_of"].isin([3, 5]))
    ].copy()
    te = elo_df[
        (elo_df["level_file"] == "tour")
        & (elo_df["date"] >= TRAIN_CUTOFF_DATE)
        & (elo_df["surface"].isin(ALLOWED_SURFACES))
        & (elo_df["best_of"].isin([3, 5]))
    ].copy()

    params: Dict[Tuple[str, str], Tuple[float, float]] = {}
    metrics: dict = {"train_window": f"{TRAIN_START_DATE}..<{TRAIN_CUTOFF_DATE}", "cells": {}}

    for tour_u in ("ATP", "WTA"):
        for surf in ("Hard", "Clay", "Grass"):
            sub = tr[(tr["tour_u"] == tour_u) & (tr["surface"] == surf)]
            dro = (sub["ro_winner"].to_numpy(dtype=np.float64) - sub["ro_loser"].to_numpy(dtype=np.float64)) / 400.0
            drs = (sub["rs_winner"].to_numpy(dtype=np.float64) - sub["rs_loser"].to_numpy(dtype=np.float64)) / 400.0
            ws = _surf_weight(sub["n_surf_winner"].to_numpy(), sub["n_surf_loser"].to_numpy())
            bo = sub["best_of"].to_numpy(dtype=np.int32)

            # Antisymmetric zero-intercept model: maximizing log P(winner) over (winner, loser)
            # is mathematically identical to symmetrized binary log-likelihood over (+delta, y=1) and (-delta, y=0).
            def nll(theta: np.ndarray) -> float:
                b_ro, b_rs = float(theta[0]), float(theta[1])
                if b_ro < 0.0 or b_rs < 0.0:
                    return 1e6 + 100.0 * (min(0.0, b_ro) ** 2 + min(0.0, b_rs) ** 2)
                p_s = expit(b_ro * dro + b_rs * ws * drs)
                p_m = np.clip(_p_match_vec(p_s, bo), 1e-9, 1.0 - 1e-9)
                return float(-np.mean(np.log(p_m)))

            res = minimize(nll, np.array([1.0, 0.5]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
            b_ro, b_rs = float(res.x[0]), float(res.x[1])
            params[(tour_u, surf)] = (b_ro, b_rs)

            # OOS verification on 2024-2026
            sub_te = te[(te["tour_u"] == tour_u) & (te["surface"] == surf)]
            dro_t = (sub_te["ro_winner"].to_numpy(dtype=np.float64) - sub_te["ro_loser"].to_numpy(dtype=np.float64)) / 400.0
            drs_t = (sub_te["rs_winner"].to_numpy(dtype=np.float64) - sub_te["rs_loser"].to_numpy(dtype=np.float64)) / 400.0
            ws_t = _surf_weight(sub_te["n_surf_winner"].to_numpy(), sub_te["n_surf_loser"].to_numpy())
            bo_t = sub_te["best_of"].to_numpy(dtype=np.int32)
            p_s_t = expit(b_ro * dro_t + b_rs * ws_t * drs_t)
            p_m_t = np.clip(_p_match_vec(p_s_t, bo_t), 1e-9, 1.0 - 1e-9)
            p_raw = np.clip(sub_te["p_winner_recomputed"].to_numpy(dtype=np.float64), 1e-9, 1.0 - 1e-9)

            cell_key = f"{tour_u}_{surf}"
            metrics["cells"][cell_key] = {
                "n_train": int(len(sub)),
                "n_oos": int(len(sub_te)),
                "beta_ro": round(b_ro, 5),
                "beta_rs": round(b_rs, 5),
                "oos_ll_raw_elo": round(float(-np.mean(np.log(p_raw))), 5),
                "oos_ll_markov": round(float(-np.mean(np.log(p_m_t))), 5),
                "oos_brier_raw_elo": round(float(np.mean((1.0 - p_raw) ** 2)), 5),
                "oos_brier_markov": round(float(np.mean((1.0 - p_m_t) ** 2)), 5),
            }
            print(
                f"  [{cell_key:9s}] n_tr={len(sub):5,d} n_oos={len(sub_te):4,d} | "
                f"b_ro={b_ro:.4f} b_rs={b_rs:.4f} | "
                f"OOS LL: {metrics['cells'][cell_key]['oos_ll_raw_elo']:.4f} -> "
                f"{metrics['cells'][cell_key]['oos_ll_markov']:.4f} | "
                f"Brier: {metrics['cells'][cell_key]['oos_brier_raw_elo']:.4f} -> "
                f"{metrics['cells'][cell_key]['oos_brier_markov']:.4f}"
            )

    print(f"[1/5] Calibrated leak-free Markov set-WP model on {len(tr):,} historical matches in {time.time() - t0:.2f}s.")
    return params, metrics


def load_raw_tour_matches_2426() -> pd.DataFrame:
    """Load 2024-2025 frozen Sackmann CSVs + 2026 TML live feeds with canonical UIDs."""
    t0 = time.time()
    parts: List[pd.DataFrame] = []
    for tour in ("atp", "wta"):
        tour_u = tour.upper()
        for yr in (2024, 2025):
            p = _common.RAW / "github" / tour / f"{tour}_matches_{yr}.csv"
            if not p.exists():
                raise FileNotFoundError(f"Missing Sackmann archive CSV: {p}")
            df = pd.read_csv(p, low_memory=False)
            df["tour_u"] = tour_u
            df["season"] = yr
            df["winner_uid"] = tour + ":" + pd.to_numeric(df["winner_id"], errors="coerce").astype("Int64").astype(str)
            df["loser_uid"] = tour + ":" + pd.to_numeric(df["loser_id"], errors="coerce").astype("Int64").astype(str)
            parts.append(df)

        # 2026+ from TennisMyLife (reusing bridge_tennismylife name/ID crosswalk for 100% UID continuity)
        tml_frames = [bridge.read_tml(tour), bridge.read_tml_ongoing(tour)]
        df26 = bridge._dedupe_live_frames(tml_frames)
        if df26.empty:
            raise RuntimeError(f"TML live feed returned 0 rows for {tour} 2026+")
        # Restrict strictly to TARGET_SEASONS (2026)
        df26["season"] = pd.to_datetime(
            df26["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce"
        ).dt.year
        df26 = df26[df26["season"].isin(TARGET_SEASONS)].copy()

        name_to_id = bridge.build_name_to_id(tour)
        loose = bridge.build_loose_name_to_id(tour)
        for side in ("winner", "loser"):
            ids = []
            for name in df26[f"{side}_name"]:
                key = bridge.norm(name)
                if key in name_to_id:
                    ids.append(name_to_id[key])
                else:
                    hit = next((loose[lk] for lk in bridge.loose_keys(name) if lk in loose), None)
                    ids.append(hit if hit is not None else bridge.synthetic_id(key))
            df26[f"{side}_uid"] = [f"{tour}:{i}" for i in ids]
        df26["tour_u"] = tour_u
        parts.append(df26)

    raw = pd.concat(parts, ignore_index=True)
    print(f"[2/5] Loaded {len(raw):,} raw 2024-2026 ATP & WTA rows in {time.time() - t0:.2f}s.")
    return raw


def parse_match_sets(score_str: str, best_of: int) -> List[Tuple[int, int, str | None]] | None:
    """Parse score string into list of (w_games, l_games, tb_loser_pts_str) from match winner's view.

    Returns None if any token is non-standard or completed set count does not match best_of.
    """
    s = str(score_str or "").strip()
    if not s or NON_COMPLETED_RE.search(s):
        return None
    tokens = s.split()
    if not tokens:
        return None

    sets: List[Tuple[int, int, str | None]] = []
    sets_w = 0
    sets_l = 0
    for tok in tokens:
        m = SET_TOKEN_RE.match(tok)
        if not m:
            return None
        gw = int(m.group(1))
        gl = int(m.group(2))
        tb = m.group(3)
        if gw == gl:
            return None
        if gw > gl:
            sets_w += 1
        else:
            sets_l += 1
        sets.append((gw, gl, tb))

    n_req = (int(best_of) + 1) // 2
    if sets_w != n_req or sets_l >= n_req:
        return None
    return sets


def write_browser_safe_parquet(df: pd.DataFrame, path: Path) -> Tuple[int, int]:
    """Cast strictly to browser-safe Arrow types (ZERO int64/uint64, ZERO NaN/Inf) and write Snappy."""
    fields = []
    arrays = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            arr = pa.array(s.fillna(False).to_numpy(dtype=bool), type=pa.bool_())
            fields.append(pa.field(col, pa.bool_()))
        elif pd.api.types.is_integer_dtype(s):
            arr = pa.array(s.fillna(0).to_numpy(dtype=np.int32), type=pa.int32())
            fields.append(pa.field(col, pa.int32()))
        elif pd.api.types.is_float_dtype(s):
            vals = s.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                bad = int(np.sum(~np.isfinite(vals)))
                raise ValueError(f"Non-finite values ({bad}) detected in {path.name}.{col}")
            if col in FULL_PRECISION_FLOAT_COLS:
                arr = pa.array(vals.astype(np.float32), type=pa.float32())
            elif col in TWO_DEC_FLOAT_COLS:
                arr = pa.array(np.round(vals, 2).astype(np.float32), type=pa.float32())
            elif col.endswith("_elo") or col.endswith("_pct"):
                arr = pa.array(np.round(vals, 1).astype(np.float32), type=pa.float32())
            elif col.endswith("_pp"):
                arr = pa.array(np.round(vals, 2).astype(np.float32), type=pa.float32())
            else:
                arr = pa.array(np.round(vals, 4).astype(np.float32), type=pa.float32())
            fields.append(pa.field(col, pa.float32()))
        else:
            vals = s.fillna("").astype(str).tolist()
            arr = pa.array(vals, type=pa.string())
            fields.append(pa.field(col, pa.string()))
        arrays.append(arr)

    table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        str(path),
        compression="SNAPPY",
        use_dictionary=True,
        write_statistics=True,
    )
    return len(df), path.stat().st_size


def verify_parquet_file(path: Path) -> dict:
    """Hard schema & integrity check: zero int64/uint64, zero NaN/Inf, SNAPPY codec."""
    pf = pq.ParquetFile(str(path))
    tbl = pf.read()
    codecs = set()
    for rg in range(pf.num_row_groups):
        row_grp = pf.metadata.row_group(rg)
        for c in range(row_grp.num_columns):
            codecs.add(row_grp.column(c).compression)

    int64_cols = []
    non_finite_cols = {}
    schema_cols = []
    for field in tbl.schema:
        tstr = str(field.type)
        schema_cols.append(f"{field.name}:{tstr}")
        if tstr in ("int64", "uint64"):
            int64_cols.append(field.name)
        if pa.types.is_floating(field.type):
            arr = tbl[field.name].to_numpy(zero_copy_only=False)
            bad = int(np.sum(~np.isfinite(arr)))
            if bad > 0:
                non_finite_cols[field.name] = bad

    if int64_cols:
        raise AssertionError(f"{path.name}: forbidden int64/uint64 columns: {int64_cols}")
    if non_finite_cols:
        raise AssertionError(f"{path.name}: NaN/Inf detected: {non_finite_cols}")
    if not codecs.issubset({"SNAPPY"}):
        raise AssertionError(f"{path.name}: unexpected codecs {codecs}")

    return {
        "file": path.name,
        "rows": tbl.num_rows,
        "bytes": path.stat().st_size,
        "codecs": sorted(codecs),
        "int64_cols": 0,
        "non_finite": 0,
        "schema": schema_cols,
    }


def upload_to_r2(out_dir: Path, files: List[str]) -> List[dict]:
    """Upload verified parquets to Cloudflare R2 (Cache-Control: max-age=300) and verify HTTP 200."""
    wrangler = shutil.which("wrangler") or ("wrangler.cmd" if os.name == "nt" else "wrangler")
    results = []
    for fname in files:
        fpath = out_dir / fname
        obj_key = f"{R2_BUCKET}/{R2_PREFIX}/{fname}"
        cmd = [
            wrangler,
            "r2", "object", "put", obj_key,
            "--file", str(fpath),
            "--remote",
            "--content-type", "application/octet-stream",
            "--cache-control", R2_CACHE_CONTROL,
        ]
        print(f"  [R2 PUT] {obj_key} ({fpath.stat().st_size:,} bytes, {R2_CACHE_CONTROL})...")
        last_res = None
        for attempt in range(1, 4):
            last_res = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            if last_res.returncode == 0:
                break
            if attempt < 3:
                time.sleep(attempt * 3)
        if last_res is None or last_res.returncode != 0:
            out_s = last_res.stdout if last_res else ""
            err_s = last_res.stderr if last_res else ""
            raise RuntimeError(f"wrangler put failed for {fname}:\n{out_s}\n{err_s}")

        url = f"{R2_PUBLIC_BASE}/{fname}"
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "User-Agent": "dropshot-explorer-verify/1.0",
                "Cache-Control": "no-cache",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            body = resp.read()
        if status != 200:
            raise RuntimeError(f"Live URL {url} returned HTTP {status}")

        buf = pa.BufferReader(body)
        pf = pq.ParquetFile(buf)
        tbl = pf.read()
        n_int64 = sum(1 for f in tbl.schema if str(f.type) in ("int64", "uint64"))
        n_bad = 0
        for f in tbl.schema:
            if pa.types.is_floating(f.type):
                n_bad += int(np.sum(~np.isfinite(tbl[f.name].to_numpy(zero_copy_only=False))))
        assert n_int64 == 0 and n_bad == 0, f"Remote verification failed for {url}"
        print(
            f"  [LIVE OK] {url} -> HTTP 200 | {tbl.num_rows:,} rows | "
            f"{len(body):,} bytes | {len(tbl.schema)} cols | 0 int64 | 0 NaN/Inf"
        )
        results.append({
            "url": url,
            "http_status": status,
            "rows": tbl.num_rows,
            "bytes": len(body),
            "cols": len(tbl.schema),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tennis Stathead Match, Set & Tiebreak Explorer R2 Parquets")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for parquets")
    parser.add_argument("--elo-raw", default=str(ELO_RAW_PATH), help="Path to elo_raw_ratings_full.parquet")
    parser.add_argument("--elo-snap", default=str(ELO_SNAP_PATH), help="Path to elo_state_snapshot.parquet")
    parser.add_argument("--upload", action="store_true", help="Upload parquets to Cloudflare R2 and verify HTTP 200")
    args = parser.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load pre-match Elo history & fit leak-free Markov p_set calibration (< 2024-01-01)
    elo_path = Path(args.elo_raw)
    if not elo_path.exists():
        raise FileNotFoundError(f"Missing pre-match Elo file: {elo_path}")
    elo = pd.read_parquet(
        elo_path,
        columns=[
            "date", "tour", "level_file", "surface", "round", "best_of",
            "winner_uid", "loser_uid", "ro_winner", "ro_loser",
            "rs_winner", "rs_loser", "n_surf_winner", "n_surf_loser",
            "p_winner_recomputed",
        ],
    )
    elo["tour_u"] = elo["tour"].astype(str).str.upper()
    calib_params, calib_metrics = fit_leak_free_markov_calibration(elo)

    # 2. Load raw 2024-2026 ATP & WTA matches and filter to completed Tour + Grand Slam matches
    raw = load_raw_tour_matches_2426()
    raw["match_date"] = pd.to_datetime(
        raw["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    raw["surface_clean"] = raw["surface"].astype(str).str.strip().str.title()
    raw["round_clean"] = raw["round"].fillna("").astype(str).str.strip().replace({"f": "F"})
    raw["tourney_clean"] = raw["tourney_name"].map(_norm_tourney_name)
    raw["best_of_i"] = pd.to_numeric(raw["best_of"], errors="coerce").fillna(3).astype(int)

    raw["level_clean"] = [
        _classify_tourney_level(t, int(s), lv, tn)
        for t, s, lv, tn in zip(raw["tour_u"], raw["season"], raw["tourney_level"], raw["tourney_clean"])
    ]

    keep_mask = (
        raw["match_date"].notna()
        & raw["level_clean"].notna()
        & raw["surface_clean"].isin(ALLOWED_SURFACES)
        & raw["round_clean"].isin(ALLOWED_ROUNDS)
        & raw["best_of_i"].isin([3, 5])
        & ~raw["winner_uid"].str.contains("<NA>", na=True)
        & ~raw["loser_uid"].str.contains("<NA>", na=True)
    )
    cand = raw[keep_mask].copy().reset_index(drop=True)

    # Parse every set score strictly & drop retirements/walkovers/incomplete matches
    parsed_list = [parse_match_sets(sc, bo) for sc, bo in zip(cand["score"], cand["best_of_i"])]
    valid_score = [p is not None for p in parsed_list]
    n_dropped_score = int(len(cand) - sum(valid_score))
    cand = cand[valid_score].copy().reset_index(drop=True)
    parsed_sets = [p for p in parsed_list if p is not None]
    print(
        f"[3/5] Filtered to {len(cand):,} completed 2024-2026 ATP & WTA Tour+Slam matches "
        f"(excluded {n_dropped_score:,} retirements/walkovers/incomplete)."
    )

    # 3. Join strictly leak-free pre-match Elo from elo_raw_ratings_full.parquet
    elo_recent = elo[(elo["level_file"] == "tour") & (elo["date"] >= "2023-12-20")].copy()
    elo_recent["match_date"] = elo_recent["date"].dt.strftime("%Y-%m-%d")
    elo_recent["round_clean"] = elo_recent["round"].astype(str).str.strip().replace({"f": "F"})
    join_cols = ["tour_u", "match_date", "round_clean", "winner_uid", "loser_uid"]
    elo_dedup = elo_recent.drop_duplicates(subset=join_cols, keep="first")

    cand = cand.merge(
        elo_dedup[join_cols + ["ro_winner", "ro_loser", "rs_winner", "rs_loser", "n_surf_winner", "n_surf_loser"]],
        on=join_cols,
        how="left",
    )
    n_missing_elo = int(cand["ro_winner"].isna().sum())
    if n_missing_elo > 0:
        raise RuntimeError(
            f"{n_missing_elo} completed matches failed to join pre-match Elo in {elo_path.name}! "
            "Run regen_elo_raw_with_bridge.py first."
        )
    print(f"      Pre-match Elo exact join: {len(cand):,}/{len(cand):,} (100.00%).")

    # Deterministic unique match_id
    # Sort chronologically (date, tour, tourney_id, round_order, match_num) before assigning unique IDs
    round_order_map = {"R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "RR": 6, "SF": 7, "F": 8}
    cand["sort_r_ord"] = cand["round_clean"].map(round_order_map).fillna(9).astype(int)
    cand["sort_mnum"] = pd.to_numeric(cand["match_num"], errors="coerce").fillna(0).astype(int)
    cand["sort_orig_idx"] = np.arange(len(cand))
    cand = cand.sort_values(
        ["match_date", "season", "tour_u", "tourney_clean", "sort_r_ord", "sort_mnum", "winner_uid", "loser_uid"],
        kind="mergesort",
    ).reset_index(drop=True)
    parsed_sets = [parsed_sets[i] for i in cand["sort_orig_idx"].to_numpy()]

    # Build clean unique match_ids
    seen_ids: Dict[str, int] = {}
    match_ids: List[str] = []
    for r in cand.itertuples(index=False):
        tid = re.sub(r"[^A-Za-z0-9_-]+", "", str(r.tourney_id or "").strip()) or "T"
        base_id = f"{r.tour_u}_{int(r.season)}_{tid}_{int(r.sort_mnum)}"
        cnt = seen_ids.get(base_id, 0)
        seen_ids[base_id] = cnt + 1
        match_ids.append(base_id if cnt == 0 else f"{base_id}_{cnt}")
    cand["match_id"] = match_ids

    # 4. Build Table 1 (matches) and Table 2 (sets) with exact Markov WP & telescopic Set WPA
    print("[4/5] Computing exact Markov set-state WP & telescopic Set WPA across all matches & sets...")
    match_rows: List[dict] = []
    set_rows: List[dict] = []

    max_f64_tele_err = 0.0
    n_neg_wpa = 0

    for idx, r in enumerate(cand.itertuples(index=False)):
        sets = parsed_sets[idx]
        tour_u = str(r.tour_u)
        surf = str(r.surface_clean)
        bo = int(r.best_of_i)
        b_ro, b_rs = calib_params[(tour_u, surf)]

        ro_w = float(r.ro_winner)
        ro_l = float(r.ro_loser)
        rs_w = float(r.rs_winner)
        rs_l = float(r.rs_loser)
        ns_w = float(r.n_surf_winner)
        ns_l = float(r.n_surf_loser)

        dro = (ro_w - ro_l) / 400.0
        drs = (rs_w - rs_l) / 400.0
        ws = min(ns_w, ns_l) / (min(ns_w, ns_l) + SURF_K0)
        p_set_w = float(expit(b_ro * dro + b_rs * ws * drs))
        p_set_w = min(1.0 - 1e-6, max(1e-6, p_set_w))

        pre_wp_w = markov_match_wp(0, 0, p_set_w, bo)

        sw_running = 0
        sl_running = 0
        min_winner_wp = pre_wp_w
        max_set_wpa = 0.0
        total_abs_wpa = 0.0
        total_games = 0
        n_tiebreaks = 0
        tele_sum_w = 0.0
        set_winners_flags: List[bool] = []
        norm_score_tokens: List[str] = []

        w_key = str(r.winner_uid)
        w_name = str(r.winner_name).strip()
        l_key = str(r.loser_uid)
        l_name = str(r.loser_name).strip()

        for set_num, (g_mw, g_ml, tb_str) in enumerate(sets, start=1):
            total_games += g_mw + g_ml
            norm_tok = f"{g_mw}-{g_ml}({tb_str})" if tb_str is not None else f"{g_mw}-{g_ml}"
            norm_score_tokens.append(norm_tok)

            mw_won_set = g_mw > g_ml
            set_winners_flags.append(mw_won_set)

            v_before_mw = markov_match_wp(sw_running, sl_running, p_set_w, bo)
            if mw_won_set:
                sw_after = sw_running + 1
                sl_after = sl_running
                v_after_mw = markov_match_wp(sw_after, sl_after, p_set_w, bo)
                wp_before_sw = v_before_mw
                wp_after_sw = v_after_mw
                sw_before_sw, sl_before_sw = sw_running, sl_running
                set_w_key, set_w_name = w_key, w_name
                set_l_key, set_l_name = l_key, l_name
                games_w, games_l = g_mw, g_ml
                set_score_oriented = f"{games_w}-{games_l}({tb_str})" if tb_str is not None else f"{games_w}-{games_l}"
            else:
                sw_after = sw_running
                sl_after = sl_running + 1
                v_after_mw = markov_match_wp(sw_after, sl_after, p_set_w, bo)
                wp_before_sw = 1.0 - v_before_mw
                wp_after_sw = 1.0 - v_after_mw
                sw_before_sw, sl_before_sw = sl_running, sw_running
                set_w_key, set_w_name = l_key, l_name
                set_l_key, set_l_name = w_key, w_name
                games_w, games_l = g_ml, g_mw
                set_score_oriented = f"{games_w}-{games_l}({tb_str})" if tb_str is not None else f"{games_w}-{games_l}"

            set_wpa_pp = (wp_after_sw - wp_before_sw) * 100.0
            if set_wpa_pp < 0.0:
                n_neg_wpa += 1

            is_tb = bool((games_w == 7 and games_l == 6) or (tb_str is not None))
            if is_tb:
                n_tiebreaks += 1
            is_bagel = bool(games_w == 6 and games_l == 0)
            is_decider_set = bool(set_num == bo)

            tele_sum_w += set_wpa_pp if mw_won_set else -set_wpa_pp
            total_abs_wpa += set_wpa_pp
            if set_wpa_pp > max_set_wpa:
                max_set_wpa = set_wpa_pp
            if v_after_mw < min_winner_wp:
                min_winner_wp = v_after_mw

            set_rows.append({
                "set_id": f"{r.match_id}_S{set_num}",
                "match_id": str(r.match_id),
                "match_date": str(r.match_date),
                "season": int(r.season),
                "tour": tour_u,
                "tourney_name": str(r.tourney_clean),
                "tourney_level": str(r.level_clean),
                "surface": surf,
                "round": str(r.round_clean),
                "best_of": bo,
                "set_num": set_num,
                "set_winner_key": set_w_key,
                "set_winner_name": set_w_name,
                "set_loser_key": set_l_key,
                "set_loser_name": set_l_name,
                "games_w": games_w,
                "games_l": games_l,
                "set_score": set_score_oriented,
                "is_tiebreak": is_tb,
                "is_bagel": is_bagel,
                "is_decider_set": is_decider_set,
                "sets_w_before": sw_before_sw,
                "sets_l_before": sl_before_sw,
                "wp_before": wp_before_sw,
                "wp_after": wp_after_sw,
                "set_wpa_pp": set_wpa_pp,
                "won_match": mw_won_set,
            })

            sw_running, sl_running = sw_after, sl_after

        expected_tele = (1.0 - pre_wp_w) * 100.0
        tele_err = abs(tele_sum_w - expected_tele)
        if tele_err > max_f64_tele_err:
            max_f64_tele_err = tele_err

        is_decider = bool((bo == 3 and sl_running == 1) or (bo == 5 and sl_running == 2))
        is_comeback = bool(not set_winners_flags[0])
        is_2set_comeback = bool(bo == 5 and len(set_winners_flags) == 5 and (not set_winners_flags[0]) and (not set_winners_flags[1]))
        comeback_pp = max(0.0, (1.0 - min_winner_wp) * 100.0)
        upset_flag = bool(pre_wp_w < 0.35)

        w_ace_val = int(r.w_ace) if pd.notna(r.w_ace) and float(r.w_ace) >= 0 else 0
        l_ace_val = int(r.l_ace) if pd.notna(r.l_ace) and float(r.l_ace) >= 0 else 0
        min_val = int(r.minutes) if pd.notna(r.minutes) and float(r.minutes) > 0 else 0

        match_rows.append({
            "match_id": str(r.match_id),
            "match_date": str(r.match_date),
            "season": int(r.season),
            "tour": tour_u,
            "tourney_name": str(r.tourney_clean),
            "tourney_level": str(r.level_clean),
            "surface": surf,
            "round": str(r.round_clean),
            "best_of": bo,
            "winner_key": w_key,
            "winner_name": w_name,
            "loser_key": l_key,
            "loser_name": l_name,
            "winner_elo": ro_w,
            "loser_elo": ro_l,
            "score_str": " ".join(norm_score_tokens),
            "sets_w": sw_running,
            "sets_l": sl_running,
            "total_games": total_games,
            "n_tiebreaks": n_tiebreaks,
            "had_tiebreak": bool(n_tiebreaks > 0),
            "is_decider": is_decider,
            "is_comeback": is_comeback,
            "is_2set_comeback": is_2set_comeback,
            "winner_pre_wp": pre_wp_w,
            "min_winner_wp": min_winner_wp,
            "comeback_pp": comeback_pp,
            "upset_flag": upset_flag,
            "max_set_wpa_pp": max_set_wpa,
            "total_abs_wpa_pp": total_abs_wpa,
            "winner_aces": w_ace_val,
            "loser_aces": l_ace_val,
            "minutes": min_val,
        })

    assert n_neg_wpa == 0, f"Found {n_neg_wpa} negative set_wpa_pp rows!"
    assert max_f64_tele_err < 1e-10, f"float64 telescopic error too high: {max_f64_tele_err}"

    t_matches = (
        pd.DataFrame(match_rows)
        .sort_values(["match_date", "match_id"], ascending=[False, False])
        .reset_index(drop=True)
    )
    t_sets = (
        pd.DataFrame(set_rows)
        .sort_values(["match_date", "match_id", "set_num"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    # Join real historical pre-match closing market odds (Pinnacle -> Betfair -> Consensus Avg -> Bet365)
    odds_df, odds_stats = join_historical_market_odds(t_matches)
    t_matches = t_matches.merge(odds_df, on="match_id", how="left")
    t_matches["w_mkt_odds"] = t_matches["w_mkt_odds"].fillna(0.0).astype(np.float64)
    t_matches["l_mkt_odds"] = t_matches["l_mkt_odds"].fillna(0.0).astype(np.float64)
    t_matches["mkt_wp_w"] = t_matches["mkt_wp_w"].fillna(0.0).astype(np.float64)
    t_matches["mkt_src"] = t_matches["mkt_src"].fillna("").astype(str)

    for ic in ["season", "best_of", "sets_w", "sets_l", "total_games", "n_tiebreaks", "winner_aces", "loser_aces", "minutes"]:
        t_matches[ic] = t_matches[ic].astype(np.int32)
    for ic in ["season", "best_of", "set_num", "games_w", "games_l", "sets_w_before", "sets_l_before"]:
        t_sets[ic] = t_sets[ic].astype(np.int32)

    # 5. Build Table 3: tennis_explorer_players.parquet (>= 10 tour matches in 2024-2026)
    snap_elo_map: Dict[str, float] = {}
    snap_path = Path(args.elo_snap)
    if snap_path.exists():
        snap_df = pd.read_parquet(snap_path, columns=["uid", "elo_state_overall"])
        snap_elo_map = dict(zip(snap_df["uid"].astype(str), snap_df["elo_state_overall"].astype(float)))

    # Best available pre-match win probability for Fav (>=50%) vs Underdog (<50%) splits:
    # Real closing market de-vigged WP where available (>92% of matches), Elo pre-WP fallback otherwise.
    p_eff_w = np.where(
        t_matches["mkt_wp_w"].to_numpy(dtype=np.float64) > 0.0,
        t_matches["mkt_wp_w"].to_numpy(dtype=np.float64),
        t_matches["winner_pre_wp"].to_numpy(dtype=np.float64),
    )

    # Long player-match table (2 rows per match)
    w_side = pd.DataFrame({
        "player_key": t_matches["winner_key"],
        "player_name": t_matches["winner_name"],
        "tour": t_matches["tour"],
        "match_date": t_matches["match_date"],
        "surface": t_matches["surface"],
        "is_slam": (t_matches["tourney_level"] == "Grand Slam"),
        "won": True,
        "elo": t_matches["winner_elo"],
        "pre_wp_eff": p_eff_w,
        "is_decider": t_matches["is_decider"],
        "is_comeback_win": t_matches["is_comeback"],
        "is_upset_win": t_matches["upset_flag"],
    })
    l_side = pd.DataFrame({
        "player_key": t_matches["loser_key"],
        "player_name": t_matches["loser_name"],
        "tour": t_matches["tour"],
        "match_date": t_matches["match_date"],
        "surface": t_matches["surface"],
        "is_slam": (t_matches["tourney_level"] == "Grand Slam"),
        "won": False,
        "elo": t_matches["loser_elo"],
        "pre_wp_eff": 1.0 - p_eff_w,
        "is_decider": t_matches["is_decider"],
        "is_comeback_win": False,
        "is_upset_win": False,
    })
    pm = pd.concat([w_side, l_side], ignore_index=True)

    # Long player-set table (2 rows per set: +set_wpa_pp for set winner, -set_wpa_pp for set loser)
    sw_side = pd.DataFrame({
        "player_key": t_sets["set_winner_key"],
        "tb_won": t_sets["is_tiebreak"].astype(np.int32),
        "tb_played": t_sets["is_tiebreak"].astype(np.int32),
        "signed_wpa": t_sets["set_wpa_pp"].to_numpy(dtype=np.float64),
        "clutch_wpa": np.where(t_sets["is_decider_set"], t_sets["set_wpa_pp"].to_numpy(dtype=np.float64), 0.0),
    })
    sl_side = pd.DataFrame({
        "player_key": t_sets["set_loser_key"],
        "tb_won": np.zeros(len(t_sets), dtype=np.int32),
        "tb_played": t_sets["is_tiebreak"].astype(np.int32),
        "signed_wpa": -t_sets["set_wpa_pp"].to_numpy(dtype=np.float64),
        "clutch_wpa": np.where(t_sets["is_decider_set"], -t_sets["set_wpa_pp"].to_numpy(dtype=np.float64), 0.0),
    })
    ps = pd.concat([sw_side, sl_side], ignore_index=True)
    ps_agg = ps.groupby("player_key", as_index=False).agg(
        tb_won=("tb_won", "sum"),
        tb_played=("tb_played", "sum"),
        total_set_wpa_pp=("signed_wpa", "sum"),
        clutch_set_wpa_pp=("clutch_wpa", "sum"),
    )

    pm_recent = pm.sort_values("match_date", ascending=False)
    latest_meta = (
        pm_recent.drop_duplicates("player_key")
        .set_index("player_key")[["player_name", "tour", "elo"]]
    )

    pm["slam_win"] = (pm["is_slam"] & pm["won"]).astype(np.int32)
    pm["slam_m"] = pm["is_slam"].astype(np.int32)
    pm["dec_win"] = (pm["is_decider"] & pm["won"]).astype(np.int32)
    pm["dec_m"] = pm["is_decider"].astype(np.int32)
    pm["hard_w"] = ((pm["surface"] == "Hard") & pm["won"]).astype(np.int32)
    pm["hard_m"] = (pm["surface"] == "Hard").astype(np.int32)
    pm["clay_w"] = ((pm["surface"] == "Clay") & pm["won"]).astype(np.int32)
    pm["clay_m"] = (pm["surface"] == "Clay").astype(np.int32)
    pm["grass_w"] = ((pm["surface"] == "Grass") & pm["won"]).astype(np.int32)
    pm["grass_m"] = (pm["surface"] == "Grass").astype(np.int32)
    is_fav_pm = pm["pre_wp_eff"] >= 0.5
    pm["fav_w"] = (is_fav_pm & pm["won"]).astype(np.int32)
    pm["fav_l"] = (is_fav_pm & (~pm["won"])).astype(np.int32)
    pm["dog_w"] = ((~is_fav_pm) & pm["won"]).astype(np.int32)
    pm["dog_l"] = ((~is_fav_pm) & (~pm["won"])).astype(np.int32)
    pm["fav_exp_w"] = np.where(is_fav_pm, pm["pre_wp_eff"].to_numpy(dtype=np.float64), 0.0)
    pm["dog_exp_w"] = np.where(~is_fav_pm, pm["pre_wp_eff"].to_numpy(dtype=np.float64), 0.0)

    pl = pm.groupby("player_key", as_index=False).agg(
        matches=("won", "size"),
        wins=("won", "sum"),
        peak_elo=("elo", "max"),
        slam_wins=("slam_win", "sum"),
        slam_matches=("slam_m", "sum"),
        decider_won=("dec_win", "sum"),
        decider_played=("dec_m", "sum"),
        comeback_wins=("is_comeback_win", "sum"),
        upset_wins=("is_upset_win", "sum"),
        hard_w=("hard_w", "sum"),
        hard_m=("hard_m", "sum"),
        clay_w=("clay_w", "sum"),
        clay_m=("clay_m", "sum"),
        grass_w=("grass_w", "sum"),
        grass_m=("grass_m", "sum"),
        fav_w=("fav_w", "sum"),
        fav_l=("fav_l", "sum"),
        fav_exp_wins=("fav_exp_w", "sum"),
        dog_w=("dog_w", "sum"),
        dog_l=("dog_l", "sum"),
        dog_exp_wins=("dog_exp_w", "sum"),
    )
    pl = pl[pl["matches"] >= MIN_PLAYER_MATCHES].copy()
    pl = pl.merge(ps_agg, on="player_key", how="left")

    pl["player_name"] = pl["player_key"].map(latest_meta["player_name"])
    pl["tour"] = pl["player_key"].map(latest_meta["tour"])
    pl["losses"] = pl["matches"] - pl["wins"]
    pl["win_pct"] = (pl["wins"] * 100.0 / pl["matches"]).astype(np.float64)

    # Current Elo from latest snapshot (fallback to last pre-match Elo); ensure peak_elo >= current_elo
    last_pre_elo = pl["player_key"].map(latest_meta["elo"]).to_numpy(dtype=np.float64)
    curr_elo = np.array([snap_elo_map.get(k, lpe) for k, lpe in zip(pl["player_key"], last_pre_elo)], dtype=np.float64)
    pl["current_elo"] = curr_elo
    pl["peak_elo"] = np.maximum(pl["peak_elo"].to_numpy(dtype=np.float64), curr_elo)

    pl["tb_pct"] = np.where(pl["tb_played"] > 0, pl["tb_won"] * 100.0 / pl["tb_played"], 0.0)
    pl["decider_pct"] = np.where(pl["decider_played"] > 0, pl["decider_won"] * 100.0 / pl["decider_played"], 0.0)
    pl["hard_win_pct"] = np.where(pl["hard_m"] > 0, pl["hard_w"] * 100.0 / pl["hard_m"], 0.0)
    pl["clay_win_pct"] = np.where(pl["clay_m"] > 0, pl["clay_w"] * 100.0 / pl["clay_m"], 0.0)
    pl["grass_win_pct"] = np.where(pl["grass_m"] > 0, pl["grass_w"] * 100.0 / pl["grass_m"], 0.0)
    pl["dog_overperf"] = (pl["dog_w"].to_numpy(dtype=np.float64) - pl["dog_exp_wins"].to_numpy(dtype=np.float64))

    t_players = (
        pl[[
            "player_key", "player_name", "tour",
            "matches", "wins", "losses", "win_pct",
            "current_elo", "peak_elo",
            "slam_wins", "slam_matches",
            "tb_won", "tb_played", "tb_pct",
            "decider_won", "decider_played", "decider_pct",
            "comeback_wins", "upset_wins",
            "fav_w", "fav_l", "fav_exp_wins",
            "dog_w", "dog_l", "dog_exp_wins", "dog_overperf",
            "total_set_wpa_pp", "clutch_set_wpa_pp",
            "hard_win_pct", "clay_win_pct", "grass_win_pct",
        ]]
        .sort_values("current_elo", ascending=False)
        .reset_index(drop=True)
    )
    for ic in [
        "matches", "wins", "losses", "slam_wins", "slam_matches",
        "tb_won", "tb_played", "decider_won", "decider_played",
        "comeback_wins", "upset_wins",
        "fav_w", "fav_l", "dog_w", "dog_l",
    ]:
        t_players[ic] = t_players[ic].astype(np.int32)

    # 6. Write & Verify all 3 Browser-Safe Snappy Parquets
    print("[5/5] Writing & verifying 3 browser-safe Snappy Parquets...")
    tables = [
        ("tennis_explorer_matches.parquet", t_matches),
        ("tennis_explorer_sets.parquet", t_sets),
        ("tennis_explorer_players.parquet", t_players),
    ]

    summary = []
    for fname, tbl_df in tables:
        fpath = out_dir / fname
        write_browser_safe_parquet(tbl_df, fpath)
        info = verify_parquet_file(fpath)
        summary.append(info)
        size_mb = info["bytes"] / 1_000_000.0
        assert info["bytes"] <= 2_500_000, f"{fname} exceeded 2.5 MB budget ({size_mb:.2f} MB)!"
        print(
            f"  [OK] {fname:34s} | rows={info['rows']:7,d} | "
            f"size={info['bytes']/1024:7.1f} KB ({size_mb:.2f} MB) | cols={len(info['schema'])}"
        )

    # 7. Post-write round-trip sanity & telescopic verification on the ACTUAL written float32 Parquets!
    rt_m = pd.read_parquet(out_dir / "tennis_explorer_matches.parquet")
    rt_s = pd.read_parquet(out_dir / "tennis_explorer_sets.parquet")
    rt_p = pd.read_parquet(out_dir / "tennis_explorer_players.parquet")

    neg_rt = int((rt_s["set_wpa_pp"] < 0.0).sum())
    assert neg_rt == 0, f"Round-trip negative set_wpa_pp count: {neg_rt}"
    assert bool(rt_s["wp_before"].between(0.0, 1.0).all()), "wp_before out of [0, 1]"
    assert bool(rt_s["wp_after"].between(0.0, 1.0).all()), "wp_after out of [0, 1]"
    assert bool(rt_m["winner_pre_wp"].between(0.0, 1.0).all()), "winner_pre_wp out of [0, 1]"
    assert bool(rt_m["min_winner_wp"].between(0.0, 1.0).all()), "min_winner_wp out of [0, 1]"
    assert bool(rt_m["mkt_wp_w"].between(0.0, 1.0).all()), "mkt_wp_w out of [0, 1]"
    assert bool((rt_m["w_mkt_odds"] >= 0.0).all() and (rt_m["l_mkt_odds"] >= 0.0).all()), "negative market odds"
    assert bool(((rt_p["fav_w"] + rt_p["fav_l"] + rt_p["dog_w"] + rt_p["dog_l"]) == rt_p["matches"]).all()), "Fav/Dog match sum mismatch"
    assert bool(((rt_p["fav_w"] + rt_p["dog_w"]) == rt_p["wins"]).all()), "Fav/Dog win sum mismatch"

    rt_s["_signed_w"] = np.where(rt_s["won_match"], rt_s["set_wpa_pp"].astype(np.float64), -rt_s["set_wpa_pp"].astype(np.float64))
    tele_check = rt_s.groupby("match_id", as_index=False)["_signed_w"].sum().merge(
        rt_m[["match_id", "winner_pre_wp"]], on="match_id", how="inner"
    )
    assert len(tele_check) == len(rt_m), "Set-to-match join mismatch!"
    tele_err_rt = np.abs(tele_check["_signed_w"] - (1.0 - tele_check["winner_pre_wp"].astype(np.float64)) * 100.0)
    max_rt_tele_err = float(tele_err_rt.max())
    p99_rt_tele_err = float(np.quantile(tele_err_rt, 0.99))
    assert max_rt_tele_err < 1e-4, f"Float32 round-trip telescopic max error {max_rt_tele_err:.2e} >= 1e-4!"

    print(
        f"\n=== HARD SANITY GATES PASSED ===\n"
        f"  Date range: {rt_m['match_date'].min()} .. {rt_m['match_date'].max()}\n"
        f"  Matches by tour:   {rt_m['tour'].value_counts().to_dict()}\n"
        f"  Matches by season: {rt_m['season'].value_counts().sort_index().to_dict()}\n"
        f"  Matches by level:  {rt_m['tourney_level'].value_counts().to_dict()}\n"
        f"  Matches by surf:   {rt_m['surface'].value_counts().to_dict()}\n"
        f"  Negative set_wpa_pp: 0 / {len(rt_s):,}\n"
        f"  Telescopic sum max err (float64): {max_f64_tele_err:.3e} pp\n"
        f"  Telescopic sum max err (float32 round-trip): {max_rt_tele_err:.3e} pp (p99={p99_rt_tele_err:.3e} pp, gate < 1e-4)\n"
        f"  5-set 0-2 comebacks: {int(rt_m['is_2set_comeback'].sum())} | "
        f"All Set-1 comebacks: {int(rt_m['is_comeback'].sum()):,} | "
        f"Upsets (<35% pre-WP): {int(rt_m['upset_flag'].sum()):,} | "
        f"Tiebreak sets: {int(rt_s['is_tiebreak'].sum()):,} | Bagels: {int(rt_s['is_bagel'].sum()):,}"
    )

    print("\n=== TOP 5 BIGGEST UPSETS (LOWEST WINNER PRE-MATCH WP) ===")
    for rank, r in enumerate(rt_m.sort_values("winner_pre_wp", ascending=True).head(5).itertuples(index=False), 1):
        print(
            f"  #{rank} | preWP={r.winner_pre_wp*100:4.1f}% | {r.match_date} [{r.tour}] {r.tourney_name} ({r.tourney_level}, {r.round}, {r.surface}) | "
            f"{r.winner_name} ({r.winner_elo:.0f}) d. {r.loser_name} ({r.loser_elo:.0f}) {r.score_str}"
        )

    print("\n=== TOP 5 GRAND SLAM UPSETS ===")
    gs_m = rt_m[rt_m["tourney_level"] == "Grand Slam"]
    for rank, r in enumerate(gs_m.sort_values("winner_pre_wp", ascending=True).head(5).itertuples(index=False), 1):
        print(
            f"  #{rank} | preWP={r.winner_pre_wp*100:4.1f}% | {r.match_date} [{r.tour}] {r.tourney_name} ({r.round}, {r.surface}) | "
            f"{r.winner_name} ({r.winner_elo:.0f}) d. {r.loser_name} ({r.loser_elo:.0f}) {r.score_str}"
        )

    print("\n=== TOP 5 0-2 -> 3-2 FIVE-SET COMEBACKS (BY COMEBACK_PP) ===")
    cb5 = rt_m[rt_m["is_2set_comeback"]].sort_values("comeback_pp", ascending=False)
    for rank, r in enumerate(cb5.head(5).itertuples(index=False), 1):
        print(
            f"  #{rank} | minWP={r.min_winner_wp*100:4.2f}% comeback={r.comeback_pp:5.2f}pp absWPA={r.total_abs_wpa_pp:5.1f}pp | "
            f"{r.match_date} {r.tourney_name} ({r.round}) | {r.winner_name} d. {r.loser_name} {r.score_str}"
        )

    print("\n=== TOP 5 TIEBREAK DRAMA MATCHES (BY TOTAL ABS WPA) ===")
    tb_m = rt_m[rt_m["had_tiebreak"]].sort_values("total_abs_wpa_pp", ascending=False)
    for rank, r in enumerate(tb_m.head(5).itertuples(index=False), 1):
        print(
            f"  #{rank} | absWPA={r.total_abs_wpa_pp:5.1f}pp tb={r.n_tiebreaks} | "
            f"{r.match_date} [{r.tour}] {r.tourney_name} ({r.round}) | {r.winner_name} d. {r.loser_name} {r.score_str}"
        )

    print("\n=== TOP 5 HIGHEST SINGLE-SET WPA MOMENTS ===")
    for rank, r in enumerate(rt_s.sort_values("set_wpa_pp", ascending=False).head(5).itertuples(index=False), 1):
        print(
            f"  #{rank} | +{r.set_wpa_pp:5.2f}pp (WP {r.wp_before*100:4.1f}%->{r.wp_after*100:5.1f}%) | "
            f"{r.match_date} [{r.tour}] {r.tourney_name} ({r.round}) S{r.set_num} | "
            f"{r.set_winner_name} d. {r.set_loser_name} {r.set_score} (won_match={r.won_match})"
        )

    print("\n=== TOP 5 ATP & TOP 5 WTA PLAYERS (BY CURRENT ELO) ===")
    for tour_u in ("ATP", "WTA"):
        print(f"  -- {tour_u} --")
        sub_p = t_players[t_players["tour"] == tour_u].head(5)
        for r in sub_p.itertuples(index=False):
            print(
                f"    {r.player_name:20s} | Elo={r.current_elo:6.1f} (pk {r.peak_elo:6.1f}) | "
                f"{r.wins:3d}-{r.losses:2d} ({r.win_pct:4.1f}%) | Slam {r.slam_wins:2d}/{r.slam_matches:2d} | "
                f"TB {r.tb_won:2d}/{r.tb_played:2d} ({r.tb_pct:4.1f}%) | "
                f"WPA={r.total_set_wpa_pp:+7.1f}pp clutch={r.clutch_set_wpa_pp:+6.1f}pp"
            )

    upload_res = []
    if args.upload:
        print("\n=== UPLOADING TO CLOUDFLARE R2 ===")
        upload_res = upload_to_r2(out_dir, [f for f, _ in tables])

    manifest_path = out_dir / "tennis_explorer_build_summary.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "runtime_sec": round(time.time() - t_start, 2),
                "calibration": calib_metrics,
                "market_odds": odds_stats,
                "max_telescopic_err_f64_pp": max_f64_tele_err,
                "max_telescopic_err_f32_rt_pp": max_rt_tele_err,
                "tables": summary,
                "uploads": upload_res,
            },
            fh,
            indent=2,
        )
    print(f"\nDone in {time.time() - t_start:.1f}s. Summary: {manifest_path}")


if __name__ == "__main__":
    main()
