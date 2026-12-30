#!/usr/bin/env python3
"""Build Tennis Within-Point Rally EPV & Shot-Skill Ratings Parquet (MCP).

Ports the verified Match Charting Project (MCP) within-point rally EPV and
shot-skill leaderboards into a reproducible, browser/hyparquet-safe SNAPPY
Parquet covering BOTH ATP and WTA across two cohorts:
  1. `active_2024_2026_main_draw` (2024-2026 tour-level main draw; excludes
     Challenger / ITF / WTA 125 / Qualies)
  2. `all_time_2010_2026` (full 2010-2026 charted corpus)

Five verified repeatable pillars (all `positive_is_good`, odd-vs-even match
split-half Spearman-Brown verified on 2010-2026):
  1. Unreturned-Serve AE                      (SB ~ 0.954)
  2. Serve Placement xPoint EPV               (SB ~ 0.940)
  3. Serve +1 Dominance (Return-Depth/Dir)    (SB ~ 0.700)
  4. Neutral Rally EPV (5+ Shots, Srv + Ret)  (SB ~ 0.758)
  5. Net Approach Value (P(win|app) AE & rate)(SB ~ 0.624)

Strictly enforces `date <= --max-date` (default `2026-12-31`, leaving the 2027
holdout 100% untouched). Runs from any working directory via `_common`.

Usage:
    python dropshotdata/scripts/build_rally_epv_ratings.py \
        --out dropshotdata/blog/tennis-rally-epv-ratings.parquet
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common

SHOT_LETTERS = frozenset("fbrsvzhoplmuyijktq")
NET_SHOT_LETTERS = frozenset("vzhoijpk")
FAULT_CODES = frozenset({"n", "w", "d", "x", "g", "e", "n@", "w@", "d@", "x@", "g@", "e@", "!"})
SCORE_MAP = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4, "A": 4}

SRV_RE = re.compile(r"^c*([0456])(\+?)")
SHOT_RE = re.compile(r"([fbrsvzhoplmuyijktq])([^fbrsvzhoplmuyijktq]*)")
SUBTOUR_TOURNEY_RE = re.compile(
    r"\bch\b|challenger|\bitf\b|\bw\d{2}\b|\bm\d{2}\b|\bw100\b|\bw75\b|\bw50\b|\bw35\b|\bw15\b|futures|125k|wta 125",
    flags=re.IGNORECASE,
)
QUAL_ROUND_RE = re.compile(r"^Q[1-4]?$", flags=re.IGNORECASE)

# Browser/hyparquet-safe schema (int32, float64, string, bool — NO int64 BigInts)
OUTPUT_SCHEMA = pa.schema([
    ("cohort", pa.string()),
    ("tour", pa.string()),
    ("player_name", pa.string()),
    ("player_hand", pa.string()),
    ("last_match_date", pa.string()),
    ("n_matches", pa.int32()),
    ("n_points_total", pa.int32()),
    ("n_inplay_serves", pa.int32()),
    ("n_s3_pts", pa.int32()),
    ("n_ral5_pts", pa.int32()),
    ("n_net_approaches", pa.int32()),
    # Pillar 1: Unreturned-Serve AE (SB = 0.954)
    ("unret_serve_eb_ae", pa.float64()),
    ("unret_serve_raw_ae", pa.float64()),
    ("unret_serve_rate", pa.float64()),
    ("elig_unret_serve", pa.bool_()),
    ("rank_unret_serve", pa.int32()),
    # Pillar 2: Serve Placement xPoint EPV (SB = 0.940)
    ("serve_placement_eb_epv", pa.float64()),
    ("serve_placement_raw_epv", pa.float64()),
    ("elig_serve_placement", pa.bool_()),
    ("rank_serve_placement", pa.int32()),
    # Pillar 3: Serve +1 Dominance (Return-Depth & Direction Controlled, SB = 0.700)
    ("serve_plus1_eb_ae", pa.float64()),
    ("serve_plus1_raw_ae", pa.float64()),
    ("serve_plus1_raw_win", pa.float64()),
    ("serve_plus1_fh_pct", pa.float64()),
    ("elig_serve_plus1", pa.bool_()),
    ("rank_serve_plus1", pa.int32()),
    # Pillar 4: Neutral Rally EPV (5+ Shots, Both Serving & Returning, SB = 0.758)
    ("neutral_rally_eb_ae", pa.float64()),
    ("neutral_rally_raw_ae", pa.float64()),
    ("neutral_rally_raw_win", pa.float64()),
    ("elig_neutral_rally", pa.bool_()),
    ("rank_neutral_rally", pa.int32()),
    # Pillar 5: Net Approach Value (P(win|app) AE & Approach Rate, SB = 0.624)
    ("net_approach_eb_ae", pa.float64()),
    ("net_approach_raw_ae", pa.float64()),
    ("net_approach_raw_win", pa.float64()),
    ("net_approach_rate", pa.float64()),
    ("elig_net_approach", pa.bool_()),
    ("rank_net_approach", pa.int32()),
    ("sign_convention", pa.string()),
])


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x_c = x - x.mean()
    y_c = y - y.mean()
    denom = float(np.sqrt(np.dot(x_c, x_c) * np.dot(y_c, y_c)))
    return float(np.dot(x_c, y_c) / denom) if denom > 0.0 else float("nan")


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    return _pearson_r(rx, ry)


def parse_pts(pts_str: str, is_tb: bool) -> tuple[int, int]:
    s = str(pts_str or "0-0").strip().upper()
    parts = s.split("-")
    if len(parts) != 2:
        return 0, 0
    a_s, b_s = parts[0].strip(), parts[1].strip()
    if is_tb:
        try:
            return max(0, int(a_s)), max(0, int(b_s))
        except ValueError:
            return 0, 0
    a = SCORE_MAP.get(a_s)
    b = SCORE_MAP.get(b_s)
    if a is None or b is None:
        try:
            a, b = int(a_s), int(b_s)
        except ValueError:
            return 0, 0
    if a >= 3 and b >= 3:
        d = a - b
        return (3, 3) if d == 0 else ((4, 3) if d > 0 else (3, 4))
    return min(max(a, 0), 4), min(max(b, 0), 4)


def shot_family(ch: str) -> int:
    # 0=none, 1=FH(f), 2=BH(b), 3=Slice(r,s), 4=Net, 5=Drop(u,y), 6=Lob(l,m), 7=Other
    if ch == "f":
        return 1
    if ch == "b":
        return 2
    if ch in ("r", "s"):
        return 3
    if ch in NET_SHOT_LETTERS:
        return 4
    if ch in ("u", "y"):
        return 5
    if ch in ("l", "m"):
        return 6
    return 7


def load_and_parse_mcp(mcp_dir: Path, max_date: str = "2026-12-31") -> pd.DataFrame:
    t0 = time.perf_counter()
    cutoff_ts = pd.Timestamp(max_date)
    parts: list[pd.DataFrame] = []
    for tour, mf, pfs in [
        ("atp", "charting-m-matches.parquet", ["charting-m-points-2010s.parquet", "charting-m-points-2020s.parquet"]),
        ("wta", "charting-w-matches.parquet", ["charting-w-points-2010s.parquet", "charting-w-points-2020s.parquet"]),
    ]:
        mp = mcp_dir / mf
        if not mp.exists():
            raise FileNotFoundError(f"Missing MCP matches parquet: {mp}")
        mm = pd.read_parquet(mp)
        mm["date"] = pd.to_datetime(mm["Date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        mm = mm.dropna(subset=["date"]).copy()
        # Strict holdout guard (2027 untouched when max_date=2026-12-31)
        mm = mm[mm["date"] <= cutoff_ts].copy()
        mm["year"] = mm["date"].dt.year.astype(np.int32)
        mm["surface"] = mm["Surface"].astype(str).str.strip().str.lower()
        mm = mm[mm["surface"].isin(["hard", "clay", "grass"])].copy()
        mm["p1_hand"] = mm["Pl 1 hand"].fillna("U").astype(str).str.strip().str.upper().str[:1]
        mm["p2_hand"] = mm["Pl 2 hand"].fillna("U").astype(str).str.strip().str.upper().str[:1]
        mm["p1_name"] = mm["Player 1"].astype(str).str.strip()
        mm["p2_name"] = mm["Player 2"].astype(str).str.strip()
        mm["tournament"] = mm["Tournament"].fillna("").astype(str).str.strip()
        mm["round_str"] = mm["Round"].fillna("").astype(str).str.strip()
        mm["is_subtour"] = (
            mm["tournament"].str.contains(SUBTOUR_TOURNEY_RE, regex=True)
            | mm["round_str"].str.match(QUAL_ROUND_RE)
        ).astype(np.int8)
        mm = mm.drop_duplicates("match_id")
        mm_keep = mm[
            ["match_id", "date", "year", "surface", "p1_name", "p2_name", "p1_hand", "p2_hand", "is_subtour"]
        ]

        for pf in pfs:
            pp_path = mcp_dir / pf
            if not pp_path.exists():
                raise FileNotFoundError(f"Missing MCP points parquet: {pp_path}")
            pp = pd.read_parquet(
                pp_path,
                columns=["match_id", "Gm1", "Gm2", "Pts", "Svr", "1st", "2nd", "PtWinner"],
            )
            pp = pp[pp["Svr"].isin([1, 2]) & pp["PtWinner"].isin([1, 2])].copy()
            j = pp.merge(mm_keep, on="match_id", how="inner")
            j["tour"] = tour
            parts.append(j)

    df = pd.concat(parts, ignore_index=True)
    if len(df) == 0:
        raise ValueError("No MCP points loaded")
    assert df["date"].max() <= cutoff_ts, f"Holdout leak detected: {df['date'].max()} > {cutoff_ts}"

    n = len(df)
    svr = df["Svr"].to_numpy(dtype=np.int8)
    p1n = df["p1_name"].to_numpy()
    p2n = df["p2_name"].to_numpy()
    p1h = df["p1_hand"].to_numpy()
    p2h = df["p2_hand"].to_numpy()

    g1 = pd.to_numeric(df["Gm1"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    g2 = pd.to_numeric(df["Gm2"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    games_srv = np.where(svr == 1, g1, g2)
    games_ret = np.where(svr == 1, g2, g1)
    is_tb = (games_srv == 6) & (games_ret == 6)

    pts_arr = df["Pts"].astype(str).to_numpy()
    pts_srv = np.zeros(n, dtype=np.int16)
    pts_ret = np.zeros(n, dtype=np.int16)
    pt_cache: dict[tuple[str, bool], tuple[int, int]] = {}
    for i in range(n):
        k = (pts_arr[i], bool(is_tb[i]))
        v = pt_cache.get(k)
        if v is None:
            v = parse_pts(pts_arr[i], bool(is_tb[i]))
            pt_cache[k] = v
        pts_srv[i], pts_ret[i] = v

    is_ad_court = ((pts_srv + pts_ret) % 2 == 1).astype(np.int8)
    srv_won = (svr == df["PtWinner"].to_numpy(dtype=np.int8)).astype(np.int8)

    s1_str = df["1st"].fillna("").astype(str).str.strip().to_numpy()
    s2_str = df["2nd"].fillna("").astype(str).str.strip().to_numpy()

    serve_num = np.ones(n, dtype=np.int8)
    active_srv_dir = np.zeros(n, dtype=np.int8)
    is_sv = np.zeros(n, dtype=np.int8)
    is_df = np.zeros(n, dtype=np.int8)
    is_ace = np.zeros(n, dtype=np.int8)
    is_unret_srv = np.zeros(n, dtype=np.int8)
    valid_point = np.zeros(n, dtype=np.int8)
    rally_shots = np.zeros(n, dtype=np.int16)
    end_code = np.zeros(n, dtype=np.int8)

    ret_dir = np.zeros(n, dtype=np.int8)
    ret_dep = np.zeros(n, dtype=np.int8)
    s3_fam = np.zeros(n, dtype=np.int8)

    srv_approached = np.zeros(n, dtype=np.int8)
    ret_approached = np.zeros(n, dtype=np.int8)
    srv_app_shot = np.zeros(n, dtype=np.int16)

    parity_ok = 0
    parity_tot = 0

    for i in range(n):
        seq1 = s1_str[i]
        seq2 = s2_str[i]
        has2 = len(seq2) > 0
        seq = seq2 if has2 else seq1
        serve_num[i] = 2 if has2 else 1

        m = SRV_RE.match(seq)
        if not m:
            continue
        d = ord(m.group(1)) - 48
        if d in (4, 5, 6):
            active_srv_dir[i] = d
            valid_point[i] = 1
        sv_flag = 1 if m.group(2) == "+" else 0
        is_sv[i] = sv_flag
        rest = seq[m.end():]
        rest_clean = rest.rstrip(";")
        if not rest_clean:
            continue

        if has2 and rest_clean in FAULT_CODES:
            is_df[i] = 1
            rally_shots[i] = 0
            end_code[i] = 4
            continue

        if sv_flag:
            srv_approached[i] = 1
            srv_app_shot[i] = 1

        if rest_clean == "*":
            is_ace[i] = 1
            is_unret_srv[i] = 1
            rally_shots[i] = 1
            end_code[i] = 1
            continue
        if rest_clean == "#":
            is_unret_srv[i] = 1
            rally_shots[i] = 1
            end_code[i] = 3
            continue

        shots = SHOT_RE.findall(rest)
        ns = len(shots)
        if ns == 0:
            continue

        rally_shots[i] = 1 + ns
        last_ch = rest_clean[-1]
        if last_ch == "*":
            end_code[i] = 1
        elif last_ch == "@":
            end_code[i] = 2
        elif last_ch == "#":
            end_code[i] = 3

        if end_code[i] in (1, 2, 3):
            last_hitter_srv = (ns % 2 == 0)
            pred_win = 1 if (
                (last_hitter_srv and end_code[i] == 1)
                or ((not last_hitter_srv) and end_code[i] in (2, 3))
            ) else 0
            parity_tot += 1
            if pred_win == srv_won[i]:
                parity_ok += 1

        # Shot #2 (Return)
        _, rm = shots[0]
        if "1" in rm:
            ret_dir[i] = 1
        elif "2" in rm:
            ret_dir[i] = 2
        elif "3" in rm:
            ret_dir[i] = 3
        if "7" in rm:
            ret_dep[i] = 7
        elif "8" in rm:
            ret_dep[i] = 8
        elif "9" in rm:
            ret_dep[i] = 9
        if ns == 1 and end_code[i] in (2, 3):
            is_unret_srv[i] = 1

        # Shot #3 (Serve +1)
        if ns >= 2:
            s3t, _ = shots[1]
            s3_fam[i] = shot_family(s3t)

        # Scan rally for net approaches ('+')
        for idx_s, (_, sm) in enumerate(shots):
            if "+" in sm:
                shot_num = idx_s + 2
                if shot_num % 2 == 1:
                    if srv_approached[i] == 0:
                        srv_approached[i] = 1
                        srv_app_shot[i] = shot_num
                else:
                    if ret_approached[i] == 0:
                        ret_approached[i] = 1

    out = pd.DataFrame({
        "match_id": df["match_id"].to_numpy(),
        "date": df["date"].to_numpy(),
        "year": df["year"].to_numpy(dtype=np.int32),
        "days": (df["date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int32),
        "tour": df["tour"].to_numpy(),
        "surface": df["surface"].to_numpy(),
        "is_subtour": df["is_subtour"].to_numpy(dtype=np.int8),
        "srv_name": np.where(svr == 1, p1n, p2n),
        "ret_name": np.where(svr == 1, p2n, p1n),
        "srv_hand": np.where(svr == 1, p1h, p2h),
        "ret_hand": np.where(svr == 1, p2h, p1h),
        "is_ad_court": is_ad_court,
        "srv_won": srv_won,
        "valid_point": valid_point,
        "serve_num": serve_num,
        "active_srv_dir": active_srv_dir,
        "is_sv": is_sv,
        "is_df": is_df,
        "is_ace": is_ace,
        "is_unret_srv": is_unret_srv,
        "rally_shots": rally_shots,
        "ret_dir": ret_dir,
        "ret_dep": ret_dep,
        "s3_fam": s3_fam,
        "srv_approached": srv_approached,
        "ret_approached": ret_approached,
        "srv_app_shot": srv_app_shot,
    })

    parity_acc = parity_ok / max(1, parity_tot)
    df_srv_win = float(out.loc[out["is_df"] == 1, "srv_won"].mean())
    ace_srv_win = float(out.loc[out["is_ace"] == 1, "srv_won"].mean())
    assert parity_acc > 0.995, f"Shot-parity invariant failed: {parity_acc:.5%}"
    assert df_srv_win < 0.005, f"Double-fault invariant failed: {df_srv_win:.5f}"
    assert ace_srv_win > 0.995, f"Ace invariant failed: {ace_srv_win:.5f}"

    elapsed = time.perf_counter() - t0
    _common.log(
        f"[PARSE] Loaded & parsed {len(out):,} MCP points ({out['match_id'].nunique():,} matches) in {elapsed:.1f}s | "
        f"max_date={out['date'].max().date()} | parity={parity_acc:.4%}"
    )
    return out


def compute_split_half(
    player_match_df: pd.DataFrame,
    val_col: str,
    wt_col: str,
    *,
    min_matches: int = 20,
    min_wt_per_half: float = 30.0,
    tour_demean: bool = True,
) -> dict[str, Any]:
    d = player_match_df.sort_values(["tour", "player", "days", "match_id"], kind="mergesort").copy()
    d["m_idx"] = d.groupby(["tour", "player"]).cumcount()
    d["half"] = d["m_idx"] % 2

    m_cnt = d.groupby(["tour", "player"])["match_id"].nunique()
    keep = m_cnt[m_cnt >= min_matches].index
    d = d.set_index(["tour", "player"]).loc[keep].reset_index()

    agg = (
        d.groupby(["tour", "player", "half"])
        .agg(num=(val_col, "sum"), den=(wt_col, "sum"))
        .reset_index()
    )
    agg["rate"] = agg["num"] / np.maximum(agg["den"], 1e-9)
    piv = agg.pivot(index=["tour", "player"], columns="half", values=["rate", "den"]).dropna()
    mask = (piv[("den", 0)] >= min_wt_per_half) & (piv[("den", 1)] >= min_wt_per_half)
    piv = piv[mask].copy()
    if len(piv) < 10:
        return {"n_players": int(len(piv)), "r": float("nan"), "sb": float("nan"), "rho": float("nan")}

    x = piv[("rate", 0)].to_numpy(dtype=np.float64, copy=True)
    y = piv[("rate", 1)].to_numpy(dtype=np.float64, copy=True)
    if tour_demean:
        tours = piv.index.get_level_values("tour").to_numpy()
        for t in np.unique(tours):
            mt = tours == t
            x[mt] -= x[mt].mean()
            y[mt] -= y[mt].mean()

    r = _pearson_r(x, y)
    rho = _spearman_rho(x, y)
    sb = (2.0 * r) / (1.0 + r) if r > -0.99 else float("nan")
    return {"n_players": int(len(piv)), "r": float(r), "sb": float(sb), "rho": float(rho)}


def compute_pillar_frames(sub: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute point-level residual frames for all 5 verified pillars within a cohort."""
    # 1 & 2. In-play serves: Unreturned-Serve AE & Serve Placement xPoint EPV
    ip = sub[sub["is_df"] == 0].copy()
    ip["exp_unret"] = ip.groupby(["tour", "surface", "serve_num", "is_ad_court"])["is_unret_srv"].transform("mean")
    ip["unret_ae"] = ip["is_unret_srv"] - ip["exp_unret"]
    ip["exp_srv_win"] = ip.groupby(["tour", "surface", "serve_num", "is_ad_court"])["srv_won"].transform("mean")
    ip["exp_srv_dir_win"] = ip.groupby(
        ["tour", "surface", "serve_num", "is_ad_court", "active_srv_dir", "is_sv"]
    )["srv_won"].transform("mean")
    ip["srv_placement_epv"] = ip["exp_srv_dir_win"] - ip["exp_srv_win"]

    # 3. Serve +1 Dominance (Return-Depth & Direction Controlled)
    s3 = sub[sub["rally_shots"] >= 3].copy()
    s3["exp_s3_retctrl"] = s3.groupby(
        ["tour", "surface", "serve_num", "ret_dep", "ret_dir"]
    )["srv_won"].transform("mean")
    s3["s3_ae"] = s3["srv_won"] - s3["exp_s3_retctrl"]
    s3["s3_is_fh"] = (s3["s3_fam"] == 1).astype(np.float64)

    # 4. Neutral Rally EPV (5+ Shots, serving + returning combined)
    ral5 = sub[sub["rally_shots"] >= 5].copy()
    ral5["exp_ral5_srv"] = ral5.groupby(["tour", "surface"])["srv_won"].transform("mean")
    ral5["ral5_srv_ae"] = ral5["srv_won"] - ral5["exp_ral5_srv"]
    ral5_both = pd.concat([
        ral5[["tour", "days", "match_id", "srv_name", "ral5_srv_ae", "srv_won"]].rename(
            columns={"srv_name": "player", "ral5_srv_ae": "ral5_ae", "srv_won": "pt_won"}
        ),
        ral5[["tour", "days", "match_id", "ret_name", "ral5_srv_ae", "srv_won"]].assign(
            ral5_ae=lambda x: -x["ral5_srv_ae"],
            pt_won=lambda x: 1.0 - x["srv_won"],
        ).rename(columns={"ret_name": "player"})[["tour", "days", "match_id", "player", "ral5_ae", "pt_won"]],
    ], ignore_index=True)

    # 5. Net Approach Value (P(win | approach) AE, serving + returning combined)
    app_s = sub[sub["srv_approached"] == 1].copy()
    app_s["app_phase"] = np.where(app_s["srv_app_shot"] == 1, 1, np.where(app_s["srv_app_shot"] == 3, 2, 3))
    app_s["exp_app"] = app_s.groupby(["tour", "surface", "app_phase"])["srv_won"].transform("mean")
    app_s["app_ae"] = app_s["srv_won"] - app_s["exp_app"]

    app_r = sub[sub["ret_approached"] == 1].copy()
    app_r["ret_won"] = 1.0 - app_r["srv_won"]
    app_r["exp_app"] = app_r.groupby(["tour", "surface"])["ret_won"].transform("mean")
    app_r["app_ae"] = app_r["ret_won"] - app_r["exp_app"]

    app_both = pd.concat([
        app_s[["tour", "days", "match_id", "srv_name", "app_ae", "srv_won"]].rename(
            columns={"srv_name": "player", "srv_won": "pt_won"}
        ),
        app_r[["tour", "days", "match_id", "ret_name", "app_ae", "ret_won"]].rename(
            columns={"ret_name": "player", "ret_won": "pt_won"}
        ),
    ], ignore_index=True)

    return {"ip": ip, "s3": s3, "ral5_both": ral5_both, "app_both": app_both}


def verify_split_half_reliability(vdf_all: pd.DataFrame) -> pd.DataFrame:
    frames = compute_pillar_frames(vdf_all)
    ip = frames["ip"]
    s3 = frames["s3"]
    ral5_both = frames["ral5_both"]
    app_both = frames["app_both"]

    unret_pm = ip.groupby(["tour", "srv_name", "days", "match_id"]).agg(ae_sum=("unret_ae", "sum"), n=("unret_ae", "count")).reset_index().rename(columns={"srv_name": "player"})
    place_pm = ip.groupby(["tour", "srv_name", "days", "match_id"]).agg(ae_sum=("srv_placement_epv", "sum"), n=("srv_placement_epv", "count")).reset_index().rename(columns={"srv_name": "player"})
    s3_pm = s3.groupby(["tour", "srv_name", "days", "match_id"]).agg(ae_sum=("s3_ae", "sum"), n=("s3_ae", "count")).reset_index().rename(columns={"srv_name": "player"})
    ral5_pm = ral5_both.groupby(["tour", "player", "days", "match_id"]).agg(ae_sum=("ral5_ae", "sum"), n=("ral5_ae", "count")).reset_index()
    app_pm = app_both.groupby(["tour", "player", "days", "match_id"]).agg(ae_sum=("app_ae", "sum"), n=("app_ae", "count")).reset_index()
    app_rate_pm = ip.groupby(["tour", "srv_name", "days", "match_id"]).agg(app_sum=("srv_approached", "sum"), n=("srv_approached", "count")).reset_index().rename(columns={"srv_name": "player"})

    specs = [
        ("1. Unreturned-Serve AE", unret_pm, "ae_sum", "n", 20, 200),
        ("2. Serve Placement xPoint EPV", place_pm, "ae_sum", "n", 20, 200),
        ("3. Serve +1 Dominance (Ret-Depth/Dir Ctrl)", s3_pm, "ae_sum", "n", 20, 120),
        ("4. Neutral Rally EPV (5+ Shots, Both)", ral5_pm, "ae_sum", "n", 20, 150),
        ("5a. Net Approach Value (P(win|app) AE, Both)", app_pm, "ae_sum", "n", 20, 40),
        ("5b. Net Approach Frequency (Server style)", app_rate_pm, "app_sum", "n", 20, 200),
    ]
    rows = []
    for label, pm_df, vcol, wcol, min_m, min_w in specs:
        r_all = compute_split_half(pm_df, vcol, wcol, min_matches=min_m, min_wt_per_half=min_w, tour_demean=True)
        r_atp = compute_split_half(pm_df[pm_df["tour"] == "atp"], vcol, wcol, min_matches=min_m, min_wt_per_half=min_w, tour_demean=False)
        r_wta = compute_split_half(pm_df[pm_df["tour"] == "wta"], vcol, wcol, min_matches=min_m, min_wt_per_half=min_w, tour_demean=False)
        rows.append({
            "Pillar": label,
            "N_players": r_all["n_players"],
            "All_r": round(r_all["r"], 4),
            "SB": round(r_all["sb"], 4),
            "rho": round(r_all["rho"], 4),
            "ATP_r": round(r_atp["r"], 4),
            "WTA_r": round(r_wta["r"], 4),
        })
    return pd.DataFrame(rows)


def build_cohort_ratings(
    sub: pd.DataFrame,
    cohort_name: str,
    *,
    min_matches: int = 10,
    prior_unret: float = 300.0,
    prior_place: float = 300.0,
    prior_s3: float = 250.0,
    prior_ral5: float = 400.0,
    prior_net: float = 120.0,
    min_pts_serve: int = 300,
    min_pts_s3: int = 200,
    min_pts_ral5: int = 300,
    min_pts_net: int = 80,
) -> pd.DataFrame:
    frames = compute_pillar_frames(sub)
    ip = frames["ip"]
    s3 = frames["s3"]
    ral5_both = frames["ral5_both"]
    app_both = frames["app_both"]

    # Base player index across all matches in cohort (both serving & returning)
    p_srv = sub[["tour", "match_id", "date", "srv_name", "srv_hand"]].rename(
        columns={"srv_name": "player_name", "srv_hand": "player_hand"}
    )
    p_ret = sub[["tour", "match_id", "date", "ret_name", "ret_hand"]].rename(
        columns={"ret_name": "player_name", "ret_hand": "player_hand"}
    )
    p_all = pd.concat([p_srv, p_ret], ignore_index=True)
    base = (
        p_all.sort_values("date")
        .groupby(["tour", "player_name"], as_index=False)
        .agg(
            player_hand=("player_hand", "last"),
            last_match_date=("date", "max"),
            n_matches=("match_id", "nunique"),
            n_points_total=("match_id", "count"),
        )
    )
    base = base[base["n_matches"] >= min_matches].copy()
    base["last_match_date"] = pd.to_datetime(base["last_match_date"]).dt.strftime("%Y-%m-%d")
    base["player_hand"] = base["player_hand"].fillna("U").replace("", "U")

    # Pillar 1 & 2: Unreturned-Serve AE & Serve Placement xPoint EPV
    g_ip = (
        ip.groupby(["tour", "srv_name"], as_index=False)
        .agg(
            n_inplay_serves=("unret_ae", "count"),
            n_ip_matches=("match_id", "nunique"),
            unret_sum=("unret_ae", "sum"),
            unret_raw_ae=("unret_ae", "mean"),
            unret_serve_rate=("is_unret_srv", "mean"),
            place_sum=("srv_placement_epv", "sum"),
            place_raw_epv=("srv_placement_epv", "mean"),
        )
        .rename(columns={"srv_name": "player_name"})
    )

    # Pillar 3: Serve +1 Dominance (Return-Depth/Dir Controlled)
    g_s3 = (
        s3.groupby(["tour", "srv_name"], as_index=False)
        .agg(
            n_s3_pts=("s3_ae", "count"),
            n_s3_matches=("match_id", "nunique"),
            s3_sum=("s3_ae", "sum"),
            s3_raw_ae=("s3_ae", "mean"),
            s3_raw_win=("srv_won", "mean"),
            s3_fh_pct=("s3_is_fh", "mean"),
        )
        .rename(columns={"srv_name": "player_name"})
    )

    # Pillar 4: Neutral Rally EPV (5+ Shots)
    g_r5 = (
        ral5_both.groupby(["tour", "player"], as_index=False)
        .agg(
            n_ral5_pts=("ral5_ae", "count"),
            n_ral5_matches=("match_id", "nunique"),
            r5_sum=("ral5_ae", "sum"),
            r5_raw_ae=("ral5_ae", "mean"),
            r5_raw_win=("pt_won", "mean"),
        )
        .rename(columns={"player": "player_name"})
    )

    # Pillar 5: Net Approach Value + Approach Rate
    g_net = (
        app_both.groupby(["tour", "player"], as_index=False)
        .agg(
            n_net_approaches=("app_ae", "count"),
            n_net_matches=("match_id", "nunique"),
            net_sum=("app_ae", "sum"),
            net_raw_ae=("app_ae", "mean"),
            net_raw_win=("pt_won", "mean"),
        )
        .rename(columns={"player": "player_name"})
    )

    sr_r = ip.groupby(["tour", "srv_name"])["srv_approached"].agg(["sum", "count"]).reset_index().rename(columns={"srv_name": "player_name"})
    rr_r = ip.groupby(["tour", "ret_name"])["ret_approached"].agg(["sum", "count"]).reset_index().rename(columns={"ret_name": "player_name"})
    tot_app = pd.concat([sr_r, rr_r], ignore_index=True).groupby(["tour", "player_name"], as_index=False).sum()
    tot_app["net_approach_rate"] = tot_app["sum"] / np.maximum(1, tot_app["count"])
    tot_app = tot_app[["tour", "player_name", "net_approach_rate"]]

    # Cohort-tour neutral defaults for rare zero-count raw-rate cells (EB shrinks to 0.0)
    tour_defaults = {
        t: {
            "unret_rate": float(ip.loc[ip["tour"] == t, "is_unret_srv"].mean()),
            "s3_win": float(s3.loc[s3["tour"] == t, "srv_won"].mean()),
            "s3_fh": float(s3.loc[s3["tour"] == t, "s3_is_fh"].mean()),
            "r5_win": float(ral5_both.loc[ral5_both["tour"] == t, "pt_won"].mean()),
            "net_win": float(app_both.loc[app_both["tour"] == t, "pt_won"].mean()),
        }
        for t in ("atp", "wta")
    }

    df = (
        base
        .merge(g_ip, on=["tour", "player_name"], how="left")
        .merge(g_s3, on=["tour", "player_name"], how="left")
        .merge(g_r5, on=["tour", "player_name"], how="left")
        .merge(g_net, on=["tour", "player_name"], how="left")
        .merge(tot_app, on=["tour", "player_name"], how="left")
    )

    for c in ["n_inplay_serves", "n_ip_matches", "n_s3_pts", "n_s3_matches", "n_ral5_pts", "n_ral5_matches", "n_net_approaches", "n_net_matches"]:
        df[c] = df[c].fillna(0).astype(np.int32)
    for c in ["unret_sum", "unret_raw_ae", "place_sum", "place_raw_epv", "s3_sum", "s3_raw_ae", "r5_sum", "r5_raw_ae", "net_sum", "net_raw_ae", "net_approach_rate"]:
        df[c] = df[c].fillna(0.0).astype(np.float64)

    for col, key in [
        ("unret_serve_rate", "unret_rate"),
        ("s3_raw_win", "s3_win"),
        ("s3_fh_pct", "s3_fh"),
        ("r5_raw_win", "r5_win"),
        ("net_raw_win", "net_win"),
    ]:
        fallback = df["tour"].map(lambda t: tour_defaults[t][key])
        df[col] = df[col].fillna(fallback).astype(np.float64)

    # Empirical Bayes shrunk ratings (positive_is_good)
    df["unret_serve_eb_ae"] = np.round(df["unret_sum"] / (df["n_inplay_serves"] + prior_unret), 5)
    df["serve_placement_eb_epv"] = np.round(df["place_sum"] / (df["n_inplay_serves"] + prior_place), 5)
    df["serve_plus1_eb_ae"] = np.round(df["s3_sum"] / (df["n_s3_pts"] + prior_s3), 5)
    df["neutral_rally_eb_ae"] = np.round(df["r5_sum"] / (df["n_ral5_pts"] + prior_ral5), 5)
    df["net_approach_eb_ae"] = np.round(df["net_sum"] / (df["n_net_approaches"] + prior_net), 5)

    # Eligibility flags matching verified leaderboard thresholds
    df["elig_unret_serve"] = (df["n_inplay_serves"] >= min_pts_serve) & (df["n_ip_matches"] >= min_matches)
    df["elig_serve_placement"] = df["elig_unret_serve"]
    df["elig_serve_plus1"] = (df["n_s3_pts"] >= min_pts_s3) & (df["n_s3_matches"] >= min_matches)
    df["elig_neutral_rally"] = (df["n_ral5_pts"] >= min_pts_ral5) & (df["n_ral5_matches"] >= min_matches)
    df["elig_net_approach"] = (df["n_net_approaches"] >= min_pts_net) & (df["n_net_matches"] >= min_matches)

    # Keep players eligible for at least one pillar
    any_elig = (
        df["elig_unret_serve"]
        | df["elig_serve_plus1"]
        | df["elig_neutral_rally"]
        | df["elig_net_approach"]
    )
    df = df[any_elig].copy().reset_index(drop=True)

    # Assign per-tour ranks among eligible players (0 = below pillar minimum sample)
    rank_specs = [
        ("unret_serve_eb_ae", "elig_unret_serve", "rank_unret_serve"),
        ("serve_placement_eb_epv", "elig_serve_placement", "rank_serve_placement"),
        ("serve_plus1_eb_ae", "elig_serve_plus1", "rank_serve_plus1"),
        ("neutral_rally_eb_ae", "elig_neutral_rally", "rank_neutral_rally"),
        ("net_approach_eb_ae", "elig_net_approach", "rank_net_approach"),
    ]
    for val_col, elig_col, rk_col in rank_specs:
        df[rk_col] = np.int32(0)
        for tour in ("atp", "wta"):
            m = (df["tour"] == tour) & df[elig_col]
            if m.any():
                order = df.loc[m, val_col].sort_values(ascending=False).index
                df.loc[order, rk_col] = np.arange(1, len(order) + 1, dtype=np.int32)

    out = pd.DataFrame({
        "cohort": cohort_name,
        "tour": df["tour"].astype(str),
        "player_name": df["player_name"].astype(str),
        "player_hand": df["player_hand"].astype(str),
        "last_match_date": df["last_match_date"].astype(str),
        "n_matches": df["n_matches"].astype(np.int32),
        "n_points_total": df["n_points_total"].astype(np.int32),
        "n_inplay_serves": df["n_inplay_serves"].astype(np.int32),
        "n_s3_pts": df["n_s3_pts"].astype(np.int32),
        "n_ral5_pts": df["n_ral5_pts"].astype(np.int32),
        "n_net_approaches": df["n_net_approaches"].astype(np.int32),
        "unret_serve_eb_ae": df["unret_serve_eb_ae"].astype(np.float64),
        "unret_serve_raw_ae": np.round(df["unret_raw_ae"], 5),
        "unret_serve_rate": np.round(df["unret_serve_rate"], 4),
        "elig_unret_serve": df["elig_unret_serve"].astype(bool),
        "rank_unret_serve": df["rank_unret_serve"].astype(np.int32),
        "serve_placement_eb_epv": df["serve_placement_eb_epv"].astype(np.float64),
        "serve_placement_raw_epv": np.round(df["place_raw_epv"], 5),
        "elig_serve_placement": df["elig_serve_placement"].astype(bool),
        "rank_serve_placement": df["rank_serve_placement"].astype(np.int32),
        "serve_plus1_eb_ae": df["serve_plus1_eb_ae"].astype(np.float64),
        "serve_plus1_raw_ae": np.round(df["s3_raw_ae"], 5),
        "serve_plus1_raw_win": np.round(df["s3_raw_win"], 4),
        "serve_plus1_fh_pct": np.round(df["s3_fh_pct"], 4),
        "elig_serve_plus1": df["elig_serve_plus1"].astype(bool),
        "rank_serve_plus1": df["rank_serve_plus1"].astype(np.int32),
        "neutral_rally_eb_ae": df["neutral_rally_eb_ae"].astype(np.float64),
        "neutral_rally_raw_ae": np.round(df["r5_raw_ae"], 5),
        "neutral_rally_raw_win": np.round(df["r5_raw_win"], 4),
        "elig_neutral_rally": df["elig_neutral_rally"].astype(bool),
        "rank_neutral_rally": df["rank_neutral_rally"].astype(np.int32),
        "net_approach_eb_ae": df["net_approach_eb_ae"].astype(np.float64),
        "net_approach_raw_ae": np.round(df["net_raw_ae"], 5),
        "net_approach_raw_win": np.round(df["net_raw_win"], 4),
        "net_approach_rate": np.round(df["net_approach_rate"], 4),
        "elig_net_approach": df["elig_net_approach"].astype(bool),
        "rank_net_approach": df["rank_net_approach"].astype(np.int32),
        "sign_convention": "positive_is_good",
    })
    out = out.sort_values(["tour", "elig_serve_plus1", "serve_plus1_eb_ae"], ascending=[True, False, False]).reset_index(drop=True)
    return out


def validate_and_write_parquet(df: pd.DataFrame, out_path: Path, max_date: str) -> None:
    if len(df) == 0:
        raise ValueError("Refusing to write empty tennis-rally-epv-ratings table")

    expected_cols = [f.name for f in OUTPUT_SCHEMA]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Schema mismatch: got {list(df.columns)}, expected {expected_cols}")

    nan_counts = df.isna().sum()
    bad_nans = nan_counts[nan_counts > 0]
    if len(bad_nans) > 0:
        raise ValueError(f"Zero-NaN assertion failed: {bad_nans.to_dict()}")

    for col in df.select_dtypes(include=[np.number]).columns:
        vals = df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite values detected in numeric column '{col}'")

    if not (df["sign_convention"] == "positive_is_good").all():
        raise ValueError("sign_convention assertion failed")

    if str(df["last_match_date"].max()) > max_date:
        raise ValueError(f"Holdout guard failed: max last_match_date {df['last_match_date'].max()} > {max_date}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=OUTPUT_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")

    pf = pq.ParquetFile(out_path)
    if pf.metadata.num_rows != len(df):
        raise RuntimeError(f"Row count mismatch after write: {pf.metadata.num_rows} != {len(df)}")
    for rg in range(pf.metadata.num_row_groups):
        row_grp = pf.metadata.row_group(rg)
        for ci in range(row_grp.num_columns):
            codec = row_grp.column(ci).compression
            if str(codec).upper() != "SNAPPY":
                raise RuntimeError(f"Expected SNAPPY compression on col {ci}, got {codec}")
    readback = pq.read_table(out_path).to_pandas()
    if int(readback.isna().sum().sum()) != 0:
        raise RuntimeError("NaNs detected on Parquet read-back")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Tennis Within-Point Rally EPV & Shot-Skill ratings parquet from local MCP data."
    )
    parser.add_argument(
        "--mcp-dir",
        type=Path,
        default=_common.RAW / "mcp",
        help="Directory containing charting-{m,w}-{matches,points-2010s,points-2020s}.parquet.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=_common.BLOG / "tennis-rally-epv-ratings.parquet",
        help="Output SNAPPY parquet path.",
    )
    parser.add_argument(
        "--max-date",
        type=str,
        default="2026-12-31",
        help="Strict inclusive ISO date ceiling (default 2026-12-31; keeps 2027 holdout untouched).",
    )
    parser.add_argument(
        "--active-start-year",
        type=int,
        default=2024,
        help="First inclusive year for the Active Main-Draw cohort (default 2024).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress split-half reliability and leaderboard printouts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_and_parse_mcp(mcp_dir=args.mcp_dir, max_date=args.max_date)
    vdf = df[df["valid_point"] == 1].copy()
    _common.log(f"[CORPUS] Valid charted serve points: {len(vdf):,} / {len(df):,} ({len(vdf)/len(df):.3%})")

    if not args.quiet:
        _common.log("\n=== ODD-VS-EVEN MATCH SPLIT-HALF RELIABILITY (2010-2026) ===")
        rel_df = verify_split_half_reliability(vdf)
        _common.log(rel_df.to_string(index=False))

    max_year = int(vdf["year"].max())
    active_sub = vdf[(vdf["year"] >= args.active_start_year) & (vdf["is_subtour"] == 0)].copy()
    active_cohort = f"active_{args.active_start_year}_{max_year}_main_draw"
    alltime_cohort = f"all_time_2010_{max_year}"

    active_ratings = build_cohort_ratings(active_sub, active_cohort)
    alltime_ratings = build_cohort_ratings(vdf, alltime_cohort)
    combined = pd.concat([active_ratings, alltime_ratings], ignore_index=True)

    validate_and_write_parquet(combined, args.out, max_date=args.max_date)

    if not args.quiet:
        board_specs = [
            ("UNRETURNED-SERVE AE", "elig_unret_serve", "rank_unret_serve", "unret_serve_eb_ae", "unret_serve_rate", "n_inplay_serves"),
            ("SERVE PLACEMENT xPOINT EPV", "elig_serve_placement", "rank_serve_placement", "serve_placement_eb_epv", "unret_serve_rate", "n_inplay_serves"),
            ("SERVE +1 DOMINANCE (RET-DEPTH CTRL)", "elig_serve_plus1", "rank_serve_plus1", "serve_plus1_eb_ae", "serve_plus1_raw_win", "n_s3_pts"),
            ("NEUTRAL RALLY EPV (5+ SHOTS)", "elig_neutral_rally", "rank_neutral_rally", "neutral_rally_eb_ae", "neutral_rally_raw_win", "n_ral5_pts"),
            ("NET APPROACH VALUE (P(WIN|APP) AE)", "elig_net_approach", "rank_net_approach", "net_approach_eb_ae", "net_approach_rate", "n_net_approaches"),
        ]
        for tour in ("atp", "wta"):
            _common.log(f"\n=== {tour.upper()} {active_cohort.upper()} TOP 5 BOARDS ===")
            tdf = active_ratings[active_ratings["tour"] == tour]
            for title, ecol, rcol, vcol, xcol, ncol in board_specs:
                top = tdf[tdf[ecol]].sort_values(rcol).head(5)
                _common.log(f"\n  [{title}]")
                _common.log(
                    top[[rcol, "player_name", "n_matches", ncol, vcol, xcol]].to_string(index=False)
                )

    size_kb = args.out.stat().st_size / 1024.0
    _common.log(
        f"\n[DONE] Wrote {args.out} ({len(combined):,} rows: "
        f"{len(active_ratings):,} {active_cohort} + {len(alltime_ratings):,} {alltime_cohort}, "
        f"{size_kb:.1f} KB, SNAPPY, 0 NaNs)"
    )


if __name__ == "__main__":
    main()
