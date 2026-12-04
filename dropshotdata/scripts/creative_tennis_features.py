"""Creative outside-the-box strictly-causal tennis features from raw Sackmann archive.

Extracts four orthogonal signal families currently unused in dropshotverse Config D
(all strictly causal: computed ONLY from prior matches / prior years):
  1. Match-Minutes Fatigue & Recovery (decayed minutes in last 3d, 7d, 14d +
     cumulative minutes in current tournament) — replaces crude integer match count.
  2. Surface-Transition Adaptation Penalty (matches played on current surface in
     last 30d & 60d, binary first-match-after-surface-switch) — targets Clay->Grass.
  3. As-Of Tournament Court-Speed Index (prior-year historical ace rate & hold
     rate per tournament name) x Player 1st-Serve/Ace/2nd-Serve/DF/BP Profile.
  4. Within-Tournament Live Momentum (cumulative games-share surprise & serve-pct
     excess in prior rounds of the SAME tournament, strictly causal).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROUND_RANK = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "Q5": 4, "ER": 5,
    "R128": 6, "R64": 7, "R32": 8, "R16": 9,
    "QF": 10, "RR": 11, "SF": 12, "F": 13, "BR": 13,
}


def build_creative_tennis_features(raw_dir: Path, start_year: int = 2010, end_year: int = 2026) -> pd.DataFrame:
    t0 = time.time()
    parts = []
    usecols = [
        "tourney_id", "tourney_name", "surface", "tourney_level", "tourney_date",
        "round", "best_of", "minutes",
        "winner_id", "loser_id", "winner_rank", "loser_rank",
        "winner_rank_points", "loser_rank_points",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    ]
    for tour in ("atp", "wta"):
        for yr in range(start_year - 2, end_year + 1):
            fp = raw_dir / tour / f"{tour}_matches_{yr}.csv"
            if not fp.exists():
                continue
            d = pd.read_csv(fp, usecols=lambda c: c in usecols, low_memory=False)
            d["tour"] = tour
            parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date", "winner_id", "loser_id"]).copy()
    df["year"] = df["date"].dt.year.astype(int)
    df["days"] = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    df["winner_uid"] = df["tour"] + ":" + df["winner_id"].astype("Int64").astype(str)
    df["loser_uid"] = df["tour"] + ":" + df["loser_id"].astype("Int64").astype(str)
    df["round_rank"] = df["round"].astype(str).str.strip().replace({"f": "F"}).map(ROUND_RANK).fillna(99).astype(int)
    df["tname_key"] = df["tour"] + "|" + df["tourney_name"].astype(str).str.strip().str.lower()

    # Sort strictly chronologically: (date, tourney_id, round_rank)
    df = df.sort_values(["days", "tourney_id", "round_rank"], kind="mergesort").reset_index(drop=True)
    n = len(df)

    # 1. Strictly-causal Tournament Court-Speed Index (prior years ONLY, shrunk toward surface mean)
    tot_svpt = df["w_svpt"].fillna(0).values + df["l_svpt"].fillna(0).values
    tot_ace = df["w_ace"].fillna(0).values + df["l_ace"].fillna(0).values
    tot_won = (df["w_1stWon"].fillna(0).values + df["w_2ndWon"].fillna(0).values +
               df["l_1stWon"].fillna(0).values + df["l_2ndWon"].fillna(0).values)
    has_p = (df["w_svpt"].fillna(0).values > 0) & (df["l_svpt"].fillna(0).values > 0)

    # Aggregate per (tname_key, year) and per (tour, surface, year)
    df["_svpt"] = np.where(has_p, tot_svpt, 0.0)
    df["_ace"] = np.where(has_p, tot_ace, 0.0)
    df["_won"] = np.where(has_p, tot_won, 0.0)

    surf_yr = df.groupby(["tour", "surface", "year"], as_index=False)[["_svpt", "_ace", "_won"]].sum()
    surf_yr = surf_yr.sort_values(["tour", "surface", "year"])
    # Cumulative strictly BEFORE current year
    for col in ("_svpt", "_ace", "_won"):
        surf_yr[f"c{col}"] = surf_yr.groupby(["tour", "surface"])[col].cumsum() - surf_yr[col]
    surf_yr["surf_ace_prior"] = surf_yr["c_ace"] / np.maximum(surf_yr["c_svpt"], 1.0)
    surf_yr["surf_spw_prior"] = surf_yr["c_won"] / np.maximum(surf_yr["c_svpt"], 1.0)

    tn_yr = df.groupby(["tname_key", "tour", "surface", "year"], as_index=False)[["_svpt", "_ace", "_won"]].sum()
    tn_yr = tn_yr.sort_values(["tname_key", "year"])
    for col in ("_svpt", "_ace", "_won"):
        tn_yr[f"t{col}"] = tn_yr.groupby("tname_key")[col].cumsum() - tn_yr[col]
    tn_yr = tn_yr.merge(surf_yr[["tour", "surface", "year", "surf_ace_prior", "surf_spw_prior"]],
                        on=["tour", "surface", "year"], how="left")
    # Empirical Bayes shrinkage toward tour-surface prior (pseudo_svpt = 3000 pts ~ 20 matches)
    pseudo = 3000.0
    tn_yr["court_ace_idx"] = (tn_yr["t_ace"] + pseudo * tn_yr["surf_ace_prior"].fillna(0.06)) / (tn_yr["t_svpt"] + pseudo)
    tn_yr["court_spw_idx"] = (tn_yr["t_won"] + pseudo * tn_yr["surf_spw_prior"].fillna(0.60)) / (tn_yr["t_svpt"] + pseudo)
    tn_yr["court_speed_z"] = (tn_yr["court_ace_idx"] - tn_yr["surf_ace_prior"].fillna(0.06)) * 20.0 + \
                             (tn_yr["court_spw_idx"] - tn_yr["surf_spw_prior"].fillna(0.60)) * 10.0

    df = df.merge(tn_yr[["tname_key", "surface", "year", "court_ace_idx", "court_spw_idx", "court_speed_z"]].drop_duplicates(["tname_key", "surface", "year"]),
                  on=["tname_key", "surface", "year"], how="left")
    n = len(df)

    # 2. Single chronological pass per player for:
    #    - Decayed minutes load (3d, 7d, 14d) + same-tournament cumulative minutes
    #    - Surface-transition adaptation (matches on current surface in last 30d & 60d, days since last on surface)
    #    - 1st-serve win%, 2nd-serve win%, ace rate, DF rate, BP save excess (EWM alpha=0.12)
    #    - Within-tournament live serve-pct & dominance momentum (prior rounds in SAME tourney_id)
    min_3d_w = np.zeros(n); min_3d_l = np.zeros(n)
    min_14d_w = np.zeros(n); min_14d_l = np.zeros(n)
    tmin_w = np.zeros(n); tmin_l = np.zeros(n)
    surf30_w = np.zeros(n); surf30_l = np.zeros(n)
    first_surf_w = np.zeros(n); first_surf_l = np.zeros(n)

    ace_w = np.full(n, np.nan); ace_l = np.full(n, np.nan)
    df_w = np.full(n, np.nan); df_l = np.full(n, np.nan)
    s1_w = np.full(n, np.nan); s1_l = np.full(n, np.nan)
    s2_w = np.full(n, np.nan); s2_l = np.full(n, np.nan)
    bp_w = np.full(n, np.nan); bp_l = np.full(n, np.nan)
    tmom_w = np.zeros(n); tmom_l = np.zeros(n)

    # State dicts
    last_day: dict[str, int] = {}
    ml3: dict[str, float] = {}
    ml14: dict[str, float] = {}
    t_state: dict[tuple[str, str], tuple[float, float, int]] = {}  # (uid, tourney_id) -> (mins, srv_sum, n_rds)
    surf_hist: dict[tuple[str, str], list[int]] = {}  # (uid, surface) -> recent match days

    # EWM serve-profile dicts (alpha = 0.10)
    ewm_ace: dict[str, float] = {}
    ewm_df: dict[str, float] = {}
    ewm_s1: dict[str, float] = {}
    ewm_s2: dict[str, float] = {}
    ewm_bp: dict[str, float] = {}
    ewm_spw: dict[str, float] = {}
    ewm_n: dict[str, int] = {}

    wu = df["winner_uid"].values
    lu = df["loser_uid"].values
    days = df["days"].values
    tids = df["tourney_id"].astype(str).values
    surfs = df["surface"].astype(str).values
    mins = df["minutes"].values.astype(float)
    bos = df["best_of"].fillna(3).values.astype(int)
    w_svpt = df["w_svpt"].values.astype(float); l_svpt = df["l_svpt"].values.astype(float)
    w_ace_v = df["w_ace"].values.astype(float); l_ace_v = df["l_ace"].values.astype(float)
    w_df_v = df["w_df"].values.astype(float); l_df_v = df["l_df"].values.astype(float)
    w_1in = df["w_1stIn"].values.astype(float); l_1in = df["l_1stIn"].values.astype(float)
    w_1w = df["w_1stWon"].values.astype(float); l_1w = df["l_1stWon"].values.astype(float)
    w_2w = df["w_2ndWon"].values.astype(float); l_2w = df["l_2ndWon"].values.astype(float)
    w_bps = df["w_bpSaved"].values.astype(float); l_bps = df["l_bpSaved"].values.astype(float)
    w_bpf = df["w_bpFaced"].values.astype(float); l_bpf = df["l_bpFaced"].values.astype(float)

    alpha = 0.10
    for i in range(n):
        w, l, d, tid, sf = wu[i], lu[i], int(days[i]), tids[i], surfs[i]

        # Read pre-match decayed minutes
        dw = max(0, d - last_day.get(w, d))
        dl = max(0, d - last_day.get(l, d))
        m3w = ml3.get(w, 0.0) * math.exp(-dw / 3.0)
        m3l = ml3.get(l, 0.0) * math.exp(-dl / 3.0)
        m14w = ml14.get(w, 0.0) * math.exp(-dw / 14.0)
        m14l = ml14.get(l, 0.0) * math.exp(-dl / 14.0)
        min_3d_w[i], min_3d_l[i] = m3w, m3l
        min_14d_w[i], min_14d_l[i] = m14w, m14l

        # Same-tournament cumulative minutes & within-tournament serve momentum
        tm_w_prev, ts_w_prev, tr_w_prev = t_state.get((w, tid), (0.0, 0.0, 0))
        tm_l_prev, ts_l_prev, tr_l_prev = t_state.get((l, tid), (0.0, 0.0, 0))
        tmin_w[i], tmin_l[i] = tm_w_prev, tm_l_prev
        if tr_w_prev > 0 and w in ewm_spw:
            # Empirical Bayes shrunk within-tournament serve-pct excess (darts momentum formula!)
            tmom_w[i] = (ts_w_prev / tr_w_prev - ewm_spw[w]) * (tr_w_prev / (tr_w_prev + 2.0))
        if tr_l_prev > 0 and l in ewm_spw:
            tmom_l[i] = (ts_l_prev / tr_l_prev - ewm_spw[l]) * (tr_l_prev / (tr_l_prev + 2.0))

        # Surface-transition counts (matches on this surface in last 35 days, incl. prior rounds of same tourney)
        sh_w = surf_hist.get((w, sf))
        if sh_w:
            c30w = sum(1 for dd in sh_w if 0 <= (d - dd) <= 35)
        else:
            c30w = 0
        sh_l = surf_hist.get((l, sf))
        if sh_l:
            c30l = sum(1 for dd in sh_l if 0 <= (d - dd) <= 35)
        else:
            c30l = 0
        surf30_w[i], surf30_l[i] = c30w, c30l
        first_surf_w[i] = 1.0 if c30w == 0 else 0.0
        first_surf_l[i] = 1.0 if c30l == 0 else 0.0

        # Read pre-match EWM serve profiles (require >= 3 prior stat matches)
        if ewm_n.get(w, 0) >= 3:
            ace_w[i] = ewm_ace[w]; df_w[i] = ewm_df[w]
            s1_w[i] = ewm_s1[w]; s2_w[i] = ewm_s2[w]; bp_w[i] = ewm_bp.get(w, np.nan)
        if ewm_n.get(l, 0) >= 3:
            ace_l[i] = ewm_ace[l]; df_l[i] = ewm_df[l]
            s1_l[i] = ewm_s1[l]; s2_l[i] = ewm_s2[l]; bp_l[i] = ewm_bp.get(l, np.nan)

        # --- POST-MATCH STATE UPDATES (strictly after reading pre-match features) ---
        m_val = mins[i] if (np.isfinite(mins[i]) and 15.0 <= mins[i] <= 480.0) else (145.0 if bos[i] == 5 else 95.0)
        ml3[w] = m3w + m_val; ml3[l] = m3l + m_val
        ml14[w] = m14w + m_val; ml14[l] = m14l + m_val
        last_day[w] = d; last_day[l] = d

        # Keep last 20 match days on each surface
        for u_k in (w, l):
            lst = surf_hist.get((u_k, sf))
            if lst is None:
                surf_hist[(u_k, sf)] = [d]
            else:
                lst.append(d)
                if len(lst) > 20:
                    del lst[:-20]

        # Serve stats update
        spw_w_obs = np.nan; spw_l_obs = np.nan
        for uid, sv, ac, dfv, i1, w1, w2, bps, bpf, is_w in (
            (w, w_svpt[i], w_ace_v[i], w_df_v[i], w_1in[i], w_1w[i], w_2w[i], w_bps[i], w_bpf[i], True),
            (l, l_svpt[i], l_ace_v[i], l_df_v[i], l_1in[i], l_1w[i], l_2w[i], l_bps[i], l_bpf[i], False),
        ):
            if np.isfinite(sv) and sv >= 15.0 and np.isfinite(w1) and np.isfinite(w2):
                spw = (w1 + w2) / sv
                if is_w:
                    spw_w_obs = spw
                else:
                    spw_l_obs = spw
                ar = ac / sv if np.isfinite(ac) else np.nan
                dr = dfv / sv if np.isfinite(dfv) else np.nan
                p1w = w1 / i1 if (np.isfinite(i1) and i1 >= 5.0) else np.nan
                sv2 = sv - i1 if np.isfinite(i1) else np.nan
                p2w = w2 / sv2 if (np.isfinite(sv2) and sv2 >= 5.0) else np.nan
                # BP save excess over player's normal serve-point win rate
                bpx = (bps / bpf - spw) if (np.isfinite(bpf) and bpf >= 2.0 and np.isfinite(bps)) else np.nan

                n_prev = ewm_n.get(uid, 0)
                a_eff = 1.0 / (n_prev + 1) if n_prev < 9 else alpha
                ewm_spw[uid] = spw if uid not in ewm_spw else (1 - a_eff) * ewm_spw[uid] + a_eff * spw
                if np.isfinite(ar):
                    ewm_ace[uid] = ar if uid not in ewm_ace else (1 - a_eff) * ewm_ace[uid] + a_eff * ar
                if np.isfinite(dr):
                    ewm_df[uid] = dr if uid not in ewm_df else (1 - a_eff) * ewm_df[uid] + a_eff * dr
                if np.isfinite(p1w):
                    ewm_s1[uid] = p1w if uid not in ewm_s1 else (1 - a_eff) * ewm_s1[uid] + a_eff * p1w
                if np.isfinite(p2w):
                    ewm_s2[uid] = p2w if uid not in ewm_s2 else (1 - a_eff) * ewm_s2[uid] + a_eff * p2w
                if np.isfinite(bpx):
                    ewm_bp[uid] = bpx if uid not in ewm_bp else (1 - a_eff) * ewm_bp[uid] + a_eff * bpx
                ewm_n[uid] = n_prev + 1

        # Update within-tournament state
        if np.isfinite(spw_w_obs):
            t_state[(w, tid)] = (tm_w_prev + m_val, ts_w_prev + spw_w_obs, tr_w_prev + 1)
        else:
            t_state[(w, tid)] = (tm_w_prev + m_val, ts_w_prev, tr_w_prev)
        if np.isfinite(spw_l_obs):
            t_state[(l, tid)] = (tm_l_prev + m_val, ts_l_prev + spw_l_obs, tr_l_prev + 1)
        else:
            t_state[(l, tid)] = (tm_l_prev + m_val, ts_l_prev, tr_l_prev)

    out = pd.DataFrame({
        "date": df["date"].values,
        "tour": df["tour"].values,
        "winner_uid": wu,
        "loser_uid": lu,
        "winner_rank": df["winner_rank"].values,
        "loser_rank": df["loser_rank"].values,
        "winner_rank_points": df["winner_rank_points"].values,
        "loser_rank_points": df["loser_rank_points"].values,
        "court_ace_idx": df["court_ace_idx"].values,
        "court_spw_idx": df["court_spw_idx"].values,
        "court_speed_z": df["court_speed_z"].values,
        "min_3d_w": min_3d_w, "min_3d_l": min_3d_l,
        "min_14d_w": min_14d_w, "min_14d_l": min_14d_l,
        "tmin_w": tmin_w, "tmin_l": tmin_l,
        "surf30_w": surf30_w, "surf30_l": surf30_l,
        "first_surf_w": first_surf_w, "first_surf_l": first_surf_l,
        "ace_w": ace_w, "ace_l": ace_l,
        "df_w": df_w, "df_l": df_l,
        "s1_w": s1_w, "s1_l": s1_l,
        "s2_w": s2_w, "s2_l": s2_l,
        "bp_w": bp_w, "bp_l": bp_l,
        "tmom_w": tmom_w, "tmom_l": tmom_l,
    })
    out = out[out["date"].dt.year >= start_year].drop_duplicates(
        subset=["date", "tour", "winner_uid", "loser_uid"], keep="first"
    ).reset_index(drop=True)
    print(f"Built creative tennis features ({len(out):,} rows, {start_year}-{end_year}) in {time.time()-t0:.1f}s", flush=True)
    return out
