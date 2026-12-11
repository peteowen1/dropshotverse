"""Pre-AO 2027 Tennis Upgrade: Strictly Walk-Forward OOS Ablation for:
  1. WTA 197k ITF Futures + Online Kalman + Multi-Feature WTA 125K / Tour & Slam Qualifying
  2. Live Pricer (`price_v7_matchup`) Kalman + Ridge-BT + Decayed Fatigue Evaluation (ATP & WTA Lower-Tier)
  3. WTA Main Tour (`R1_v7_Lean` + WTA ITF Kalman Flat & Thin-History Gated)
  4. Parsimonious Orthogonal Main Tour Fatigue / Layoff (>30d/>60d) / Decayed Retirement (14d/30d) Ablation

Strict anti-leakage protocol:
  - TUNE / HYPERPARAM FIT WINDOW: date < 2025-07-01
  - UNTOUCHED TIME-FORWARD HOLDOUT: date >= 2025-07-01 (scored ONCE)
  - All features 100% strictly causal (prior dates < d; within-tournament strictly < round_ord).
  - Evaluates vs Pinnacle Close, Betfair Close, AND Betfair Balanced Open (net 2% comm, odds <= 8.0),
    with paired bootstrap 95% CIs (2,000 resamples) and two-sided p-values.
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
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_challengers_v4_itf_kalman_oos as chall_v4
import eval_kalman_and_itf_futures_oos as ek
import exp_a_causal_fatigue_layoff_retirement_holdout as exp_a
import tennis_physics_gh as gh

DD = SCRIPTS_DIR.parent
RAW_DIR = DD / "raw"
SCRATCH_DIR = DD / "tune_scratch"
BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")

SPLIT_DATE = pd.Timestamp("2025-07-01")
CV_VAL_START = pd.Timestamp("2024-01-01")

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

BASE_SPW_WTA_SURF = {"hard": 0.568, "clay": 0.541, "grass": 0.594}
WTA_CHALL_QUALI_LEVELS = frozenset({"C", "I", "G", "P", "PM", "W"})


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _last_name(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def _clip(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def paired_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20250701,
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


def eval_roi_cap8(
    y: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    o_a: np.ndarray,
    o_b: np.ndarray,
    edge: float = 0.03,
    comm: float = 0.02,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    ok = np.isfinite(p_mod) & np.isfinite(p_mkt) & np.isfinite(o_a) & np.isfinite(o_b)
    b_a = ok & ((p_mod - p_mkt) >= edge) & (o_a > 1.01) & (o_a <= max_odds)
    b_b = ok & (((1.0 - p_mod) - (1.0 - p_mkt)) >= edge) & (o_b > 1.01) & (o_b <= max_odds)
    pnl = np.concatenate([
        np.where(y[b_a] == 1.0, (o_a[b_a] - 1.0) * (1.0 - comm), -1.0),
        np.where(y[b_b] == 0.0, (o_b[b_b] - 1.0) * (1.0 - comm), -1.0),
    ])
    if len(pnl) == 0:
        return 0, float("nan")
    return int(len(pnl)), float(np.mean(pnl) * 100.0)


def summarize_arm(
    name: str,
    y: np.ndarray,
    p_arm: np.ndarray,
    p_base: np.ndarray,
    p_mkt: np.ndarray,
    o_a: np.ndarray,
    o_b: np.ndarray,
    comm: float = 0.02,
) -> dict[str, Any]:
    l_arm = _ll_vec(y, p_arm)
    l_base = _ll_vec(y, p_base)
    l_mkt = _ll_vec(y, p_mkt)
    d_base, b_lo, b_hi, p_b = paired_bootstrap_ci(l_arm - l_base)
    d_mkt, m_lo, m_hi, p_m = paired_bootstrap_ci(l_arm - l_mkt)
    n3, r3 = eval_roi_cap8(y, p_arm, p_mkt, o_a, o_b, edge=0.03, comm=comm)
    n5, r5 = eval_roi_cap8(y, p_arm, p_mkt, o_a, o_b, edge=0.05, comm=comm)
    print(
        f"  {name:32s} | LL={l_arm.mean():.5f} vsBase={d_base:+.5f} [{b_lo:+.5f},{b_hi:+.5f}] p={p_b:.3g}"
        f" | vsMkt={d_mkt:+.5f} [{m_lo:+.5f},{m_hi:+.5f}] p={p_m:.3g}"
        f" | ROI3={r3:+6.2f}%({n3:3d}b) ROI5={r5:+6.2f}%({n5:3d}b)"
    )
    return {
        "arm": name,
        "sample_n": int(len(y)),
        "ll": float(l_arm.mean()),
        "base_ll": float(l_base.mean()),
        "market_ll": float(l_mkt.mean()),
        "delta_vs_base": d_base,
        "ci95_vs_base": [b_lo, b_hi],
        "p_val_vs_base": p_b,
        "delta_vs_mkt": d_mkt,
        "ci95_vs_mkt": [m_lo, m_hi],
        "p_val_vs_mkt": p_m,
        "roi3_pct": r3, "n3": n3,
        "roi5_pct": r5, "n5": n5,
    }


def load_wta_all_tiers(min_year: int = 2015) -> pd.DataFrame:
    """Load WTA Main + WTA 125K + WTA Quali + 197k WTA ITF Futures in strict chronological round order."""
    raw_wta = RAW_DIR / "github" / "wta"
    use_cols = {
        "tourney_id", "tourney_date", "tourney_name", "tourney_level", "surface",
        "match_num", "round", "score", "best_of", "minutes",
        "winner_id", "winner_name", "winner_entry", "winner_hand", "winner_ht", "winner_age",
        "winner_rank", "winner_rank_points",
        "loser_id", "loser_name", "loser_entry", "loser_hand", "loser_ht", "loser_age",
        "loser_rank", "loser_rank_points",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    }
    parts: list[pd.DataFrame] = []
    for yr in range(min_year, 2027):
        for pat, is_main in ((f"wta_matches_{yr}.csv", True), (f"wta_matches_qual_itf_{yr}.csv", False)):
            fp = raw_wta / pat
            if not fp.exists():
                continue
            try:
                d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
            except Exception:
                continue
            if d.empty:
                continue
            lv = d["tourney_level"].fillna("").astype(str).str.strip().str.upper()
            if is_main:
                d["src_tier"] = "main"
                d["sub_tier"] = "main"
            else:
                d["src_tier"] = np.where(lv.isin(WTA_CHALL_QUALI_LEVELS), "chall", "futures")
                d["sub_tier"] = np.where(
                    lv == "C", "wta125",
                    np.where(lv == "G", "slam_quali",
                             np.where(lv.isin(WTA_CHALL_QUALI_LEVELS), "tour_quali", "itf"))
                )
            parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df["dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["dt", "winner_name", "loser_name"]).copy()
    df = df[~df["score"].astype(str).str.upper().str.contains("W/O|DEF|UNP", na=False)].copy()
    df["surf"] = df["surface"].fillna("Hard").astype(str).str.lower().map(
        lambda s: "clay" if "clay" in s else ("grass" if "grass" in s else "hard")
    )
    df["level_str"] = df["tourney_level"].fillna("").astype(str).str.strip().str.upper()
    df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["w_norm"] = df["winner_name"].map(_norm)
    df["l_norm"] = df["loser_name"].map(_norm)
    df["w_last"] = df["w_norm"].map(_last_name)
    df["l_last"] = df["l_norm"].map(_last_name)
    df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper()
    df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(int)
    df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(int)
    df = df.sort_values(["dt", "tourney_id", "round_ord", "mnum"], kind="mergesort").reset_index(drop=True)
    return df


def build_causal_wta_chall_features(df_all: pd.DataFrame) -> pd.DataFrame:
    """Single-pass strictly causal feature engine for WTA 125K + Tour/Slam Qualifying + ITF Futures.

    Mirror of `chall_v4.build_causal_challenger_features` tuned for WTA physics (base SPW by surface,
    WTA 197k ITF Kalman + Surface Kalman + Opp-Adjusted Serve/Return 2D-GH + Game/Set Dominance + Rank/Age).
    """
    n = len(df_all)
    dts = (df_all["dt"] - pd.Timestamp("1970-01-01")).dt.days.values.astype(np.int32)
    wid = df_all["w_id"].values
    lid = df_all["l_id"].values
    surfs = df_all["surf"].values
    tiers = df_all["src_tier"].values
    scores = df_all["score"].values

    wrank = pd.to_numeric(df_all.get("winner_rank"), errors="coerce").values
    lrank = pd.to_numeric(df_all.get("loser_rank"), errors="coerce").values
    wrpts = pd.to_numeric(df_all.get("winner_rank_points"), errors="coerce").values
    lrpts = pd.to_numeric(df_all.get("loser_rank_points"), errors="coerce").values
    wage = pd.to_numeric(df_all.get("winner_age"), errors="coerce").values
    lage = pd.to_numeric(df_all.get("loser_age"), errors="coerce").values

    w_svpt = pd.to_numeric(df_all.get("w_svpt"), errors="coerce").values
    w_1w = pd.to_numeric(df_all.get("w_1stWon"), errors="coerce").values
    w_2w = pd.to_numeric(df_all.get("w_2ndWon"), errors="coerce").values
    l_svpt = pd.to_numeric(df_all.get("l_svpt"), errors="coerce").values
    l_1w = pd.to_numeric(df_all.get("l_1stWon"), errors="coerce").values
    l_2w = pd.to_numeric(df_all.get("l_2ndWon"), errors="coerce").values

    # Online Adaptive Kalman (overall + surface)
    kal_mu: dict[str, float] = {}
    kal_p: dict[str, float] = {}
    kal_d: dict[str, int] = {}
    kal_smu: dict[tuple[str, str], float] = {}
    kal_cnt: dict[str, int] = {}

    # Fast/slow Elo & Game/Set Dominance EWMA
    elo_fast: dict[str, float] = {}
    gdiff_ema: dict[str, float] = {}
    sdiff_ema: dict[str, float] = {}

    # Opponent-adjusted Serve/Return EKF
    sr_a: dict[str, float] = {}
    sr_b: dict[str, float] = {}
    sr_av: dict[str, float] = {}
    sr_bv: dict[str, float] = {}
    sr_as: dict[tuple[str, str], float] = {}
    sr_bs: dict[tuple[str, str], float] = {}

    last_rank: dict[str, float] = {}
    last_rpts: dict[str, float] = {}
    last_age: dict[str, tuple[float, int]] = {}

    Q_DAY = 0.00055
    Q_MATCH = 0.008
    P0 = 0.65
    PRIOR_TIER = {"main": 0.40, "chall": -0.25, "futures": -0.95}

    out_rows: list[dict[str, Any]] = []
    # Also emit WTA Main Tour Kalman predictions for Part 3!
    main_kal_p = np.full(n, np.nan, dtype=np.float64)
    main_kal_vsum = np.full(n, np.nan, dtype=np.float64)
    main_kal_nmin = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        w, l, s, t, d = wid[i], lid[i], surfs[i], tiers[i], int(dts[i])
        prior = PRIOR_TIER.get(t, -0.25)

        if w in kal_mu:
            mw = kal_mu[w]
            pw = min(1.20, kal_p[w] + Q_DAY * max(0, d - kal_d[w])) + Q_MATCH
        else:
            mw, pw = prior, P0
        if l in kal_mu:
            ml = kal_mu[l]
            pl = min(1.20, kal_p[l] + Q_DAY * max(0, d - kal_d[l])) + Q_MATCH
        else:
            ml, pl = prior, P0

        sw = kal_smu.get((w, s), 0.0)
        sl = kal_smu.get((l, s), 0.0)
        eta_k = (mw - ml) + 0.35 * (sw - sl)
        v_tot = pw + pl
        atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)
        pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta_k * atten))))

        if t == "main":
            main_kal_p[i] = pk
            main_kal_vsum[i] = v_tot
            main_kal_nmin[i] = min(kal_cnt.get(w, 0), kal_cnt.get(l, 0))

        # Serve/return log-odds before match
        beta_s = math.log(BASE_SPW_WTA_SURF[s] / (1.0 - BASE_SPW_WTA_SURF[s]))
        aw, bw = sr_a.get(w, 0.0), sr_b.get(w, 0.0)
        al, bl = sr_a.get(l, 0.0), sr_b.get(l, 0.0)
        asw, bsw = sr_as.get((w, s), 0.0), sr_bs.get((w, s), 0.0)
        asl, bsl = sr_as.get((l, s), 0.0), sr_bs.get((l, s), 0.0)
        avw, bvw = sr_av.get(w, 0.06), sr_bv.get(w, 0.06)
        avl, bvl = sr_av.get(l, 0.06), sr_bv.get(l, 0.06)

        d1_m = beta_s + (aw + asw) - (bl + bsl)
        d2_m = beta_s + (al + asl) - (bw + bsw)
        d1_v = avw + bvl
        d2_v = avl + bvw

        # Rank & age strictly pre-match (fallback to last known)
        rw = float(wrank[i]) if np.isfinite(wrank[i]) and wrank[i] > 0 else last_rank.get(w, 450.0)
        rl = float(lrank[i]) if np.isfinite(lrank[i]) and lrank[i] > 0 else last_rank.get(l, 450.0)
        rpw = float(wrpts[i]) if np.isfinite(wrpts[i]) and wrpts[i] >= 0 else last_rpts.get(w, 40.0)
        rpl = float(lrpts[i]) if np.isfinite(lrpts[i]) and lrpts[i] >= 0 else last_rpts.get(l, 40.0)

        if np.isfinite(wage[i]) and 13.0 <= wage[i] <= 55.0:
            agw = float(wage[i])
        elif w in last_age:
            agw = last_age[w][0] + max(0, d - last_age[w][1]) / 365.25
        else:
            agw = 23.0
        if np.isfinite(lage[i]) and 13.0 <= lage[i] <= 55.0:
            agl = float(lage[i])
        elif l in last_age:
            agl = last_age[l][0] + max(0, d - last_age[l][1]) / 365.25
        else:
            agl = 23.0

        # Record row for WTA 125K + Qualifying (2019+)
        if t == "chall" and d >= 17897:  # 2019-01-01
            out_rows.append({
                "idx": i,
                "dt": df_all["dt"].iloc[i],
                "w_id": w,
                "l_id": l,
                "w_norm": df_all["w_norm"].iloc[i],
                "l_norm": df_all["l_norm"].iloc[i],
                "w_last": df_all["w_last"].iloc[i],
                "l_last": df_all["l_last"].iloc[i],
                "surf": s,
                "level_str": df_all["level_str"].iloc[i],
                "sub_tier": df_all["sub_tier"].iloc[i],
                "round_str": df_all["round_str"].iloc[i],
                "p_kal": pk,
                "kal_logit": eta_k * atten,
                "kal_mu_diff": mw - ml,
                "kal_surf_diff": sw - sl,
                "kal_var_sum": v_tot,
                "kal_var_diff": pw - pl,
                "elo_fast_diff": elo_fast.get(w, 0.0) - elo_fast.get(l, 0.0),
                "gdiff_ema_diff": gdiff_ema.get(w, 0.0) - gdiff_ema.get(l, 0.0),
                "sdiff_ema_diff": sdiff_ema.get(w, 0.0) - sdiff_ema.get(l, 0.0),
                "d1_m": d1_m,
                "d2_m": d2_m,
                "d1_v": d1_v,
                "d2_v": d2_v,
                "sr_dmean_diff": d1_m - d2_m,
                "sr_a_diff": (aw + asw) - (al + asl),
                "sr_b_diff": (bw + bsw) - (bl + bsl),
                "log_rank_diff": math.log(rl + 5.0) - math.log(rw + 5.0),
                "log_rpts_diff": math.log1p(rpw) - math.log1p(rpl),
                "age_diff": agw - agl,
                "cnt_diff": math.log1p(kal_cnt.get(w, 0)) - math.log1p(kal_cnt.get(l, 0)),
                "is_clay": 1.0 if s == "clay" else 0.0,
                "is_grass": 1.0 if s == "grass" else 0.0,
                "is_wta125": 1.0 if df_all["sub_tier"].iloc[i] == "wta125" else 0.0,
                "is_slam_quali": 1.0 if df_all["sub_tier"].iloc[i] == "slam_quali" else 0.0,
            })

        # --- Post-match causal updates ---
        info = max(0.05, pk * (1.0 - pk))
        denom = 1.0 + v_tot * info
        err = 1.0 - pk
        kal_mu[w] = mw + (pw / denom) * err
        kal_mu[l] = ml - (pl / denom) * err
        kal_p[w] = max(0.015, pw * (1.0 - (pw * info) / denom))
        kal_p[l] = max(0.015, pl * (1.0 - (pl * info) / denom))
        kal_d[w] = d
        kal_d[l] = d
        kal_smu[(w, s)] = 0.96 * sw + 0.12 * err
        kal_smu[(l, s)] = 0.96 * sl - 0.12 * err
        kal_cnt[w] = kal_cnt.get(w, 0) + 1
        kal_cnt[l] = kal_cnt.get(l, 0) + 1

        # Fast Elo
        efw, efl = elo_fast.get(w, 0.0), elo_fast.get(l, 0.0)
        pef = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, efw - efl))))
        elo_fast[w] = 0.992 * efw + 0.22 * (1.0 - pef)
        elo_fast[l] = 0.992 * efl - 0.22 * (1.0 - pef)

        # Games & Sets dominance EWMA
        sw_s, sl_s, gw_s, gl_s, is_ret = chall_v4._parse_score_sets_games(scores[i])
        if (gw_s + gl_s) >= 6 and not is_ret:
            gd = (gw_s - gl_s) / float(gw_s + gl_s)
            sd_v = (sw_s - sl_s) / max(1.0, float(sw_s + sl_s))
            gdiff_ema[w] = 0.88 * gdiff_ema.get(w, 0.0) + 0.12 * gd
            gdiff_ema[l] = 0.88 * gdiff_ema.get(l, 0.0) - 0.12 * gd
            sdiff_ema[w] = 0.88 * sdiff_ema.get(w, 0.0) + 0.12 * sd_v
            sdiff_ema[l] = 0.88 * sdiff_ema.get(l, 0.0) - 0.12 * sd_v

        # Serve/Return EKF update when serve stats exist
        if np.isfinite(w_svpt[i]) and w_svpt[i] >= 20 and np.isfinite(w_1w[i]) and np.isfinite(w_2w[i]):
            spw1 = max(0.20, min(0.90, float(w_1w[i] + w_2w[i]) / float(w_svpt[i])))
            p_pred1 = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, d1_m))))
            e1 = spw1 - p_pred1
            lr1 = 0.18 if t != "futures" else 0.11
            sr_a[w] = 0.99 * aw + lr1 * e1
            sr_b[l] = 0.99 * bl - lr1 * e1
            sr_as[(w, s)] = 0.96 * asw + 0.08 * e1
            sr_bs[(l, s)] = 0.96 * bsl - 0.08 * e1
            sr_av[w] = max(0.008, avw * 0.93)
            sr_bv[l] = max(0.008, bvl * 0.93)
        if np.isfinite(l_svpt[i]) and l_svpt[i] >= 20 and np.isfinite(l_1w[i]) and np.isfinite(l_2w[i]):
            spw2 = max(0.20, min(0.90, float(l_1w[i] + l_2w[i]) / float(l_svpt[i])))
            p_pred2 = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, d2_m))))
            e2 = spw2 - p_pred2
            lr2 = 0.18 if t != "futures" else 0.11
            sr_a[l] = 0.99 * al + lr2 * e2
            sr_b[w] = 0.99 * bw - lr2 * e2
            sr_as[(l, s)] = 0.96 * asl + 0.08 * e2
            sr_bs[(w, s)] = 0.96 * bsw - 0.08 * e2
            sr_av[l] = max(0.008, avl * 0.93)
            sr_bv[w] = max(0.008, bvw * 0.93)

        if np.isfinite(wrank[i]) and wrank[i] > 0:
            last_rank[w] = float(wrank[i])
        if np.isfinite(lrank[i]) and lrank[i] > 0:
            last_rank[l] = float(lrank[i])
        if np.isfinite(wrpts[i]) and wrpts[i] >= 0:
            last_rpts[w] = float(wrpts[i])
        if np.isfinite(lrpts[i]) and lrpts[i] >= 0:
            last_rpts[l] = float(lrpts[i])
        if np.isfinite(wage[i]) and 13.0 <= wage[i] <= 55.0:
            last_age[w] = (float(wage[i]), d)
        if np.isfinite(lage[i]) and 13.0 <= lage[i] <= 55.0:
            last_age[l] = (float(lage[i]), d)

    ch = pd.DataFrame(out_rows)
    if not ch.empty:
        p_gh = gh.p_match_gh_vec(
            ch["d1_m"].values, ch["d1_v"].values,
            ch["d2_m"].values, ch["d2_v"].values,
            np.full(len(ch), 3, dtype=int),
            sigma_form=0.22, rho_form=0.85, n_quad=5,
        )
        ch["sr_gh_logit"] = _logit(p_gh)

    main_meta = df_all[df_all["src_tier"] == "main"][["dt", "w_id", "l_id"]].copy()
    main_meta["p_kal"] = main_kal_p[df_all["src_tier"].values == "main"]
    main_meta["kal_vsum"] = main_kal_vsum[df_all["src_tier"].values == "main"]
    main_meta["kal_nmin"] = main_kal_nmin[df_all["src_tier"].values == "main"]
    return ch, main_meta


WTA_V4_SIGNED = [
    "kal_logit", "kal_mu_diff", "kal_surf_diff", "kal_var_diff",
    "elo_fast_diff", "gdiff_ema_diff", "sdiff_ema_diff",
    "sr_gh_logit", "sr_dmean_diff", "sr_a_diff", "sr_b_diff",
    "log_rank_diff", "log_rpts_diff", "age_diff", "cnt_diff",
]
WTA_V4_UNSIGNED = ["kal_var_sum", "is_clay", "is_grass", "is_wta125", "is_slam_quali"]


def fit_score_antisym_model(
    tr: pd.DataFrame,
    ho: pd.DataFrame,
    signed_cols: list[str],
    unsigned_cols: list[str],
    C_lr: float = 0.08,
) -> tuple[np.ndarray, LogisticRegression]:
    import xgboost as xgb

    all_cols = signed_cols + unsigned_cols
    X_tr_s = np.nan_to_num(tr[signed_cols].values.astype(np.float64), nan=0.0)
    X_ho_s = np.nan_to_num(ho[signed_cols].values.astype(np.float64), nan=0.0)
    X_tr_aug = np.vstack([X_tr_s, -X_tr_s])
    y_tr_aug = np.concatenate([np.ones(len(tr)), np.zeros(len(tr))])
    sc = StandardScaler(with_mean=False)
    X_tr_sc = sc.fit_transform(X_tr_aug)
    lr = LogisticRegression(C=C_lr, fit_intercept=False, max_iter=500)
    lr.fit(X_tr_sc, y_tr_aug)
    lg_tr = lr.decision_function(sc.transform(X_tr_s))
    lg_ho_lr = lr.decision_function(sc.transform(X_ho_s))

    X_tr_all = np.nan_to_num(tr[all_cols].values.astype(np.float64), nan=0.0)
    X_tr_rev = X_tr_all.copy()
    X_tr_rev[:, : len(signed_cols)] *= -1.0
    X_tr_x = np.vstack([X_tr_all, X_tr_rev])
    bm_tr = np.concatenate([lg_tr, -lg_tr])

    X_ho_all = np.nan_to_num(ho[all_cols].values.astype(np.float64), nan=0.0)
    X_ho_rev = X_ho_all.copy()
    X_ho_rev[:, : len(signed_cols)] *= -1.0

    dtr = xgb.DMatrix(X_tr_x, label=y_tr_aug, base_margin=bm_tr)
    dho_f = xgb.DMatrix(X_ho_all, base_margin=lg_ho_lr)
    dho_r = xgb.DMatrix(X_ho_rev, base_margin=-lg_ho_lr)

    params_off = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "max_depth": 3, "learning_rate": 0.03, "subsample": 0.80,
        "colsample_bytree": 0.70, "min_child_weight": 80,
        "reg_lambda": 25.0, "reg_alpha": 2.0, "tree_method": "hist",
        "seed": 42, "nthread": 4,
    }
    bst_off = xgb.train(params_off, dtr, num_boost_round=160, verbose_eval=False)
    lg_ho_off = 0.5 * (bst_off.predict(dho_f, output_margin=True) - bst_off.predict(dho_r, output_margin=True))

    return _sigmoid(0.45 * lg_ho_lr + 0.55 * lg_ho_off), lr


def run_part1_wta_lower_tier(bf: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    print("\n" + "=" * 110)
    print("PART 1: WTA 197k ITF + MULTI-FEATURE WTA 125K / QUALIFYING / SLAM QUALI (UNTOUCHED HOLDOUT >= 2025-07-01)")
    print("=" * 110, flush=True)

    # W0: No-ITF Kalman baseline
    wta_noitf = ek.load_sackmann_matches("wta", include_chall=True, include_futures=False, min_year=2018)
    sc_noitf = ek.run_elo_and_kalman(wta_noitf)
    jm_noitf = ek.join_betfair(sc_noitf, bf, "chall")
    noitf_map = jm_noitf.set_index("market_id")["p_kal"].to_dict()

    # Full WTA archive + strictly causal v4 features
    df_wta = load_wta_all_tiers(min_year=2015)
    ch, main_kal = build_causal_wta_chall_features(df_wta)
    ch["date"] = pd.to_datetime(ch["dt"])
    ch["winner_uid"] = "wta:" + ch["w_id"].astype(str)
    ch["loser_uid"] = "wta:" + ch["l_id"].astype(str)

    # Strictly causal fatigue/layoff/retirement features (INCLUDING retirements & W/O!)
    h_wta = exp_a.load_full_history_with_retirements("wta", min_year=2015)
    f_wta30 = exp_a.compute_strict_causal_fatigue_features(h_wta, tau_ret=30.0)
    f_wta14 = exp_a.compute_strict_causal_fatigue_features(h_wta, tau_ret=14.0)
    f_wta30["ret_decay_14d_w"] = f_wta14["ret_decay_w"]
    f_wta30["ret_decay_14d_l"] = f_wta14["ret_decay_l"]
    f_wta30["layoff_60d_w"] = (np.expm1(f_wta30["log_days_since_last_w"]) >= 60.0).astype(np.float64)
    f_wta30["layoff_60d_l"] = (np.expm1(f_wta30["log_days_since_last_l"]) >= 60.0).astype(np.float64)

    f_ch = f_wta30[f_wta30["src_tier"].isin(["chall", "lower"])].drop_duplicates(
        subset=["date", "winner_uid", "loser_uid", "round_str"], keep="first"
    )
    ch = ch.merge(
        f_ch.drop(columns=["tour", "src_tier", "round_ord"]),
        on=["date", "winner_uid", "loser_uid", "round_str"],
        how="left",
    )
    fat_cov = float(ch["matches_7d_w"].notna().mean())
    print(f"  Joined WTA causal fatigue features onto WTA 125K+Quali: coverage={100*fat_cov:.2f}% (n={len(ch):,})", flush=True)
    assert fat_cov > 0.90, f"WTA fatigue join coverage too low: {fat_cov:.3f}"
    fat_raw = list(exp_a.EXP_A_RAW_COLS) + ["ret_decay_14d", "layoff_60d"]
    for c in fat_raw:
        ch[f"{c}_diff"] = ch[f"{c}_w"].fillna(0.0).values - ch[f"{c}_l"].fillna(0.0).values
    fat_diff = [f"{c}_diff" for c in fat_raw]

    # Strict Tune / Holdout split
    tr = ch[ch["date"] < SPLIT_DATE].copy()
    ho = ch[ch["date"] >= SPLIT_DATE].copy().reset_index(drop=True)
    print(f"  WTA 125K+Quali rows: TUNE (<2025-07-01) n={len(tr):,} | HOLDOUT (>=2025-07-01) n={len(ho):,}", flush=True)

    # Lightweight live-pricer fatigue only (log_days, matches_7d, ret_decay_30d vs prev_retired) on top of Kalman
    # Fit lightweight fatigue logit shift strictly on Tune
    def fit_kal_plus_light_fat(tr_df: pd.DataFrame, ho_df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        Xtr = np.column_stack([_logit(tr_df["p_kal"].values), np.nan_to_num(tr_df[cols].values, nan=0.0)])
        Xho = np.column_stack([_logit(ho_df["p_kal"].values), np.nan_to_num(ho_df[cols].values, nan=0.0)])
        Xtr_aug = np.vstack([Xtr, -Xtr])
        y_aug = np.concatenate([np.ones(len(tr_df)), np.zeros(len(tr_df))])
        sc = StandardScaler(with_mean=False)
        lr = LogisticRegression(C=0.05, fit_intercept=False, max_iter=500)
        lr.fit(sc.fit_transform(Xtr_aug), y_aug)
        return _sigmoid(lr.decision_function(sc.transform(Xho))), lr, sc

    ho["p_w2_kal_fat_bin"], lr_fb, sc_fb = fit_kal_plus_light_fat(
        tr, ho, ["log_days_since_last_diff", "matches_7d_diff", "prev_match_retired_diff"]
    )
    ho["p_w2_kal_fat_dec"], lr_fd, sc_fd = fit_kal_plus_light_fat(
        tr, ho, ["log_days_since_last_diff", "matches_7d_diff", "ret_decay_diff", "played_yesterday_3set_diff"]
    )

    ho["p_w3_v4_base"], lr_v4 = fit_score_antisym_model(tr, ho, WTA_V4_SIGNED, WTA_V4_UNSIGNED)
    ho["p_w4_v4_plus_fat"], lr_v4f = fit_score_antisym_model(tr, ho, WTA_V4_SIGNED + fat_diff, WTA_V4_UNSIGNED)

    # Print learned fatigue weights on WTA 125K + Quali (Tune)
    print("  [WTA 125K+Quali Tune Standardized Fatigue Weights]:")
    for nm, val in zip(fat_diff, lr_v4f.coef_[0][len(WTA_V4_SIGNED):]):
        print(f"    {nm:30s}: {val:+.5f}")

    # Join Holdout to Betfair
    jm = chall_v4.join_betfair(ho, bf)
    jm["p_noitf"] = jm["market_id"].map(noitf_map)
    jm = jm[jm["p_noitf"].notna()].copy().reset_index(drop=True)

    rng = np.random.default_rng(42)
    flip = rng.random(len(jm)) < 0.5
    yy = np.where(flip, 0.0, 1.0)
    jm["y_e"] = yy
    for src, dst in [
        ("p_noitf", "p0"),
        ("p_kal", "p1"),
        ("p_w2_kal_fat_bin", "p2b"),
        ("p_w2_kal_fat_dec", "p2d"),
        ("p_w3_v4_base", "p3"),
        ("p_w4_v4_plus_fat", "p4"),
        ("cl_p_w", "cl_p"),
    ]:
        jm[dst] = np.where(flip, 1.0 - jm[src].values, jm[src].values)
    jm["cl_oa"] = np.where(flip, jm["cl_o_l"].values, jm["cl_o_w"].values)
    jm["cl_ob"] = np.where(flip, jm["cl_o_w"].values, jm["cl_o_l"].values)
    jm["op_ok"] = jm["op_p_w"].notna().values
    jm["op_p"] = np.where(flip, 1.0 - jm["op_p_w"].fillna(0.5).values, jm["op_p_w"].fillna(0.5).values)
    jm["op_oa"] = np.where(flip, jm["op_o_l"].values, jm["op_o_w"].values)
    jm["op_ob"] = np.where(flip, jm["op_o_w"].values, jm["op_o_l"].values)

    out: dict[str, Any] = {}
    for slbl, mask in [
        ("WTA 125+Quali ALL", np.ones(len(jm), dtype=bool)),
        ("WTA 125K ONLY", (jm["sub_tier"] == "wta125").values),
        ("WTA Tour+Slam Quali", (jm["sub_tier"] != "wta125").values),
        ("WTA Slam Quali ONLY (G)", (jm["sub_tier"] == "slam_quali").values),
    ]:
        sub = jm[mask]
        if len(sub) < 20:
            continue
        print(f"\n--- {slbl} vs BETFAIR CLOSE (n={len(sub):,}) ---")
        rows_cl = [
            summarize_arm("W0_NoITF_Kalman", sub["y_e"].values, sub["p0"].values, sub["p0"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("W1_197k_ITF_Kalman", sub["y_e"].values, sub["p1"].values, sub["p0"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("W2a_Kalman+BinFat (vs W1)", sub["y_e"].values, sub["p2b"].values, sub["p1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("W2b_Kalman+DecFat (vs W1)", sub["y_e"].values, sub["p2d"].values, sub["p1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("W3_WTA_ITF_v4_Full (vs W1)", sub["y_e"].values, sub["p3"].values, sub["p1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("W4_WTA_ITF_v4+Fat (vs W3)", sub["y_e"].values, sub["p4"].values, sub["p3"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
        ]
        out[f"{slbl} [CLOSE]"] = rows_cl

        sub_op = sub[sub["op_ok"]]
        if len(sub_op) >= 20:
            print(f"--- {slbl} vs BETFAIR BALANCED OPEN (n={len(sub_op):,}) ---")
            rows_op = [
                summarize_arm("W1_197k_ITF_Kalman", sub_op["y_e"].values, sub_op["p1"].values, sub_op["p0"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("W3_WTA_ITF_v4_Full (vs W1)", sub_op["y_e"].values, sub_op["p3"].values, sub_op["p1"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("W4_WTA_ITF_v4+Fat (vs W3)", sub_op["y_e"].values, sub_op["p4"].values, sub_op["p3"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
            ]
            out[f"{slbl} [OPEN]"] = rows_op

    return out, main_kal


def run_part2_atp_chall_and_slam_quali(bf: pd.DataFrame) -> dict[str, Any]:
    """Compare undecayed prev_retired vs time-decayed ret_decay (14d/30d) + layoff 60d + Slam Quali slice on ATP Challengers."""
    print("\n" + "=" * 110)
    print("PART 2: ATP CHALLENGERS + SLAM QUALIFYING - DECAYED RETIREMENT & FATIGUE ABLATION (HOLDOUT >= 2025-07-01)")
    print("=" * 110, flush=True)

    df_atp = chall_v4.load_atp_all_tiers(min_year=2015)
    ch = chall_v4.build_causal_challenger_features(df_atp)
    ch["date"] = pd.to_datetime(ch["dt"])
    ch["winner_uid"] = "atp:" + ch["w_id"].astype(str)
    ch["loser_uid"] = "atp:" + ch["l_id"].astype(str)

    h_atp = exp_a.load_full_history_with_retirements("atp", min_year=2015)
    f30 = exp_a.compute_strict_causal_fatigue_features(h_atp, tau_ret=30.0)
    f14 = exp_a.compute_strict_causal_fatigue_features(h_atp, tau_ret=14.0)
    f30["ret_decay_14d_w"] = f14["ret_decay_w"]
    f30["ret_decay_14d_l"] = f14["ret_decay_l"]
    f30["layoff_60d_w"] = (np.expm1(f30["log_days_since_last_w"]) >= 60.0).astype(np.float64)
    f30["layoff_60d_l"] = (np.expm1(f30["log_days_since_last_l"]) >= 60.0).astype(np.float64)

    f_ch = f30[f30["src_tier"] == "chall"].drop_duplicates(
        subset=["date", "winner_uid", "loser_uid", "round_str"], keep="first"
    )
    ch = ch.merge(
        f_ch.drop(columns=["tour", "src_tier", "round_ord"]),
        on=["date", "winner_uid", "loser_uid", "round_str"],
        how="left",
    )
    fat_raw = list(exp_a.EXP_A_RAW_COLS) + ["ret_decay_14d", "layoff_60d"]
    for c in fat_raw:
        ch[f"{c}_diff"] = ch[f"{c}_w"].fillna(0.0).values - ch[f"{c}_l"].fillna(0.0).values

    tr = ch[ch["date"] < SPLIT_DATE].copy()
    ho = ch[ch["date"] >= SPLIT_DATE].copy().reset_index(drop=True)

    # Test lightweight live-pricer Challenger fatigue variants on top of Kalman (matching export_v7_live_ratings.py!)
    def fit_kal_shift(cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        Xtr = np.column_stack([_logit(tr["p_kal"].values), np.nan_to_num(tr[cols].values, nan=0.0)])
        Xho = np.column_stack([_logit(ho["p_kal"].values), np.nan_to_num(ho[cols].values, nan=0.0)])
        Xtr_aug = np.vstack([Xtr, -Xtr])
        y_aug = np.concatenate([np.ones(len(tr)), np.zeros(len(tr))])
        lr = LogisticRegression(C=0.5, fit_intercept=False, max_iter=500)
        lr.fit(Xtr_aug, y_aug)
        return _sigmoid(lr.decision_function(Xho)), lr.coef_[0]

    ho["p_k_bin"], c_bin = fit_kal_shift(["log_days_since_last_diff", "matches_7d_diff", "prev_match_retired_diff"])
    ho["p_k_dec30"], c_dec30 = fit_kal_shift(["log_days_since_last_diff", "matches_7d_diff", "ret_decay_diff"])
    ho["p_k_dec14"], c_dec14 = fit_kal_shift(["log_days_since_last_diff", "matches_7d_diff", "ret_decay_14d_diff"])
    ho["p_k_dec30_y3"], c_d30y3 = fit_kal_shift(["log_days_since_last_diff", "matches_7d_diff", "ret_decay_diff", "played_yesterday_3set_diff"])

    print(f"  [Live-Pricer ATP Chall Tune Coefs]:")
    print(f"    Bin(log_d, m7, prev_ret):       {np.round(c_bin, 4)}")
    print(f"    Dec30(log_d, m7, ret_dec30):    {np.round(c_dec30, 4)}")
    print(f"    Dec14(log_d, m7, ret_dec14):    {np.round(c_dec14, 4)}")
    print(f"    Dec30+Y3(log_d,m7,ret30,y3):    {np.round(c_d30y3, 4)}")

    # Full v4 ablation by feature group
    base_s = list(chall_v4.SIGNED_FEATURES)
    base_u = list(chall_v4.UNSIGNED_FEATURES)
    ho["p_v4_base"], _ = fit_score_antisym_model(tr, ho, base_s, base_u)
    ho["p_v4_acute"], _ = fit_score_antisym_model(tr, ho, base_s + ["matches_7d_diff", "sets_7d_diff", "minutes_7d_diff", "played_yesterday_3set_diff", "qualifying_fatigue_diff"], base_u)
    ho["p_v4_layoff"], _ = fit_score_antisym_model(tr, ho, base_s + ["log_days_since_last_diff", "layoff_30d_diff", "layoff_60d_diff", "layoff_90d_diff"], base_u)
    ho["p_v4_ret"], _ = fit_score_antisym_model(tr, ho, base_s + ["prev_match_retired_diff", "ret_decay_diff", "ret_decay_14d_diff", "retirements_180d_diff"], base_u)
    ho["p_v4_all"], _ = fit_score_antisym_model(tr, ho, base_s + [f"{c}_diff" for c in fat_raw], base_u)

    jm = chall_v4.join_betfair(ho, bf)
    rng = np.random.default_rng(42)
    flip = rng.random(len(jm)) < 0.5
    jm["y_e"] = np.where(flip, 0.0, 1.0)
    for src, dst in [
        ("p_kal", "pk"), ("p_k_bin", "pkb"), ("p_k_dec30", "pk30"), ("p_k_dec14", "pk14"), ("p_k_dec30_y3", "pk30y3"),
        ("p_v4_base", "pb"), ("p_v4_acute", "pa"), ("p_v4_layoff", "pl"), ("p_v4_ret", "pr"), ("p_v4_all", "pall"),
        ("cl_p_w", "cl_p"),
    ]:
        jm[dst] = np.where(flip, 1.0 - jm[src].values, jm[src].values)
    jm["cl_oa"] = np.where(flip, jm["cl_o_l"].values, jm["cl_o_w"].values)
    jm["cl_ob"] = np.where(flip, jm["cl_o_w"].values, jm["cl_o_l"].values)
    jm["op_ok"] = jm["op_p_w"].notna().values
    jm["op_p"] = np.where(flip, 1.0 - jm["op_p_w"].fillna(0.5).values, jm["op_p_w"].fillna(0.5).values)
    jm["op_oa"] = np.where(flip, jm["op_o_l"].values, jm["op_o_w"].values)
    jm["op_ob"] = np.where(flip, jm["op_o_w"].values, jm["op_o_l"].values)

    out: dict[str, Any] = {"live_coefs": {"bin": c_bin.tolist(), "dec30": c_dec30.tolist(), "dec14": c_dec14.tolist(), "dec30_y3": c_d30y3.tolist()}}
    for slbl, mask in [
        ("ATP Chall+Quali ALL", np.ones(len(jm), dtype=bool)),
        ("ATP Slam Quali ONLY (G)", (jm["level_str"] == "G").values),
    ]:
        sub = jm[mask]
        if len(sub) < 20:
            continue
        print(f"\n--- {slbl} vs BETFAIR CLOSE (n={len(sub):,}) ---")
        rows_cl = [
            summarize_arm("K0_Kalman_Bare", sub["y_e"].values, sub["pk"].values, sub["pk"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("K1_Kal+BinFat (vs K0)", sub["y_e"].values, sub["pkb"].values, sub["pk"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("K2_Kal+Dec30Fat (vs K0)", sub["y_e"].values, sub["pk30"].values, sub["pk"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("K3_Kal+Dec14Fat (vs K0)", sub["y_e"].values, sub["pk14"].values, sub["pk"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("K4_Kal+Dec30+Y3 (vs K0)", sub["y_e"].values, sub["pk30y3"].values, sub["pk"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("V4_Base (No ExpA)", sub["y_e"].values, sub["pb"].values, sub["pb"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("V4+AcuteLoad (vs V4)", sub["y_e"].values, sub["pa"].values, sub["pb"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("V4+Layoff30/60/90 (vs V4)", sub["y_e"].values, sub["pl"].values, sub["pb"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("V4+RetDecay (vs V4)", sub["y_e"].values, sub["pr"].values, sub["pb"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("V4+AllFatigue (vs V4)", sub["y_e"].values, sub["pall"].values, sub["pb"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
        ]
        out[f"{slbl} [CLOSE]"] = rows_cl

        sub_op = sub[sub["op_ok"]]
        if len(sub_op) >= 20:
            print(f"--- {slbl} vs BETFAIR BALANCED OPEN (n={len(sub_op):,}) ---")
            rows_op = [
                summarize_arm("K0_Kalman_Bare", sub_op["y_e"].values, sub_op["pk"].values, sub_op["pk"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("K2_Kal+Dec30Fat (vs K0)", sub_op["y_e"].values, sub_op["pk30"].values, sub_op["pk"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("V4_Base (No ExpA)", sub_op["y_e"].values, sub_op["pb"].values, sub_op["pb"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("V4+AllFatigue (vs V4)", sub_op["y_e"].values, sub_op["pall"].values, sub_op["pb"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
            ]
            out[f"{slbl} [OPEN]"] = rows_op

    return out


def run_part3_main_tour_ablations(bf: pd.DataFrame, wta_main_kal: pd.DataFrame) -> dict[str, Any]:
    """Part 3:
      A) WTA Main Tour: R1_v7_Lean + WTA 197k ITF Kalman (Flat vs Thin-History/High-Uncertainty Gated)
      B) ATP & WTA Main Tour: Parsimonious Orthogonal Fatigue / Layoff (>30d/>60d) / Decayed Retirement (14d/30d) Ablation
    """
    print("\n" + "=" * 110)
    print("PART 3: MAIN TOUR - WTA ITF KALMAN GATED BLEND & PARSIMONIOUS FATIGUE/LAYOFF/RETIREMENT ABLATION")
    print("=" * 110, flush=True)

    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf["date"] = pd.to_datetime(wf["date"])
    wf = wf[wf["date"] >= pd.Timestamp("2020-01-01")].copy()

    # Load full fatigue/retirement history for ATP + WTA
    fat_parts = []
    for tour in ("atp", "wta"):
        h = exp_a.load_full_history_with_retirements(tour, min_year=2015)
        f30 = exp_a.compute_strict_causal_fatigue_features(h, tau_ret=30.0)
        f14 = exp_a.compute_strict_causal_fatigue_features(h, tau_ret=14.0)
        f30["ret_decay_14d_w"] = f14["ret_decay_w"]
        f30["ret_decay_14d_l"] = f14["ret_decay_l"]
        f30["layoff_60d_w"] = (np.expm1(f30["log_days_since_last_w"]) >= 60.0).astype(np.float64)
        f30["layoff_60d_l"] = (np.expm1(f30["log_days_since_last_l"]) >= 60.0).astype(np.float64)
        fm = f30[f30["src_tier"] == "main"].drop_duplicates(subset=["date", "winner_uid", "loser_uid"], keep="first")
        fat_parts.append(fm)
    fat_main = pd.concat(fat_parts, ignore_index=True)

    m = wf.merge(fat_main, on=["date", "tour", "winner_uid", "loser_uid"], how="inner")
    y = m["y"].values.astype(np.float64)
    sign_y = np.where(y == 1.0, 1.0, -1.0)
    orth_raw = ["matches_7d", "sets_7d", "played_yesterday_3set", "layoff_30d", "layoff_60d", "prev_match_retired", "ret_decay", "ret_decay_14d"]
    for c in orth_raw:
        m[f"{c}_diff"] = sign_y * (m[f"{c}_w"].values - m[f"{c}_l"].values)

    # Attach WTA 197k ITF Kalman onto WTA rows
    wk = wta_main_kal.copy()
    wk["date"] = pd.to_datetime(wk["dt"])
    wk["tour"] = "wta"
    wk["winner_uid"] = "wta:" + wk["w_id"].astype(str)
    wk["loser_uid"] = "wta:" + wk["l_id"].astype(str)
    wk = wk.drop_duplicates(subset=["date", "winner_uid", "loser_uid"], keep="first")
    m = m.merge(wk[["date", "tour", "winner_uid", "loser_uid", "p_kal", "kal_vsum", "kal_nmin"]], on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    m["p_kal_a"] = np.where(y == 1.0, m["p_kal"].values, 1.0 - m["p_kal"].values)

    # Attach Betfair Close & Open to holdout rows
    names = pd.read_parquet(SCRATCH_DIR / "elo_raw_ratings_full.parquet", columns=["winner_uid", "winner_name", "loser_uid", "loser_name"])
    u2n = dict(zip(names["winner_uid"], names["winner_name"]))
    u2n.update(dict(zip(names["loser_uid"], names["loser_name"])))
    m["w_norm"] = m["winner_uid"].map(lambda u: _norm(u2n.get(u, "")))
    m["l_norm"] = m["loser_uid"].map(lambda u: _norm(u2n.get(u, "")))
    m["w_last"] = m["w_norm"].map(_last_name)
    m["l_last"] = m["l_norm"].map(_last_name)

    tune = (m["date"] < SPLIT_DATE).values
    hold = (m["date"] >= SPLIT_DATE).values

    # Fit orthogonal residual heads strictly on TUNE (< 2025-07-01) on top of frozen L_r1
    L_r1 = _logit(m["p_l2_lean"].values)
    out: dict[str, Any] = {}

    def fit_resid_head(feat_cols: list[str], mask_tr: np.ndarray, lam_grid=(200.0, 800.0, 2500.0)) -> tuple[np.ndarray, dict[str, float]]:
        cv_tr = mask_tr & (m["date"] < CV_VAL_START).values
        cv_va = mask_tr & (m["date"] >= CV_VAL_START).values
        best_l, best_v = 800.0, 99.0
        for lam in lam_grid:
            w, sd = exp_a.fit_antisym_l2_head(
                L_r1[cv_tr, None], m.loc[cv_tr, feat_cols].fillna(0.0).values, y[cv_tr],
                lam=lam, free_base_cols=1, w0_base=np.array([1.0]),
            )
            pv = exp_a.predict_antisym_l2_head(L_r1[cv_va, None], m.loc[cv_va, feat_cols].fillna(0.0).values, w, sd)
            vll = float(np.mean(_ll_vec(y[cv_va], pv)))
            if vll < best_v:
                best_v, best_l = vll, lam
        w, sd = exp_a.fit_antisym_l2_head(
            L_r1[mask_tr, None], m.loc[mask_tr, feat_cols].fillna(0.0).values, y[mask_tr],
            lam=best_l, free_base_cols=1, w0_base=np.array([1.0]),
        )
        p_all = exp_a.predict_antisym_l2_head(L_r1[:, None], m[feat_cols].fillna(0.0).values, w, sd)
        coefs = {c: float(val) for c, val in zip(feat_cols, w[1:])}
        return p_all, coefs

    groups = {
        "M_AcuteLoad": ["matches_7d_diff", "sets_7d_diff", "played_yesterday_3set_diff"],
        "M_Layoff30_60": ["layoff_30d_diff", "layoff_60d_diff"],
        "M_RetDecay": ["prev_match_retired_diff", "ret_decay_diff", "ret_decay_14d_diff"],
        "M_OrthogAll": ["played_yesterday_3set_diff", "layoff_30d_diff", "layoff_60d_diff", "ret_decay_diff", "ret_decay_14d_diff"],
    }
    out["main_orthog_coefs"] = {}
    for gname, gcols in groups.items():
        m[gname], coefs = fit_resid_head(gcols, tune)
        out["main_orthog_coefs"][gname] = coefs
        print(f"  [Main Tour Tune {gname}]: " + ", ".join(f"{k}={v:+.4f}" for k, v in coefs.items()))

    # WTA Main Tour: Flat vs Thin-History/High-Uncertainty Gated ITF Kalman blend (fit strictly on WTA Tune!)
    wta_tr = tune & (m["tour"] == "wta").values & m["p_kal_a"].notna().values
    L_k_wta = _logit(np.where(m["p_kal_a"].notna().values, m["p_kal_a"].fillna(0.5).values, 0.5))
    def obj_flat(a: float) -> float:
        p = _sigmoid((1.0 - a) * L_r1[wta_tr] + a * L_k_wta[wta_tr])
        return float(np.mean(_ll_vec(y[wta_tr], p)))
    a_flat = float(minimize_scalar(obj_flat, bounds=(0.0, 0.4), method="bounded").x)

    # Gated blend: a_i = clip(a0 + a1 * thin_indicator), where thin = (kal_nmin < 60) or (kal_vsum > 0.20)
    thin = ((m["kal_nmin"].fillna(100.0).values < 60.0) | (m["kal_vsum"].fillna(0.1).values > 0.18)).astype(np.float64)
    def obj_gate(ab: np.ndarray) -> float:
        a_v = np.clip(ab[0] + ab[1] * thin[wta_tr], 0.0, 0.5)
        p = _sigmoid((1.0 - a_v) * L_r1[wta_tr] + a_v * L_k_wta[wta_tr])
        return float(np.mean(_ll_vec(y[wta_tr], p))) + 0.001 * (ab[0] ** 2 + ab[1] ** 2)
    res_g = minimize(obj_gate, np.array([a_flat, 0.05]), bounds=[(0.0, 0.3), (-0.1, 0.4)], method="L-BFGS-B")
    a0_g, a1_g = float(res_g.x[0]), float(res_g.x[1])
    print(f"  [WTA Main Tune Kalman Blend]: flat alpha={a_flat:.4f} | gated a0={a0_g:.4f}, a1_thin={a1_g:+.4f}")
    out["wta_kalman_blend_params"] = {"a_flat": a_flat, "a0_gate": a0_g, "a1_thin": a1_g}

    m["p_wta_kal_flat"] = _sigmoid((1.0 - a_flat) * L_r1 + a_flat * L_k_wta)
    a_v_all = np.clip(a0_g + a1_g * thin, 0.0, 0.5)
    m["p_wta_kal_gated"] = _sigmoid((1.0 - a_v_all) * L_r1 + a_v_all * L_k_wta)

    # Evaluate Untouched Holdout (>= 2025-07-01) vs Pinnacle Close
    ho = m[hold].copy().reset_index(drop=True)
    ho_ps = ho[ho["p_mkt_ps"].notna()].copy()
    print(f"\n--- MAIN TOUR HOLDOUT vs PINNACLE CLOSE (ALL n={len(ho_ps):,}) ---")
    out["main_pinnacle_all"] = [
        summarize_arm("M0_R1_Lean", ho_ps["y"].values, ho_ps["p_l2_lean"].values, ho_ps["p_l2_lean"].values, ho_ps["p_mkt_ps"].values, ho_ps["odds_ps_a"].values, ho_ps["odds_ps_b"].values, comm=0.0),
    ] + [
        summarize_arm(g, ho_ps["y"].values, ho_ps[g].values, ho_ps["p_l2_lean"].values, ho_ps["p_mkt_ps"].values, ho_ps["odds_ps_a"].values, ho_ps["odds_ps_b"].values, comm=0.0)
        for g in groups
    ]

    ho_ps_w = ho_ps[(ho_ps["tour"] == "wta") & ho_ps["p_kal_a"].notna()]
    print(f"\n--- WTA MAIN HOLDOUT vs PINNACLE CLOSE (n={len(ho_ps_w):,}) ---")
    out["wta_main_pinnacle"] = [
        summarize_arm("M0_R1_Lean", ho_ps_w["y"].values, ho_ps_w["p_l2_lean"].values, ho_ps_w["p_l2_lean"].values, ho_ps_w["p_mkt_ps"].values, ho_ps_w["odds_ps_a"].values, ho_ps_w["odds_ps_b"].values, comm=0.0),
        summarize_arm("M1_R1+WTA_ITF_Kal_Flat", ho_ps_w["y"].values, ho_ps_w["p_wta_kal_flat"].values, ho_ps_w["p_l2_lean"].values, ho_ps_w["p_mkt_ps"].values, ho_ps_w["odds_ps_a"].values, ho_ps_w["odds_ps_b"].values, comm=0.0),
        summarize_arm("M2_R1+WTA_ITF_Kal_Gated", ho_ps_w["y"].values, ho_ps_w["p_wta_kal_gated"].values, ho_ps_w["p_l2_lean"].values, ho_ps_w["p_mkt_ps"].values, ho_ps_w["odds_ps_a"].values, ho_ps_w["odds_ps_b"].values, comm=0.0),
    ]

    # Join Main Holdout to Betfair Close AND Open
    jm = ho.merge(bf, on=["w_last", "l_last"], suffixes=("", "_bf"))
    jm = jm[(jm["w_norm"].str[:1] == jm["w_norm_bf"].str[:1]) & (jm["l_norm"].str[:1] == jm["l_norm_bf"].str[:1])]
    jm["gap"] = (jm["bf_date"] - jm["date"]).dt.days
    jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= 14)].copy()
    jm["abs_gap"] = jm["gap"].abs()
    jm = jm.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(["date", "tour", "winner_uid", "loser_uid"])
    jm = jm[jm["cl_p_w"].notna() & (jm["cl_p_w"] > 0.01) & (jm["cl_p_w"] < 0.99)].copy().reset_index(drop=True)
    yb = jm["y"].values.astype(np.float64)
    jm["cl_pa"] = np.where(yb == 1.0, jm["cl_p_w"].values, 1.0 - jm["cl_p_w"].values)
    jm["cl_oa"] = np.where(yb == 1.0, jm["cl_o_w"].values, jm["cl_o_l"].values)
    jm["cl_ob"] = np.where(yb == 1.0, jm["cl_o_l"].values, jm["cl_o_w"].values)
    jm["op_ok"] = jm["op_p_w"].notna().values
    jm["op_pa"] = np.where(yb == 1.0, jm["op_p_w"].fillna(0.5).values, 1.0 - jm["op_p_w"].fillna(0.5).values)
    jm["op_oa"] = np.where(yb == 1.0, jm["op_o_w"].values, jm["op_o_l"].values)
    jm["op_ob"] = np.where(yb == 1.0, jm["op_o_l"].values, jm["op_o_w"].values)

    print(f"\n--- MAIN TOUR HOLDOUT vs BETFAIR CLOSE (ALL n={len(jm):,}) ---")
    out["main_bf_close_all"] = [
        summarize_arm("M0_R1_Lean", jm["y"].values, jm["p_l2_lean"].values, jm["p_l2_lean"].values, jm["cl_pa"].values, jm["cl_oa"].values, jm["cl_ob"].values),
    ] + [
        summarize_arm(g, jm["y"].values, jm[g].values, jm["p_l2_lean"].values, jm["cl_pa"].values, jm["cl_oa"].values, jm["cl_ob"].values)
        for g in groups
    ]

    jm_op = jm[jm["op_ok"]]
    print(f"\n--- MAIN TOUR HOLDOUT vs BETFAIR BALANCED OPEN (ALL n={len(jm_op):,}) ---")
    out["main_bf_open_all"] = [
        summarize_arm("M0_R1_Lean", jm_op["y"].values, jm_op["p_l2_lean"].values, jm_op["p_l2_lean"].values, jm_op["op_pa"].values, jm_op["op_oa"].values, jm_op["op_ob"].values),
    ] + [
        summarize_arm(g, jm_op["y"].values, jm_op[g].values, jm_op["p_l2_lean"].values, jm_op["op_pa"].values, jm_op["op_oa"].values, jm_op["op_ob"].values)
        for g in groups
    ]

    jm_w = jm[(jm["tour"] == "wta") & jm["p_kal_a"].notna()]
    print(f"\n--- WTA MAIN HOLDOUT vs BETFAIR CLOSE (n={len(jm_w):,}) ---")
    out["wta_main_bf_close"] = [
        summarize_arm("M0_R1_Lean", jm_w["y"].values, jm_w["p_l2_lean"].values, jm_w["p_l2_lean"].values, jm_w["cl_pa"].values, jm_w["cl_oa"].values, jm_w["cl_ob"].values),
        summarize_arm("M1_R1+WTA_ITF_Kal_Flat", jm_w["y"].values, jm_w["p_wta_kal_flat"].values, jm_w["p_l2_lean"].values, jm_w["cl_pa"].values, jm_w["cl_oa"].values, jm_w["cl_ob"].values),
        summarize_arm("M2_R1+WTA_ITF_Kal_Gated", jm_w["y"].values, jm_w["p_wta_kal_gated"].values, jm_w["p_l2_lean"].values, jm_w["cl_pa"].values, jm_w["cl_oa"].values, jm_w["cl_ob"].values),
    ]
    jm_w_op = jm_w[jm_w["op_ok"]]
    print(f"\n--- WTA MAIN HOLDOUT vs BETFAIR BALANCED OPEN (n={len(jm_w_op):,}) ---")
    out["wta_main_bf_open"] = [
        summarize_arm("M0_R1_Lean", jm_w_op["y"].values, jm_w_op["p_l2_lean"].values, jm_w_op["p_l2_lean"].values, jm_w_op["op_pa"].values, jm_w_op["op_oa"].values, jm_w_op["op_ob"].values),
        summarize_arm("M1_R1+WTA_ITF_Kal_Flat", jm_w_op["y"].values, jm_w_op["p_wta_kal_flat"].values, jm_w_op["p_l2_lean"].values, jm_w_op["op_pa"].values, jm_w_op["op_oa"].values, jm_w_op["op_ob"].values),
        summarize_arm("M2_R1+WTA_ITF_Kal_Gated", jm_w_op["y"].values, jm_w_op["p_wta_kal_gated"].values, jm_w_op["p_l2_lean"].values, jm_w_op["op_pa"].values, jm_w_op["op_oa"].values, jm_w_op["op_ob"].values),
    ]

    return out


def main() -> None:
    t0 = time.time()
    part1_only = "--part1-only" in sys.argv
    bf = chall_v4.load_betfair_tennis()
    print(f"Loaded Betfair Tennis (2023-2026): n={len(bf):,}", flush=True)

    res_p1, wta_main_kal = run_part1_wta_lower_tier(bf)
    out_json = SCRATCH_DIR / "exp_ao27_wta_itf_and_fatigue_summary.json"
    if part1_only and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        prev["part1_wta_lower_tier"] = res_p1
        prev["elapsed_sec_p1_rerun"] = round(time.time() - t0, 1)
        out_json.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        print(f"\nUpdated Part 1 in {out_json} (elapsed {time.time() - t0:.1f}s)", flush=True)
        return

    res_p2 = run_part2_atp_chall_and_slam_quali(bf)
    res_p3 = run_part3_main_tour_ablations(bf, wta_main_kal)

    summary = {
        "split_date": str(SPLIT_DATE.date()),
        "part1_wta_lower_tier": res_p1,
        "part2_atp_chall_and_slam_quali": res_p2,
        "part3_main_tour": res_p3,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_json} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
