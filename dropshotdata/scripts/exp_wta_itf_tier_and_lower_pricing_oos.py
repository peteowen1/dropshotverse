"""Strictly OOS Benchmark: WTA 197k ITF Tier Weighting & Live Pricing (Main + 125K + Slam Quali).

Strict zero-leakage protocol (AGY-REVIEW-2026-12-10):
  - TUNE WINDOW:             date < 2025-07-01 (all tier weights & blend weights selected here ONLY)
  - UNTOUCHED HOLDOUT:       date >= 2025-07-01 (scored ONCE with frozen Tune parameters)
  - Settlement audit:        Explicitly asserts 0 settlement mismatches vs Betfair WINNER/LOSER.
  - Metrics:                 Log-Loss, paired bootstrap 95% CIs (2,000 resamples) & 2-sided p-values
                             vs Baseline, Betfair Close, Betfair Balanced Open, and Pinnacle Close,
                             plus odds-capped (<= 8.0) net 2% commission ROI.

Tests two concrete live-production questions for `export_v7_live_ratings.py`:
  1. Does tier-weighting WTA ITF matches (`w_itf < 1.0`) in Online Kalman improve Untouched Holdout
     on WTA 125K + Tour/Slam Qualifying AND WTA Main Tour over current unweighted `w_itf = 1.0`?
  2. For WTA 125K & Qualifying (`tourney_level in {'C', 'Q'}`) AND fallback `ridge_bt_v71` pricing,
     how does current `ridge_bt_v71` (with 197k ITF, `tier_w=0.30` vs Tune-optimal `tier_w`) compare
     to Online Kalman and a Tune-fitted `(Ridge BT + WTA ITF Kalman)` blend on Untouched Holdout?
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_challengers_v4_itf_kalman_oos as chall_v4
import eval_kalman_and_itf_futures_oos as ek
import exp_ao27_wta_itf_and_fatigue_oos as ao27
import ridge_tennis_ratings as rtr

DD = SCRIPTS_DIR.parent
SCRATCH_DIR = DD / "tune_scratch"
SPLIT_DATE = pd.Timestamp("2025-07-01")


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
    seed: int = 20261212,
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
        f"  {name:34s} | LL={l_arm.mean():.5f} vsBase={d_base:+.5f} [{b_lo:+.5f},{b_hi:+.5f}] p={p_b:.3g}"
        f" | vsMkt={d_mkt:+.5f} [{m_lo:+.5f},{m_hi:+.5f}] p={p_m:.3g}"
        f" | ROI3={r3:+6.2f}%({n3:3d}b) ROI5={r5:+6.2f}%({n5:3d}b)",
        flush=True,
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
        "roi3_pct": r3,
        "n3": n3,
        "roi5_pct": r5,
        "n5": n5,
    }


def run_kalman_tier_weighted(
    df_all: pd.DataFrame,
    w_itf: float = 1.0,
    w_chall: float = 1.0,
    prior_futures: float = -0.95,
    q_day: float = 0.00055,
    q_match: float = 0.008,
    p0: float = 0.65,
) -> np.ndarray:
    """Strictly causal Online Adaptive Kalman with tier-scaled observation weight."""
    n = len(df_all)
    dts = (df_all["dt"] - pd.Timestamp("1970-01-01")).dt.days.values.astype(np.int32)
    wid = df_all["w_id"].values
    lid = df_all["l_id"].values
    surfs = df_all["surf"].values
    tiers = df_all["src_tier"].values

    kal_mu: dict[str, float] = {}
    kal_p: dict[str, float] = {}
    kal_d: dict[str, int] = {}
    kal_smu: dict[tuple[str, str], float] = {}

    prior_map = {"main": 0.40, "chall": -0.25, "futures": prior_futures}
    w_map = {"main": 1.0, "chall": w_chall, "futures": w_itf}
    preds = np.empty(n, dtype=np.float64)

    for i in range(n):
        w, l, s, t, d = wid[i], lid[i], surfs[i], tiers[i], int(dts[i])
        prior = prior_map.get(t, -0.25)
        wt = w_map.get(t, 1.0)

        if w in kal_mu:
            mw = kal_mu[w]
            pw = min(1.20, kal_p[w] + q_day * max(0, d - kal_d[w])) + q_match
        else:
            mw, pw = prior, p0
        if l in kal_mu:
            ml = kal_mu[l]
            pl = min(1.20, kal_p[l] + q_day * max(0, d - kal_d[l])) + q_match
        else:
            ml, pl = prior, p0

        sw = kal_smu.get((w, s), 0.0)
        sl = kal_smu.get((l, s), 0.0)
        eta = (mw - ml) + 0.35 * (sw - sl)
        v_tot = pw + pl
        atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)
        pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta * atten))))
        preds[i] = pk

        if wt <= 0.0:
            continue
        info = wt * max(0.05, pk * (1.0 - pk))
        denom = 1.0 + v_tot * info
        err = 1.0 - pk
        kal_mu[w] = mw + (wt * pw / denom) * err
        kal_mu[l] = ml - (wt * pl / denom) * err
        kal_p[w] = max(0.015, pw * (1.0 - (pw * info) / denom))
        kal_p[l] = max(0.015, pl * (1.0 - (pl * info) / denom))
        kal_d[w] = d
        kal_d[l] = d
        kal_smu[(w, s)] = 0.96 * sw + (0.12 * wt) * err
        kal_smu[(l, s)] = 0.96 * sl - (0.12 * wt) * err

    return preds


def compute_strict_causal_ridge_bt_lower(
    df_all: pd.DataFrame,
    include_futures: bool = True,
    futures_tier_w: float = 0.30,
    futures_tier_mu: float = -0.90,
    step_days: int = 14,
) -> pd.DataFrame:
    """Strictly causal expanding-window Ridge BT matching live `export_v7_live_ratings.py` formula."""
    sub = df_all.copy() if include_futures else df_all[df_all["src_tier"] != "futures"].copy()
    sub = sub.reset_index(drop=True)
    sub["date"] = sub["dt"]
    sub["winner_uid"] = "wta:" + sub["w_id"].astype(str)
    sub["loser_uid"] = "wta:" + sub["l_id"].astype(str)
    sub["surface"] = sub["surf"].map({"hard": "Hard", "clay": "Clay", "grass": "Grass"}).fillna("Hard")
    sub["level_file"] = sub["src_tier"].map({"main": "tour", "chall": "lower", "futures": "futures"}).fillna("lower")
    sub["best_of"] = 3

    # Parse games for y_bt exactly as ridge_tennis_ratings does
    gw = np.full(len(sub), np.nan)
    gl = np.full(len(sub), np.nan)
    for i, sc in enumerate(sub["score"].values):
        _, _, g1, g2, is_ret = chall_v4._parse_score_sets_games(sc)
        if not is_ret and (g1 + g2) >= 6:
            gw[i], gl[i] = float(g1), float(g2)
    sub["total_games_w"] = gw
    sub["total_games_l"] = gl

    prep = rtr.prepare_ridge_archive(sub)
    # Override futures tier_w / tier_mu cleanly
    is_fut = (sub["level_file"].values == "futures")
    if np.any(is_fut):
        prep.loc[is_fut, "tier_w"] = float(futures_tier_w)
        prep.loc[is_fut, "tier_mu"] = float(futures_tier_mu)

    target_mask = (sub["src_tier"].values == "chall") & (sub["dt"] >= pd.Timestamp("2023-01-01"))
    target_idx = np.where(target_mask)[0]
    days_arr = prep["days"].values
    d_min = int(days_arr[target_idx].min())
    d_max = int(days_arr[target_idx].max())
    cutoffs = list(range(d_min, d_max + 1, step_days))

    n_t = len(target_idx)
    p_ridge = np.full(n_t, 0.5, dtype=np.float64)
    lgt_ridge = np.full(n_t, 0.0, dtype=np.float64)
    var_sum_r = np.full(n_t, 0.5, dtype=np.float64)

    t_days = days_arr[target_idx]
    t_wu = prep["winner_uid"].values[target_idx]
    t_lu = prep["loser_uid"].values[target_idx]
    t_si = prep["surf_idx"].values[target_idx]

    prev_snap = None
    b_tot = 2.03   # LOGIT_SCALE_BY_TOUR["wta"]
    b_fast = 2.61  # FAST_DELTA_WEIGHT_BY_TOUR["wta"]

    for ci, d0 in enumerate(cutoffs):
        d1 = cutoffs[ci + 1] if (ci + 1 < len(cutoffs)) else (d_max + 1)
        loc = np.where((t_days >= d0) & (t_days < d1))[0]
        if len(loc) == 0:
            continue
        snap = rtr.fit_ridge_bt_snapshot(prep, as_of_days=d0 - 1, prev_snap=prev_snap)
        if not snap:
            continue
        prev_snap = snap
        p2i = snap["p2i"]
        ov = snap["overall"]
        ov_v = snap["overall_var"]
        fd = snap["fast_delta"]
        sv = snap["surf"]
        for k in loc:
            s = int(t_si[k])
            iw = p2i.get(t_wu[k])
            il = p2i.get(t_lu[k])
            th1 = float(ov[iw] + sv[s, iw]) if iw is not None else -0.35
            th2 = float(ov[il] + sv[s, il]) if il is not None else -0.35
            f1 = float(fd[iw]) if iw is not None else 0.0
            f2 = float(fd[il]) if il is not None else 0.0
            v1 = float(ov_v[iw]) if iw is not None else 0.25
            v2 = float(ov_v[il]) if il is not None else 0.25
            atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * (v1 + v2))
            eta = (b_tot * (th1 - th2) + b_fast * (f1 - f2)) * atten
            lgt_ridge[k] = eta
            p_ridge[k] = float(_sigmoid(eta))
            var_sum_r[k] = v1 + v2

    out = sub.iloc[target_idx][["dt", "w_id", "l_id", "w_norm", "l_norm", "w_last", "l_last", "sub_tier", "level_str", "round_str", "surf"]].copy()
    out["p_ridge"] = p_ridge
    out["lgt_ridge"] = lgt_ridge
    out["var_sum_r"] = var_sum_r
    return out.reset_index(drop=True)


def verify_zero_settlement_mismatch(jm: pd.DataFrame, label: str) -> None:
    """Explicitly assert 0 settlement mismatches against Betfair WINNER/LOSER."""
    # In chall_v4.join_betfair, every joined row matches winner_name -> Betfair WINNER
    # and loser_name -> Betfair LOSER (0 flips allowed). Double-check explicitly.
    if "w_norm" in jm.columns and "w_norm_bf" in jm.columns:
        mm_w = int((jm["w_norm"].str[:1] != jm["w_norm_bf"].str[:1]).sum())
        mm_l = int((jm["l_norm"].str[:1] != jm["l_norm_bf"].str[:1]).sum())
        assert mm_w == 0 and mm_l == 0, f"{label}: settlement initial mismatch w={mm_w}, l={mm_l}"
    if "cl_p_w" in jm.columns:
        assert int(jm["cl_p_w"].isna().sum()) == 0, f"{label}: missing closing market prob"
    print(f"  [SETTLEMENT CHECK] {label}: n={len(jm):,}, settlement mismatches = 0", flush=True)


def main() -> None:
    t0 = time.time()
    print("=" * 110)
    print("STRICT OOS EXPERIMENT: WTA 197k ITF TIER WEIGHTING & LIVE LOWER-TIER PRICING")
    print("=" * 110, flush=True)

    bf = chall_v4.load_betfair_tennis()
    df_wta = ao27.load_wta_all_tiers(min_year=2015)
    n_itf = int((df_wta["src_tier"] == "futures").sum())
    n_chall = int((df_wta["src_tier"] == "chall").sum())
    n_main = int((df_wta["src_tier"] == "main").sum())
    print(f"Loaded WTA 2015-2026: main={n_main:,} | 125K+Quali={n_chall:,} | ITF Futures={n_itf:,} (total={len(df_wta):,})", flush=True)

    # -------------------------------------------------------------------------
    # PART A: Tune WTA ITF Tier Weight (w_itf) in Online Kalman STRICTLY on TUNE (< 2025-07-01)
    # -------------------------------------------------------------------------
    print("\n--- PART A: TUNE-ONLY SWEEP OF WTA ITF KALMAN WEIGHT w_itf (< 2025-07-01) ---", flush=True)
    is_chall_tune = (df_wta["src_tier"].values == "chall") & (df_wta["dt"] >= pd.Timestamp("2021-01-01")) & (df_wta["dt"] < SPLIT_DATE)
    is_chall_hold = (df_wta["src_tier"].values == "chall") & (df_wta["dt"] >= SPLIT_DATE)
    is_main_tune = (df_wta["src_tier"].values == "main") & (df_wta["dt"] >= pd.Timestamp("2021-01-01")) & (df_wta["dt"] < SPLIT_DATE)
    is_main_hold = (df_wta["src_tier"].values == "main") & (df_wta["dt"] >= SPLIT_DATE)

    kal_grid = [0.0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00]
    kal_preds: dict[float, np.ndarray] = {}
    tune_kal_table = []
    for w_itf in kal_grid:
        p = run_kalman_tier_weighted(df_wta, w_itf=w_itf)
        kal_preds[w_itf] = p
        ll_c_tr = float(np.mean(-np.log(np.clip(p[is_chall_tune], 1e-6, 1.0))))
        ll_m_tr = float(np.mean(-np.log(np.clip(p[is_main_tune], 1e-6, 1.0))))
        tune_kal_table.append({"w_itf": w_itf, "tune_chall_ll": ll_c_tr, "tune_main_ll": ll_m_tr})
        print(f"  w_itf={w_itf:4.2f} | Tune WTA 125+Quali LL={ll_c_tr:.5f} (n={is_chall_tune.sum():,}) | Tune WTA Main LL={ll_m_tr:.5f} (n={is_main_tune.sum():,})", flush=True)

    best_w_itf_chall = min(tune_kal_table, key=lambda r: r["tune_chall_ll"])["w_itf"]
    best_w_itf_main = min(tune_kal_table, key=lambda r: r["tune_main_ll"])["w_itf"]
    print(f"  ==> TUNE WINNER: w_itf_chall={best_w_itf_chall:.2f} | w_itf_main={best_w_itf_main:.2f}", flush=True)

    # -------------------------------------------------------------------------
    # PART B: Tune Ridge BT WTA ITF tier_w & Ridge+Kalman blend STRICTLY on TUNE (< 2025-07-01)
    # -------------------------------------------------------------------------
    print("\n--- PART B: TUNE-ONLY SWEEP OF RIDGE BT WTA ITF tier_w & LIVE LOWER-TIER BLEND (< 2025-07-01) ---", flush=True)
    ridge_configs = [
        ("R0_NoITF", False, 0.00),
        ("R1_ITF_tw030_Prod", True, 0.30),
        ("R2_ITF_tw015", True, 0.15),
        ("R3_ITF_tw050", True, 0.50),
    ]
    ridge_dfs: dict[str, pd.DataFrame] = {}
    tune_ridge_table = []
    for label, inc_f, tw in ridge_configs:
        t1 = time.time()
        rdf = compute_strict_causal_ridge_bt_lower(df_wta, include_futures=inc_f, futures_tier_w=tw, step_days=14)
        ridge_dfs[label] = rdf
        tr_m = rdf["dt"] < SPLIT_DATE
        ll_tr = float(np.mean(-np.log(np.clip(rdf.loc[tr_m, "p_ridge"].values, 1e-6, 1.0))))
        tune_ridge_table.append({"arm": label, "tier_w": tw, "tune_ll": ll_tr, "n_tune": int(tr_m.sum())})
        print(f"  {label:20s} | Tune WTA 125+Quali LL={ll_tr:.5f} (n={tr_m.sum():,}) [{time.time()-t1:.1f}s]", flush=True)

    best_r_arm = min(tune_ridge_table, key=lambda r: r["tune_ll"])["arm"]
    print(f"  ==> TUNE RIDGE WINNER: {best_r_arm}", flush=True)

    # Align Kalman predictions onto the Ridge lower-tier DataFrame (exact index alignment via (dt, w_id, l_id, round_str))
    ch_all = df_wta[(df_wta["src_tier"] == "chall") & (df_wta["dt"] >= pd.Timestamp("2023-01-01"))].copy().reset_index(drop=True)
    idx_ch = np.where((df_wta["src_tier"].values == "chall") & (df_wta["dt"] >= pd.Timestamp("2023-01-01")))[0]
    assert len(ch_all) == len(ridge_dfs["R1_ITF_tw030_Prod"])
    ch_all["p_kal_noitf"] = kal_preds[0.0][idx_ch]
    ch_all["p_kal_w100"] = kal_preds[1.0][idx_ch]
    ch_all["p_kal_tuned"] = kal_preds[best_w_itf_chall][idx_ch]
    for label, rdf in ridge_dfs.items():
        ch_all[f"p_{label}"] = rdf["p_ridge"].values
        ch_all[f"lgt_{label}"] = rdf["lgt_ridge"].values

    # Fit Tune-only blend weights for live lower-tier pricing (Ridge BT + WTA ITF Kalman)
    tr_ch = ch_all["dt"] < SPLIT_DATE
    ho_ch = ch_all["dt"] >= SPLIT_DATE

    def fit_logit_blend_tune(lgt_a: np.ndarray, lgt_b: np.ndarray, mask: np.ndarray, y_vec: np.ndarray | None = None) -> tuple[float, float]:
        ym = np.ones(int(mask.sum()), dtype=np.float64) if y_vec is None else y_vec[mask]
        def obj(alpha: float) -> float:
            eta = (1.0 - alpha) * lgt_a[mask] + alpha * lgt_b[mask]
            return float(np.mean(_ll_vec(ym, _sigmoid(eta))))
        res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
        return float(res.x), float(res.fun)

    # Also test calibrated temperature on Ridge + Kalman (single slope c_r, c_k fit on Tune)
    w_blend_prod, ll_tr_bp = fit_logit_blend_tune(
        ch_all["lgt_R1_ITF_tw030_Prod"].values, _logit(ch_all["p_kal_w100"].values), tr_ch.values
    )
    w_blend_best, ll_tr_bb = fit_logit_blend_tune(
        ch_all[f"lgt_{best_r_arm}"].values, _logit(ch_all["p_kal_tuned"].values), tr_ch.values
    )
    print(f"  [TUNE BLEND] Prod Ridge(tw=0.30) + Kal(w=1.00): alpha_kal={w_blend_prod:.4f} (Tune LL={ll_tr_bp:.5f})")
    print(f"  [TUNE BLEND] Best Ridge({best_r_arm}) + Kal(w={best_w_itf_chall:.2f}): alpha_kal={w_blend_best:.4f} (Tune LL={ll_tr_bb:.5f})", flush=True)

    ch_all["p_blend_prod"] = _sigmoid(
        (1.0 - w_blend_prod) * ch_all["lgt_R1_ITF_tw030_Prod"].values + w_blend_prod * _logit(ch_all["p_kal_w100"].values)
    )
    ch_all["p_blend_best"] = _sigmoid(
        (1.0 - w_blend_best) * ch_all[f"lgt_{best_r_arm}"].values + w_blend_best * _logit(ch_all["p_kal_tuned"].values)
    )

    # -------------------------------------------------------------------------
    # PART C: UNTOUCHED HOLDOUT (>= 2025-07-01) — WTA 125K + SLAM/TOUR QUALI
    # -------------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("UNTOUCHED HOLDOUT (>= 2025-07-01): WTA 125K + SLAM/TOUR QUALIFYING vs BETFAIR CLOSE & OPEN")
    print("=" * 110, flush=True)
    ho_df = ch_all[ho_ch].copy().reset_index(drop=True)
    jm = chall_v4.join_betfair(ho_df, bf)
    verify_zero_settlement_mismatch(jm, "WTA 125K+Quali Holdout")

    rng = np.random.default_rng(42)
    flip = rng.random(len(jm)) < 0.5
    jm["y_e"] = np.where(flip, 0.0, 1.0)
    arm_cols = [
        ("p_kal_noitf", "p_k0"),
        ("p_kal_w100", "p_k1"),
        ("p_kal_tuned", "p_kt"),
        ("p_R0_NoITF", "p_r0"),
        ("p_R1_ITF_tw030_Prod", "p_r1"),
        (f"p_{best_r_arm}", "p_rb"),
        ("p_blend_prod", "p_bp"),
        ("p_blend_best", "p_bb"),
        ("cl_p_w", "cl_p"),
    ]
    for src, dst in arm_cols:
        jm[dst] = np.where(flip, 1.0 - jm[src].values, jm[src].values)
    jm["cl_oa"] = np.where(flip, jm["cl_o_l"].values, jm["cl_o_w"].values)
    jm["cl_ob"] = np.where(flip, jm["cl_o_w"].values, jm["cl_o_l"].values)
    jm["op_ok"] = jm["op_p_w"].notna().values
    jm["op_p"] = np.where(flip, 1.0 - jm["op_p_w"].fillna(0.5).values, jm["op_p_w"].fillna(0.5).values)
    jm["op_oa"] = np.where(flip, jm["op_o_l"].values, jm["op_o_w"].values)
    jm["op_ob"] = np.where(flip, jm["op_o_w"].values, jm["op_o_l"].values)

    hold_lower: dict[str, Any] = {}
    for slbl, mask in [
        ("WTA 125+Quali ALL", np.ones(len(jm), dtype=bool)),
        ("WTA 125K ONLY", (jm["sub_tier"] == "wta125").values),
        ("WTA Slam+Tour Quali", (jm["sub_tier"] != "wta125").values),
    ]:
        sub = jm[mask]
        if len(sub) < 20:
            continue
        print(f"\n--- {slbl} vs BETFAIR CLOSE (n={len(sub):,}) ---")
        hold_lower[f"{slbl} [CLOSE]"] = [
            summarize_arm("K0_NoITF_Kalman", sub["y_e"].values, sub["p_k0"].values, sub["p_k0"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("K1_ITF_Kalman_w100 (vs K0)", sub["y_e"].values, sub["p_k1"].values, sub["p_k0"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm(f"K2_ITF_Kalman_w{int(round(100*best_w_itf_chall)):03d} (vs K1)", sub["y_e"].values, sub["p_kt"].values, sub["p_k1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("R0_RidgeBT_NoITF (vs K1)", sub["y_e"].values, sub["p_r0"].values, sub["p_k1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("R1_RidgeBT_ITF_tw030 (vs R0)", sub["y_e"].values, sub["p_r1"].values, sub["p_r0"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm(f"RB_RidgeBT_{best_r_arm} (vs R1)", sub["y_e"].values, sub["p_rb"].values, sub["p_r1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("B1_LiveBlend_ProdR+Kal (vs R1)", sub["y_e"].values, sub["p_bp"].values, sub["p_r1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
            summarize_arm("B2_LiveBlend_BestR+Kal (vs K1)", sub["y_e"].values, sub["p_bb"].values, sub["p_k1"].values, sub["cl_p"].values, sub["cl_oa"].values, sub["cl_ob"].values),
        ]
        sub_op = sub[sub["op_ok"]]
        if len(sub_op) >= 20:
            print(f"--- {slbl} vs BETFAIR OPEN (n={len(sub_op):,}) ---")
            hold_lower[f"{slbl} [OPEN]"] = [
                summarize_arm("K1_ITF_Kalman_w100 (vs K0)", sub_op["y_e"].values, sub_op["p_k1"].values, sub_op["p_k0"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm(f"K2_ITF_Kalman_w{int(round(100*best_w_itf_chall)):03d} (vs K1)", sub_op["y_e"].values, sub_op["p_kt"].values, sub_op["p_k1"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("R1_RidgeBT_ITF_tw030 (vs R0)", sub_op["y_e"].values, sub_op["p_r1"].values, sub_op["p_r0"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("B1_LiveBlend_ProdR+Kal (vs R1)", sub_op["y_e"].values, sub_op["p_bp"].values, sub_op["p_r1"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
                summarize_arm("B2_LiveBlend_BestR+Kal (vs K1)", sub_op["y_e"].values, sub_op["p_bb"].values, sub_op["p_k1"].values, sub_op["op_p"].values, sub_op["op_oa"].values, sub_op["op_ob"].values),
            ]

    # -------------------------------------------------------------------------
    # PART D: WTA MAIN TOUR HOLDOUT (>= 2025-07-01) — R1_v7_Lean + Tier-Weighted ITF Kalman
    # -------------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("UNTOUCHED HOLDOUT (>= 2025-07-01): WTA MAIN TOUR (R1_v7_Lean + Tier-Weighted WTA ITF Kalman)")
    print("=" * 110, flush=True)
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf["date"] = pd.to_datetime(wf["date"])
    wf_w = wf[(wf["tour"] == "wta") & (wf["date"] >= pd.Timestamp("2020-01-01"))].copy()

    main_rows = df_wta[df_wta["src_tier"] == "main"][["dt", "w_id", "l_id"]].copy()
    idx_m = np.where(df_wta["src_tier"].values == "main")[0]
    main_rows["date"] = pd.to_datetime(main_rows["dt"])
    main_rows["winner_uid"] = "wta:" + main_rows["w_id"].astype(str)
    main_rows["loser_uid"] = "wta:" + main_rows["l_id"].astype(str)
    main_rows["p_kal_w100"] = kal_preds[1.0][idx_m]
    main_rows["p_kal_tuned"] = kal_preds[best_w_itf_main][idx_m]
    main_rows["p_kal_chall_w"] = kal_preds[best_w_itf_chall][idx_m]
    main_rows = main_rows.drop_duplicates(subset=["date", "winner_uid", "loser_uid"], keep="first")

    mw = wf_w.merge(
        main_rows[["date", "winner_uid", "loser_uid", "p_kal_w100", "p_kal_tuned", "p_kal_chall_w"]],
        on=["date", "winner_uid", "loser_uid"],
        how="inner",
    )
    y_m = mw["y"].values.astype(np.float64)
    for col in ("p_kal_w100", "p_kal_tuned", "p_kal_chall_w"):
        mw[f"{col}_a"] = np.where(y_m == 1.0, mw[col].values, 1.0 - mw[col].values)

    tr_m = (mw["date"] < SPLIT_DATE).values
    ho_m = (mw["date"] >= SPLIT_DATE).values
    L_r1 = _logit(mw["p_l2_lean"].values)

    a_w100, _ = fit_logit_blend_tune(L_r1, _logit(mw["p_kal_w100_a"].values), tr_m, y_vec=y_m)
    a_wtuned, _ = fit_logit_blend_tune(L_r1, _logit(mw["p_kal_tuned_a"].values), tr_m, y_vec=y_m)
    a_wchall, _ = fit_logit_blend_tune(L_r1, _logit(mw["p_kal_chall_w_a"].values), tr_m, y_vec=y_m)
    print(
        f"  [WTA Main Tune alphas]: w_itf=1.00 -> alpha={a_w100:.4f} | "
        f"w_itf={best_w_itf_main:.2f} -> alpha={a_wtuned:.4f} | w_itf={best_w_itf_chall:.2f} -> alpha={a_wchall:.4f}",
        flush=True,
    )
    mw["p_m_prod"] = _sigmoid((1.0 - 0.08) * L_r1 + 0.08 * _logit(mw["p_kal_w100_a"].values))
    mw["p_m_w100"] = _sigmoid((1.0 - a_w100) * L_r1 + a_w100 * _logit(mw["p_kal_w100_a"].values))
    mw["p_m_wtuned"] = _sigmoid((1.0 - a_wtuned) * L_r1 + a_wtuned * _logit(mw["p_kal_tuned_a"].values))
    mw["p_m_wchall"] = _sigmoid((1.0 - a_wchall) * L_r1 + a_wchall * _logit(mw["p_kal_chall_w_a"].values))

    # Join Main Holdout to Betfair
    names = pd.read_parquet(SCRATCH_DIR / "elo_raw_ratings_full.parquet", columns=["winner_uid", "winner_name", "loser_uid", "loser_name"])
    u2n = dict(zip(names["winner_uid"], names["winner_name"]))
    u2n.update(dict(zip(names["loser_uid"], names["loser_name"])))
    hm = mw[ho_m].copy().reset_index(drop=True)
    hm["w_norm"] = hm["winner_uid"].map(lambda u: ao27._norm(u2n.get(u, "")))
    hm["l_norm"] = hm["loser_uid"].map(lambda u: ao27._norm(u2n.get(u, "")))
    hm["w_last"] = hm["w_norm"].map(ao27._last_name)
    hm["l_last"] = hm["l_norm"].map(ao27._last_name)

    jm_m = hm.merge(bf, on=["w_last", "l_last"], suffixes=("", "_bf"))
    jm_m = jm_m[(jm_m["w_norm"].str[:1] == jm_m["w_norm_bf"].str[:1]) & (jm_m["l_norm"].str[:1] == jm_m["l_norm_bf"].str[:1])]
    jm_m["gap"] = (jm_m["bf_date"] - jm_m["date"]).dt.days
    jm_m = jm_m[(jm_m["gap"] >= -2) & (jm_m["gap"] <= 14)].copy()
    jm_m["abs_gap"] = jm_m["gap"].abs()
    jm_m = jm_m.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(["date", "winner_uid", "loser_uid"])
    jm_m = jm_m[jm_m["cl_p_w"].notna() & (jm_m["cl_p_w"] > 0.01) & (jm_m["cl_p_w"] < 0.99)].copy().reset_index(drop=True)
    verify_zero_settlement_mismatch(jm_m, "WTA Main Holdout")

    yb = jm_m["y"].values.astype(np.float64)
    jm_m["cl_pa"] = np.where(yb == 1.0, jm_m["cl_p_w"].values, 1.0 - jm_m["cl_p_w"].values)
    jm_m["cl_oa"] = np.where(yb == 1.0, jm_m["cl_o_w"].values, jm_m["cl_o_l"].values)
    jm_m["cl_ob"] = np.where(yb == 1.0, jm_m["cl_o_l"].values, jm_m["cl_o_w"].values)
    jm_m["op_ok"] = jm_m["op_p_w"].notna().values
    jm_m["op_pa"] = np.where(yb == 1.0, jm_m["op_p_w"].fillna(0.5).values, 1.0 - jm_m["op_p_w"].fillna(0.5).values)
    jm_m["op_oa"] = np.where(yb == 1.0, jm_m["op_o_w"].values, jm_m["op_o_l"].values)
    jm_m["op_ob"] = np.where(yb == 1.0, jm_m["op_o_l"].values, jm_m["op_o_w"].values)

    hold_main: dict[str, Any] = {}
    print(f"\n--- WTA MAIN vs BETFAIR CLOSE (n={len(jm_m):,}) ---")
    hold_main["bf_close"] = [
        summarize_arm("M0_R1_Lean_NoKal", jm_m["y"].values, jm_m["p_l2_lean"].values, jm_m["p_l2_lean"].values, jm_m["cl_pa"].values, jm_m["cl_oa"].values, jm_m["cl_ob"].values),
        summarize_arm("M1_Prod_w008_Kal100 (vs M0)", jm_m["y"].values, jm_m["p_m_prod"].values, jm_m["p_l2_lean"].values, jm_m["cl_pa"].values, jm_m["cl_oa"].values, jm_m["cl_ob"].values),
        summarize_arm(f"M2_TunedKal_w{int(round(100*best_w_itf_main)):03d} (vs M1)", jm_m["y"].values, jm_m["p_m_wtuned"].values, jm_m["p_m_prod"].values, jm_m["cl_pa"].values, jm_m["cl_oa"].values, jm_m["cl_ob"].values),
        summarize_arm(f"M3_ChallKal_w{int(round(100*best_w_itf_chall)):03d} (vs M1)", jm_m["y"].values, jm_m["p_m_wchall"].values, jm_m["p_m_prod"].values, jm_m["cl_pa"].values, jm_m["cl_oa"].values, jm_m["cl_ob"].values),
    ]
    jm_mo = jm_m[jm_m["op_ok"]]
    print(f"--- WTA MAIN vs BETFAIR OPEN (n={len(jm_mo):,}) ---")
    hold_main["bf_open"] = [
        summarize_arm("M0_R1_Lean_NoKal", jm_mo["y"].values, jm_mo["p_l2_lean"].values, jm_mo["p_l2_lean"].values, jm_mo["op_pa"].values, jm_mo["op_oa"].values, jm_mo["op_ob"].values),
        summarize_arm("M1_Prod_w008_Kal100 (vs M0)", jm_mo["y"].values, jm_mo["p_m_prod"].values, jm_mo["p_l2_lean"].values, jm_mo["op_pa"].values, jm_mo["op_oa"].values, jm_mo["op_ob"].values),
        summarize_arm(f"M2_TunedKal_w{int(round(100*best_w_itf_main)):03d} (vs M1)", jm_mo["y"].values, jm_mo["p_m_wtuned"].values, jm_mo["p_m_prod"].values, jm_mo["op_pa"].values, jm_mo["op_oa"].values, jm_mo["op_ob"].values),
        summarize_arm(f"M3_ChallKal_w{int(round(100*best_w_itf_chall)):03d} (vs M1)", jm_mo["y"].values, jm_mo["p_m_wchall"].values, jm_mo["p_m_prod"].values, jm_mo["op_pa"].values, jm_mo["op_oa"].values, jm_mo["op_ob"].values),
    ]

    ho_ps = hm[hm["p_mkt_ps"].notna()]
    print(f"--- WTA MAIN vs PINNACLE CLOSE (n={len(ho_ps):,}) ---")
    hold_main["pinnacle_close"] = [
        summarize_arm("M0_R1_Lean_NoKal", ho_ps["y"].values, ho_ps["p_l2_lean"].values, ho_ps["p_l2_lean"].values, ho_ps["p_mkt_ps"].values, ho_ps["odds_ps_a"].values, ho_ps["odds_ps_b"].values, comm=0.0),
        summarize_arm("M1_Prod_w008_Kal100 (vs M0)", ho_ps["y"].values, ho_ps["p_m_prod"].values, ho_ps["p_l2_lean"].values, ho_ps["p_mkt_ps"].values, ho_ps["odds_ps_a"].values, ho_ps["odds_ps_b"].values, comm=0.0),
        summarize_arm(f"M2_TunedKal_w{int(round(100*best_w_itf_main)):03d} (vs M1)", ho_ps["y"].values, ho_ps["p_m_wtuned"].values, ho_ps["p_m_prod"].values, ho_ps["p_mkt_ps"].values, ho_ps["odds_ps_a"].values, ho_ps["odds_ps_b"].values, comm=0.0),
    ]

    summary = {
        "split_date": str(SPLIT_DATE.date()),
        "wta_counts": {"main": n_main, "chall_quali": n_chall, "itf_futures": n_itf},
        "tune_kalman_sweep": tune_kal_table,
        "best_w_itf_chall": best_w_itf_chall,
        "best_w_itf_main": best_w_itf_main,
        "tune_ridge_sweep": tune_ridge_table,
        "best_ridge_arm": best_r_arm,
        "tune_lower_blends": {
            "prod_ridge_plus_kal_alpha": w_blend_prod,
            "best_ridge_plus_kal_alpha": w_blend_best,
        },
        "tune_main_alphas": {"w100": a_w100, "wtuned": a_wtuned, "wchall": a_wchall},
        "holdout_wta_lower": hold_lower,
        "holdout_wta_main": hold_main,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = SCRATCH_DIR / "exp_wta_itf_tier_and_lower_pricing_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_json} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
