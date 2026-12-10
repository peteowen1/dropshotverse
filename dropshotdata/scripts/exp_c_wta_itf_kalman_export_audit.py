"""Experiment C: WTA 197k ITF + Online Kalman Live Export Audit & Strict Holdout Verification.

Checks:
  1. Live local `v7_ratings.parquet` & R2 `https://data.inthegame.blog/tennis/v7_ratings.parquet`
     schema, coverage, Kalman presence, and `ridge_tennis_ratings.py` tier-weighting audit.
  2. Strict Tune (< 2025-07-01) vs UNTOUCHED HOLDOUT (>= 2025-07-01) verification of
     WTA 197k+ ITF + Online Adaptive Kalman on WTA Main, WTA 125/Quali, and WTA ITF vs
     Betfair Close & Betfair Balanced Open (with paired bootstrap 95% CI, p-val, net-2%-comm ROI <= 8.0).
  3. Tests whether blending WTA 197k ITF+Kalman onto `R1_L2_Offset_Lean` (fitted strictly on
     < 2025-07-01) helps WTA Main Tour on untouched holdout (>= 2025-07-01) vs Pinnacle & Betfair Close!
  4. Benchmarks a ready-to-wire `build_kalman_itf_snapshot()` table for `export_v7_live_ratings.py`
     (ATP + WTA, Main + Chall + ITF + TML 2026) — verifying coverage, anchors, and runtime.
"""
from __future__ import annotations

import io
import json
import math
import pathlib
import sys
import time
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_kalman_and_itf_futures_oos as ek

RAW_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw")
BLOG_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\blog")
SCRATCH_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\tune_scratch")
R2_V7_URL = "https://data.inthegame.blog/tennis/v7_ratings.parquet"
SPLIT_DATE = pd.Timestamp("2025-07-01")


def _clip(p: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)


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


def audit_live_v7_ratings() -> dict[str, Any]:
    print("=" * 100)
    print("PART 1: LIVE LOCAL & R2 `v7_ratings.parquet` EXPORT AUDIT")
    print("=" * 100)
    loc_p = BLOG_DIR / "v7_ratings.parquet"
    loc = pd.read_parquet(loc_p)
    kal_cols_loc = [c for c in loc.columns if "kal" in c.lower()]
    info: dict[str, Any] = {
        "local_exists": True,
        "local_shape": list(loc.shape),
        "local_as_of": str(loc["ratings_as_of"].iloc[0]),
        "local_updated_at": str(loc["updated_at"].iloc[0]),
        "local_model_version": str(loc["model_version"].iloc[0]),
        "local_tour_counts": loc["tour"].value_counts().to_dict(),
        "local_kalman_cols": kal_cols_loc,
    }
    print(f"  Local v7_ratings.parquet: shape={loc.shape}, as_of={info['local_as_of']}, ver={info['local_model_version']}")
    print(f"    tour_counts={info['local_tour_counts']}, kalman_cols={kal_cols_loc}")

    # Check R2 live copy
    try:
        req = urllib.request.Request(R2_V7_URL, headers={"User-Agent": "dropshotverse-audit/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            r2 = pd.read_parquet(io.BytesIO(resp.read()))
        kal_cols_r2 = [c for c in r2.columns if "kal" in c.lower()]
        info.update({
            "r2_reachable": True,
            "r2_shape": list(r2.shape),
            "r2_as_of": str(r2["ratings_as_of"].iloc[0]),
            "r2_updated_at": str(r2["updated_at"].iloc[0]),
            "r2_model_version": str(r2["model_version"].iloc[0]),
            "r2_tour_counts": r2["tour"].value_counts().to_dict(),
            "r2_kalman_cols": kal_cols_r2,
        })
        print(f"  R2 Live v7_ratings.parquet: shape={r2.shape}, as_of={info['r2_as_of']}, updated_at={info['r2_updated_at']}, kalman_cols={kal_cols_r2}")
    except Exception as exc:
        info["r2_reachable"] = False
        info["r2_error"] = str(exc)
        print(f"  R2 Live check failed: {exc}")

    # Code-level audit of `hierarchical_model.py` + `ridge_tennis_ratings.py` + `export_v7_live_ratings.py`:
    hm_txt = (SCRIPTS_DIR / "hierarchical_model.py").read_text(encoding="utf-8")
    rtr_txt = (SCRIPTS_DIR / "ridge_tennis_ratings.py").read_text(encoding="utf-8")
    exp_txt = (SCRIPTS_DIR / "export_v7_live_ratings.py").read_text(encoding="utf-8")
    findings = {
        "hm_loads_wta_qual_itf": "wta_matches_qual_itf" in hm_txt or "_matches_qual_itf_" in hm_txt,
        "hm_loads_atp_futures": "_matches_futures_" in hm_txt,
        "hm_sets_level_file_lower": '"lower"' in hm_txt,
        "rtr_checks_qual_chall_mismatch": 'lf == "qual_chall"' in rtr_txt,
        "export_computes_kalman": "kal_mu" in exp_txt or "run_elo_and_kalman" in exp_txt,
        "export_uses_kalman_in_pricer": "kal_mu" in exp_txt,
    }
    info["code_audit"] = findings
    print("  Code Pipeline Audit:")
    for k, v in findings.items():
        print(f"    {k:34s}: {v}")
    return info


def eval_wta_holdout_split(
    label: str,
    jm_noitf: pd.DataFrame,
    jm_itf: pd.DataFrame,
    holdout_only: bool = True,
) -> dict[str, Any]:
    """Paired comparison of No-ITF vs +197k ITF Kalman & Elo strictly on untouched holdout (>= 2025-07-01)."""
    if holdout_only:
        a = jm_noitf[jm_noitf["dt"] >= SPLIT_DATE].copy()
        b = jm_itf[jm_itf["dt"] >= SPLIT_DATE].copy()
    else:
        a = jm_noitf[jm_noitf["dt"] < SPLIT_DATE].copy()
        b = jm_itf[jm_itf["dt"] < SPLIT_DATE].copy()

    common = b.merge(
        a[["market_id", "p_elo", "p_kal", "seen_both"]].rename(
            columns={"p_elo": "p_elo_noitf", "p_kal": "p_kal_noitf", "seen_both": "seen_noitf"}
        ),
        on="market_id",
        how="inner",
    ).sort_values("market_id").reset_index(drop=True)

    if len(common) < 20:
        print(f"  {label}: too few common matches (n={len(common)})")
        return {"label": label, "sample_n": int(len(common))}

    rng = np.random.default_rng(42)
    flip = rng.random(len(common)) < 0.5
    y = np.where(flip, 0.0, 1.0)
    cl_p = np.where(flip, 1.0 - common["cl_p_w"].values, common["cl_p_w"].values)
    cl_oa = np.where(flip, common["cl_o_l"].values, common["cl_o_w"].values)
    cl_ob = np.where(flip, common["cl_o_w"].values, common["cl_o_l"].values)
    op_ok = common["op_p_w"].notna().values
    op_p = np.where(flip, 1.0 - common["op_p_w"].fillna(0.5).values, common["op_p_w"].fillna(0.5).values)
    op_oa = np.where(flip, common["op_o_l"].values, common["op_o_w"].values)
    op_ob = np.where(flip, common["op_o_w"].values, common["op_o_l"].values)

    p_k0 = np.where(flip, 1.0 - common["p_kal_noitf"].values, common["p_kal_noitf"].values)
    p_k1 = np.where(flip, 1.0 - common["p_kal"].values, common["p_kal"].values)
    p_e1 = np.where(flip, 1.0 - common["p_elo"].values, common["p_elo"].values)

    l_cl = _ll_vec(y, cl_p)
    l_k0 = _ll_vec(y, p_k0)
    l_k1 = _ll_vec(y, p_k1)
    l_e1 = _ll_vec(y, p_e1)

    d_itf, ci_i_lo, ci_i_hi, pv_i = paired_bootstrap_ci(l_k1 - l_k0)
    d_kal_elo, ci_ke_lo, ci_ke_hi, pv_ke = paired_bootstrap_ci(l_k1 - l_e1)
    d_mkt, ci_m_lo, ci_m_hi, pv_m = paired_bootstrap_ci(l_k1 - l_cl)

    n3_cl, r3_cl = eval_roi_cap8(y, p_k1, cl_p, cl_oa, cl_ob, edge=0.03, comm=0.02)
    n5_cl, r5_cl = eval_roi_cap8(y, p_k1, cl_p, cl_oa, cl_ob, edge=0.05, comm=0.02)

    if op_ok.sum() >= 20:
        l_op = _ll_vec(y[op_ok], op_p[op_ok])
        l_k1_op = _ll_vec(y[op_ok], p_k1[op_ok])
        d_op, ci_o_lo, ci_o_hi, pv_o = paired_bootstrap_ci(l_k1_op - l_op)
        n3_op, r3_op = eval_roi_cap8(y[op_ok], p_k1[op_ok], op_p[op_ok], op_oa[op_ok], op_ob[op_ok], edge=0.03, comm=0.02)
        n5_op, r5_op = eval_roi_cap8(y[op_ok], p_k1[op_ok], op_p[op_ok], op_oa[op_ok], op_ob[op_ok], edge=0.05, comm=0.02)
        op_ll_m, op_ll_k = float(l_op.mean()), float(l_k1_op.mean())
    else:
        d_op = ci_o_lo = ci_o_hi = pv_o = op_ll_m = op_ll_k = r3_op = r5_op = float("nan")
        n3_op = n5_op = 0

    tag = "HOLDOUT >=2025-07-01" if holdout_only else "TUNE <2025-07-01"
    print(f"\n  [{label} | {tag}] (n={len(common):,} Close | n_op={int(op_ok.sum()):,} BalOpen | seen_both: {common['seen_noitf'].mean()*100:.1f}% -> {common['seen_both'].mean()*100:.1f}%)")
    print(f"    No-ITF Kalman LL={l_k0.mean():.5f} -> +197k ITF Kalman LL={l_k1.mean():.5f} | ITF Lift={d_itf:+.5f} 95%CI=[{ci_i_lo:+.5f}, {ci_i_hi:+.5f}] p={pv_i:.4g}")
    print(f"    +ITF Elo LL     ={l_e1.mean():.5f} | Kalman vs Elo={d_kal_elo:+.5f} 95%CI=[{ci_ke_lo:+.5f}, {ci_ke_hi:+.5f}] p={pv_ke:.4g}")
    print(f"    vs BF Close     ={l_cl.mean():.5f} | dMkt={d_mkt:+.5f} 95%CI=[{ci_m_lo:+.5f}, {ci_m_hi:+.5f}] p={pv_m:.4g} | Cl ROI3={r3_cl:+6.2f}%({n3_cl}b) ROI5={r5_cl:+6.2f}%({n5_cl}b)")
    print(f"    vs BF BalOpen   ={op_ll_m:.5f} | Mod={op_ll_k:.5f} dOp={d_op:+.5f} 95%CI=[{ci_o_lo:+.5f}, {ci_o_hi:+.5f}] p={pv_o:.4g} | Op ROI3={r3_op:+6.2f}%({n3_op}b) ROI5={r5_op:+6.2f}%({n5_op}b)")

    return {
        "label": label,
        "window": tag,
        "sample_n": int(len(common)),
        "sample_n_open": int(op_ok.sum()),
        "seen_both_before_pct": float(common["seen_noitf"].mean() * 100.0),
        "seen_both_after_pct": float(common["seen_both"].mean() * 100.0),
        "no_itf_kalman_ll": float(l_k0.mean()),
        "itf_kalman_ll": float(l_k1.mean()),
        "itf_elo_ll": float(l_e1.mean()),
        "bf_close_ll": float(l_cl.mean()),
        "delta_ll_itf_lift": d_itf,
        "ci95_itf_lift": [ci_i_lo, ci_i_hi],
        "p_val_itf_lift": pv_i,
        "delta_ll_vs_bf_close": d_mkt,
        "ci95_vs_bf_close": [ci_m_lo, ci_m_hi],
        "p_val_vs_bf_close": pv_m,
        "roi3_close_cap8_pct": r3_cl, "n3_close": n3_cl,
        "roi5_close_cap8_pct": r5_cl, "n5_close": n5_cl,
        "bf_open_ll": op_ll_m,
        "itf_kalman_open_ll": op_ll_k,
        "delta_ll_vs_bf_open": d_op,
        "ci95_vs_bf_open": [ci_o_lo, ci_o_hi],
        "p_val_vs_bf_open": pv_o,
        "roi3_open_cap8_pct": r3_op, "n3_open": n3_op,
        "roi5_open_cap8_pct": r5_op, "n5_open": n5_op,
    }


def test_wta_main_blend_with_r1_lean(sc_wta_all: pd.DataFrame, bf: pd.DataFrame) -> dict[str, Any]:
    """Test whether blending WTA 197k ITF + Kalman onto `R1_L2_Offset_Lean` (fitted STRICTLY on
    < 2025-07-01) improves WTA Main Tour on untouched holdout (>= 2025-07-01) vs Pinnacle & Betfair Close!"""
    print("\n" + "=" * 100)
    print("PART 3: WTA MAIN TOUR — DOES BLENDING +197k ITF KALMAN ONTO R1_L2_OFFSET_LEAN HELP HOLDOUT (>= 2025-07-01)?")
    print("=" * 100)
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf["date"] = pd.to_datetime(wf["date"])
    wf = wf[(wf["tour"] == "wta") & (wf["date"] >= pd.Timestamp("2020-01-01"))].copy()

    km = sc_wta_all[sc_wta_all["src_tier"] == "main"].copy()
    km["date"] = km["dt"]
    km["winner_uid"] = "wta:" + km["w_id"].astype(str)
    km["loser_uid"] = "wta:" + km["l_id"].astype(str)
    km = km.drop_duplicates(subset=["date", "winner_uid", "loser_uid"], keep="first")

    m = wf.merge(km[["date", "winner_uid", "loser_uid", "p_kal", "seen_both"]], on=["date", "winner_uid", "loser_uid"], how="inner")
    y = m["y"].values.astype(float)
    p_kal_a = np.where(y == 1.0, m["p_kal"].values, 1.0 - m["p_kal"].values)
    m["L_r1"] = _logit(m["p_l2_lean"].values)
    m["L_kal"] = _logit(p_kal_a)

    tr = (m["date"] < SPLIT_DATE).values
    ho = (m["date"] >= SPLIT_DATE).values

    # Fit blend weight alpha strictly on TUNE (< 2025-07-01)
    def obj(a: float) -> float:
        p = _sigmoid((1.0 - a) * m.loc[tr, "L_r1"].values + a * m.loc[tr, "L_kal"].values)
        return float(np.mean(_ll_vec(y[tr], p)))

    res = minimize_scalar(obj, bounds=(0.0, 0.5), method="bounded")
    a_opt = float(res.x)
    print(f"  [TUNE < 2025-07-01 n={int(tr.sum()):,}] Optimal blend weight on WTA 197k ITF Kalman: alpha = {a_opt:.4f}")

    m["p_blend"] = _sigmoid((1.0 - a_opt) * m["L_r1"].values + a_opt * m["L_kal"].values)
    ho_df = m[ho].copy()

    out = {"alpha_tune": a_opt}
    # 1. vs Pinnacle Close
    ps = ho_df[ho_df["p_mkt_ps"].notna()]
    y_ps = ps["y"].values.astype(float)
    l_r1 = _ll_vec(y_ps, ps["p_l2_lean"].values)
    l_bl = _ll_vec(y_ps, ps["p_blend"].values)
    l_mk = _ll_vec(y_ps, ps["p_mkt_ps"].values)
    d_lift, ci_lo, ci_hi, pv_lift = paired_bootstrap_ci(l_bl - l_r1)
    d_mkt, ci_mlo, ci_mhi, pv_m = paired_bootstrap_ci(l_bl - l_mk)
    n3, r3 = eval_roi_cap8(y_ps, ps["p_blend"].values, ps["p_mkt_ps"].values, ps["odds_ps_a"].values, ps["odds_ps_b"].values, edge=0.03, comm=0.0)
    print(f"  WTA Main Holdout vs Pinnacle Close (n={len(ps)}): R1={l_r1.mean():.5f} -> Blend={l_bl.mean():.5f} (lift={d_lift:+.5f}, 95%CI=[{ci_lo:+.5f},{ci_hi:+.5f}], p={pv_lift:.4g}) | vs PS={d_mkt:+.5f} (PS={l_mk.mean():.5f}) | ROI3={r3:+.2f}%({n3}b)")
    out["pinnacle_holdout"] = {
        "sample_n": int(len(ps)), "r1_ll": float(l_r1.mean()), "blend_ll": float(l_bl.mean()),
        "market_ll": float(l_mk.mean()), "delta_lift": d_lift, "ci95_lift": [ci_lo, ci_hi], "p_val_lift": pv_lift,
        "delta_vs_mkt": d_mkt, "ci95_vs_mkt": [ci_mlo, ci_mhi], "p_val_vs_mkt": pv_m,
    }

    # 2. vs Betfair Close
    names = pd.read_parquet(SCRATCH_DIR / "elo_raw_ratings_full.parquet", columns=["winner_uid", "winner_name", "loser_uid", "loser_name"])
    u2n = dict(zip(names["winner_uid"], names["winner_name"]))
    u2n.update(dict(zip(names["loser_uid"], names["loser_name"])))
    ho_df["w_norm"] = ho_df["winner_uid"].map(lambda u: ek._norm(u2n.get(u, "")))
    ho_df["l_norm"] = ho_df["loser_uid"].map(lambda u: ek._norm(u2n.get(u, "")))
    ho_df["w_last"] = ho_df["w_norm"].map(ek._last_name)
    ho_df["l_last"] = ho_df["l_norm"].map(ek._last_name)
    jm = ho_df.merge(bf, on=["w_last", "l_last"], suffixes=("", "_bf"))
    jm = jm[(jm["w_norm"].str[:1] == jm["w_norm_bf"].str[:1]) & (jm["l_norm"].str[:1] == jm["l_norm_bf"].str[:1])]
    jm["gap"] = (jm["bf_date"] - jm["date"]).dt.days
    jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= 14)].copy()
    jm = jm.sort_values("gap").drop_duplicates("market_id").drop_duplicates(["date", "winner_uid", "loser_uid"])
    jm = jm[jm["cl_p_w"].notna() & (jm["cl_p_w"] > 0.01) & (jm["cl_p_w"] < 0.99)].copy()
    yb = jm["y"].values.astype(float)
    p_bf = np.where(yb == 1.0, jm["cl_p_w"].values, 1.0 - jm["cl_p_w"].values)
    oa = np.where(yb == 1.0, jm["cl_o_w"].values, jm["cl_o_l"].values)
    ob = np.where(yb == 1.0, jm["cl_o_l"].values, jm["cl_o_w"].values)
    l_r1b = _ll_vec(yb, jm["p_l2_lean"].values)
    l_blb = _ll_vec(yb, jm["p_blend"].values)
    l_mkb = _ll_vec(yb, p_bf)
    d_lb, ci_blo, ci_bhi, pv_lb = paired_bootstrap_ci(l_blb - l_r1b)
    d_mb, ci_mlob, ci_mhib, pv_mb = paired_bootstrap_ci(l_blb - l_mkb)
    n3b, r3b = eval_roi_cap8(yb, jm["p_blend"].values, p_bf, oa, ob, edge=0.03, comm=0.02)
    print(f"  WTA Main Holdout vs Betfair Close  (n={len(jm)}): R1={l_r1b.mean():.5f} -> Blend={l_blb.mean():.5f} (lift={d_lb:+.5f}, 95%CI=[{ci_blo:+.5f},{ci_bhi:+.5f}], p={pv_lb:.4g}) | vs BF={d_mb:+.5f} (BF={l_mkb.mean():.5f}) | ROI3={r3b:+.2f}%({n3b}b)")
    out["betfair_holdout"] = {
        "sample_n": int(len(jm)), "r1_ll": float(l_r1b.mean()), "blend_ll": float(l_blb.mean()),
        "market_ll": float(l_mkb.mean()), "delta_lift": d_lb, "ci95_lift": [ci_blo, ci_bhi], "p_val_lift": pv_lb,
        "delta_vs_mkt": d_mb, "ci95_vs_mkt": [ci_mlob, ci_mhib], "p_val_vs_mkt": pv_mb,
        "roi3_cap8_pct": r3b, "n3": n3b,
    }
    return out


def benchmark_live_kalman_export_readiness() -> dict[str, Any]:
    """Dry-run prototype of a clean WTA+ATP ITF+Kalman live state snapshot for `v7_ratings.parquet`."""
    print("\n" + "=" * 100)
    print("PART 4: LIVE EXPORT READINESS CHECK (DRY-RUN KALMAN+ITF SNAPSHOT FOR TAB 2)")
    print("=" * 100)
    t0 = time.time()
    v7 = pd.read_parquet(BLOG_DIR / "v7_ratings.parquet")
    v7_ids = set(v7["player_id"].astype(str))
    stats_out = {}

    for tour in ("wta", "atp"):
        df = ek.load_sackmann_matches(tour, include_chall=True, include_futures=True, min_year=2018)
        # Check active players in last 545 days
        max_dt = df["dt"].max()
        rec = df[df["dt"] >= max_dt - pd.Timedelta(days=545)]
        active_uids = set(tour + ":" + rec["w_id"].astype(str)) | set(tour + ":" + rec["l_id"].astype(str))
        in_v7 = active_uids & v7_ids
        missing_in_v7 = active_uids - v7_ids
        stats_out[tour] = {
            "total_matches_2018_2026": int(len(df)),
            "itf_matches": int((df["src_tier"] == "futures").sum()),
            "active_545d_players": int(len(active_uids)),
            "in_current_v7_ratings": int(len(in_v7)),
            "missing_from_v7_ratings": int(len(missing_in_v7)),
            "sackmann_max_dt": str(max_dt.date()),
        }
        print(
            f"  [{tour.upper()}] 2018-26 matches={len(df):,} (ITF={(df['src_tier']=='futures').sum():,}, max_dt={max_dt.date()}) | "
            f"active_545d={len(active_uids):,} | in_v7={len(in_v7):,} | missing_from_v7={len(missing_in_v7):,}"
        )
    stats_out["dry_run_elapsed_sec"] = round(time.time() - t0, 1)
    return stats_out


def main() -> None:
    t0 = time.time()
    audit = audit_live_v7_ratings()

    print("\n" + "=" * 100)
    print("PART 2: STRICT UNTOUCHED HOLDOUT (>= 2025-07-01) VERIFICATION OF WTA 197k ITF + KALMAN")
    print("=" * 100)
    bf = ek.load_betfair_tennis()

    wta_cq = ek.load_sackmann_matches("wta", include_chall=True, include_futures=False, min_year=2018)
    sc_cq = ek.run_elo_and_kalman(wta_cq)
    jm_main_noitf = ek.join_betfair(sc_cq, bf, "main")
    jm_cq_noitf = ek.join_betfair(sc_cq, bf, "chall")

    wta_all = ek.load_sackmann_matches("wta", include_chall=True, include_futures=True, min_year=2018)
    print(
        f"  Loaded WTA ALL (2018-2026): total={len(wta_all):,} "
        f"(main={(wta_all['src_tier']=='main').sum():,}, wta125={(wta_all['sub_tier']=='wta125').sum():,}, "
        f"quali={(wta_all['sub_tier']=='quali').sum():,}, itf={(wta_all['src_tier']=='futures').sum():,})"
    )
    sc_all = ek.run_elo_and_kalman(wta_all)
    jm_main_all = ek.join_betfair(sc_all, bf, "main")
    jm_cq_all = ek.join_betfair(sc_all, bf, "chall")
    jm_w125_noitf = ek.join_betfair(sc_cq, bf, "wta125", filter_col="sub_tier")
    jm_w125_all = ek.join_betfair(sc_all, bf, "wta125", filter_col="sub_tier")
    jm_wq_noitf = ek.join_betfair(sc_cq, bf, "quali", filter_col="sub_tier")
    jm_wq_all = ek.join_betfair(sc_all, bf, "quali", filter_col="sub_tier")

    holdout_results = [
        eval_wta_holdout_split("WTA 125 + Quali", jm_cq_noitf, jm_cq_all, holdout_only=True),
        eval_wta_holdout_split("WTA 125 ONLY", jm_w125_noitf, jm_w125_all, holdout_only=True),
        eval_wta_holdout_split("WTA Tour Quali ONLY", jm_wq_noitf, jm_wq_all, holdout_only=True),
        eval_wta_holdout_split("WTA Main Tour", jm_main_noitf, jm_main_all, holdout_only=True),
        eval_wta_holdout_split("WTA 125 + Quali (Tune ref)", jm_cq_noitf, jm_cq_all, holdout_only=False),
    ]

    blend_res = test_wta_main_blend_with_r1_lean(sc_all, bf)
    export_res = benchmark_live_kalman_export_readiness()

    summary = {
        "live_audit": audit,
        "wta_itf_kalman_holdout": holdout_results,
        "wta_main_r1_blend": blend_res,
        "export_readiness": export_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = SCRATCH_DIR / "exp_c_wta_itf_kalman_audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_json} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
