"""Strict Walk-Forward OOS Evaluation for Task 2 (Pinnacle Close n=23,584 & Betfair Close n~5,008).

Evaluates three strictly-causal pre-match feature families against BOTH:
  - Champion baseline ``R1_v7_Lean`` (``eval_v7_tennis_physics_offset.py``)
  - Existing 64-feature ``B5`` base-layer model (``base_layer_model.py``)
  - Offline closing market benchmarks: Pinnacle Close (2020-2026, n=23,584) and
    Betfair Exchange Close (2023-2026, n~5,008). ZERO market inputs enter any model!

Hard Guard: ``date < 2027-01-01`` (2027 ATP/WTA season frozen holdout 100% untouched).
Strict Antisymmetry: exact 2x mirrored L2 logistic regression with zero intercept;
train-only feature standardization; L2 regularization tuned strictly on prior years
(``year < test_year``) when swept, never peeking at the test year.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

import _common
import base_layer_model as blm
import prematch_causal_features as pcf

SCRATCH = _common.SCRATCH
BF_DIR = Path("C:/dev/local_odds_cache/betfair")

AUX_LEAN: list[str] = [
    "ridge_bt_tot_diff",
    "log_rank_pts_diff",
    "min_3d_diff",
    "tmin_diff",
    "surf30_diff",
    "first_surf_diff",
]


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    yv = np.asarray(y, dtype=np.float64)
    return -(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc))


def _norm_bf_name(s: str) -> str:
    s = re.sub(r"[^a-z\s]", " ", str(s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _last_tok(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def paired_bootstrap_ci(
    diff: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    B: int = 2000,
    seed: int = 20261227,
) -> dict[str, float]:
    """Paired bootstrap 95% CI & two-sided p-value (match-level or cluster-level)."""
    d = np.asarray(diff, dtype=np.float64)
    ok = np.isfinite(d)
    d = d[ok]
    if len(d) < 5 or np.max(np.abs(d)) < 1e-12:
        return {"mean": float(np.mean(d)) if len(d) else 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    if cluster_ids is None:
        idx = rng.integers(0, len(d), size=(B, len(d)))
        means = d[idx].mean(axis=1)
    else:
        cl = np.asarray(cluster_ids, dtype=str)[ok]
        _, inv = np.unique(cl, return_inverse=True)
        G = int(inv.max()) + 1
        cs = np.bincount(inv, weights=d, minlength=G)
        cc = np.bincount(inv, minlength=G).astype(np.float64)
        idx = rng.integers(0, G, size=(B, G))
        means = cs[idx].sum(axis=1) / cc[idx].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    pval = float(min(1.0, 2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0))))
    return {"mean": float(np.mean(d)), "ci_lo": float(lo), "ci_hi": float(hi), "p_value": pval}


def fit_predict_expanding_ridge(
    df: pd.DataFrame,
    ext_cols: list[str],
    lam_ext: float = 800.0,
    lam_base: float = 40.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strictly expanding year-by-year (2020..2026) exact antisymmetric 2x mirrored L2 offset.

    Year 2019 is used only as initial training fold (never scored in 2020-2026 OOS).
    Every year ``yr in 2020..2026`` trains strictly on ``year < yr``.
    """
    n = len(df)
    preds = np.full(n, np.nan, dtype=np.float64)
    years = df["year"].to_numpy(dtype=np.int32)
    y = df["y"].to_numpy(dtype=np.float64)
    L_v6 = df["L_v6"].to_numpy(dtype=np.float64)
    L_m3 = df["L_m3"].to_numpy(dtype=np.float64)
    X_aux = df[AUX_LEAN].fillna(0.0).to_numpy(dtype=np.float64)
    X_ext_all = (
        df[ext_cols].fillna(0.0).to_numpy(dtype=np.float64)
        if ext_cols
        else np.zeros((n, 0), dtype=np.float64)
    )
    k_b = 2 + len(AUX_LEAN)
    k_e = X_ext_all.shape[1]

    last_coefs: dict[str, float] = {}
    for yr in range(2019, 2027):
        tr = years < yr
        te = years == yr
        if not np.any(te):
            continue
        if int(np.sum(tr)) < 2000:
            preds[te] = _sig(0.75 * L_v6[te] + 0.25 * L_m3[te])
            continue

        sd_b = np.maximum(X_aux[tr].std(axis=0), 1e-6)
        Xtr_b = np.column_stack([L_v6[tr], L_m3[tr], X_aux[tr] / sd_b])
        Xte_b = np.column_stack([L_v6[te], L_m3[te], X_aux[te] / sd_b])

        if k_e > 0:
            sd_e = np.maximum(X_ext_all[tr].std(axis=0), 1e-6)
            Xtr = np.hstack([Xtr_b, X_ext_all[tr] / sd_e])
            Xte = np.hstack([Xte_b, X_ext_all[te] / sd_e])
        else:
            Xtr = Xtr_b
            Xte = Xte_b

        # Exact 2x orientation mirror => zero intercept & exact P(A,B)+P(B,A)==1!
        Z = np.vstack([Xtr, -Xtr])
        ym = np.concatenate([y[tr], 1.0 - y[tr]])
        n_m = len(ym)

        w0 = np.zeros(k_b + k_e, dtype=np.float64)
        w0[0], w0[1] = 0.75, 0.25
        pen = np.empty(k_b + k_e, dtype=np.float64)
        pen[:2] = 0.05 * lam_base
        pen[2:k_b] = lam_base
        if k_e > 0:
            pen[k_b:] = lam_ext
        # Divide by original n_tr (matches eval_v7_tennis_physics_offset.py exact scaling!)
        pen_scaled = pen / float(np.sum(tr))

        def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(Z @ w, -25.0, 25.0)
            p = _sig(eta)
            loss = float(np.mean(_ll(ym, p))) + 0.5 * float(np.sum(pen_scaled * (w - w0) ** 2))
            grad = (Z.T @ ((p - ym) / n_m)) + pen_scaled * (w - w0)
            return loss, grad

        res = minimize(obj_grad, w0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 300})
        preds[te] = _clip(_sig(Xte @ res.x))

        if yr == 2025:
            names = ["L_v6", "L_m3"] + AUX_LEAN + ext_cols
            last_coefs = {nm: float(val) for nm, val in zip(names, res.x)}

    return preds, last_coefs


def join_betfair_2023_2026(df: pd.DataFrame) -> pd.DataFrame:
    """Join Betfair Exchange 2023-2026 closing MATCH_ODDS strictly offline as benchmark."""
    parts = []
    for fn in ("betfair_tennis_2023_2025_closing.parquet", "betfair_tennis_2026_closing.parquet"):
        fp = BF_DIR / fn
        if fp.exists():
            parts.append(pd.read_parquet(fp))
    if not parts:
        return pd.DataFrame()
    bf = pd.concat(parts, ignore_index=True)
    bf = bf[(bf["market_type"] == "MATCH_ODDS") & bf["status"].isin(["WINNER", "LOSER"])].copy()
    bf = bf.drop_duplicates(["market_id", "runner_id"])
    for c in ("closing_ltp", "closing_fair_p"):
        bf[c] = pd.to_numeric(bf[c], errors="coerce")
    bf["bf_date"] = pd.to_datetime(bf["market_time"].astype(str).str.slice(0, 10), errors="coerce")
    bf["r_norm"] = bf["runner_name"].map(_norm_bf_name)
    bf["r_last"] = bf["r_norm"].map(_last_tok)
    bf["won"] = (bf["status"] == "WINNER").astype(int)

    cnt = bf.groupby("market_id")["won"].agg(["count", "sum"])
    ok_ids = set(cnt[(cnt["count"] == 2) & (cnt["sum"] == 1)].index)
    bf = bf[bf["market_id"].isin(ok_ids)].copy()

    w = bf[bf["won"] == 1].set_index("market_id")
    l = bf[bf["won"] == 0].set_index("market_id")
    common = w.index.intersection(l.index)
    w, l = w.loc[common], l.loc[common]
    bf_m = pd.DataFrame({
        "market_id": common,
        "bf_date": w["bf_date"].values,
        "w_norm_bf": w["r_norm"].values,
        "l_norm_bf": l["r_norm"].values,
        "w_last": w["r_last"].values,
        "l_last": l["r_last"].values,
        "p_w_bf": w["closing_fair_p"].values,
        "o_w_bf": w["closing_ltp"].values,
        "o_l_bf": l["closing_ltp"].values,
    })

    sub = df[df["year"] >= 2023].copy()
    sub["w_norm"] = sub["winner_name"].map(_norm_bf_name)
    sub["l_norm"] = sub["loser_name"].map(_norm_bf_name)
    sub["w_last"] = sub["w_norm"].map(_last_tok)
    sub["l_last"] = sub["l_norm"].map(_last_tok)

    jm = sub.merge(bf_m, on=["w_last", "l_last"], how="inner")
    jm = jm[(jm["w_norm"].str[:1] == jm["w_norm_bf"].str[:1]) & (jm["l_norm"].str[:1] == jm["l_norm_bf"].str[:1])]
    jm["gap"] = (jm["bf_date"] - jm["date"]).dt.days
    jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= 14)].copy()
    jm["abs_gap"] = jm["gap"].abs()
    jm = jm.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(
        ["date", "tour", "winner_uid", "loser_uid"]
    ).copy()
    jm = jm[jm["p_w_bf"].notna() & (jm["p_w_bf"] > 0.01) & (jm["p_w_bf"] < 0.99)].copy()

    y_v = jm["y"].to_numpy(dtype=np.float64)
    jm["p_mkt_bf"] = np.where(y_v == 1.0, jm["p_w_bf"].to_numpy(), 1.0 - jm["p_w_bf"].to_numpy())
    jm["o_bf_a"] = np.where(y_v == 1.0, jm["o_w_bf"].to_numpy(), jm["o_l_bf"].to_numpy())
    jm["o_bf_b"] = np.where(y_v == 1.0, jm["o_l_bf"].to_numpy(), jm["o_w_bf"].to_numpy())
    return jm


def compute_capped_roi(
    y: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    o_a: np.ndarray,
    o_b: np.ndarray,
    edge: float = 0.05,
    max_odds: float = 8.0,
    comm: float = 0.0,
) -> dict[str, float]:
    bA = (p_mod - p_mkt >= edge) & np.isfinite(o_a) & (o_a > 1.01) & (o_a <= max_odds)
    bB = ((1.0 - p_mod) - (1.0 - p_mkt) >= edge) & np.isfinite(o_b) & (o_b > 1.01) & (o_b <= max_odds)
    pnl_a = np.where(bA, np.where(y == 1.0, (1.0 - comm) * (o_a - 1.0), -1.0), 0.0)
    pnl_b = np.where(bB, np.where(y == 0.0, (1.0 - comm) * (o_b - 1.0), -1.0), 0.0)
    mask = bA | bB
    nb = int(bA.sum() + bB.sum())
    if nb == 0:
        return {"n_bets": 0, "pnl": 0.0, "roi_pct": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    per_bet = np.concatenate([pnl_a[bA], pnl_b[bB]])
    ci = paired_bootstrap_ci(per_bet, B=1000, seed=20261227)
    return {
        "n_bets": nb,
        "pnl": float(per_bet.sum()),
        "roi_pct": 100.0 * float(per_bet.mean()),
        "ci_lo": 100.0 * ci["ci_lo"],
        "ci_hi": 100.0 * ci["ci_hi"],
    }


def main() -> None:
    t0 = time.time()
    wf = pd.read_parquet(SCRATCH / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf["date"] = pd.to_datetime(wf["date"])
    assert wf["date"].max() < pd.Timestamp("2027-01-01"), "2027 frozen holdout violation!"

    t2_path = SCRATCH / "task2_causal_features_2019_2026.parquet"
    if not t2_path.exists():
        t2 = pcf.build_task2_causal_features(start_year=2019, end_year=2026)
        t2.to_parquet(t2_path, index=False)
    else:
        t2 = pd.read_parquet(t2_path)
    t2["date"] = pd.to_datetime(t2["date"])

    elo = pd.read_parquet(
        SCRATCH / "elo_raw_ratings_full.parquet",
        columns=["date", "tour", "winner_uid", "loser_uid", "winner_name", "loser_name", "surface", "round", "best_of"],
    ).drop_duplicates(["date", "tour", "winner_uid", "loser_uid"])
    elo["date"] = pd.to_datetime(elo["date"])

    keys = ["date", "tour", "winner_uid", "loser_uid"]
    df = wf.merge(elo, on=keys, how="left")
    df = df.merge(t2.drop_duplicates(keys), on=keys, how="left")

    # Orient ALL Task 2 features strictly to Side A minus Side B using sgn (+1 if y==1 else -1)
    y = df["y"].to_numpy(dtype=np.float64)
    sgn = np.where(y == 1.0, 1.0, -1.0)
    extra_cols: dict[str, np.ndarray] = {
        c: sgn * pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        for c in pcf.ALL_TASK2_NEW_COLS
    }

    # Also attach existing B5 64-feature base_layer_causal_features_2019_2026 via canonical u_lo|u_hi * orient!
    bl = pd.read_parquet(SCRATCH / "base_layer_causal_features_2019_2026.parquet").set_index("pair_key")
    pA_uid = np.where(y == 1.0, df["winner_uid"].astype(str), df["loser_uid"].astype(str))
    pB_uid = np.where(y == 1.0, df["loser_uid"].astype(str), df["winner_uid"].astype(str))
    u_lo = np.minimum(pA_uid, pB_uid)
    u_hi = np.maximum(pA_uid, pB_uid)
    orient = np.where(pA_uid < pB_uid, 1.0, -1.0)[:, None]
    d_str = df["date"].dt.strftime("%Y-%m-%d").to_numpy()
    t_str = df["tour"].astype(str).to_numpy()
    pair_keys = pd.Index(d_str + "|" + t_str + "|" + u_lo + "|" + u_hi)
    bl_matched = pair_keys.isin(bl.index).mean()
    sub_bl = bl.reindex(pair_keys)[blm.ALL_RAW_DIFF_COLS].fillna(0.0).to_numpy(dtype=np.float64) * orient
    for ci, col_nm in enumerate(blm.ALL_RAW_DIFF_COLS):
        extra_cols[col_nm] = sub_bl[:, ci]
    # Build the 2 WTA interaction columns matching base_layer_model.EXT_FEATURE_NAMES
    is_wta = (df["tour"].astype(str).str.lower() == "wta").to_numpy(dtype=np.float64)
    extra_cols["wta_x_b3_break_prob_skill_diff"] = is_wta * extra_cols["b3_break_prob_skill_diff"]
    extra_cols["wta_x_b3_alltier_game_kalman_diff"] = is_wta * extra_cols["b3_alltier_game_kalman_diff"]

    iso = df["date"].dt.isocalendar()
    extra_cols["tour_week"] = (
        df["tour"].astype(str) + "_" + iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    ).to_numpy()
    df = pd.concat(
        [df.drop(columns=[c for c in extra_cols if c in df.columns]), pd.DataFrame(extra_cols, index=df.index)],
        axis=1,
    )

    t2_cov = df["dt_srv_surf_diff"].notna().mean()
    print(f"Dataset loaded: {len(df):,} rows (2019-2026) | Task2 cov={t2_cov:.4f} | B5 pair_key cov={bl_matched:.4f}", flush=True)

    # 1. Market-Residual Regression X-Ray against Pinnacle Close (2020-2026, n=23,584)
    ev = df[df["year"] >= 2020].copy()
    ps_m = ev["p_mkt_ps"].notna().to_numpy()
    ev_ps = ev.loc[ps_m]
    resid_ps = _logit(ev_ps["p_mkt_ps"].to_numpy()) - _logit(ev_ps["p_l2_lean"].to_numpy())
    print(f"\n=== MARKET-RESIDUAL X-RAY: logit(Pinnacle) - logit(R1_v7_Lean) (n={len(ev_ps):,}) ===")
    xray_rows = []
    for c in pcf.ALL_TASK2_NEW_COLS:
        x = ev_ps[c].to_numpy(dtype=np.float64)
        if np.std(x) < 1e-9:
            continue
        r, _ = stats.pearsonr(x, resid_ps)
        t_st = r * np.sqrt((len(x) - 2) / max(1.0 - r * r, 1e-12))
        xray_rows.append((c, float(r), float(t_st)))
    xray_rows.sort(key=lambda z: abs(z[2]), reverse=True)
    for c, r, ts in xray_rows:
        print(f"  {c:32s} | r={r:+.4f} | t={ts:+6.2f}")

    # 2. Run strict expanding walk-forward (2020..2026) across all candidate arms!
    # Also test compact orthogonal subsets (non-collinear!) with proper strong L2 regularization
    compact_fatigue_travel = [
        "sets_7d_diff", "games_14d_diff", "acute_chronic_min_diff",
        "b2b_decider_diff", "prev_decider_same_tourn_diff", "prev_5setter_diff",
        "travel_continent_jump_diff", "travel_tz_shift_diff", "surf_switch_heavy_diff",
    ]
    compact_dual_track = [
        "dt_srv_surf_diff", "dt_ret_surf_diff", "dt_matchup_gh_logit",
        "dt_bp_save_clutch_diff", "dt_bp_conv_clutch_diff", "dt_tb_clutch_diff",
        "dt_srv_x_bo5_diff", "dt_srv_x_grass_diff",
    ]
    compact_slam_la = [
        "pre_slam_top32_diff", "pre_slam_rank_motiv_diff",
        "slam_r1_after_warmup_deep_diff", "pre_m1000_top20_diff",
    ]
    compact_all = compact_slam_la + compact_fatigue_travel + compact_dual_track

    arms: list[tuple[str, list[str], float]] = [
        ("A0_R1_v7_Lean", [], 40.0),
        ("A1_SlamLookAhead", list(pcf.GROUP_SLAM_LOOKAHEAD_COLS), 2500.0),
        ("A2_FatigueTravel", list(pcf.GROUP_FATIGUE_TRAVEL_COLS), 2500.0),
        ("A3_DualTrackSR", list(pcf.GROUP_DUAL_TRACK_SR_COLS), 2500.0),
        ("A4_Task2_All3_lam2500", list(pcf.ALL_TASK2_NEW_COLS), 2500.0),
        ("A4c_Task2_Compact", compact_all, 2500.0),
        ("A5_B5_BaseLayer64", list(blm.EXT_FEATURE_NAMES), 2000.0),
        ("A6_B5_Plus_Task2", list(blm.EXT_FEATURE_NAMES) + list(pcf.ALL_TASK2_NEW_COLS), 2500.0),
        ("A6c_B5_Plus_Compact", list(blm.EXT_FEATURE_NAMES) + compact_all, 2500.0),
        ("A7_B5_Plus_SlamLA", list(blm.EXT_FEATURE_NAMES) + compact_slam_la, 2000.0),
        ("A8_B5_Plus_DualTrackSR", list(blm.EXT_FEATURE_NAMES) + compact_dual_track, 2000.0),
        ("A9_B5_Plus_FatigueTravel", list(blm.EXT_FEATURE_NAMES) + compact_fatigue_travel, 2000.0),
    ]

    pred_cols: dict[str, np.ndarray] = {}
    coefs_2025: dict[str, dict[str, float]] = {}
    for name, cols, lam_e in arms:
        p_arm, c25 = fit_predict_expanding_ridge(df, cols, lam_ext=lam_e, lam_base=40.0)
        pred_cols[f"p_{name}"] = p_arm
        coefs_2025[name] = c25
    df = pd.concat([df, pd.DataFrame(pred_cols, index=df.index)], axis=1)

    # Verify A0 reproduces R1_v7_Lean closely
    ev = df[df["year"] >= 2020].copy()
    ps_m = ev["p_mkt_ps"].notna().to_numpy()
    ev_ps = ev.loc[ps_m].copy()
    y_ps = ev_ps["y"].to_numpy(dtype=np.float64)
    tw_ps = ev_ps["tour_week"].to_numpy()
    ll_ps_mkt = _ll(y_ps, ev_ps["p_mkt_ps"].to_numpy())
    ll_r1_ref = _ll(y_ps, ev_ps["p_l2_lean"].to_numpy())

    print(f"\n================ PINNACLE CLOSE OOS (2020-2026, n={len(ev_ps):,}) ================")
    print(f"  Ref stored p_l2_lean: LL={ll_r1_ref.mean():.5f} | Pinnacle={ll_ps_mkt.mean():.5f} | Gap={ll_r1_ref.mean()-ll_ps_mkt.mean():+.5f}")
    ps_results: dict[str, Any] = {}
    for name, _, _ in arms:
        p_a = ev_ps[f"p_{name}"].to_numpy()
        ll_a = _ll(y_ps, p_a)
        brier_a = float(np.mean((y_ps - p_a) ** 2))
        ci_vs_r1 = paired_bootstrap_ci(ll_a - ll_r1_ref, cluster_ids=tw_ps, B=2000)
        ci_vs_ps = paired_bootstrap_ci(ll_a - ll_ps_mkt, cluster_ids=tw_ps, B=2000)
        roi3 = compute_capped_roi(y_ps, p_a, ev_ps["p_mkt_ps"].to_numpy(), ev_ps["odds_ps_a"].to_numpy(), ev_ps["odds_ps_b"].to_numpy(), edge=0.03, comm=0.0)
        roi5 = compute_capped_roi(y_ps, p_a, ev_ps["p_mkt_ps"].to_numpy(), ev_ps["odds_ps_a"].to_numpy(), ev_ps["odds_ps_b"].to_numpy(), edge=0.05, comm=0.0)
        ps_results[name] = {
            "ll": float(ll_a.mean()), "brier": brier_a,
            "vs_r1": ci_vs_r1, "vs_ps": ci_vs_ps,
            "roi3": roi3, "roi5": roi5,
        }
        print(
            f"  {name:24s} | LL={ll_a.mean():.5f} | Brier={brier_a:.5f} "
            f"| dR1={ci_vs_r1['mean']:+.5f} [{ci_vs_r1['ci_lo']:+.5f},{ci_vs_r1['ci_hi']:+.5f}] p={ci_vs_r1['p_value']:.4f} "
            f"| vsPS={ci_vs_ps['mean']:+.5f} [{ci_vs_ps['ci_lo']:+.5f},{ci_vs_ps['ci_hi']:+.5f}] "
            f"| ROI5={roi5['roi_pct']:+.2f}% ({roi5['pnl']:+.1f}u, n={roi5['n_bets']})"
        )

    # 3. Betfair Close 2023-2026 benchmark
    bf_df = join_betfair_2023_2026(df)
    y_bf = bf_df["y"].to_numpy(dtype=np.float64)
    tw_bf = bf_df["tour_week"].to_numpy()
    ll_bf_mkt = _ll(y_bf, bf_df["p_mkt_bf"].to_numpy())
    ll_bf_r1 = _ll(y_bf, bf_df["p_l2_lean"].to_numpy())
    print(f"\n================ BETFAIR CLOSE OOS (2023-2026, n={len(bf_df):,}) ================")
    print(f"  by year: {bf_df['year'].value_counts().sort_index().to_dict()}")
    print(f"  Ref stored p_l2_lean: LL={ll_bf_r1.mean():.5f} | Betfair={ll_bf_mkt.mean():.5f} | Gap={ll_bf_r1.mean()-ll_bf_mkt.mean():+.5f}")
    bf_results: dict[str, Any] = {}
    for name, _, _ in arms:
        p_a = bf_df[f"p_{name}"].to_numpy()
        ll_a = _ll(y_bf, p_a)
        brier_a = float(np.mean((y_bf - p_a) ** 2))
        ci_vs_r1 = paired_bootstrap_ci(ll_a - ll_bf_r1, cluster_ids=tw_bf, B=2000)
        ci_vs_bf = paired_bootstrap_ci(ll_a - ll_bf_mkt, cluster_ids=tw_bf, B=2000)
        roi3 = compute_capped_roi(y_bf, p_a, bf_df["p_mkt_bf"].to_numpy(), bf_df["o_bf_a"].to_numpy(), bf_df["o_bf_b"].to_numpy(), edge=0.03, comm=0.02)
        roi5 = compute_capped_roi(y_bf, p_a, bf_df["p_mkt_bf"].to_numpy(), bf_df["o_bf_a"].to_numpy(), bf_df["o_bf_b"].to_numpy(), edge=0.05, comm=0.02)
        bf_results[name] = {
            "ll": float(ll_a.mean()), "brier": brier_a,
            "vs_r1": ci_vs_r1, "vs_bf": ci_vs_bf,
            "roi3": roi3, "roi5": roi5,
        }
        print(
            f"  {name:24s} | LL={ll_a.mean():.5f} | Brier={brier_a:.5f} "
            f"| dR1={ci_vs_r1['mean']:+.5f} [{ci_vs_r1['ci_lo']:+.5f},{ci_vs_r1['ci_hi']:+.5f}] p={ci_vs_r1['p_value']:.4f} "
            f"| vsBF={ci_vs_bf['mean']:+.5f} [{ci_vs_bf['ci_lo']:+.5f},{ci_vs_bf['ci_hi']:+.5f}] "
            f"| ROI3={roi3['roi_pct']:+.2f}% ROI5={roi5['roi_pct']:+.2f}%"
        )

    # 4. Also check ALL-matches 2020-2026 (n=25,918) and Locked 2025-2026 (n=6,495)
    ev25 = df[df["year"].isin([2025, 2026])].copy()
    y_25 = ev25["y"].to_numpy(dtype=np.float64)
    tw_25 = ev25["tour_week"].to_numpy()
    ll_25_r1 = _ll(y_25, ev25["p_A0_R1_v7_Lean"].to_numpy())
    print(f"\n================ ALL TOUR MATCHES 2025-2026 (n={len(ev25):,}) ================")
    for name, _, _ in arms:
        p_a = ev25[f"p_{name}"].to_numpy()
        ll_a = _ll(y_25, p_a)
        ci = paired_bootstrap_ci(ll_a - ll_25_r1, cluster_ids=tw_25, B=2000)
        print(f"  {name:24s} | LL={ll_a.mean():.5f} | dR1={ci['mean']:+.5f} [{ci['ci_lo']:+.5f},{ci['ci_hi']:+.5f}] p={ci['p_value']:.4f}")

    # 5. Per-year + Pre-Slam Warm-Up + Tour + Surface breakdown for best arms vs R1_v7_Lean & Pinnacle
    print("\n--- Per-Year Pinnacle Slice: R1_v7_Lean vs A4_Task2 vs A5_B5 vs A6_B5+Task2 vs Pinnacle ---")
    for yr, g in ev_ps.groupby("year"):
        yg = g["y"].to_numpy()
        l0 = _ll(yg, g["p_l2_lean"].to_numpy()).mean()
        l4 = _ll(yg, g["p_A4_Task2_All3_lam2500"].to_numpy()).mean()
        l5 = _ll(yg, g["p_A5_B5_BaseLayer64"].to_numpy()).mean()
        l6 = _ll(yg, g["p_A6_B5_Plus_Task2"].to_numpy()).mean()
        lp = _ll(yg, g["p_mkt_ps"].to_numpy()).mean()
        print(f"  {yr} (n={len(g):4d}): R1={l0:.5f} | Task2={l4:.5f} ({l4-l0:+.5f}) | B5={l5:.5f} ({l5-l0:+.5f}) | B5+T2={l6:.5f} ({l6-l0:+.5f}) | PS={lp:.5f}")

    # Pre-Slam Warm-up slice check
    pre_slam_mask = (
        (ev_ps["pre_slam_top32_diff"].abs() > 0)
        | (ev_ps["pre_slam_rank_motiv_diff"].abs() > 0)
    ).to_numpy()
    if int(pre_slam_mask.sum()) >= 50:
        g = ev_ps.loc[pre_slam_mask]
        yg = g["y"].to_numpy()
        print(
            f"\n--- Pre-Slam Warm-Up Slice (n={len(g):,}) ---\n"
            f"  R1={_ll(yg, g['p_l2_lean']).mean():.5f} | A1_SlamLA={_ll(yg, g['p_A1_SlamLookAhead']).mean():.5f} "
            f"| A5_B5={_ll(yg, g['p_A5_B5_BaseLayer64']).mean():.5f} | A6_B5+T2={_ll(yg, g['p_A6_B5_Plus_Task2']).mean():.5f} "
            f"| PS={_ll(yg, g['p_mkt_ps']).mean():.5f}"
        )

    out_json = {
        "n_pinnacle": int(len(ev_ps)),
        "n_betfair": int(len(bf_df)),
        "n_all_2025_2026": int(len(ev25)),
        "pinnacle_mkt_ll": float(ll_ps_mkt.mean()),
        "betfair_mkt_ll": float(ll_bf_mkt.mean()),
        "pinnacle_results": ps_results,
        "betfair_results": bf_results,
        "xray_pinnacle_residuals": xray_rows,
        "coefs_2025_A4": coefs_2025.get("A4_Task2_All3_lam2500", {}),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = SCRATCH / "task2_walkforward_pinnacle_betfair_summary.json"
    out_p.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
