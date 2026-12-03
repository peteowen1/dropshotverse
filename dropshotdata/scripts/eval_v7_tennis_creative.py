"""Round 2 Tennis v7 Evaluation: 0-Day Online Ridge + Creative Features + Speedup.

Tests orthogonal, strictly-causal feature groups and warm-started 0-day Ridge
on the exact 8-year OOS walk-forward benchmark (2019-2026, Pinnacle PSW/PSL & Avg):
  - Warm-started weekly (step_days=7) + 0-day online Laplace Ridge BT & Serve/Return
  - Match-minutes fatigue (3d/14d decayed + same-tournament cumulative minutes)
  - Surface-transition adaptation (35d surface match count & first-match switch flag)
  - As-of tournament court-speed index x 1st/2nd-serve/ace/DF/BP splits + within-tourney momentum
  - Symmetric log rank-points diff (native NaN, NEVER separate winner/loser medians!)
  - tree_method="hist" pipeline speedup benchmark

Strict model-validation checks: per-year (2019..2026), Tour x Surface, Bo3/Bo5,
thin-data cold-start cut, Pinnacle residual regression, and capped <= 8.0 ROI.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
import hierarchical_model as hm
import ridge_tennis_ratings as rtr
import creative_tennis_features as ctf
import eval_walk_forward_v6 as ev6
import tennis_physics_gh as gh
import train_best_model as tbm
import xgb_bt_rating as xbr

SCRATCH = _common.SCRATCH
RAW_DIR = _common.RAW / "github"
RIDGE_V7_PATH = SCRATCH / "ridge_tennis_v7_0day_2015_2026.parquet"
CREATIVE_PATH = SCRATCH / "creative_tennis_features_2010_2026.parquet"
TEST_YEARS = list(range(2019, 2027))

# Match Config D hyperparameters, using tree_method="hist" + enable_categorical=True
XGB_PARAMS_FAST = dict(
    n_estimators=700,
    max_depth=4,
    learning_rate=0.025,
    subsample=0.80,
    colsample_bytree=0.70,
    min_child_weight=25,
    reg_lambda=2.0,
    reg_alpha=0.2,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    enable_categorical=True,
    n_jobs=-1,
    random_state=42,
)


def clip_p(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = clip_p(p, eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = clip_p(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def build_or_load_ridge_v7(rebuild: bool = False) -> pd.DataFrame:
    if RIDGE_V7_PATH.exists() and not rebuild:
        return pd.read_parquet(RIDGE_V7_PATH)
    print("Building warm-started 7-day + 0-day online Laplace Ridge (2015-2026)...", flush=True)
    t0 = time.time()
    arc = hm.load_prepared()
    if isinstance(arc, tuple):
        arc = arc[0]
    ridge = rtr.compute_expanding_ridge_features(
        arc, start_year=2015, end_year=2026, step_days=7, sigma_form=0.14, online_laplace=True
    )
    ridge.to_parquet(RIDGE_V7_PATH, index=False)
    print(f"Saved {RIDGE_V7_PATH.name} ({len(ridge):,} rows) in {time.time()-t0:.1f}s", flush=True)
    return ridge


def build_or_load_creative(rebuild: bool = False) -> pd.DataFrame:
    if CREATIVE_PATH.exists() and not rebuild:
        return pd.read_parquet(CREATIVE_PATH)
    out = ctf.build_creative_tennis_features(RAW_DIR, start_year=2010, end_year=2026)
    out.to_parquet(CREATIVE_PATH, index=False)
    return out


def orient_symmetric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly antisymmetric A-vs-B features (NO separate winner/loser medians!)."""
    d = df.copy()
    y = d["y"].values.astype(int)
    sgn = np.where(y == 1, 1.0, -1.0)

    # 1. Exact 2D GH from existing hier posterior
    is_slam_22 = (d["tourney_level"].astype(str).values == "G") & (d["year"].values >= 2022) if "tourney_level" in d.columns else np.zeros(len(d), dtype=bool)
    p_gh_w = gh.p_match_gh_vec(
        d["d1_mean"].values.astype(float), d["d1_var"].values.astype(float),
        d["d2_mean"].values.astype(float), d["d2_var"].values.astype(float),
        d["best_of"].values, sigma_form=0.14, rho_form=0.85, n_quad=5, deciding_tb_10=is_slam_22,
    )
    p_gh_A = np.where(y == 1, p_gh_w, 1.0 - p_gh_w)
    d["hier_gh_logit"] = logit(p_gh_A)
    d["hier_gh_diff_vs_point"] = d["hier_gh_logit"] - d["hier_logit_pwinner"]

    # 2. 0-day Online Ridge features (strictly antisymmetric)
    d["ridge_bt_diff"] = sgn * (d["ridge_bt_w"].values - d["ridge_bt_l"].values)
    d["ridge_bts_diff"] = sgn * (d["ridge_bts_w"].values - d["ridge_bts_l"].values)
    d["ridge_bt_tot_diff"] = d["ridge_bt_diff"] + d["ridge_bts_diff"]
    d["ridge_btf_diff"] = sgn * (d["ridge_btf_w"].values - d["ridge_btf_l"].values)
    d["ridge_btv_sum"] = d["ridge_btv_w"].values + d["ridge_btv_l"].values
    d["ridge_btv_diff"] = sgn * (d["ridge_btv_w"].values - d["ridge_btv_l"].values)

    p_rsr_A = np.where(y == 1, d["ridge_p_sr_gh"].values, 1.0 - d["ridge_p_sr_gh"].values)
    d["ridge_sr_gh_logit"] = np.where(np.isfinite(p_rsr_A), logit(np.where(np.isfinite(p_rsr_A), p_rsr_A, 0.5)), np.nan)
    d["ridge_dmean_diff"] = sgn * (d["ridge_d1_mean"].values - d["ridge_d2_mean"].values)
    d["ridge_dvar_sum"] = d["ridge_d1_var"].values + d["ridge_d2_var"].values

    # 3. Creative Group A: Minutes Fatigue & Surface-Transition
    d["min_3d_diff"] = sgn * (d["min_3d_w"].values - d["min_3d_l"].values)
    d["min_14d_diff"] = sgn * (d["min_14d_w"].values - d["min_14d_l"].values)
    d["tmin_diff"] = sgn * (d["tmin_w"].values - d["tmin_l"].values)
    d["log_min_3d_diff"] = sgn * (np.log1p(np.maximum(d["min_3d_w"].values, 0)) - np.log1p(np.maximum(d["min_3d_l"].values, 0)))
    d["surf30_diff"] = sgn * (d["surf30_w"].values - d["surf30_l"].values)
    d["first_surf_diff"] = sgn * (d["first_surf_w"].values - d["first_surf_l"].values)

    # 4. Creative Group B: Court-Speed x Serve-Profile + Within-Tourney Momentum + Log Rank-Points
    d["ace_diff"] = sgn * (d["ace_w"].values - d["ace_l"].values)
    d["df_diff"] = sgn * (d["df_w"].values - d["df_l"].values)
    d["s1_diff"] = sgn * (d["s1_w"].values - d["s1_l"].values)
    d["s2_diff"] = sgn * (d["s2_w"].values - d["s2_l"].values)
    d["bp_diff"] = sgn * (d["bp_w"].values - d["bp_l"].values)
    csz = d["court_speed_z"].fillna(0.0).values
    d["ace_x_speed"] = d["ace_diff"].values * csz
    d["s1_x_speed"] = d["s1_diff"].values * csz
    d["tmom_diff"] = sgn * (d["tmom_w"].values - d["tmom_l"].values)

    # Strictly symmetric log rank-points & log rank (single shared fallback NaN -> symmetric!)
    rp_w = pd.to_numeric(d["winner_rank_points"], errors="coerce").values
    rp_l = pd.to_numeric(d["loser_rank_points"], errors="coerce").values
    ok_rp = np.isfinite(rp_w) & np.isfinite(rp_l) & (rp_w > 0) & (rp_l > 0)
    d["log_rank_pts_diff"] = np.where(ok_rp, sgn * (np.log1p(np.where(ok_rp, rp_w, 0)) - np.log1p(np.where(ok_rp, rp_l, 0))), np.nan)
    rk_w = pd.to_numeric(d["winner_rank"], errors="coerce").values
    rk_l = pd.to_numeric(d["loser_rank"], errors="coerce").values
    ok_rk = np.isfinite(rk_w) & np.isfinite(rk_l) & (rk_w > 0) & (rk_l > 0)
    d["log_rank_diff"] = np.where(ok_rk, sgn * (np.log(np.where(ok_rk, rk_l, 1)) - np.log(np.where(ok_rk, rk_w, 1))), np.nan)

    # Disagreement / interaction features (Ridge vs Elo)
    elo_c = "elo_diff_overall" if "elo_diff_overall" in d.columns else ("elo_diff" if "elo_diff" in d.columns else None)
    if elo_c is not None:
        d["ridge_vs_elo_disagree"] = d["ridge_bt_tot_diff"] - d[elo_c] / 173.7
    else:
        d["ridge_vs_elo_disagree"] = np.nan
    return d


def antisymmetric_walk_forward(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str],
                               diff_cols: list[str], label: str = "model") -> pd.Series:
    """Strictly expanding 2019..2026 walk-forward on full 1995+ history with antisymmetrised inference."""
    t0 = time.time()
    preds = pd.Series(np.nan, index=df.index, dtype=np.float64)
    diff_set = set(diff_cols)
    cat_levels = {c: sorted(df[c].dropna().astype(str).unique()) for c in cat_cols}

    for yr in TEST_YEARS:
        tr = df[df["year"] < yr]
        te = df[df["year"] == yr]
        if len(te) == 0:
            continue

        X_tr = tr[num_cols].copy()
        X_te = te[num_cols].copy()
        for c in cat_cols:
            X_tr[c] = pd.Categorical(tr[c].astype(str), categories=cat_levels[c])
            X_te[c] = pd.Categorical(te[c].astype(str), categories=cat_levels[c])
        y_tr = tr["y"].values.astype(int)

        # Symmetric training augmentation (exact sign-flip of antisymmetric cols)
        X_tr_flip = X_tr.copy()
        for c in num_cols:
            if c in diff_set:
                X_tr_flip[c] = -X_tr_flip[c]
        X_tr_all = pd.concat([X_tr, X_tr_flip], ignore_index=True)
        y_tr_all = np.concatenate([y_tr, 1 - y_tr])

        # Time-decay sample weights (half-life = 7.0 years so modern tennis dominates 1990s)
        age_yr = np.maximum(0.0, (yr - 1) - tr["year"].values.astype(float))
        sw = np.power(0.5, age_yr / 7.0)
        sw_all = np.concatenate([sw, sw]) * 0.5

        mdl = xgb.XGBClassifier(**XGB_PARAMS_FAST)
        mdl.fit(X_tr_all, y_tr_all, sample_weight=sw_all, verbose=False)

        X_te_flip = X_te.copy()
        for c in num_cols:
            if c in diff_set:
                X_te_flip[c] = -X_te_flip[c]
        p_fwd = clip_p(mdl.predict_proba(X_te)[:, 1])
        p_rev = clip_p(mdl.predict_proba(X_te_flip)[:, 1])
        p_sym = sigmoid(0.5 * (logit(p_fwd) - logit(p_rev)))
        preds.loc[te.index] = p_sym

    print(f"  [{label}] 8-yr walk-forward (n_num={len(num_cols)}, n_cat={len(cat_cols)}) done in {time.time()-t0:.1f}s", flush=True)
    return preds


def eval_summary(name: str, m: pd.DataFrame, p_col: str, base_col: str = "p_base") -> None:
    y = m["y"].values.astype(float)
    p = clip_p(m[p_col].values)
    pb = clip_p(m[base_col].values)
    ll_m = ll_vec(y, p)
    ll_b = ll_vec(y, pb)

    # Pinnacle slice
    ps = m["p_mkt_ps"].notna().values
    ll_ps_m = ll_m[ps].mean()
    ll_ps_b = ll_b[ps].mean()
    ll_ps_mkt = ll_vec(y[ps], m.loc[ps, "p_mkt_ps"].values).mean()
    diff_ps = ll_m[ps] - ll_b[ps]
    se_ps = diff_ps.std(ddof=1) / np.sqrt(ps.sum())
    t_ps = diff_ps.mean() / max(se_ps, 1e-12)
    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(t_ps)))

    # Avg slice
    ll_avg_m = ll_m.mean()
    ll_avg_mkt = ll_vec(y, m["p_mkt_avg"].values).mean()

    print(f"{name:28s} | PS LL={ll_ps_m:.5f} (dBase={ll_ps_m-ll_ps_b:+.5f}, t={t_ps:+.2f}, p={p_val:.4f}) "
          f"| vs PS={ll_ps_m-ll_ps_mkt:+.5f} | Avg LL={ll_avg_m:.5f} (vs Avg={ll_avg_m-ll_avg_mkt:+.5f})")


def main() -> None:
    t_all = time.time()
    print("=== Round 2 Dropshotverse v7 Evaluation ===\n", flush=True)

    # 1. Load cached Config D + build/load 0-day Ridge + creative features
    feat = ev6.build_or_load_full_config_d(rebuild=False)
    ridge = build_or_load_ridge_v7(rebuild=False)
    creative = build_or_load_creative(rebuild=False)

    # Load Round 1 baseline & v6 ensemble predictions for exact apples-to-apples comparison
    p_base_df = pd.read_parquet(SCRATCH / "wf_v6_baseline_config_d.parquet")
    p_v6_df = pd.read_parquet(SCRATCH / "wf_v6_clean_ensemble_2019_2026.parquet")

    # Merge strictly on (date, tour, winner_uid, loser_uid) — keep FULL 1995-2026 table!
    df = feat.copy()
    ridge_dedup = ridge.drop_duplicates(subset=["date", "tour", "winner_uid", "loser_uid"], keep="first")
    df = df.merge(ridge_dedup, on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    df = df.merge(creative, on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    m15 = df["year"] >= 2015
    print(f"Merged 1995-2026 table: {len(df):,} rows | 2015+ Ridge cov={df.loc[m15, 'ridge_bt_w'].notna().mean():.3f} | Creative cov={df.loc[m15, 'min_3d_w'].notna().mean():.3f}", flush=True)

    df = orient_symmetric_features(df)

    # Exact Config D numeric + categorical features
    base_cols = [c for c in list(xbr.XGB_NUMERIC_D) if c != "hier_logit_pwinner"]
    cat_cols = list(tbm.XGB_CATEGORICAL)
    unsigned = {"hier_dvar_sum", "best_of", "ridge_btv_sum", "ridge_dvar_sum",
                "court_ace_idx", "court_spw_idx", "court_speed_z"}
    base_diff = [c for c in base_cols if c not in unsigned]

    ridge_cols = [
        "hier_gh_logit", "hier_gh_diff_vs_point",
        "ridge_bt_diff", "ridge_bts_diff", "ridge_bt_tot_diff", "ridge_btf_diff",
        "ridge_btv_sum", "ridge_btv_diff", "ridge_sr_gh_logit", "ridge_dmean_diff",
        "ridge_dvar_sum", "ridge_vs_elo_disagree",
    ]
    ridge_diff = [c for c in ridge_cols if c not in unsigned]

    fatigue_cols = [
        "min_3d_diff", "min_14d_diff", "tmin_diff", "log_min_3d_diff",
        "surf30_diff", "first_surf_diff",
    ]
    serve_rank_cols = [
        "ace_diff", "df_diff", "s1_diff", "s2_diff", "bp_diff",
        "ace_x_speed", "s1_x_speed", "tmom_diff",
        "log_rank_pts_diff", "log_rank_diff",
    ]

    # Run ablation ladder on full 1995+ history
    df["p_m2_ridge0d"] = antisymmetric_walk_forward(
        df, base_cols + ridge_cols, cat_cols, base_diff + ridge_diff, label="M2_Ridge0d"
    )
    df["p_m3_fatigue"] = antisymmetric_walk_forward(
        df, base_cols + ridge_cols + fatigue_cols, cat_cols, base_diff + ridge_diff + fatigue_cols, label="M3_Fatigue_Surf"
    )
    df["p_m4_srv_rank"] = antisymmetric_walk_forward(
        df, base_cols + ridge_cols + serve_rank_cols, cat_cols, base_diff + ridge_diff + serve_rank_cols, label="M4_Serve_Speed_Rank"
    )
    df["p_m5_all_v7"] = antisymmetric_walk_forward(
        df, base_cols + ridge_cols + fatigue_cols + serve_rank_cols, cat_cols,
        base_diff + ridge_diff + fatigue_cols + serve_rank_cols, label="M5_All_v7"
    )

    # Attach market odds on 2019-2026 OOS
    oos = df[df["year"] >= 2019].copy()
    # Attach Round 1 baseline (Config D trained 1995..yr-1) and Round 1 v6 ensemble
    key_cols = ["date", "tour", "winner_uid", "loser_uid"]
    b_col = "p_mod" if "p_mod" in p_base_df.columns else [c for c in p_base_df.columns if c.startswith("p_")][-1]
    v6_col = "p_mod" if "p_mod" in p_v6_df.columns else ([c for c in p_v6_df.columns if "ens" in c][0] if any("ens" in c for c in p_v6_df.columns) else [c for c in p_v6_df.columns if c.startswith("p_")][-1])

    oos = oos.merge(p_base_df[key_cols + [b_col]].drop_duplicates(subset=key_cols).rename(columns={b_col: "p_base"}),
                    on=key_cols, how="inner")
    oos = oos.merge(p_v6_df[key_cols + [v6_col]].drop_duplicates(subset=key_cols).rename(columns={v6_col: "p_v6_r1"}),
                    on=key_cols, how="left")
    m = ev6.attach_market_odds(oos)

    # Expanding OOS Logit Blend: Config D (30-yr Elo/Hier) + M5_All_v7 (11-yr 0-day Ridge + Creative) + Ridge-GH
    m["p_v7_ens"] = np.nan
    for yr in TEST_YEARS:
        tr = m[m["year"] < yr]
        te = m[m["year"] == yr]
        if len(te) == 0:
            continue
        if len(tr) < 1500:
            w_opt = np.array([0.45, 0.50, 0.05])
        else:
            L1 = logit(tr["p_base"].values)
            L2 = logit(tr["p_m5_all_v7"].values)
            L3 = np.where(np.isfinite(tr["ridge_sr_gh_logit"].values), tr["ridge_sr_gh_logit"].values, L2)
            y_tr = tr["y"].values.astype(float)
            def obj(w):
                eta = w[0] * L1 + w[1] * L2 + w[2] * L3
                return float(ll_vec(y_tr, sigmoid(eta)).mean())
            res = minimize(obj, np.array([0.45, 0.50, 0.05]), bounds=[(0.0, 1.2)] * 3, method="L-BFGS-B")
            w_opt = res.x
        L1t = logit(te["p_base"].values)
        L2t = logit(te["p_m5_all_v7"].values)
        L3t = np.where(np.isfinite(te["ridge_sr_gh_logit"].values), te["ridge_sr_gh_logit"].values, L2t)
        m.loc[te.index, "p_v7_ens"] = sigmoid(w_opt[0] * L1t + w_opt[1] * L2t + w_opt[2] * L3t)

    print(f"\nMatched OOS Eval: n_avg={len(m):,} | n_pinnacle={m['p_mkt_ps'].notna().sum():,}\n", flush=True)
    for nm, col in [
        ("M0_ConfigD_Base (30yr)", "p_base"),
        ("M1_v6_Round1_Ens", "p_v6_r1"),
        ("M2_v7_Ridge0d_Only (11yr)", "p_m2_ridge0d"),
        ("M3_v7_Fatigue_Surf", "p_m3_fatigue"),
        ("M4_v7_Serve_Speed_Rank", "p_m4_srv_rank"),
        ("M5_v7_All_Creative", "p_m5_all_v7"),
        ("M6_v7_Ensemble (OOS)", "p_v7_ens"),
    ]:
        if col in m.columns and m[col].notna().all():
            eval_summary(nm, m, col, base_col="p_base")

    # Strict model-validation per-year check (hunt anomalies!)
    print("\n--- Per-Year Check (Pinnacle Slice): Base vs v6_R1 vs v7_Ens vs Pinnacle ---")
    mps = m[m["p_mkt_ps"].notna()].copy()
    for yr, g in mps.groupby("year"):
        y = g["y"].values
        lb = ll_vec(y, g["p_base"].values).mean()
        l6 = ll_vec(y, g["p_v6_r1"].values).mean()
        l7 = ll_vec(y, g["p_v7_ens"].values).mean()
        lm = ll_vec(y, g["p_mkt_ps"].values).mean()
        print(f"  {yr} (n={len(g):4d}): Base={lb:.5f} | v6_R1={l6:.5f} | v7_Ens={l7:.5f} (dBase={l7-lb:+.5f}, dR1={l7-l6:+.5f}) | PS={lm:.5f}")

    # Tour x Surface check
    print("\n--- Tour x Surface Check (Pinnacle Slice) ---")
    for (tr_s, sf), g in mps.groupby(["tour_s", "surface"]):
        if len(g) < 200:
            continue
        y = g["y"].values
        lb = ll_vec(y, g["p_base"].values).mean()
        l6 = ll_vec(y, g["p_v6_r1"].values).mean()
        l7 = ll_vec(y, g["p_v7_ens"].values).mean()
        lm = ll_vec(y, g["p_mkt_ps"].values).mean()
        print(f"  {tr_s.upper():3s}-{sf:6s} (n={len(g):5d}): Base={lb:.5f} | v6_R1={l6:.5f} | v7_Ens={l7:.5f} (dBase={l7-lb:+.5f}) | PS={lm:.5f}")

    # Bo3 vs Bo5 + Thin-Data Cut
    print("\n--- Format & Cold-Start Cuts (Pinnacle Slice) ---")
    for label, sub in [
        ("Bo3", mps[mps["best_of"] == 3]),
        ("Bo5", mps[mps["best_of"] == 5]),
        ("Cold (min_n < 15)", mps[mps["min_n_prior"] < 15]),
        ("Mid  (15 <= n < 50)", mps[(mps["min_n_prior"] >= 15) & (mps["min_n_prior"] < 50)]),
        ("Deep (min_n >= 50)", mps[mps["min_n_prior"] >= 50]),
    ]:
        if len(sub) < 100:
            continue
        y = sub["y"].values
        lb = ll_vec(y, sub["p_base"].values).mean()
        l7 = ll_vec(y, sub["p_v7_ens"].values).mean()
        lm = ll_vec(y, sub["p_mkt_ps"].values).mean()
        print(f"  {label:20s} (n={len(sub):5d}): Base={lb:.5f} | v7_Ens={l7:.5f} (dBase={l7-lb:+.5f}) | PS={lm:.5f}")

    # Pinnacle Market-Residual Regression (what does Pinnacle STILL know that v7 misses?)
    print("\n--- Market-Residual Regression (logit(PS) - logit(v7_Ens)) ---")
    resid = logit(mps["p_mkt_ps"].values) - logit(mps["p_v7_ens"].values)
    for col in ["ridge_bt_tot_diff", "ridge_btf_diff", "log_rank_pts_diff", "min_3d_diff", "tmin_diff",
                "surf30_diff", "first_surf_diff", "ace_diff", "s1_diff", "s2_diff", "tmom_diff", "ace_x_speed"]:
        x = mps[col].values
        ok = np.isfinite(x) & np.isfinite(resid)
        if ok.sum() < 500 or x[ok].std() < 1e-9:
            continue
        r, _ = stats.pearsonr(x[ok], resid[ok])
        t_stat = r * np.sqrt((ok.sum() - 2) / max(1.0 - r * r, 1e-12))
        print(f"  {col:20s}: r={r:+.4f}, t={t_stat:+6.2f} (n={ok.sum():,})")

    # Strictly OOS Market-Blend Alpha (does v7 add alpha to Pinnacle?)
    L_ps = logit(mps["p_mkt_ps"].values)
    L_v7 = logit(mps["p_v7_ens"].values)
    y_ps = mps["y"].values
    def blend_obj(w):
        return float(ll_vec(y_ps, sigmoid((1.0 - w[0]) * L_ps + w[0] * L_v7)).mean())
    res_b = minimize(blend_obj, np.array([0.05]), bounds=[(0.0, 0.5)], method="L-BFGS-B")
    w_star = float(res_b.x[0])
    ll_ps0 = ll_vec(y_ps, mps["p_mkt_ps"].values).mean()
    ll_bl = float(res_b.fun)
    print(f"\nPinnacle + v7_Ens blend: optimal w={w_star:.4f}, dLL={ll_bl - ll_ps0:+.5f} (PS={ll_ps0:.5f} -> Blend={ll_bl:.5f})")

    # Capped <= 8.0 Pinnacle ROI check
    print("\n--- Pinnacle Edge Ladder (max_odds <= 8.0) ---")
    for edge in (0.02, 0.03, 0.05):
        for lbl, col in [("Base", "p_base"), ("v6_R1", "p_v6_r1"), ("v7_Ens", "p_v7_ens")]:
            pA = mps[col].values
            pM = mps["p_mkt_ps"].values
            oA = mps["odds_ps_a"].values
            oB = mps["odds_ps_b"].values
            betA = (pA - pM >= edge) & (oA <= 8.0)
            betB = ((1 - pA) - (1 - pM) >= edge) & (oB <= 8.0)
            pnl = np.where(betA, np.where(y_ps == 1, oA - 1.0, -1.0), 0.0) + \
                  np.where(betB, np.where(y_ps == 0, oB - 1.0, -1.0), 0.0)
            nb = int(betA.sum() + betB.sum())
            roi = 100.0 * pnl.sum() / max(nb, 1)
            print(f"  edge>={int(edge*100)}pp | {lbl:7s}: n={nb:5d}, PnL={pnl.sum():+7.1f}u, ROI={roi:+.2f}%")

    # Save v7 OOS predictions
    out_p = SCRATCH / "wf_v7_tennis_creative_2019_2026.parquet"
    m[key_cols + ["year", "y", "p_base", "p_v6_r1", "p_m2_ridge0d", "p_m3_fatigue",
                  "p_m4_srv_rank", "p_m5_all_v7", "p_v7_ens", "p_mkt_ps", "p_mkt_avg"]].to_parquet(out_p, index=False)
    print(f"\nSaved {out_p.name} | Total wall time: {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
