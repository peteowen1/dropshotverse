"""Train & Freeze Production Dropshotverse v7.2 R1_L2_Offset_Lean Model Bundle.

Produces `dropshotdata/blog/v7_r1_lean_models/`:
  - v6_gh_s{0,1,2}.ubj       (3-seed Config D + 2D GH sigma=0.22)
  - v6_offset_s{0,1,2}.ubj   (3-seed Config D + 10 Ridge cols + physics base_margin)
  - m3_fatigue_s0.ubj        (1-seed hist Config D + 12 0-day Ridge/GH + 6 fatigue/surface cols)
  - meta.json                (exact feature lists, cat_levels, signed cols, R1_L2_Offset_Lean w_std & sd)

With `--verify-2026`, first trains strictly on `< 2026` and checks 2026 Pinnacle Closing
OOS LL parity against `wf_v7_tennis_physics_offset_2019_2026.parquet` (`p_l2_lean`) before
training and saving the full 1995-2026 production bundle.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common
import eval_v7_tennis_creative as ev7c
import eval_walk_forward_v6 as ev6
import tennis_physics_gh as gh
import train_best_model as tbm
import xgb_bt_rating as xbr

DD = _common.DD
SCRATCH = _common.SCRATCH
BUNDLE_DIR = DD / "blog" / "v7_r1_lean_models"

AUX_LEAN = [
    "ridge_bt_tot_diff",
    "log_rank_pts_diff",
    "min_3d_diff",
    "tmin_diff",
    "surf30_diff",
    "first_surf_diff",
]


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _lgt(x: np.ndarray) -> np.ndarray:
    c = _clip(x)
    return np.log(c / (1.0 - c))


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ll(y: np.ndarray, p: np.ndarray) -> float:
    c = _clip(p)
    return float(-np.mean(y * np.log(c) + (1.0 - y) * np.log(1.0 - c)))


def load_full_training_table() -> tuple[pd.DataFrame, dict]:
    """Load and merge exact 1995-2026 Config D + 0-day Ridge + Creative features."""
    feat = ev6.build_or_load_full_config_d(rebuild=False)
    ridge = pd.read_parquet(SCRATCH / "ridge_tennis_v7_0day_2015_2026.parquet").drop_duplicates(
        subset=["date", "tour", "winner_uid", "loser_uid"], keep="first"
    )
    creat = pd.read_parquet(SCRATCH / "creative_tennis_features_2010_2026.parquet").drop_duplicates(
        subset=["date", "tour", "winner_uid", "loser_uid"], keep="first"
    )

    df = feat.merge(ridge, on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    df = df.merge(creat, on=["date", "tour", "winner_uid", "loser_uid"], how="left")

    # Add 2D GH sigma=0.22 (exact v6_gh / v6_offset feature)
    df = ev6.add_gh_features(df, sigma_form=0.22, rho_form=0.85)

    # Add M3 creative symmetric features (includes hier_gh_logit @ sigma=0.14, ridge_*, fatigue_*, log_rank_pts_diff)
    df = ev7c.orient_symmetric_features(df)

    # Exact v6_offset ridge feature names matching eval_walk_forward_v6.py
    df["ridge_bt_tempered"] = df["ridge_bt_tot_diff"] / np.sqrt(
        1.0 + 1.5 * np.maximum(0.0, df["ridge_btv_sum"].fillna(0.5))
    )
    df["ridge_sr_logit_gh"] = df["ridge_sr_gh_logit"]
    df["ridge_sr_dmean_diff"] = df["ridge_dmean_diff"]
    df["ridge_sr_dvar_sum"] = df["ridge_dvar_sum"]

    base_num = list(xbr.XGB_NUMERIC_D)
    cat_cols = list(tbm.XGB_CATEGORICAL)
    cat_levels = {c: sorted(df[c].dropna().astype(str).unique()) for c in cat_cols}

    v6_gh_num = [c for c in base_num if c != "hier_logit_pwinner"] + ["hier_logit_gh"]
    v6_off_num = v6_gh_num + [
        "ridge_bt_diff", "ridge_bts_diff", "ridge_bt_tot_diff",
        "ridge_btf_diff", "ridge_btv_sum", "ridge_btv_diff",
        "ridge_bt_tempered", "ridge_sr_logit_gh", "ridge_sr_dmean_diff", "ridge_sr_dvar_sum",
    ]
    m3_num = (
        [c for c in base_num if c != "hier_logit_pwinner"]
        + [
            "hier_gh_logit", "hier_gh_diff_vs_point",
            "ridge_bt_diff", "ridge_bts_diff", "ridge_bt_tot_diff", "ridge_btf_diff",
            "ridge_btv_sum", "ridge_btv_diff", "ridge_sr_gh_logit", "ridge_dmean_diff",
            "ridge_dvar_sum", "ridge_vs_elo_disagree",
        ]
        + ["min_3d_diff", "min_14d_diff", "tmin_diff", "log_min_3d_diff", "surf30_diff", "first_surf_diff"]
    )
    unsigned = {
        "hier_dvar_sum", "best_of", "ridge_btv_sum", "ridge_sr_dvar_sum",
        "ridge_dvar_sum", "court_ace_idx", "court_spw_idx", "court_speed_z",
    }
    spec = {
        "cat_cols": cat_cols,
        "cat_levels": cat_levels,
        "unsigned": sorted(unsigned),
        "v6_gh_num": v6_gh_num,
        "v6_off_num": v6_off_num,
        "m3_num": m3_num,
    }
    return df, spec


def _prep_X(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], cat_levels: dict[str, list[str]]) -> pd.DataFrame:
    X = df[num_cols].copy()
    for c in cat_cols:
        X[c] = pd.Categorical(df[c].astype(str), categories=cat_levels[c])
    return X


def fit_arms(tr: pd.DataFrame, spec: dict, ref_date: pd.Timestamp) -> dict[str, list[xgb.Booster]]:
    """Fit exact v6_gh (3 seeds), v6_offset (3 seeds), and m3_fatigue (1 seed)."""
    cat_cols = spec["cat_cols"]
    cat_levels = spec["cat_levels"]
    unsigned = set(spec["unsigned"])
    y_tr = tr["y"].values.astype(float)
    age_yrs = np.maximum(0.0, (ref_date - tr["date"]).dt.days.values / 365.25)
    w_rec = np.power(0.5, age_yrs / 7.0)

    # 1. v6_gh (3 seeds, unweighted 1995+)
    X_gh = _prep_X(tr, spec["v6_gh_num"], cat_cols, cat_levels)
    dtr_gh = xgb.DMatrix(X_gh, label=y_tr, enable_categorical=True)
    p_gh = {**tbm.XGB_BASE_PARAMS, "nthread": 8}
    gh_mods = [xgb.train({**p_gh, "seed": s}, dtr_gh, num_boost_round=tbm.NUM_BOOST_ROUND) for s in range(3)]

    # 2. v6_offset (3 seeds, 7-yr recency, 2x symmetric mirror, physics base_margin)
    X_off = _prep_X(tr, spec["v6_off_num"], cat_cols, cat_levels)
    s_off = [c for c in spec["v6_off_num"] if c not in unsigned]
    X_off_fit = pd.concat([X_off, ev6.make_swapped_X(X_off, s_off)], ignore_index=True)
    y_fit = np.concatenate([y_tr, 1.0 - y_tr])
    w_fit = np.concatenate([w_rec, w_rec]) * 0.5
    bm_tr = np.where(
        np.isfinite(tr["ridge_sr_logit_gh"].values),
        0.5 * tr["ridge_sr_logit_gh"].values + 0.5 * tr["hier_logit_gh"].values,
        tr["hier_logit_gh"].values,
    )
    bm_tr = np.clip(np.nan_to_num(bm_tr, 0.0), -5.0, 5.0)
    bm_fit = np.concatenate([bm_tr, -bm_tr])
    dtr_off = xgb.DMatrix(X_off_fit, label=y_fit, weight=w_fit, base_margin=bm_fit, enable_categorical=True)
    p_off = {**tbm.XGB_BASE_PARAMS, "reg_lambda": 5.0, "min_child_weight": 15.0, "nthread": 8}
    off_mods = [xgb.train({**p_off, "seed": s}, dtr_off, num_boost_round=1800) for s in range(3)]

    # 3. m3_fatigue (1 seed hist, 7-yr recency, 2x symmetric mirror)
    X_m3 = _prep_X(tr, spec["m3_num"], cat_cols, cat_levels)
    s_m3 = [c for c in spec["m3_num"] if c not in unsigned]
    X_m3_fit = pd.concat([X_m3, ev6.make_swapped_X(X_m3, s_m3)], ignore_index=True)
    dtr_m3 = xgb.DMatrix(X_m3_fit, label=y_fit, weight=w_fit, enable_categorical=True)
    p_m3 = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_depth": 4,
        "eta": 0.025,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 25.0,
        "reg_lambda": 2.0,
        "reg_alpha": 0.2,
        "nthread": 8,
        "seed": 42,
    }
    m3_mods = [xgb.train(p_m3, dtr_m3, num_boost_round=700)]
    return {"v6_gh": gh_mods, "v6_offset": off_mods, "m3_fatigue": m3_mods}


def fit_l2_head(max_year: int) -> tuple[list[float], list[float]]:
    """Fit exact R1_L2_Offset_Lean zero-intercept L2 logistic weights on strictly OOS wf parquet."""
    wf = pd.read_parquet(SCRATCH / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    sub = wf[wf["year"] <= max_year].copy()
    X_a = sub[AUX_LEAN].fillna(0.0).values.astype(np.float64)
    sd = np.maximum(X_a.std(axis=0), 1e-6)
    X = np.column_stack([sub["L_v6"].values, sub["L_m3"].values, X_a / sd])
    yt = sub["y"].values.astype(np.float64)
    w0 = np.zeros(X.shape[1])
    w0[0] = 0.75
    w0[1] = 0.25
    pen = np.ones(X.shape[1])
    pen[:2] = 0.05

    def obj(w: np.ndarray) -> float:
        p = _sig(X @ w)
        nll = _ll(yt, p)
        reg = 0.5 * 40.0 / len(yt) * float(np.sum(pen * (w - w0) ** 2))
        return nll + reg

    res = minimize(obj, w0, method="BFGS")
    return [float(v) for v in res.x], [float(v) for v in sd]


def predict_arms_and_lean(te: pd.DataFrame, arms: dict, spec: dict, w_std: list[float], sd: list[float]) -> np.ndarray:
    cat_cols = spec["cat_cols"]
    cat_levels = spec["cat_levels"]
    unsigned = set(spec["unsigned"])

    def _sym_logit(models: list[xgb.Booster], num_cols: list[str], bm: np.ndarray | None = None) -> np.ndarray:
        X = _prep_X(te, num_cols, cat_cols, cat_levels)
        sc = [c for c in num_cols if c not in unsigned]
        Xs = ev6.make_swapped_X(X, sc)
        if bm is not None:
            dfwd = xgb.DMatrix(X, base_margin=bm, enable_categorical=True)
            drev = xgb.DMatrix(Xs, base_margin=-bm, enable_categorical=True)
        else:
            dfwd = xgb.DMatrix(X, enable_categorical=True)
            drev = xgb.DMatrix(Xs, enable_categorical=True)
        lgs = [0.5 * (m.predict(dfwd, output_margin=True) - m.predict(drev, output_margin=True)) for m in models]
        return np.mean(lgs, axis=0)

    L_gh = _sym_logit(arms["v6_gh"], spec["v6_gh_num"])
    bm = np.where(
        np.isfinite(te["ridge_sr_logit_gh"].values),
        0.5 * te["ridge_sr_logit_gh"].values + 0.5 * te["hier_logit_gh"].values,
        te["hier_logit_gh"].values,
    )
    bm = np.clip(np.nan_to_num(bm, 0.0), -5.0, 5.0)
    L_off = _sym_logit(arms["v6_offset"], spec["v6_off_num"], bm=bm)
    L_v6 = 0.45 * L_gh + 0.55 * L_off
    L_m3 = _sym_logit(arms["m3_fatigue"], spec["m3_num"])

    X_a = te[AUX_LEAN].fillna(0.0).values.astype(np.float64)
    X_lin = np.column_stack([L_v6, L_m3, X_a / np.asarray(sd, dtype=np.float64)])
    return _sig(X_lin @ np.asarray(w_std, dtype=np.float64))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-2026", action="store_true", help="Verify strict 2026 OOS parity before saving full 1995-2026 bundle.")
    args = ap.parse_args()

    t0 = time.time()
    print("=== Training Dropshotverse v7.2 R1_L2_Offset_Lean Production Bundle ===", flush=True)
    df, spec = load_full_training_table()
    print(f"Loaded {len(df):,} matches ({df['year'].min()}-{df['year'].max()}) in {time.time()-t0:.1f}s", flush=True)

    if args.verify_2026:
        t_v = time.time()
        tr25 = df[df["year"] < 2026].copy()
        te26 = df[df["year"] == 2026].copy()
        wf26 = pd.read_parquet(SCRATCH / "wf_v7_tennis_physics_offset_2019_2026.parquet")
        wf26 = wf26[(wf26["year"] == 2026) & wf26["p_mkt_ps"].notna()].copy()
        keys = ["date", "tour", "winner_uid", "loser_uid"]
        te26_m = te26.merge(wf26[keys + ["p_l2_lean", "p_mkt_ps"]], on=keys, how="inner")
        arms25 = fit_arms(tr25, spec, ref_date=pd.Timestamp("2026-01-01"))
        w25, sd25 = fit_l2_head(max_year=2025)
        p_bundle = predict_arms_and_lean(te26_m, arms25, spec, w25, sd25)
        y26 = te26_m["y"].values.astype(float)
        ll_bun = _ll(y26, p_bundle)
        ll_ref = _ll(y26, te26_m["p_l2_lean"].values)
        ll_ps = _ll(y26, te26_m["p_mkt_ps"].values)
        max_abs = float(np.max(np.abs(p_bundle - te26_m["p_l2_lean"].values)))
        print(
            f"[VERIFY 2026 OOS n={len(te26_m):,}] Bundle LL={ll_bun:.5f} vs Ref R1_L2_Lean LL={ll_ref:.5f} "
            f"(dLL={ll_bun-ll_ref:+.5f}, max|dp|={max_abs:.4f}) | PS Close={ll_ps:.5f} ({time.time()-t_v:.1f}s)",
            flush=True,
        )
        if abs(ll_bun - ll_ref) > 0.0025:
            raise SystemExit(f"Parity check FAILED: |dLL|={abs(ll_bun - ll_ref):.5f} > 0.0025")

    t_f = time.time()
    max_dt = pd.Timestamp(df["date"].max())
    arms_full = fit_arms(df, spec, ref_date=max_dt + pd.Timedelta(days=1))
    w_full, sd_full = fit_l2_head(max_year=2026)

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    model_files: dict[str, list[str]] = {}
    for arm_name, mods in arms_full.items():
        fnames = []
        for idx, bst in enumerate(mods):
            fn = f"{arm_name}_s{idx}.ubj"
            bst.save_model(str(BUNDLE_DIR / fn))
            fnames.append(fn)
        model_files[arm_name] = fnames

    meta = {
        "model_version": "v7.2_r1_lean",
        "trained_through": max_dt.strftime("%Y-%m-%d"),
        "n_train_matches": int(len(df)),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "models": model_files,
        "aux_lean": AUX_LEAN,
        "w_std": w_full,
        "sd": sd_full,
        "v6_blend_weights": {"v6_gh": 0.45, "v6_offset": 0.55},
        **spec,
    }
    (BUNDLE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in BUNDLE_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    print(f"Saved frozen R1_L2_Offset_Lean bundle -> {BUNDLE_DIR} ({total_mb:.2f} MB) in {time.time()-t_f:.1f}s", flush=True)
    print("  L2 head weights:", ", ".join(f"{n}={v:+.5f}" for n, v in zip(["L_v6", "L_m3"] + AUX_LEAN, w_full)))


if __name__ == "__main__":
    main()
