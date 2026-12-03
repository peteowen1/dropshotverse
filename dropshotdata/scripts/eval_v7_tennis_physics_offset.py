"""Tennis v7 Physics-Offset Residual Model (strictly expanding OOS 2019-2026).

In Round 2, burying log_rank_pts_diff (Pinnacle residual t=+23.84), min_3d_diff
(t=-11.13), tmin_diff (t=-10.21), and surf30_diff (t=+8.93) inside 47 XGBoost
tree features diluted their signal. Here we test a clean, heavily L2-regularized
logistic & shallow-tree offset model trained directly ON TOP of logit(v6_R1) /
logit(Ridge0d) strictly expanding year-by-year (2019..2026, zero market inputs!).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from scipy.optimize import minimize

SCRATCH = Path("C:/dev/dropshotverse/dropshotdata/tune_scratch")

clip = lambda x: np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)
lgt = lambda x: np.log(clip(x) / (1.0 - clip(x)))
sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
ll = lambda y, x: -(y * np.log(clip(x)) + (1.0 - y) * np.log(1.0 - clip(x)))


def main() -> None:
    t0 = time.time()
    # Load cached 2019-2026 OOS predictions + cached 0-day Ridge + cached creative features
    v7 = pd.read_parquet(SCRATCH / "wf_v7_tennis_creative_2019_2026.parquet")
    base_df = pd.read_parquet(SCRATCH / "wf_v6_baseline_config_d.parquet")
    ridge = pd.read_parquet(SCRATCH / "ridge_tennis_v7_0day_2015_2026.parquet")
    creat = pd.read_parquet(SCRATCH / "creative_tennis_features_2010_2026.parquet")

    keys = ["date", "tour", "winner_uid", "loser_uid"]
    m = v7.merge(
        base_df[keys + ["p_mod", "odds_ps_a", "odds_ps_b"]].drop_duplicates(keys).rename(columns={"p_mod": "p_base_fix"}),
        on=keys, how="inner"
    )
    m = m.merge(ridge.drop_duplicates(keys), on=keys, how="left")
    m = m.merge(creat.drop_duplicates(keys), on=keys, how="left")

    y = m["y"].values.astype(float)
    sgn = np.where(y == 1.0, 1.0, -1.0)

    # Strictly symmetric antisymmetric features (single shared fallback 0.0 when NaN -> symmetric!)
    m["ridge_bt_tot_diff"] = sgn * ((m["ridge_bt_w"] + m["ridge_bts_w"]) - (m["ridge_bt_l"] + m["ridge_bts_l"]))
    m["ridge_btf_diff"] = sgn * (m["ridge_btf_w"] - m["ridge_btf_l"])
    p_sr_A = np.where(y == 1.0, m["ridge_p_sr_gh"].values, 1.0 - m["ridge_p_sr_gh"].values)
    m["ridge_sr_gh_logit"] = np.where(np.isfinite(p_sr_A), lgt(np.where(np.isfinite(p_sr_A), p_sr_A, 0.5)), 0.0)

    m["min_3d_diff"] = sgn * (m["min_3d_w"] - m["min_3d_l"])
    m["tmin_diff"] = sgn * (m["tmin_w"] - m["tmin_l"])
    m["surf30_diff"] = sgn * (m["surf30_w"] - m["surf30_l"])
    m["first_surf_diff"] = sgn * (m["first_surf_w"] - m["first_surf_l"])

    rp_w = pd.to_numeric(m["winner_rank_points"], errors="coerce").values
    rp_l = pd.to_numeric(m["loser_rank_points"], errors="coerce").values
    ok_rp = np.isfinite(rp_w) & np.isfinite(rp_l) & (rp_w > 0) & (rp_l > 0)
    m["log_rank_pts_diff"] = np.where(ok_rp, sgn * (np.log1p(np.where(ok_rp, rp_w, 0)) - np.log1p(np.where(ok_rp, rp_l, 0))), 0.0)

    s2_w = m["s2_w"].values; s2_l = m["s2_l"].values
    ok_s2 = np.isfinite(s2_w) & np.isfinite(s2_l)
    m["s2_diff"] = np.where(ok_s2, sgn * (np.where(ok_s2, s2_w, 0) - np.where(ok_s2, s2_l, 0)), 0.0)

    # Anchor logit = clean blend of v6_R1 + M3_Fatigue
    m["L_v6"] = lgt(m["p_v6_r1"].values)
    m["L_m3"] = lgt(m["p_m3_fatigue"].values)
    m["L_base"] = lgt(m["p_base_fix"].values)

    # Strictly expanding OOS evaluation across 2020..2026 (train on strictly prior OOS years < yr!)
    # (2019 has no prior OOS years -> falls back to 0.75*L_v6 + 0.25*L_m3)
    res_cols = [
        "L_v6", "L_m3", "ridge_bt_tot_diff", "ridge_btf_diff", "ridge_sr_gh_logit",
        "log_rank_pts_diff", "min_3d_diff", "tmin_diff", "surf30_diff", "first_surf_diff", "s2_diff"
    ]

    p_l2_offset = np.full(len(m), np.nan)
    p_l2_rank_fat = np.full(len(m), np.nan)
    p_xgb_offset = np.full(len(m), np.nan)

    for yr in range(2019, 2027):
        tr = m["year"].values < yr
        te = m["year"].values == yr
        if not te.any():
            continue
        if tr.sum() < 2000:
            p_l2_offset[te] = sig(0.75 * m.loc[te, "L_v6"].values + 0.25 * m.loc[te, "L_m3"].values)
            p_l2_rank_fat[te] = p_l2_offset[te]
            p_xgb_offset[te] = p_l2_offset[te]
            continue

        # Standardize auxiliary residuals using train-only SD (zero mean preserved for exact antisymmetry!)
        aux_full = res_cols[2:]
        aux_lean = ["ridge_bt_tot_diff", "log_rank_pts_diff", "min_3d_diff", "tmin_diff", "surf30_diff", "first_surf_diff"]

        def fit_l2_sym(aux_names: list[str], lam: float = 25.0) -> np.ndarray:
            Xtr_a = m.loc[tr, aux_names].fillna(0.0).values
            Xte_a = m.loc[te, aux_names].fillna(0.0).values
            sd = np.maximum(Xtr_a.std(axis=0), 1e-6)
            Xtr = np.column_stack([m.loc[tr, "L_v6"].values, m.loc[tr, "L_m3"].values, Xtr_a / sd])
            Xte = np.column_stack([m.loc[te, "L_v6"].values, m.loc[te, "L_m3"].values, Xte_a / sd])
            yt = y[tr]
            # Antisymmetric zero-intercept L2 logistic regression anchored near [0.75, 0.25, 0, ...]
            w0 = np.zeros(Xtr.shape[1]); w0[0] = 0.75; w0[1] = 0.25
            pen_mask = np.ones(Xtr.shape[1]); pen_mask[:2] = 0.05  # tiny shrinkage on base logits
            def obj(w):
                eta = Xtr @ w
                nll = ll(yt, sig(eta)).mean()
                reg = 0.5 * lam / len(yt) * np.sum(pen_mask * (w - w0) ** 2)
                return float(nll + reg)
            res = minimize(obj, w0, method="BFGS")
            if yr == 2025:
                print(f"  [2025 coefs {len(aux_names)}f]: " + ", ".join(f"{n}={v:+.4f}" for n, v in zip(["L_v6", "L_m3"] + aux_names, res.x)))
            return sig(Xte @ res.x)

        p_l2_offset[te] = fit_l2_sym(aux_full, lam=40.0)
        p_l2_rank_fat[te] = fit_l2_sym(aux_lean, lam=40.0)

        # Shallow XGBoost residual using base_margin = 0.75*L_v6 + 0.25*L_m3
        bm_tr = 0.75 * m.loc[tr, "L_v6"].values + 0.25 * m.loc[tr, "L_m3"].values
        bm_te = 0.75 * m.loc[te, "L_v6"].values + 0.25 * m.loc[te, "L_m3"].values
        Xtr_x = m.loc[tr, aux_full].values
        Xte_x = m.loc[te, aux_full].values
        # Mirror symmetrically
        Xtr_all = np.vstack([Xtr_x, -Xtr_x])
        ytr_all = np.concatenate([y[tr], 1.0 - y[tr]])
        bm_all = np.concatenate([bm_tr, -bm_tr])
        dtr = xgb.DMatrix(Xtr_all, label=ytr_all, base_margin=bm_all)
        dte1 = xgb.DMatrix(Xte_x, base_margin=bm_te)
        dte2 = xgb.DMatrix(-Xte_x, base_margin=-bm_te)
        bst = xgb.train(
            {"objective": "binary:logistic", "max_depth": 2, "eta": 0.02, "subsample": 0.8,
             "min_child_weight": 80, "lambda": 25.0, "alpha": 2.0, "tree_method": "hist", "nthread": 8},
            dtr, num_boost_round=120, verbose_eval=False
        )
        p1 = clip(bst.predict(dte1)); p2 = clip(bst.predict(dte2))
        p_xgb_offset[te] = sig(0.5 * (lgt(p1) - lgt(p2)))

    m["p_l2_full"] = p_l2_offset
    m["p_l2_lean"] = p_l2_rank_fat
    m["p_xgb_off"] = p_xgb_offset

    # Evaluate on 2020-2026 strictly OOS (where residual head actually trains on prior OOS years!)
    eval_m = m[m["year"] >= 2020].copy()
    ps = eval_m["p_mkt_ps"].notna().values
    y_ps = eval_m.loc[ps, "y"].values
    y_av = eval_m["y"].values
    ll_b_ps = ll(y_ps, eval_m.loc[ps, "p_base_fix"].values)
    ll_6_ps = ll(y_ps, eval_m.loc[ps, "p_v6_r1"].values)
    ll_k_ps = ll(y_ps, eval_m.loc[ps, "p_mkt_ps"].values)

    print(f"\n================ TENNIS v7 PHYSICS-OFFSET RESIDUAL (2020-2026 OOS, n_PS={ps.sum():,}, n_Avg={len(eval_m):,}) ================")
    for nm, col in [
        ("M0_ConfigD_Base", "p_base_fix"),
        ("M1_v6_Round1_Ens", "p_v6_r1"),
        ("M3_v7_Fatigue_1seed", "p_m3_fatigue"),
        ("R1_L2_Offset_Lean", "p_l2_lean"),
        ("R2_L2_Offset_Full", "p_l2_full"),
        ("R3_XGB_BaseMargin", "p_xgb_off"),
    ]:
        la = ll(y_ps, eval_m.loc[ps, col].values)
        lav = ll(y_av, eval_m[col].values)
        db = la - ll_b_ps; d6 = la - ll_6_ps
        tb = db.mean() / max(db.std(ddof=1) / np.sqrt(len(db)), 1e-12)
        t6 = d6.mean() / max(d6.std(ddof=1) / np.sqrt(len(d6)), 1e-12)
        print(f"{nm:22s} | PS={la.mean():.5f} (dBase={db.mean():+.5f} t={tb:+.2f} | dR1={d6.mean():+.5f} t={t6:+.2f} | vsPS={la.mean()-ll_k_ps.mean():+.5f}) | Avg={lav.mean():.5f}")

    # Check Pinnacle capped <= 8.0 ROI on R1_L2_Offset_Lean vs M1_v6_Round1_Ens
    mps = eval_m[ps]
    print("\n--- Pinnacle Closing ROI (2020-2026, max_odds <= 8.0) ---")
    for edge in (0.03, 0.05):
        for lbl, col in [("v6_R1", "p_v6_r1"), ("R1_L2_Lean", "p_l2_lean"), ("R2_L2_Full", "p_l2_full")]:
            pA = mps[col].values; pM = mps["p_mkt_ps"].values
            oA = mps["odds_ps_a"].values; oB = mps["odds_ps_b"].values
            bA = (pA - pM >= edge) & (oA <= 8.0)
            bB = ((1 - pA) - (1 - pM) >= edge) & (oB <= 8.0)
            pnl = np.where(bA, np.where(y_ps == 1, oA - 1, -1), 0) + np.where(bB, np.where(y_ps == 0, oB - 1, -1), 0)
            nb = int(bA.sum() + bB.sum())
            print(f"  edge>={int(edge*100)}pp | {lbl:10s}: n={nb:5d}, PnL={pnl.sum():+7.1f}u, ROI={100*pnl.sum()/max(nb,1):+.2f}%")

    # Save best predictions for Betfair 2026 comparison!
    m.to_parquet(SCRATCH / "wf_v7_tennis_physics_offset_2019_2026.parquet", index=False)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
