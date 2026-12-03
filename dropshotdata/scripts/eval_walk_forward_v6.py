"""Config-D-faithful expanding walk-forward OOS & Market-Residual Diagnostic Suite.

Applies C:/dev/MODELING-PLAYBOOK.md to dropshotverse:
  - Builds/caches exact Config D features for 1995-2026 (including set_elo,
    game_elo, recent_load_diff, keep_all, and full 1995-2026 hier posterior).
  - Joins tennis-data.co.uk closing odds (Bookmaker Avg AND Pinnacle PSW/PSL)
    strictly as an OFFLINE BENCHMARK (honouring D-15: never a model input).
  - Runs strictly chronological expanding walk-forward across 2019..2025 (charter)
    plus 2026 clean forward, with antisymmetrised inference (0.5*(L(A,B)-L(B,A))).
  - Reports: per-year & pooled LogLoss/Brier/Acc, paired Diebold-Mariano p-value,
    strictly OOS logit-blend alpha w, multi-cut tables (Tour x Surface, Bo3/Bo5,
    Fav bucket, min_n_prior), Market-Residual Regression, and Odds-Capped ROI.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
import train_best_model as tbm
import xgb_bt_rating as xbr
import tennis_physics_gh as gh
from market_compare import devig_power, key_from_full, key_from_short, load_odds

DD = _common.DD
SCRATCH = _common.SCRATCH
CACHE_FEAT = SCRATCH / "features_config_d_1995_2026.parquet"
RIDGE_PATH = SCRATCH / "ridge_tennis_2015_2026.parquet"
TEST_YEARS = list(range(2019, 2027))
GAP_LO, GAP_HI = -3, 21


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


def build_or_load_full_config_d(rebuild: bool = False) -> pd.DataFrame:
    """Build exact Config D features for 1995-2026, preserving raw hier d1/d2 for GH tests."""
    if CACHE_FEAT.exists() and not rebuild:
        return pd.read_parquet(CACHE_FEAT)

    print("Building full Config D feature table (1995-2026)...", flush=True)
    years = list(range(1995, 2027))
    feat = tbm.build_elo_features(years)

    # Load 1995-2023 + 2024-2026 hierarchical posterior states
    h1 = pd.read_parquet(SCRATCH / "v25_postfix_train_canonical_preds.parquet")
    h2 = pd.read_parquet(SCRATCH / "v25_postfix_2024_2026_preds.parquet")
    hier = pd.concat([h1, h2], ignore_index=True).drop_duplicates(
        subset=["date", "tour", "winner_uid", "loser_uid"], keep="last"
    )
    hcols = ["date", "tour", "winner_uid", "loser_uid", "d1_mean", "d1_var", "d2_mean", "d2_var", "p_winner_hier"]
    j = feat.merge(hier[hcols], on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    j = j[j["p_winner_hier"].notna()].reset_index(drop=True)

    y = j["y"].values.astype(int)
    d1m, d2m = j["d1_mean"].values.astype(float), j["d2_mean"].values.astype(float)
    d1v, d2v = j["d1_var"].values.astype(float), j["d2_var"].values.astype(float)
    j["hier_dmean_diff"] = np.where(y == 1, d1m - d2m, d2m - d1m)
    j["hier_dvar_diff"] = np.where(y == 1, d1v - d2v, d2v - d1v)
    j["hier_dvar_sum"] = d1v + d2v
    p_hier = j["p_winner_hier"].values.astype(float)
    p_hier_A = clip_p(np.where(y == 1, p_hier, 1.0 - p_hier), 1e-6)
    j["hier_logit_pwinner"] = np.log(p_hier_A / (1.0 - p_hier_A))

    # Playstyle + Set/Game Elo
    playstyle = tbm.build_playstyle_features()
    j = tbm.merge_playstyle(j, playstyle)
    j = xbr.merge_granularity_elo(j, str(xbr.SET_ELO_PATH), "set")
    j = xbr.merge_granularity_elo(j, str(xbr.GAME_ELO_PATH), "game")

    # Save raw min_n_prior for evidence-depth cuts
    lay = pd.read_parquet(SCRATCH / "diag_layoff.parquet")[
        ["date", "winner_uid", "loser_uid", "n_prior_w", "n_prior_l"]
    ].drop_duplicates(subset=["date", "winner_uid", "loser_uid"])
    j = j.merge(lay, on=["date", "winner_uid", "loser_uid"], how="left")
    j["min_n_prior"] = np.minimum(j["n_prior_w"].fillna(0), j["n_prior_l"].fillna(0))
    j["year"] = j["date"].dt.year.astype(int)

    j.to_parquet(CACHE_FEAT, index=False)
    print(f"Saved {CACHE_FEAT.name}: {len(j):,} rows ({j['year'].min()}-{j['year'].max()})", flush=True)
    return j


def attach_market_odds(df: pd.DataFrame) -> pd.DataFrame:
    """Attach both de-vigged Bookmaker Avg (AvgW/L) and Pinnacle (PSW/PSL)."""
    names = pd.read_parquet(SCRATCH / "elo_raw_ratings_full.parquet",
                            columns=["winner_uid", "winner_name", "loser_uid", "loser_name"])
    uid2name = dict(zip(names["winner_uid"], names["winner_name"]))
    uid2name.update(dict(zip(names["loser_uid"], names["loser_name"])))
    del names

    d = df.copy()
    kw = d["winner_uid"].map(lambda u: key_from_full(uid2name.get(u, "")))
    kl = d["loser_uid"].map(lambda u: key_from_full(uid2name.get(u, "")))
    d["pair"] = ["|".join(sorted([a, b])) for a, b in zip(kw, kl)]
    d["tour_s"] = d["tour"].astype(str)

    o = load_odds(years=TEST_YEARS)
    o.columns = [str(c).strip() for c in o.columns]
    o = o.dropna(subset=["Winner", "Loser", "Date", "AvgW", "AvgL"]).copy()
    o["date"] = pd.to_datetime(o["Date"], errors="coerce")
    o = o.dropna(subset=["date"])
    o["pair"] = ["|".join(sorted([key_from_short(a), key_from_short(b)]))
                 for a, b in zip(o["Winner"], o["Loser"])]
    o["avg_w"] = pd.to_numeric(o["AvgW"], errors="coerce")
    o["avg_l"] = pd.to_numeric(o["AvgL"], errors="coerce")
    o["p_avg_w"] = devig_power(o["avg_w"].values, o["avg_l"].values)

    o["ps_w"] = pd.to_numeric(o["PSW"], errors="coerce") if "PSW" in o.columns else np.nan
    o["ps_l"] = pd.to_numeric(o["PSL"], errors="coerce") if "PSL" in o.columns else np.nan
    ps_ok = o["ps_w"].notna() & o["ps_l"].notna() & (o["ps_w"] > 1.0) & (o["ps_l"] > 1.0)
    o["p_ps_w"] = np.nan
    if ps_ok.any():
        o.loc[ps_ok, "p_ps_w"] = devig_power(o.loc[ps_ok, "ps_w"].values, o.loc[ps_ok, "ps_l"].values)

    o = o[o["p_avg_w"].notna()]
    o["k_w_o"] = o["Winner"].map(key_from_short)
    m = d.merge(
        o[["pair", "tour", "date", "p_avg_w", "avg_w", "avg_l", "p_ps_w", "ps_w", "ps_l", "k_w_o"]],
        left_on=["pair", "tour_s"], right_on=["pair", "tour"],
        how="inner", suffixes=("", "_o"),
    )
    m["gap"] = (m["date_o"] - m["date"]).dt.days
    m = m[(m["gap"] >= GAP_LO) & (m["gap"] <= GAP_HI)]
    m = m.sort_values("gap").drop_duplicates(subset=["date", "tour_s", "winner_uid", "loser_uid"], keep="first")

    # Verify winner alignment (same check as walk_forward_yearly.py)
    kw_m = m["winner_uid"].map(lambda u: key_from_full(uid2name.get(u, "")))
    m = m[kw_m == m["k_w_o"]].reset_index(drop=True)

    # Orient market probabilities to side A (matching y)
    y = m["y"].values.astype(int)
    m["p_mkt_avg"] = np.where(y == 1, m["p_avg_w"], 1.0 - m["p_avg_w"])
    m["odds_avg_a"] = np.where(y == 1, m["avg_w"], m["avg_l"])
    m["odds_avg_b"] = np.where(y == 1, m["avg_l"], m["avg_w"])
    m["p_mkt_ps"] = np.where(y == 1, m["p_ps_w"], 1.0 - m["p_ps_w"])
    m["odds_ps_a"] = np.where(y == 1, m["ps_w"], m["ps_l"])
    m["odds_ps_b"] = np.where(y == 1, m["ps_l"], m["ps_w"])
    return m


def add_gh_features(df: pd.DataFrame, sigma_form: float = 0.22, rho_form: float = 0.85) -> pd.DataFrame:
    """Compute exact 2D Gauss-Hermite integrated hierarchical match logit."""
    d = df.copy()
    is_slam_22 = (d["tourney_level"].astype(str).values == "G") & (d["year"].values >= 2022)
    p_gh_w = gh.p_match_gh_vec(
        d["d1_mean"].values, d["d1_var"].values,
        d["d2_mean"].values, d["d2_var"].values,
        d["best_of"].values,
        sigma_form=sigma_form, rho_form=rho_form, epistemic_scale=1.0,
        n_quad=5, deciding_tb_10=is_slam_22,
    )
    y = d["y"].values.astype(int)
    p_gh_A = clip_p(np.where(y == 1, p_gh_w, 1.0 - p_gh_w), 1e-6)
    d["hier_logit_gh"] = np.log(p_gh_A / (1.0 - p_gh_A))
    d["hier_p_gh_A"] = p_gh_A
    return d


def merge_ridge_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge strictly-causal expanding Ridge BT & Serve/Return GH features."""
    r = pd.read_parquet(RIDGE_PATH).drop_duplicates(subset=["date", "tour", "winner_uid", "loser_uid"])
    j = df.merge(r, on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    y = j["y"].values.astype(int)

    bt_tot_w = j["ridge_bt_w"].values + j["ridge_bts_w"].values
    bt_tot_l = j["ridge_bt_l"].values + j["ridge_bts_l"].values
    j["ridge_bt_diff"] = np.where(y == 1, j["ridge_bt_w"] - j["ridge_bt_l"], j["ridge_bt_l"] - j["ridge_bt_w"])
    j["ridge_bts_diff"] = np.where(y == 1, j["ridge_bts_w"] - j["ridge_bts_l"], j["ridge_bts_l"] - j["ridge_bts_w"])
    j["ridge_bt_tot_diff"] = np.where(y == 1, bt_tot_w - bt_tot_l, bt_tot_l - bt_tot_w)
    j["ridge_btf_diff"] = np.where(y == 1, j["ridge_btf_w"] - j["ridge_btf_l"], j["ridge_btf_l"] - j["ridge_btf_w"])
    j["ridge_btv_sum"] = j["ridge_btv_w"] + j["ridge_btv_l"]
    j["ridge_btv_diff"] = np.where(y == 1, j["ridge_btv_w"] - j["ridge_btv_l"], j["ridge_btv_l"] - j["ridge_btv_w"])

    # Uncertainty-tempered Ridge BT logit: diff / sqrt(1 + c * (v1 + v2))
    j["ridge_bt_tempered"] = j["ridge_bt_tot_diff"] / np.sqrt(1.0 + 1.5 * np.maximum(0.0, j["ridge_btv_sum"].fillna(0.5)))

    p_sr_w = j["ridge_p_sr_gh"].values
    p_sr_A = np.where(np.isfinite(p_sr_w), clip_p(np.where(y == 1, p_sr_w, 1.0 - p_sr_w), 1e-6), np.nan)
    j["ridge_sr_logit_gh"] = np.where(np.isfinite(p_sr_A), np.log(p_sr_A / (1.0 - p_sr_A)), np.nan)
    j["ridge_sr_dmean_diff"] = np.where(
        y == 1,
        j["ridge_d1_mean"] - j["ridge_d2_mean"],
        j["ridge_d2_mean"] - j["ridge_d1_mean"],
    )
    j["ridge_sr_dvar_sum"] = j["ridge_d1_var"] + j["ridge_d2_var"]
    return j


def make_swapped_X(X: pd.DataFrame, signed_cols: list[str]) -> pd.DataFrame:
    Xs = X.copy()
    for c in signed_cols:
        if c in Xs.columns:
            Xs[c] = -Xs[c]
    return Xs


def print_diagnostics(eval_df: pd.DataFrame, label: str, mkt_col: str = "p_mkt_avg",
                      odds_a_col: str = "odds_avg_a", odds_b_col: str = "odds_avg_b") -> dict:
    sub = eval_df[eval_df[mkt_col].notna()].copy()
    y = sub["y"].values.astype(float)
    pm = clip_p(sub["p_mod"].values)
    pk = clip_p(sub[mkt_col].values)

    llm = ll_vec(y, pm); llk = ll_vec(y, pk); lld = llm - llk
    dm_t, dm_p = stats.ttest_1samp(lld, 0.0)
    print(f"\n================ {label} vs {mkt_col} (n={len(sub):,}) ================")
    print(f"OVERALL: Mod LL={llm.mean():.5f} | Mkt LL={llk.mean():.5f} | dLL={lld.mean():+.5f} (t={dm_t:+.2f}, p={dm_p:.4f}) | "
          f"Brier {np.mean((y-pm)**2):.5f} vs {np.mean((y-pk)**2):.5f} | Acc {100*np.mean((pm>=0.5)==y):.2f}% vs {100*np.mean((pk>=0.5)==y):.2f}%")

    # Split 2019-2025 (7-yr charter) vs 2026 clean forward
    for tag, m in [("2019-2025 (7yr)", sub["year"] <= 2025), ("2026 (clean fwd)", sub["year"] == 2026)]:
        if m.sum() == 0:
            continue
        dm = lld[m]
        _, pp = stats.ttest_1samp(dm, 0.0) if m.sum() >= 10 else (np.nan, np.nan)
        print(f"  {tag:16s} n={int(m.sum()):5,d} | Mod={llm[m].mean():.5f} | Mkt={llk[m].mean():.5f} | dLL={dm.mean():+.5f} (p={pp:.4f})")

    # Per year
    print("\n--- By Year ---")
    wins_vs_mkt = 0
    for yr, g in sub.groupby("year"):
        gy = g["y"].values; gpm = clip_p(g["p_mod"].values); gpk = clip_p(g[mkt_col].values)
        d_i = ll_vec(gy, gpm) - ll_vec(gy, gpk)
        if d_i.mean() < 0:
            wins_vs_mkt += 1
        print(f"  {yr}  n={len(g):4,d} | Mod={ll_vec(gy,gpm).mean():.5f} | Mkt={ll_vec(gy,gpk).mean():.5f} | dLL={d_i.mean():+.5f}")

    # Strictly OOS logit-blend alpha (fit 2019-2022, test 2023-2026)
    tr = sub["year"].values <= 2022
    te = sub["year"].values >= 2023
    if tr.sum() > 100 and te.sum() > 100:
        from scipy.optimize import minimize_scalar
        lm_tr, lk_tr, y_tr = logit(pm[tr]), logit(pk[tr]), y[tr]
        res = minimize_scalar(lambda w: ll_vec(y_tr, sigmoid(w * lm_tr + (1 - w) * lk_tr)).mean(), bounds=(0, 1), method="bounded")
        w_opt = float(res.x)
        p_bl = sigmoid(w_opt * logit(pm[te]) + (1 - w_opt) * logit(pk[te]))
        d_bl = ll_vec(y[te], p_bl) - ll_vec(y[te], pk[te])
        _, p_bl_dm = stats.ttest_1samp(d_bl, 0.0)
        print(f"\nOOS Logit Blend (w={w_opt:.3f} fit 19-22, eval 23-26 n={int(te.sum()):,}): "
              f"Blend LL={ll_vec(y[te], p_bl).mean():.5f} vs Mkt={ll_vec(y[te], pk[te]).mean():.5f} "
              f"(gain={d_bl.mean():+.5f}, DM p={p_bl_dm:.4g})")

    # Multi-cut: Tour x Surface & Best-of
    print("\n--- By Tour x Surface & Best-of ---")
    sub["tour_surf"] = sub["tour"].astype(str).str.upper() + "-" + sub["surface"].astype(str)
    for col in ["tour_surf", "best_of"]:
        for val, g in sub.groupby(col):
            if len(g) < 50:
                continue
            gy = g["y"].values; gpm = clip_p(g["p_mod"].values); gpk = clip_p(g[mkt_col].values)
            d_i = ll_vec(gy, gpm) - ll_vec(gy, gpk)
            print(f"  {str(val):12s} n={len(g):5,d} | Mod={ll_vec(gy,gpm).mean():.5f} | Mkt={ll_vec(gy,gpk).mean():.5f} | dLL={d_i.mean():+.5f}")

    # Calibration by Market Favourite Bucket
    print("\n--- Calibration by Market Favourite Bucket ---")
    fav_side = pk >= 0.5
    p_mkt_fav = np.where(fav_side, pk, 1.0 - pk)
    p_mod_fav = np.where(fav_side, pm, 1.0 - pm)
    fav_won = np.where(fav_side, y == 1, y == 0).astype(float)
    bins = pd.cut(p_mkt_fav, [0.50, 0.60, 0.70, 0.80, 0.90, 1.00], include_lowest=True)
    for b, idx in sub.groupby(bins, observed=False).groups.items():
        pos = sub.index.get_indexer(idx)
        if len(pos) < 20:
            continue
        print(f"  {str(b):12s} n={len(pos):5,d} | Act={100*fav_won[pos].mean():5.1f}% | Mkt={100*p_mkt_fav[pos].mean():5.1f}% | "
              f"Mod={100*p_mod_fav[pos].mean():5.1f}% | dLL={(ll_vec(fav_won[pos], p_mod_fav[pos]) - ll_vec(fav_won[pos], p_mkt_fav[pos])).mean():+.5f}")

    # Odds-capped Edge Ladder (2% commission)
    print("\n--- Simulated Betting Edge Ladder (2% comm, Capped <= 8.0 vs Uncapped) ---")
    oa = sub[odds_a_col].values; ob = sub[odds_b_col].values
    for cap in (8.0, np.inf):
        for thr in (0.03, 0.05):
            ba = (pm - pk > thr) & np.isfinite(oa) & (oa > 1.01) & (oa <= cap)
            bb = (pk - pm > thr) & np.isfinite(ob) & (ob > 1.01) & (ob <= cap)
            idx = np.where(ba | bb)[0]
            if len(idx) < 10:
                continue
            sa = ba[idx]
            odds = np.where(sa, oa[idx], ob[idx])
            won = np.where(sa, y[idx] == 1, y[idx] == 0)
            pnl = np.where(won, (odds - 1.0) * 0.98, -1.0)
            _, pval = stats.ttest_1samp(pnl, 0.0, alternative="greater")
            cap_s = f"<={cap:.0f}" if np.isfinite(cap) else "uncap"
            print(f"  cap={cap_s:5s} edge>{int(100*thr)}pp | bets={len(idx):4,d} | win={100*won.mean():5.1f}% | "
                  f"profit={pnl.sum():+7.1f}u | ROI={100*pnl.mean():+6.2f}% (p={pval:.3f})")

    # Market-Residual Regression
    cand_cols = [c for c in [
        "elo_overall_diff", "elo_surface_diff", "game_elo_diff", "hier_dmean_diff",
        "ridge_bt_tot_diff", "ridge_btf_diff", "ridge_sr_logit_gh", "age_diff",
        "weeks_since_last_diff", "recent_load_diff", "fatigue_diff", "h2h_diff",
    ] if c in sub.columns]
    reg_df = sub[cand_cols].copy()
    reg_df["resid"] = logit(pk) - logit(pm)
    reg_df = reg_df.dropna()
    if len(reg_df) > 200:
        X_reg = reg_df[cand_cols].values
        X_std = (X_reg - X_reg.mean(0)) / np.maximum(X_reg.std(0), 1e-9)
        X_des = np.column_stack([np.ones(len(X_std)), X_std])
        y_reg = reg_df["resid"].values
        beta, _, _, _ = np.linalg.lstsq(X_des, y_reg, rcond=None)
        yhat = X_des @ beta
        resid = y_reg - yhat
        r2 = 1.0 - np.sum(resid ** 2) / np.sum((y_reg - y_reg.mean()) ** 2)
        s2 = np.sum(resid ** 2) / (len(y_reg) - X_des.shape[1])
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(X_des.T @ X_des)))
        tstats = beta / np.maximum(se, 1e-12)
        print(f"\n--- Market-Residual Regression (R^2 = {r2:.4f}, n={len(reg_df):,}; std betas: + means Mkt prices HIGHER than Mod) ---")
        order = np.argsort(-np.abs(tstats[1:])) + 1
        for k in order[:8]:
            print(f"  {cand_cols[k-1]:24s}: beta={beta[k]:+.4f}  t={tstats[k]:+6.2f}")

    return {
        "n": len(sub),
        "ll_all": float(llm.mean()),
        "mkt_all": float(llk.mean()),
        "dll_all": float(lld.mean()),
        "ll_19_25": float(llm[sub["year"] <= 2025].mean()),
        "mkt_19_25": float(llk[sub["year"] <= 2025].mean()),
        "ll_2026": float(llm[sub["year"] == 2026].mean()) if (sub["year"] == 2026).any() else np.nan,
        "mkt_2026": float(llk[sub["year"] == 2026].mean()) if (sub["year"] == 2026).any() else np.nan,
    }


def run_arm(df_all: pd.DataFrame, mkt_keys: pd.DataFrame, arm: str, n_seeds: int = 3) -> pd.DataFrame:
    t0 = time.time()
    base_num = list(xbr.XGB_NUMERIC_D)
    cat_cols = list(tbm.XGB_CATEGORICAL)

    # Signed cols that flip sign when swapping A <-> B
    unsigned = {"hier_dvar_sum", "best_of", "ridge_btv_sum", "ridge_sr_dvar_sum"}

    use_ridge = arm in ("v6_ridge", "v6_full", "v6_ridge_recency", "v6_offset")
    use_gh = arm in ("v6_gh", "v6_full", "v6_ridge_recency", "v6_offset")
    use_recency = arm in ("v6_full", "v6_ridge_recency", "v6_offset")
    use_sym_train = arm in ("v6_full", "v6_offset")
    use_offset = arm == "v6_offset"

    num_cols = list(base_num)
    if use_gh:
        num_cols = [c for c in num_cols if c != "hier_logit_pwinner"] + ["hier_logit_gh"]
    if use_ridge:
        num_cols = num_cols + [
            "ridge_bt_diff", "ridge_bts_diff", "ridge_bt_tot_diff",
            "ridge_btf_diff", "ridge_btv_sum", "ridge_btv_diff",
            "ridge_bt_tempered", "ridge_sr_logit_gh", "ridge_sr_dmean_diff", "ridge_sr_dvar_sum",
        ]

    signed_cols = [c for c in num_cols if c not in unsigned]
    cat_levels = {c: sorted(df_all[c].dropna().astype(str).unique()) for c in cat_cols}

    # For ridge arms, restrict training start to 2015 where ridge features are populated (or keep all with NaN)
    # Keeping all 1995+ with NaN lets XGB learn pre-2015 Elo+hier AND post-2015 Ridge cleanly!
    preds_all = []
    for yr in TEST_YEARS:
        tr = df_all[df_all["year"] < yr].copy()
        te = mkt_keys[mkt_keys["year"] == yr].copy()
        if len(te) == 0:
            continue
        assert tr["date"].max() < te["date"].min(), f"Leak in year {yr}!"

        X_tr = tr[num_cols].copy()
        X_te = te[num_cols].copy()
        for c in cat_cols:
            X_tr[c] = pd.Categorical(tr[c].astype(str), categories=cat_levels[c])
            X_te[c] = pd.Categorical(te[c].astype(str), categories=cat_levels[c])
        y_tr = tr["y"].values.astype(float)

        # Sample recency weights (half-life = 7 years so modern tennis dominates 1990s)
        if use_recency:
            yr_end = pd.Timestamp(f"{yr}-01-01")
            age_yrs = np.maximum(0.0, (yr_end - tr["date"]).dt.days.values / 365.25)
            w_tr = np.power(0.5, age_yrs / 7.0)
        else:
            w_tr = np.ones(len(tr), dtype=np.float64)

        if use_sym_train:
            X_tr_sw = make_swapped_X(X_tr, signed_cols)
            X_tr_fit = pd.concat([X_tr, X_tr_sw], ignore_index=True)
            y_tr_fit = np.concatenate([y_tr, 1.0 - y_tr])
            w_tr_fit = np.concatenate([w_tr, w_tr]) * 0.5
        else:
            X_tr_fit, y_tr_fit, w_tr_fit = X_tr, y_tr, w_tr

        # Optional physics base_margin offset
        if use_offset:
            bm_tr = np.where(np.isfinite(tr["ridge_sr_logit_gh"].values),
                             0.5 * tr["ridge_sr_logit_gh"].values + 0.5 * tr["hier_logit_gh"].values,
                             tr["hier_logit_gh"].values)
            bm_te = np.where(np.isfinite(te["ridge_sr_logit_gh"].values),
                             0.5 * te["ridge_sr_logit_gh"].values + 0.5 * te["hier_logit_gh"].values,
                             te["hier_logit_gh"].values)
            bm_tr = np.clip(np.nan_to_num(bm_tr, 0.0), -5.0, 5.0)
            bm_te = np.clip(np.nan_to_num(bm_te, 0.0), -5.0, 5.0)
            if use_sym_train:
                bm_tr_fit = np.concatenate([bm_tr, -bm_tr])
            else:
                bm_tr_fit = bm_tr
            dtr = xgb.DMatrix(X_tr_fit, label=y_tr_fit, weight=w_tr_fit, base_margin=bm_tr_fit, enable_categorical=True)
            dte_fwd = xgb.DMatrix(X_te, base_margin=bm_te, enable_categorical=True)
            dte_rev = xgb.DMatrix(make_swapped_X(X_te, signed_cols), base_margin=-bm_te, enable_categorical=True)
        else:
            dtr = xgb.DMatrix(X_tr_fit, label=y_tr_fit, weight=w_tr_fit, enable_categorical=True)
            dte_fwd = xgb.DMatrix(X_te, enable_categorical=True)
            dte_rev = xgb.DMatrix(make_swapped_X(X_te, signed_cols), enable_categorical=True)

        n_rounds = 1800 if use_offset else tbm.NUM_BOOST_ROUND
        params = {**tbm.XGB_BASE_PARAMS, "nthread": 8}
        if use_offset:
            params["reg_lambda"] = 5.0
            params["min_child_weight"] = 15.0

        logits = []
        for s in range(n_seeds):
            m = xgb.train({**params, "seed": s}, dtr, num_boost_round=n_rounds)
            lf = m.predict(dte_fwd, output_margin=True)
            lr = m.predict(dte_rev, output_margin=True)
            logits.append(0.5 * (lf - lr))

        te_out = te.copy()
        te_out["p_mod"] = sigmoid(np.mean(logits, axis=0))
        preds_all.append(te_out)

    res_df = pd.concat(preds_all, ignore_index=True)
    print(f"Arm [{arm}] finished in {time.time()-t0:.1f}s ({len(res_df):,} OOS market rows)", flush=True)
    return res_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["baseline_config_d", "v6_gh", "v6_ridge", "v6_full", "v6_offset"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    df_all = build_or_load_full_config_d(rebuild=args.rebuild)
    df_all = add_gh_features(df_all, sigma_form=0.22, rho_form=0.85)
    if RIDGE_PATH.exists():
        df_all = merge_ridge_features(df_all)
    mkt_all = attach_market_odds(df_all[df_all["year"].isin(TEST_YEARS)])
    print(f"Market-joined OOS rows (2019-2026): {len(mkt_all):,} (Pinnacle PS: {mkt_all['p_mkt_ps'].notna().sum():,})", flush=True)

    summary = []
    for arm in args.arms:
        ev = run_arm(df_all, mkt_all, arm, n_seeds=args.seeds)
        ev.to_parquet(SCRATCH / f"wf_v6_{arm}.parquet", index=False)
        s_avg = print_diagnostics(ev, f"{arm} [Avg]", "p_mkt_avg", "odds_avg_a", "odds_avg_b")
        s_ps = print_diagnostics(ev, f"{arm} [Pinnacle]", "p_mkt_ps", "odds_ps_a", "odds_ps_b")
        summary.append({"arm": arm, **{f"avg_{k}": v for k, v in s_avg.items()}, "ps_ll": s_ps["ll_all"], "ps_mkt": s_ps["mkt_all"], "ps_dll": s_ps["dll_all"]})

    print("\n==================== SUMMARY COMPARISON ====================")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
