"""Matrix-free Two-Horizon Ridge Bradley-Terry & Serve/Return ratings for tennis.

Ports the darts Model v6 Jacobi-PCG Ridge solver (C:/dev/darts/R/player_ratings.R)
to tennis with:
  1. Two-horizon exponential time decay: 0.5 * 2^(-dt/hl_fast) + 0.5 * 2^(-dt/hl_slow)
  2. Joint overall + surface-offset L2-regularized IRLS with tier-informed priors
     (eliminates ITF/Challenger cluster inflation without ad-hoc ADF clamps).
  3. Opponent- & surface-adjusted Ridge Serve/Return point model yielding exact
     diagonal-Hessian epistemic variances (d1_var, d2_var) fed directly into
     2D Gauss-Hermite exact tennis physics (tennis_physics_gh.p_match_gh_vec).
  4. Strict zero-leakage expanding-window evaluation (as_of_date = d0 - 1 day).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

import tennis_physics_gh as gh

SURFACES = ("Hard", "Clay", "Grass")
SURF_TO_IDX = {s: i for i, s in enumerate(SURFACES)}


def _solve_irls_pcg(X: sparse.csr_matrix,
                    y: np.ndarray,
                    w: np.ndarray,
                    lam: np.ndarray,
                    mu0: np.ndarray,
                    max_iter: int = 6,
                    cg_max: int = 60,
                    tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Matrix-free Jacobi-preconditioned Conjugate Gradient IRLS for weighted Ridge logistic.

    Minimizes sum_m w_m * log(1 + exp(-...)) + 0.5 * sum_k lam_k * (theta_k - mu0_k)^2.
    Returns (theta, diag_hess_inv) where diag_hess_inv approximates posterior variance.
    """
    n_p = X.shape[1]
    Xt = X.T.tocsr()
    Xt_sq = Xt.multiply(Xt)  # elementwise square for exact diagonal of X^T W X

    theta = mu0.copy()
    diag_H = lam.copy()

    for _ in range(max_iter):
        eta = np.clip(X @ theta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = w * np.maximum(1e-4, p * (1.0 - p))
        grad = (Xt @ (w * (y - p))) - lam * (theta - mu0)

        diag_H = (Xt_sq @ W) + lam
        d_inv = 1.0 / np.maximum(diag_H, 1e-12)

        # Jacobi-PCG solve: (X^T W X + diag(lam)) step = grad
        step = np.zeros(n_p, dtype=np.float64)
        r = grad.copy()
        z = d_inv * r
        p_cg = z.copy()
        rz = float(np.dot(r, z))
        if np.isfinite(rz) and rz > 1e-20:
            for _ in range(cg_max):
                Ap = (Xt @ (W * (X @ p_cg))) + lam * p_cg
                denom = float(np.dot(p_cg, Ap))
                if not np.isfinite(denom) or denom <= 1e-20:
                    break
                alpha = rz / denom
                step += alpha * p_cg
                r -= alpha * Ap
                if np.max(np.abs(r)) < tol:
                    break
                z = d_inv * r
                rz_new = float(np.dot(r, z))
                if not np.isfinite(rz_new) or rz_new <= 1e-20:
                    break
                p_cg = z + (rz_new / rz) * p_cg
                rz = rz_new

        theta += step
        if np.max(np.abs(step)) < 1e-5:
            break

    # Final diagonal Hessian inverse at converged theta
    eta = np.clip(X @ theta, -25.0, 25.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    W = w * np.maximum(1e-4, p * (1.0 - p))
    diag_H = (Xt_sq @ W) + lam
    return theta, 1.0 / np.maximum(diag_H, 1e-12)


def fit_ridge_bt_snapshot(df_hist: pd.DataFrame,
                          as_of_days: int,
                          hl_fast: float = 75.0,
                          hl_slow: float = 365.0,
                          w_fast: float = 0.50,
                          lam_overall: float = 6.0,
                          lam_surf: float = 14.0,
                          window_days: int = 1825) -> dict:
    """Fit joint overall + surface-offset Ridge BT on history strictly <= as_of_days."""
    # Filter to active window
    days = df_hist["days"].values
    mask = (days <= as_of_days) & (days >= as_of_days - window_days)
    sub = df_hist.iloc[mask]
    n_m = len(sub)
    if n_m == 0:
        return {}

    w_uid = sub["winner_uid"].values
    l_uid = sub["loser_uid"].values
    players, inv = np.unique(np.concatenate([w_uid, l_uid]), return_inverse=True)
    n_p = len(players)
    i1 = inv[:n_m]
    i2 = inv[n_m:]

    days_ago = np.maximum(0.0, as_of_days - sub["days"].values.astype(np.float64))
    time_w = w_fast * np.power(0.5, days_ago / hl_fast) + (1.0 - w_fast) * np.power(0.5, days_ago / hl_slow)

    tier_w = sub["tier_w"].values
    eff_n = sub["eff_n"].values
    w = time_w * tier_w * eff_n
    y = sub["y_bt"].values

    # Tier-informed player prior mu0 (weighted mean of match tier priors, conservative for non-tour)
    t_mu = sub["tier_mu"].values
    idx_all = np.concatenate([i1, i2])
    tw_all = np.concatenate([time_w, time_w])
    mu_all = np.concatenate([t_mu, t_mu])
    num = np.bincount(idx_all, weights=tw_all * mu_all, minlength=n_p)
    den = np.bincount(idx_all, weights=tw_all, minlength=n_p)
    mu_raw = num / np.maximum(den, 1e-9)
    is_tour = sub["is_tour"].values
    tour_cnt = np.bincount(np.concatenate([i1[is_tour], i2[is_tour]]), minlength=n_p)
    trust = np.minimum(1.0, tour_cnt / 10.0)
    mu0_overall = trust * mu_raw + (1.0 - trust) * np.minimum(mu_raw, -0.25)

    # Parameter layout: [overall (0..n_p-1), Hard (n_p..2n_p-1), Clay (2n_p..3n_p-1), Grass (3n_p..4n_p-1)]
    s_idx = sub["surf_idx"].values  # 0, 1, 2 (Carpet mapped to Hard)
    rows = np.concatenate([np.arange(n_m)] * 4)
    cols = np.concatenate([
        i1,
        i2,
        (1 + s_idx) * n_p + i1,
        (1 + s_idx) * n_p + i2,
    ])
    vals = np.concatenate([
        np.ones(n_m),
        -np.ones(n_m),
        np.ones(n_m),
        -np.ones(n_m),
    ])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_m, 4 * n_p))

    lam = np.empty(4 * n_p, dtype=np.float64)
    lam[:n_p] = lam_overall
    lam[n_p:] = lam_surf

    mu0 = np.zeros(4 * n_p, dtype=np.float64)
    mu0[:n_p] = mu0_overall

    theta, var = _solve_irls_pcg(X, y, w, lam, mu0)

    # Also compute a fast-only (HL=45d) overall rating for explicit momentum/form differential
    time_w_fast = np.power(0.5, days_ago / 45.0)
    w_f = time_w_fast * tier_w * eff_n
    X_o = sparse.csr_matrix(
        (np.concatenate([np.ones(n_m), -np.ones(n_m)]),
         (np.concatenate([np.arange(n_m), np.arange(n_m)]), np.concatenate([i1, i2]))),
        shape=(n_m, n_p),
    )
    theta_fast, _ = _solve_irls_pcg(X_o, y, w_f, np.full(n_p, lam_overall * 1.2), theta[:n_p], max_iter=4, cg_max=40)

    p2i = {u: idx for idx, u in enumerate(players)}
    return {
        "p2i": p2i,
        "overall": theta[:n_p],
        "overall_var": var[:n_p],
        "fast_delta": theta_fast - theta[:n_p],
        "surf": theta[n_p:].reshape(3, n_p),
        "surf_var": var[n_p:].reshape(3, n_p),
        "eff_matches": den,
    }


def fit_ridge_serve_return_snapshot(df_pts: pd.DataFrame,
                                    as_of_days: int,
                                    hl_fast: float = 90.0,
                                    hl_slow: float = 420.0,
                                    w_fast: float = 0.45,
                                    lam_main: float = 12.0,
                                    lam_surf: float = 35.0,
                                    window_days: int = 1825) -> dict:
    """Fit opponent- & surface-adjusted Ridge Serve/Return point model strictly <= as_of_days.

    Model: logit P(server i wins point vs returner j on surface s)
         = beta_s + (a_i + a_{i,s}) - (b_j + b_{j,s})
    """
    days = df_pts["days"].values
    mask = (days <= as_of_days) & (days >= as_of_days - window_days)
    sub = df_pts.iloc[mask]
    n_m = len(sub)
    if n_m == 0:
        return {}

    w_uid = sub["winner_uid"].values
    l_uid = sub["loser_uid"].values
    players, inv = np.unique(np.concatenate([w_uid, l_uid]), return_inverse=True)
    n_p = len(players)
    i1 = inv[:n_m]
    i2 = inv[n_m:]

    days_ago = np.maximum(0.0, as_of_days - sub["days"].values.astype(np.float64))
    time_w = w_fast * np.power(0.5, days_ago / hl_fast) + (1.0 - w_fast) * np.power(0.5, days_ago / hl_slow)
    tier_w = sub["tier_w"].values
    s_idx = sub["surf_idx"].values

    # Two observations per match: (i1 serving vs i2 returning) and (i2 serving vs i1 returning)
    n_obs = 2 * n_m
    srv_i = np.concatenate([i1, i2])
    ret_j = np.concatenate([i2, i1])
    s_obs = np.concatenate([s_idx, s_idx])
    y_obs = np.concatenate([sub["w_srv_pct"].values, sub["l_srv_pct"].values])
    # Scale point count by /20 to reflect within-match point correlation (effective independent pts)
    svpt = np.concatenate([sub["w_svpt"].values, sub["l_svpt"].values])
    w_obs = np.concatenate([time_w * tier_w, time_w * tier_w]) * np.minimum(svpt, 180.0) / 20.0

    # Layout:
    # 0..2: surface intercepts beta_s
    # 3 .. 3+n_p-1: serve main a_i
    # 3+n_p .. 3+4*n_p-1: serve surf a_{i,s}
    # 3+4*n_p .. 3+5*n_p-1: return main b_j
    # 3+5*n_p .. 3+8*n_p-1: return surf b_{j,s}
    off_a = 3
    off_as = 3 + n_p
    off_b = 3 + 4 * n_p
    off_bs = 3 + 5 * n_p
    n_cols = 3 + 8 * n_p

    r_idx = np.arange(n_obs)
    rows = np.concatenate([r_idx] * 5)
    cols = np.concatenate([
        s_obs,
        off_a + srv_i,
        off_as + s_obs * n_p + srv_i,
        off_b + ret_j,
        off_bs + s_obs * n_p + ret_j,
    ])
    vals = np.concatenate([
        np.ones(n_obs),
        np.ones(n_obs),
        np.ones(n_obs),
        -np.ones(n_obs),
        -np.ones(n_obs),
    ])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_obs, n_cols))

    lam = np.empty(n_cols, dtype=np.float64)
    lam[:3] = 0.5
    lam[off_a:off_as] = lam_main
    lam[off_as:off_b] = lam_surf
    lam[off_b:off_bs] = lam_main
    lam[off_bs:] = lam_surf

    # Empirical mean intercept prior
    p_bar = np.clip(np.average(y_obs, weights=w_obs), 0.3, 0.85)
    b0_prior = float(np.log(p_bar / (1.0 - p_bar)))
    mu0 = np.zeros(n_cols, dtype=np.float64)
    mu0[:3] = b0_prior

    theta, var = _solve_irls_pcg(X, y_obs, w_obs, lam, mu0, max_iter=5, cg_max=50)

    p2i = {u: idx for idx, u in enumerate(players)}
    return {
        "p2i": p2i,
        "beta_s": theta[:3],
        "a": theta[off_a:off_as],
        "a_var": var[off_a:off_as],
        "a_s": theta[off_as:off_b].reshape(3, n_p),
        "a_s_var": var[off_as:off_b].reshape(3, n_p),
        "b": theta[off_b:off_bs],
        "b_var": var[off_b:off_bs],
        "b_s": theta[off_bs:].reshape(3, n_p),
        "b_s_var": var[off_bs:].reshape(3, n_p),
        "lam_main": lam_main,
        "lam_surf": lam_surf,
    }


def prepare_ridge_archive(arc: pd.DataFrame) -> pd.DataFrame:
    """Precompute numeric columns for fast expanding-window Ridge snapshots."""
    df = arc.copy()
    df["days"] = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    surf_clean = df["surface"].astype(str).map(SURF_TO_IDX).fillna(0).astype(np.int32)
    df["surf_idx"] = surf_clean

    # Tier weights & priors
    lf = df["level_file"].astype(str).values
    tl = df["tourney_level"].astype(str).values if "tourney_level" in df.columns else np.full(len(df), "")
    is_tour = (lf == "tour")
    is_slam = is_tour & (tl == "G")
    is_m1000 = is_tour & np.isin(tl, ["M", "PM", "P", "1000"])
    is_chall = (lf == "qual_chall")

    tier_w = np.where(is_slam, 1.60,
             np.where(is_m1000, 1.25,
             np.where(is_tour, 1.00,
             np.where(is_chall, 0.55, 0.30))))
    tier_mu = np.where(is_tour, 0.20, np.where(is_chall, -0.35, -0.90))

    # Effective match weight + blended win/games-share target (darts v6 formula)
    gw = df["total_games_w"].values.astype(np.float64) if "total_games_w" in df.columns else np.full(len(df), np.nan)
    gl = df["total_games_l"].values.astype(np.float64) if "total_games_l" in df.columns else np.full(len(df), np.nan)
    tot_g = gw + gl
    has_g = np.isfinite(tot_g) & (tot_g > 0)
    g_share = np.where(has_g, gw / np.maximum(tot_g, 1.0), 0.65)
    y_bt = 0.45 * 1.0 + 0.55 * g_share
    eff_n = np.where(df["best_of"].values == 5, 1.35, 1.00)

    df["is_tour"] = is_tour
    df["tier_w"] = tier_w.astype(np.float64)
    df["tier_mu"] = tier_mu.astype(np.float64)
    df["y_bt"] = y_bt.astype(np.float64)
    df["eff_n"] = eff_n.astype(np.float64)

    # Serve point percentages
    if "has_points" in df.columns:
        hp = df["has_points"].values.astype(bool) & (df["w_svpt"].values > 0) & (df["l_svpt"].values > 0)
        df["has_srv_pts"] = hp
        df["w_srv_pct"] = np.where(hp, df["w_won"].values / np.maximum(df["w_svpt"].values, 1.0), np.nan)
        df["l_srv_pct"] = np.where(hp, df["l_won"].values / np.maximum(df["l_svpt"].values, 1.0), np.nan)
    else:
        df["has_srv_pts"] = False
        df["w_srv_pct"] = np.nan
        df["l_srv_pct"] = np.nan

    return df


def compute_expanding_ridge_features(arc: pd.DataFrame,
                                     start_year: int = 2015,
                                     end_year: int = 2026,
                                     step_days: int = 21,
                                     sigma_form: float = 0.14) -> pd.DataFrame:
    """Compute strictly-causal expanding-window Ridge BT & Serve/Return features for tour matches."""
    t0 = time.time()
    df = prepare_ridge_archive(arc)

    out_parts = []
    for tour in ("atp", "wta"):
        dt = df[df["tour"] == tour].sort_values("days", kind="mergesort").reset_index(drop=True)
        dt_pts = dt[dt["has_srv_pts"]].reset_index(drop=True)

        tour_target = dt[(dt["is_tour"]) & (dt["date"].dt.year >= start_year) & (dt["date"].dt.year <= end_year)].copy()
        if len(tour_target) == 0:
            continue

        d_min = int(tour_target["days"].min())
        d_max = int(tour_target["days"].max())
        cutoffs = list(range(d_min, d_max + 1, step_days))

        n_t = len(tour_target)
        bt_w = np.full(n_t, -0.35); bt_l = np.full(n_t, -0.35)
        bts_w = np.full(n_t, 0.0);  bts_l = np.full(n_t, 0.0)
        btv_w = np.full(n_t, 0.25); btv_l = np.full(n_t, 0.25)
        btf_w = np.full(n_t, 0.0);  btf_l = np.full(n_t, 0.0)

        d1_m = np.full(n_t, np.nan); d2_m = np.full(n_t, np.nan)
        d1_v = np.full(n_t, np.nan); d2_v = np.full(n_t, np.nan)

        t_days = tour_target["days"].values
        t_wu = tour_target["winner_uid"].values
        t_lu = tour_target["loser_uid"].values
        t_si = tour_target["surf_idx"].values

        for ci, d0 in enumerate(cutoffs):
            d1 = cutoffs[ci + 1] if (ci + 1 < len(cutoffs)) else (d_max + 1)
            idx = np.where((t_days >= d0) & (t_days < d1))[0]
            if len(idx) == 0:
                continue

            as_of = d0 - 1
            snap_bt = fit_ridge_bt_snapshot(dt, as_of)
            snap_sr = fit_ridge_serve_return_snapshot(dt_pts, as_of)

            if snap_bt:
                p2i = snap_bt["p2i"]
                ov = snap_bt["overall"]; ov_v = snap_bt["overall_var"]
                fd = snap_bt["fast_delta"]
                sv = snap_bt["surf"]; sv_v = snap_bt["surf_var"]
                for k in idx:
                    s = t_si[k]
                    iw = p2i.get(t_wu[k])
                    il = p2i.get(t_lu[k])
                    if iw is not None:
                        bt_w[k] = ov[iw]; bts_w[k] = sv[s, iw]; btv_w[k] = ov_v[iw] + sv_v[s, iw]; btf_w[k] = fd[iw]
                    if il is not None:
                        bt_l[k] = ov[il]; bts_l[k] = sv[s, il]; btv_l[k] = ov_v[il] + sv_v[s, il]; btf_l[k] = fd[il]

            if snap_sr:
                p2i = snap_sr["p2i"]
                beta_s = snap_sr["beta_s"]
                a = snap_sr["a"]; av = snap_sr["a_var"]
                a_s = snap_sr["a_s"]; a_sv = snap_sr["a_s_var"]
                b = snap_sr["b"]; bv = snap_sr["b_var"]
                b_s = snap_sr["b_s"]; b_sv = snap_sr["b_s_var"]
                v_unseen = 1.0 / snap_sr["lam_main"] + 1.0 / snap_sr["lam_surf"]
                for k in idx:
                    s = t_si[k]
                    iw = p2i.get(t_wu[k])
                    il = p2i.get(t_lu[k])
                    aw = (a[iw] + a_s[s, iw]) if iw is not None else -0.05
                    bw = (b[iw] + b_s[s, iw]) if iw is not None else -0.05
                    al = (a[il] + a_s[s, il]) if il is not None else -0.05
                    bl = (b[il] + b_s[s, il]) if il is not None else -0.05

                    vaw = (av[iw] + a_sv[s, iw]) if iw is not None else v_unseen
                    vbw = (bv[iw] + b_sv[s, iw]) if iw is not None else v_unseen
                    val = (av[il] + a_sv[s, il]) if il is not None else v_unseen
                    vbl = (bv[il] + b_sv[s, il]) if il is not None else v_unseen

                    d1_m[k] = beta_s[s] + aw - bl
                    d2_m[k] = beta_s[s] + al - bw
                    d1_v[k] = vaw + vbl
                    d2_v[k] = val + vbw

        # Compute exact 2D GH physics probability from Ridge serve/return!
        is_slam_22 = (tour_target["tourney_level"].astype(str).values == "G") & (tour_target["date"].dt.year.values >= 2022)
        p_sr_gh = gh.p_match_gh_vec(
            d1_m, d1_v, d2_m, d2_v,
            tour_target["best_of"].values,
            sigma_form=sigma_form, rho_form=0.85, epistemic_scale=1.0,
            n_quad=5, deciding_tb_10=is_slam_22,
        )

        res = pd.DataFrame({
            "date": tour_target["date"].values,
            "tour": tour,
            "winner_uid": t_wu,
            "loser_uid": t_lu,
            "ridge_bt_w": bt_w,
            "ridge_bt_l": bt_l,
            "ridge_bts_w": bts_w,
            "ridge_bts_l": bts_l,
            "ridge_btv_w": btv_w,
            "ridge_btv_l": btv_l,
            "ridge_btf_w": btf_w,
            "ridge_btf_l": btf_l,
            "ridge_d1_mean": d1_m,
            "ridge_d2_mean": d2_m,
            "ridge_d1_var": d1_v,
            "ridge_d2_var": d2_v,
            "ridge_p_sr_gh": p_sr_gh,
        })
        out_parts.append(res)
        print(f"  [{tour.upper()}] {len(res):,} matches across {len(cutoffs)} cutoffs done ({time.time()-t0:.1f}s)", flush=True)

    return pd.concat(out_parts, ignore_index=True)
