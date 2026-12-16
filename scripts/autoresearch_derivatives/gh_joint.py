"""Fast Vectorized Joint 2D Gauss-Hermite Set Betting & Total Games Engine.

Computes exact coherent Set Betting probabilities (Bo3: 2-0/2-1/1-2/0-2;
Bo5: 3-0/3-1/3-2/2-3/1-3/0-3) AND exact discrete Total Games PMF (support 0..65)
in a single pass over the 2D Gauss-Hermite quadrature grid.

Supports per-match:
  - `base_spw`: symmetric mean serve point-win probability (anchored to `p_match_target`
    via exact vectorized symmetric bisection)
  - `sigma_sum`: common match-day serve-environment shock SD (moves both players'
    hold rates together -> drives Total Games dispersion & tiebreaks)
  - `sigma_diff`: relative match-day form shock SD (moves players' serve levels in
    opposite directions -> drives cross-set correlation: straight sets vs deciders)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg  # noqa: E402
import tennis_physics_gh as gh  # noqa: E402

BASE_SPW_BY_TOUR_SURFACE: dict[tuple[str, str], float] = {
    ("atp", "clay"): 0.618,
    ("atp", "hard"): 0.642,
    ("atp", "grass"): 0.669,
    ("wta", "clay"): 0.541,
    ("wta", "hard"): 0.568,
    ("wta", "grass"): 0.594,
}


def default_base_spw(tour: pd.Series, surface: pd.Series) -> np.ndarray:
    """Return current production tour x surface base_spw vector."""
    t_arr = tour.astype(str).str.lower().to_numpy()
    s_arr = surface.astype(str).str.lower().to_numpy()
    out = np.empty(len(t_arr), dtype=np.float64)
    for i, (t, s) in enumerate(zip(t_arr, s_arr)):
        s_clean = s if s in ("hard", "clay", "grass") else "hard"
        out[i] = BASE_SPW_BY_TOUR_SURFACE.get((t, s_clean), 0.635 if t == "atp" else 0.560)
    return out


def sigma_form_to_sum_diff(
    sigma_form: np.ndarray | float = 0.22,
    rho_form: np.ndarray | float = 0.85,
    epistemic_var: np.ndarray | float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert `(sigma_form, rho_form, epistemic_var)` to eigen-rotated `(sigma_sum, sigma_diff)`.

    Matches `derivative_markets_gh.py` bit-for-bit:
      s = sqrt(epistemic_var + sigma_form^2)
      rho_eff = clip(rho_form * sigma_form^2 / s^2, -0.99, 0.99)
      sigma_sum = s * sqrt(0.5 * (1 + rho_eff))
      sigma_diff = s * sqrt(0.5 * (1 - rho_eff))
    """
    sf = np.asarray(sigma_form, dtype=np.float64)
    rf = np.asarray(rho_form, dtype=np.float64)
    ev = np.asarray(epistemic_var, dtype=np.float64)
    s2 = np.maximum(ev + sf * sf, 1e-9)
    s = np.sqrt(s2)
    rho_eff = np.clip(rf * (sf * sf) / s2, -0.99, 0.99)
    sig_sum = s * np.sqrt(0.5 * (1.0 + rho_eff))
    sig_diff = s * np.sqrt(0.5 * (1.0 - rho_eff))
    return sig_sum, sig_diff


def _p_match_only_vec(
    m1: np.ndarray,
    m2: np.ndarray,
    sig_sum: np.ndarray,
    sig_diff: np.ndarray,
    bo: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """Fast vectorized 2D-GH match-win probability for bisection anchoring."""
    n = len(m1)
    nq = len(z)
    is5 = bo == 5
    pm_tot = np.zeros(n, dtype=np.float64)
    for i in range(nq):
        zi = sig_sum * z[i]
        wi = w[i]
        for j in range(nq):
            wij = wi * w[j]
            zj = sig_diff * z[j]
            p1 = gh.sigmoid_vec(m1 + zi + zj)
            p2 = gh.sigmoid_vec(m2 + zi - zj)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            p_tb_win = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
            ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0)
            qs = 1.0 - ps
            pm3 = ps * ps * (1.0 + 2.0 * qs)
            pm5 = (ps ** 3) * (1.0 + 3.0 * qs + 6.0 * qs * qs)
            pm_tot += wij * np.where(is5, pm5, pm3)
    return pm_tot


def price_joint_derivatives(
    p_match_target: np.ndarray,
    base_spw: np.ndarray | float = 0.635,
    best_of: np.ndarray | int = 3,
    sigma_form: np.ndarray | float = 0.22,
    rho_form: np.ndarray | float = 0.85,
    epistemic_var: np.ndarray | float = 0.04,
    sigma_sum_override: np.ndarray | None = None,
    sigma_diff_override: np.ndarray | None = None,
    n_quad: int = 5,
    n_iter: int = 24,
) -> pd.DataFrame:
    """Single-pass vectorized 2D-GH Set Betting + Total Games PMF pricer.

    Anchored via exact symmetric bisection to `p_match_target` so Set Betting
    marginals match `p_match_target` to < 1e-6 and swapping Side A <-> Side B
    is exact to machine precision.
    """
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=np.float64)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=np.float64), (n,)), 0.42, 0.78)
    bo = np.broadcast_to(np.asarray(best_of, dtype=np.int32), (n,))
    mu0 = np.log(bs / (1.0 - bs))

    if sigma_sum_override is not None and sigma_diff_override is not None:
        sig_sum = np.clip(np.broadcast_to(np.asarray(sigma_sum_override, dtype=np.float64), (n,)), 0.01, 0.85)
        sig_diff = np.clip(np.broadcast_to(np.asarray(sigma_diff_override, dtype=np.float64), (n,)), 0.01, 0.85)
    else:
        ss_raw, sd_raw = sigma_form_to_sum_diff(sigma_form=sigma_form, rho_form=rho_form, epistemic_var=epistemic_var)
        sig_sum = np.clip(np.broadcast_to(ss_raw, (n,)), 0.01, 0.85)
        sig_diff = np.clip(np.broadcast_to(sd_raw, (n,)), 0.01, 0.85)

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)

    # Exact symmetric bisection matching derivative_markets_gh.py
    lo = np.zeros(n, dtype=np.float64)
    hi = np.full(n, 2.5, dtype=np.float64)
    p_hi = np.maximum(pt, 1.0 - pt)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = _p_match_only_vec(mu0 + mid, mu0 - mid, sig_sum, sig_diff, bo, z, w)
        go_up = pm < p_hi
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)

    delta_pos = np.where(np.abs(pt - 0.5) < 1e-12, 0.0, 0.5 * (lo + hi))
    delta = np.where(pt >= 0.5, delta_pos, -delta_pos)
    m1 = mu0 + delta
    m2 = mu0 - delta

    is5 = bo == 5
    has_bo5 = bool(np.any(is5))

    p_2_0 = np.zeros(n, dtype=np.float64)
    p_2_1 = np.zeros(n, dtype=np.float64)
    p_1_2 = np.zeros(n, dtype=np.float64)
    p_0_2 = np.zeros(n, dtype=np.float64)
    p_3_0 = np.zeros(n, dtype=np.float64)
    p_3_1 = np.zeros(n, dtype=np.float64)
    p_3_2 = np.zeros(n, dtype=np.float64)
    p_2_3 = np.zeros(n, dtype=np.float64)
    p_1_3 = np.zeros(n, dtype=np.float64)
    p_0_3 = np.zeros(n, dtype=np.float64)
    p_tb_match = np.zeros(n, dtype=np.float64)
    pmf_tot = np.zeros((n, 66), dtype=np.float64)

    for i in range(n_quad):
        zi = sig_sum * z[i]
        wi = w[i]
        for j in range(n_quad):
            wij = wi * w[j]
            zj = sig_diff * z[j]
            p1 = gh.sigmoid_vec(m1 + zi + zj)
            p2 = gh.sigmoid_vec(m2 + zi - zj)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            ptb = gh.p_tiebreak_vec(p1, p2)

            wt, lt, _, _ = dmg._set_score_pmf_vec(h1, h2, ptb)
            ps = np.clip(wt.sum(axis=1), 0.0, 1.0)
            qs = np.clip(lt.sum(axis=1), 0.0, 1.0)
            p_tb_set = np.clip(wt[:, 13] + lt[:, 13], 0.0, 1.0)
            qtb = 1.0 - p_tb_set

            # Set betting probabilities
            p20 = ps * ps
            p21 = 2.0 * ps * ps * qs
            p12 = 2.0 * ps * qs * qs
            p02 = qs * qs

            # Convolve 2 sets and 3 sets for Total Games PMF
            wt2 = dmg._conv_batch(wt, wt)
            lt2 = dmg._conv_batch(lt, lt)
            wt2_lt = dmg._conv_batch(wt2, lt)
            lt2_wt = dmg._conv_batch(lt2, wt)

            bo3_tot = np.zeros((n, 66), dtype=np.float64)
            bo3_tot[:, :27] += wt2 + lt2
            bo3_tot[:, :40] += 2.0 * (wt2_lt + lt2_wt)

            if has_bo5:
                p30 = ps ** 3
                p31 = 3.0 * (ps ** 3) * qs
                p32 = 6.0 * (ps ** 3) * (qs ** 2)
                p23 = 6.0 * (ps ** 2) * (qs ** 3)
                p13 = 3.0 * ps * (qs ** 3)
                p03 = qs ** 3

                wt3 = dmg._conv_batch(wt2, wt)
                lt3 = dmg._conv_batch(lt2, lt)
                wt3_lt = dmg._conv_batch(wt3, lt)
                lt3_wt = dmg._conv_batch(lt3, wt)
                wt3_lt2 = dmg._conv_batch(wt3, lt2)
                lt3_wt2 = dmg._conv_batch(lt3, wt2)

                bo5_tot = np.zeros((n, 66), dtype=np.float64)
                bo5_tot[:, :40] += wt3 + lt3
                bo5_tot[:, :53] += 3.0 * (wt3_lt + lt3_wt)
                bo5_tot[:, :66] += 6.0 * (wt3_lt2 + lt3_wt2)

                p_3_0 += wij * np.where(is5, p30, 0.0)
                p_3_1 += wij * np.where(is5, p31, 0.0)
                p_3_2 += wij * np.where(is5, p32, 0.0)
                p_2_3 += wij * np.where(is5, p23, 0.0)
                p_1_3 += wij * np.where(is5, p13, 0.0)
                p_0_3 += wij * np.where(is5, p03, 0.0)
                p_2_0 += wij * np.where(is5, 0.0, p20)
                p_2_1 += wij * np.where(is5, 0.0, p21)
                p_1_2 += wij * np.where(is5, 0.0, p12)
                p_0_2 += wij * np.where(is5, 0.0, p02)

                ptb_m = np.where(
                    is5,
                    (p30 + p03) * (1.0 - qtb ** 3) + (p31 + p13) * (1.0 - qtb ** 4) + (p32 + p23) * (1.0 - qtb ** 5),
                    (p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3),
                )
                p_tb_match += wij * ptb_m
                pmf_tot += wij * np.where(is5[:, None], bo5_tot, bo3_tot)
            else:
                p_2_0 += wij * p20
                p_2_1 += wij * p21
                p_1_2 += wij * p12
                p_0_2 += wij * p02
                p_tb_match += wij * ((p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3))
                pmf_tot += wij * bo3_tot

    # Renormalize tiny numerical drift
    bo3_sum = np.maximum(p_2_0 + p_2_1 + p_1_2 + p_0_2, 1e-12)
    p_2_0 = np.where(is5, 0.0, p_2_0 / bo3_sum)
    p_2_1 = np.where(is5, 0.0, p_2_1 / bo3_sum)
    p_1_2 = np.where(is5, 0.0, p_1_2 / bo3_sum)
    p_0_2 = np.where(is5, 0.0, p_0_2 / bo3_sum)

    if has_bo5:
        bo5_sum = np.maximum(p_3_0 + p_3_1 + p_3_2 + p_2_3 + p_1_3 + p_0_3, 1e-12)
        p_3_0 = np.where(is5, p_3_0 / bo5_sum, 0.0)
        p_3_1 = np.where(is5, p_3_1 / bo5_sum, 0.0)
        p_3_2 = np.where(is5, p_3_2 / bo5_sum, 0.0)
        p_2_3 = np.where(is5, p_2_3 / bo5_sum, 0.0)
        p_1_3 = np.where(is5, p_1_3 / bo5_sum, 0.0)
        p_0_3 = np.where(is5, p_0_3 / bo5_sum, 0.0)

    pmf_tot = pmf_tot / np.maximum(pmf_tot.sum(axis=1, keepdims=True), 1e-12)
    g_vals = np.arange(66, dtype=np.float64)[None, :]
    exp_tot = (pmf_tot * g_vals).sum(axis=1)
    sd_tot = np.sqrt(np.maximum(0.25, (pmf_tot * (g_vals - exp_tot[:, None]) ** 2).sum(axis=1)))
    p_over_22_5 = np.clip((pmf_tot * (g_vals > 22.5)).sum(axis=1), 1e-5, 1.0 - 1e-5)

    p_match_out = np.where(is5, p_3_0 + p_3_1 + p_3_2, p_2_0 + p_2_1)
    return pd.DataFrame({
        "p_match": np.clip(p_match_out, 1e-6, 1.0 - 1e-6),
        "p_2_0": p_2_0,
        "p_2_1": p_2_1,
        "p_1_2": p_1_2,
        "p_0_2": p_0_2,
        "p_3_0": p_3_0,
        "p_3_1": p_3_1,
        "p_3_2": p_3_2,
        "p_2_3": p_2_3,
        "p_1_3": p_1_3,
        "p_0_3": p_0_3,
        "exp_total_games": exp_tot,
        "sd_total_games": sd_tot,
        "p_over_22_5": p_over_22_5,
        "p_tiebreak_match": np.clip(p_tb_match, 1e-6, 1.0 - 1e-6),
    })
