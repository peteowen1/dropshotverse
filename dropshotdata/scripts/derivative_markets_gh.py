"""Exact 2D Gauss-Hermite derivative market pricer for Tennis (Set Betting,
Tiebreak Probabilities, Total Games & Game Handicaps).

Uses dropshotverse's exact point-to-game-to-set Markov chain integrated over
correlated match-day form uncertainty (`sigma_form`, `rho_form`) — zero Monte
Carlo noise, exact orientation symmetry (`1e-12`), and coherent with Match Odds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import tennis_physics_gh as gh


def _set_score_pmf_vec(
    p_hold_1: np.ndarray,
    p_hold_2: np.ndarray,
    p_tb_win_1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact discrete single-set PMF over total games (6..13) and game margin (-6..+6).

    Returns `(w_tot, l_tot, w_mrg, l_mrg)` where:
      - `w_tot[n, g]`: P(P1 wins set with total games = g), g in 0..13
      - `l_tot[n, g]`: P(P2 wins set with total games = g), g in 0..13
      - `w_mrg[n, m+6]`: P(P1 wins set with game margin g1 - g2 = m), m in -6..+6
      - `l_mrg[n, m+6]`: P(P2 wins set with game margin g1 - g2 = m), m in -6..+6
    Averaged over both coin-toss first-server orders for exact P1 <-> P2 symmetry.
    """
    n = len(p_hold_1)
    w_tot = np.zeros((n, 14), dtype=float)
    l_tot = np.zeros((n, 14), dtype=float)
    w_mrg = np.zeros((n, 13), dtype=float)
    l_mrg = np.zeros((n, 13), dtype=float)

    for first_srv in (0, 1):
        dp = np.zeros((7, 7, n), dtype=float)
        dp[0, 0, :] = 1.0
        for g1 in range(7):
            for g2 in range(7):
                if g1 == 6 and g2 <= 4:
                    m_mass = 0.5 * dp[g1, g2]
                    w_tot[:, g1 + g2] += m_mass
                    w_mrg[:, (g1 - g2) + 6] += m_mass
                    continue
                if g2 == 6 and g1 <= 4:
                    m_mass = 0.5 * dp[g1, g2]
                    l_tot[:, g1 + g2] += m_mass
                    l_mrg[:, (g1 - g2) + 6] += m_mass
                    continue
                if g1 == 6 and g2 == 6:
                    continue
                if g1 == 6 and g2 == 5:
                    srv1 = ((g1 + g2 + first_srv) % 2) == 0
                    pw1 = p_hold_1 if srv1 else (1.0 - p_hold_2)
                    m75 = 0.5 * dp[6, 5] * pw1
                    w_tot[:, 12] += m75
                    w_mrg[:, 2 + 6] += m75
                    dp[6, 6] += dp[6, 5] * (1.0 - pw1)
                    continue
                if g1 == 5 and g2 == 6:
                    srv1 = ((g1 + g2 + first_srv) % 2) == 0
                    pw1 = p_hold_1 if srv1 else (1.0 - p_hold_2)
                    m57 = 0.5 * dp[5, 6] * (1.0 - pw1)
                    l_tot[:, 12] += m57
                    l_mrg[:, -2 + 6] += m57
                    dp[6, 6] += dp[5, 6] * pw1
                    continue
                mass = dp[g1, g2]
                if not np.any(mass):
                    continue
                srv1 = ((g1 + g2 + first_srv) % 2) == 0
                pw1 = p_hold_1 if srv1 else (1.0 - p_hold_2)
                dp[g1 + 1, g2] += mass * pw1
                dp[g1, g2 + 1] += mass * (1.0 - pw1)

        tb_mass = 0.5 * dp[6, 6]
        w_tb = tb_mass * p_tb_win_1
        l_tb = tb_mass * (1.0 - p_tb_win_1)
        w_tot[:, 13] += w_tb
        l_tot[:, 13] += l_tb
        w_mrg[:, 1 + 6] += w_tb
        l_mrg[:, -1 + 6] += l_tb

    return w_tot, l_tot, w_mrg, l_mrg


def _conv_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact discrete 1D convolution along axis=1 for a batch `(n, L1)` and `(n, L2)`."""
    n, l1 = a.shape
    l2 = b.shape[1]
    out = np.zeros((n, l1 + l2 - 1), dtype=float)
    for k in range(l2):
        bk = b[:, k : k + 1]
        if np.any(bk):
            out[:, k : k + l1] += a * bk
    return out


_GH_1D_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gh_1d_grid(n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _GH_1D_CACHE.get(n_quad)
    if cached is not None:
        return cached
    x, w = np.polynomial.hermite.hermgauss(n_quad)
    res = (np.sqrt(2.0) * x, w / np.sqrt(np.pi))
    _GH_1D_CACHE[n_quad] = res
    return res


def _apply_hold_logit_shift(h: np.ndarray, hold_shift: np.ndarray | None) -> np.ndarray:
    if hold_shift is None:
        return h
    hc = np.clip(h, 1e-6, 1.0 - 1e-6)
    return gh.sigmoid_vec(np.log(hc / (1.0 - hc)) + hold_shift)


def price_tennis_games_and_handicaps(
    p_match_target: np.ndarray | float,
    total_line: np.ndarray | float = 22.5,
    handicap_p1: np.ndarray | float = -2.5,
    base_spw: np.ndarray | float = 0.635,
    epistemic_var: np.ndarray | float = 0.04,
    best_of: np.ndarray | int = 3,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
    n_quad: int = 5,
    n_iter: int = 24,
    sigma_sum_override: np.ndarray | float | None = None,
    sigma_diff_override: np.ndarray | float | None = None,
    sigma_diff_set_override: np.ndarray | float | None = None,
    hold_shift_override: np.ndarray | float | None = None,
) -> pd.DataFrame:
    """Exact discrete 2D GH pricer for Tennis Total Games O/U & Game Handicap.

    Match-seeded from any calibrated `p_match_target` (so marginal match odds,
    set betting, total games Over/Under, and game handicap are 100% mutually
    coherent with zero Monte Carlo noise and exact `1e-10` P1 <-> P2 symmetry).

    Pass optional `(sigma_sum_override, sigma_diff_override)` (e.g. Wave 4 H4 dispersion
    from `deriv_dispersion_model.py`: `atp_bo3=0.2211/0.1814`, `atp_bo5=0.1130/0.1497`,
    `wta_bo3=0.1795/0.1772`) to price Total Games & Game Handicap with verified Wave 4
    dispersion (Locked ATP Main n=2,158 TG CRPS 3.6179 -> 3.6044, p=0.0107; Locked
    Betfair Handicap 6% AU qK +2.70% -> +6.39% / exB +0.63% -> +4.97%).

    Sign convention for `handicap_p1`:
      Player 1 covers `handicap_p1` iff `(games_p1 - games_p2) + handicap_p1 > 0`
      (e.g. `-3.5` requires P1 to win by 4+ games; `+3.5` allows P1 to lose by up to 3 games).
    """
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=float)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    tl = np.broadcast_to(np.asarray(total_line, dtype=float), (n,))
    hc = np.broadcast_to(np.asarray(handicap_p1, dtype=float), (n,))
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=float), (n,)), 0.40, 0.80)
    ev = np.broadcast_to(np.asarray(epistemic_var, dtype=float), (n,))
    bo = np.broadcast_to(np.asarray(best_of, dtype=int), (n,))
    mu0 = np.log(bs / (1.0 - bs))

    # Exact symmetric bisection matching price_set_betting_from_match_prob
    lo = np.zeros(n, dtype=float)
    hi = np.full(n, 2.5, dtype=float)
    p_hi = np.maximum(pt, 1.0 - pt)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = _price_tennis_p_match_only(
            mu0 + mid, ev, mu0 - mid, ev,
            best_of=bo, sigma_form=sigma_form, rho_form=rho_form, n_quad=n_quad,
            sigma_sum_override=sigma_sum_override, sigma_diff_override=sigma_diff_override,
            sigma_diff_set_override=sigma_diff_set_override, hold_shift_override=hold_shift_override,
        )
        go_up = pm < p_hi
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    delta_pos = np.where(np.abs(pt - 0.5) < 1e-12, 0.0, 0.5 * (lo + hi))
    delta = np.where(pt >= 0.5, delta_pos, -delta_pos)
    m1 = mu0 + delta
    m2 = mu0 - delta

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)
    use_override = (sigma_sum_override is not None) and (sigma_diff_override is not None)
    if use_override:
        sig_sum = np.broadcast_to(np.asarray(sigma_sum_override, dtype=float), (n,))
        sig_diff = np.broadcast_to(np.asarray(sigma_diff_override, dtype=float), (n,))
    else:
        s1 = np.sqrt(np.maximum(ev + sigma_form ** 2, 1e-9))
        s2 = s1
        rho_eff = np.clip(rho_form * (sigma_form ** 2) / np.maximum(s1 * s2, 1e-9), -0.99, 0.99)
        a_pos = np.sqrt(0.5 * (1.0 + rho_eff))
        a_neg = np.sqrt(0.5 * (1.0 - rho_eff))

    sig_diff_set = (
        np.broadcast_to(np.asarray(sigma_diff_set_override, dtype=float), (n,))
        if sigma_diff_set_override is not None
        else None
    )
    has_set_disp = sig_diff_set is not None and bool(np.any(sig_diff_set > 1e-9))
    zs_set, ws_set = _gh_1d_grid(3) if has_set_disp else (np.array([0.0]), np.array([1.0]))
    hold_shift = (
        np.broadcast_to(np.asarray(hold_shift_override, dtype=float), (n,))
        if (hold_shift_override is not None and bool(np.any(np.abs(np.asarray(hold_shift_override, dtype=float)) > 1e-9)))
        else None
    )

    # Total games support: 0..65 (len 66); Game margin support: -30..+30 (offset +30, len 61)
    pmf_tot = np.zeros((n, 66), dtype=float)
    pmf_mrg = np.zeros((n, 61), dtype=float)
    is5 = bo == 5

    for i in range(n_quad):
        for j in range(n_quad):
            wij = w[i] * w[j]
            if use_override:
                l1_base = m1 + sig_sum * z[i] + sig_diff * z[j]
                l2_base = m2 + sig_sum * z[i] - sig_diff * z[j]
            else:
                z1 = a_pos * z[i] + a_neg * z[j]
                z2 = a_pos * z[i] - a_neg * z[j]
                l1_base = m1 + s1 * z1
                l2_base = m2 + s2 * z2

            if has_set_disp:
                wt = np.zeros((n, 14), dtype=float)
                lt = np.zeros((n, 14), dtype=float)
                wm = np.zeros((n, 13), dtype=float)
                lm = np.zeros((n, 13), dtype=float)
                for k in range(len(zs_set)):
                    dz = sig_diff_set * zs_set[k]
                    p1 = gh.sigmoid_vec(l1_base + dz)
                    p2 = gh.sigmoid_vec(l2_base - dz)
                    h1 = _apply_hold_logit_shift(gh.p_game_vec(p1), hold_shift)
                    h2 = _apply_hold_logit_shift(gh.p_game_vec(p2), hold_shift)
                    ptb = gh.p_tiebreak_vec(p1, p2)
                    wtk, ltk, wmk, lmk = _set_score_pmf_vec(h1, h2, ptb)
                    wt += ws_set[k] * wtk
                    lt += ws_set[k] * ltk
                    wm += ws_set[k] * wmk
                    lm += ws_set[k] * lmk
            else:
                p1 = gh.sigmoid_vec(l1_base)
                p2 = gh.sigmoid_vec(l2_base)
                h1 = _apply_hold_logit_shift(gh.p_game_vec(p1), hold_shift)
                h2 = _apply_hold_logit_shift(gh.p_game_vec(p2), hold_shift)
                ptb = gh.p_tiebreak_vec(p1, p2)
                wt, lt, wm, lm = _set_score_pmf_vec(h1, h2, ptb)

            # Convolve 2 sets (len 27 for tot, 25 for mrg) and 3 sets (len 40 for tot, 37 for mrg)
            wt2 = _conv_batch(wt, wt)
            lt2 = _conv_batch(lt, lt)
            wm2 = _conv_batch(wm, wm)
            lm2 = _conv_batch(lm, lm)

            # Bo3: 2-0 (wt2), 0-2 (lt2), 2-1 (2 * wt2 * lt), 1-2 (2 * lt2 * wt)
            wt2_lt = _conv_batch(wt2, lt)
            lt2_wt = _conv_batch(lt2, wt)
            wm2_lm = _conv_batch(wm2, lm)
            lm2_wm = _conv_batch(lm2, wm)

            bo3_tot = np.zeros((n, 66), dtype=float)
            bo3_tot[:, :27] += wt2 + lt2
            bo3_tot[:, :40] += 2.0 * (wt2_lt + lt2_wt)

            bo3_mrg = np.zeros((n, 61), dtype=float)
            # 2-set margin shifted by +12 -> place at offset +30-12 = 18..42
            bo3_mrg[:, 18:43] += wm2 + lm2
            # 3-set margin shifted by +18 -> place at offset +30-18 = 12..48
            bo3_mrg[:, 12:49] += 2.0 * (wm2_lm + lm2_wm)

            if np.any(is5):
                wt3 = _conv_batch(wt2, wt)
                lt3 = _conv_batch(lt2, lt)
                wm3 = _conv_batch(wm2, wm)
                lm3 = _conv_batch(lm2, lm)
                wt3_lt = _conv_batch(wt3, lt)
                lt3_wt = _conv_batch(lt3, wt)
                wm3_lm = _conv_batch(wm3, lm)
                lm3_wm = _conv_batch(lm3, wm)
                wt3_lt2 = _conv_batch(wt3, lt2)
                lt3_wt2 = _conv_batch(lt3, wt2)
                wm3_lm2 = _conv_batch(wm3, lm2)
                lm3_wm2 = _conv_batch(lm3, wm2)

                bo5_tot = np.zeros((n, 66), dtype=float)
                bo5_tot[:, :40] += wt3 + lt3
                bo5_tot[:, :53] += 3.0 * (wt3_lt + lt3_wt)
                bo5_tot[:, :66] += 6.0 * (wt3_lt2 + lt3_wt2)

                bo5_mrg = np.zeros((n, 61), dtype=float)
                bo5_mrg[:, 12:49] += wm3 + lm3
                bo5_mrg[:, 6:55] += 3.0 * (wm3_lm + lm3_wm)
                bo5_mrg[:, 0:61] += 6.0 * (wm3_lm2 + lm3_wm2)

                pmf_tot += wij * np.where(is5[:, None], bo5_tot, bo3_tot)
                pmf_mrg += wij * np.where(is5[:, None], bo5_mrg, bo3_mrg)
            else:
                pmf_tot += wij * bo3_tot
                pmf_mrg += wij * bo3_mrg

    # Normalize tiny truncation/rounding drift
    pmf_tot = pmf_tot / np.maximum(pmf_tot.sum(axis=1, keepdims=True), 1e-12)
    pmf_mrg = pmf_mrg / np.maximum(pmf_mrg.sum(axis=1, keepdims=True), 1e-12)

    g_vals = np.arange(66, dtype=float)[None, :]
    m_vals = (np.arange(61, dtype=float) - 30.0)[None, :]

    exp_tot = (pmf_tot * g_vals).sum(axis=1)
    sd_tot = np.sqrt(np.maximum(0.0, (pmf_tot * (g_vals - exp_tot[:, None]) ** 2).sum(axis=1)))
    exp_mrg = (pmf_mrg * m_vals).sum(axis=1)
    sd_mrg = np.sqrt(np.maximum(0.0, (pmf_mrg * (m_vals - exp_mrg[:, None]) ** 2).sum(axis=1)))

    # Exact Over/Under & Handicap cover (push-adjusted for integer lines via 0.5 push split!)
    p_over = (pmf_tot * (g_vals > tl[:, None] + 1e-9)).sum(axis=1)
    p_push_tot = (pmf_tot * (np.abs(g_vals - tl[:, None]) <= 1e-9)).sum(axis=1)
    p_under = (pmf_tot * (g_vals < tl[:, None] - 1e-9)).sum(axis=1)
    # Push-excluded (money-back) Over probability for clean betting/pricing
    p_over_ex_push = p_over / np.maximum(1.0 - p_push_tot, 1e-12)

    p_cov = (pmf_mrg * (m_vals + hc[:, None] > 1e-9)).sum(axis=1)
    p_push_hc = (pmf_mrg * (np.abs(m_vals + hc[:, None]) <= 1e-9)).sum(axis=1)
    p_cov_ex_push = p_cov / np.maximum(1.0 - p_push_hc, 1e-12)

    return pd.DataFrame({
        "p_match": pt,
        "exp_total_games": exp_tot,
        "sd_total_games": sd_tot,
        "p_over_games": p_over_ex_push,
        "p_under_games": 1.0 - p_over_ex_push,
        "p_push_games": p_push_tot,
        "exp_game_margin": exp_mrg,
        "sd_game_margin": sd_mrg,
        "p_cover_handicap": p_cov_ex_push,
        "p_push_handicap": p_push_hc,
    })


def _set_dist_vec(p_hold_1: np.ndarray, p_hold_2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact single-set distribution via DP on game scores (g1, g2) in 0..6.

    Returns `(p_set_1, p_tb_in_set, exp_games_in_set)` for each match element.
    Alternating serve is averaged over both first-server orders for exact
    orientation symmetry (serving first is decided by pre-match coin toss).
    """
    n = len(p_hold_1)
    q_hold_1 = 1.0 - p_hold_1
    q_hold_2 = 1.0 - p_hold_2
    p_s1_tot = np.zeros(n, dtype=float)
    p_tb_tot = np.zeros(n, dtype=float)
    eg_tot = np.zeros(n, dtype=float)

    for first_srv in (0, 1):
        dp = np.zeros((7, 7, n), dtype=float)
        dp[0, 0, :] = 1.0
        p_s1 = np.zeros(n, dtype=float)
        eg = np.zeros(n, dtype=float)

        for g1 in range(7):
            for g2 in range(7):
                if g1 == 6 and g2 <= 4:
                    mass = dp[g1, g2]
                    p_s1 += mass
                    eg += (g1 + g2) * mass
                    continue
                if g2 == 6 and g1 <= 4:
                    eg += (g1 + g2) * dp[g1, g2]
                    continue
                if g1 == 6 and g2 == 6:
                    continue
                if g1 == 6 and g2 == 5:
                    srv1 = ((g1 + g2 + first_srv) % 2) == 0
                    pw1 = p_hold_1 if srv1 else q_hold_2
                    pw2 = q_hold_1 if srv1 else p_hold_2
                    m65 = dp[6, 5]
                    p_s1 += m65 * pw1
                    eg += 12.0 * m65 * pw1
                    dp[6, 6] += m65 * pw2
                    continue
                if g1 == 5 and g2 == 6:
                    srv1 = ((g1 + g2 + first_srv) % 2) == 0
                    pw1 = p_hold_1 if srv1 else q_hold_2
                    pw2 = q_hold_1 if srv1 else p_hold_2
                    m56 = dp[5, 6]
                    eg += 12.0 * m56 * pw2
                    dp[6, 6] += m56 * pw1
                    continue
                mass = dp[g1, g2]
                srv1 = ((g1 + g2 + first_srv) % 2) == 0
                pw1 = p_hold_1 if srv1 else q_hold_2
                pw2 = q_hold_1 if srv1 else p_hold_2
                dp[g1 + 1, g2] += mass * pw1
                dp[g1, g2 + 1] += mass * pw2

        p_tb = dp[6, 6]
        p_s1_tot += 0.5 * p_s1
        p_tb_tot += 0.5 * p_tb
        eg_tot += 0.5 * (eg + 13.0 * p_tb)

    return p_s1_tot, p_tb_tot, eg_tot


_GH_2D_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _gh_2d_grid(n_quad: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cached = _GH_2D_CACHE.get(n_quad)
    if cached is not None:
        return cached
    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)
    res = (np.repeat(z, n_quad), np.tile(z, n_quad), np.outer(w, w).ravel())
    _GH_2D_CACHE[n_quad] = res
    return res


def _price_tennis_p_match_only(
    d1_mean: np.ndarray,
    d1_var: np.ndarray,
    d2_mean: np.ndarray,
    d2_var: np.ndarray,
    best_of: np.ndarray | int = 3,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
    n_quad: int = 5,
    sigma_sum_override: np.ndarray | float | None = None,
    sigma_diff_override: np.ndarray | float | None = None,
    sigma_diff_set_override: np.ndarray | float | None = None,
    hold_shift_override: np.ndarray | float | None = None,
) -> np.ndarray:
    m1 = np.atleast_1d(np.asarray(d1_mean, dtype=float))
    v1 = np.atleast_1d(np.asarray(d1_var, dtype=float))
    m2 = np.atleast_1d(np.asarray(d2_mean, dtype=float))
    v2 = np.atleast_1d(np.asarray(d2_var, dtype=float))
    n = len(m1)
    bo = np.broadcast_to(np.asarray(best_of, dtype=int), (n,))
    zi, zj, wij = _gh_2d_grid(n_quad)
    q = len(wij)

    if sigma_sum_override is not None and sigma_diff_override is not None:
        sig_sum = np.broadcast_to(np.asarray(sigma_sum_override, dtype=float), (n,))
        sig_diff = np.broadcast_to(np.asarray(sigma_diff_override, dtype=float), (n,))
        l1_2d = m1[:, None] + sig_sum[:, None] * zi[None, :] + sig_diff[:, None] * zj[None, :]
        l2_2d = m2[:, None] + sig_sum[:, None] * zi[None, :] - sig_diff[:, None] * zj[None, :]
    else:
        s1 = np.sqrt(np.maximum(v1 + sigma_form ** 2, 1e-9))
        s2 = np.sqrt(np.maximum(v2 + sigma_form ** 2, 1e-9))
        rho_eff = np.clip(rho_form * (sigma_form ** 2) / np.maximum(s1 * s2, 1e-9), -0.99, 0.99)
        a_pos = np.sqrt(0.5 * (1.0 + rho_eff))
        a_neg = np.sqrt(0.5 * (1.0 - rho_eff))

        l1_2d = m1[:, None] + s1[:, None] * (a_pos[:, None] * zi[None, :] + a_neg[:, None] * zj[None, :])
        l2_2d = m2[:, None] + s2[:, None] * (a_pos[:, None] * zi[None, :] - a_neg[:, None] * zj[None, :])

    sig_diff_set = (
        np.broadcast_to(np.asarray(sigma_diff_set_override, dtype=float), (n,))
        if sigma_diff_set_override is not None
        else None
    )
    has_set_disp = sig_diff_set is not None and bool(np.any(sig_diff_set > 1e-9))
    hold_shift_flat = (
        np.repeat(np.broadcast_to(np.asarray(hold_shift_override, dtype=float), (n,)), q)
        if (hold_shift_override is not None and bool(np.any(np.abs(np.asarray(hold_shift_override, dtype=float)) > 1e-9)))
        else None
    )

    if has_set_disp:
        zs_set, ws_set = _gh_1d_grid(3)
        ps = np.zeros((n, q), dtype=float)
        sds_2d = sig_diff_set[:, None]
        for k in range(len(zs_set)):
            dz = sds_2d * zs_set[k]
            p1 = gh.sigmoid_vec((l1_2d + dz).ravel())
            p2 = gh.sigmoid_vec((l2_2d - dz).ravel())
            h1 = _apply_hold_logit_shift(gh.p_game_vec(p1), hold_shift_flat)
            h2 = _apply_hold_logit_shift(gh.p_game_vec(p2), hold_shift_flat)
            p_tb_win = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, _ = _set_dist_vec(h1, h2)
            ps += ws_set[k] * np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0).reshape(n, q)
    else:
        p1 = gh.sigmoid_vec(l1_2d.ravel())
        p2 = gh.sigmoid_vec(l2_2d.ravel())
        h1 = _apply_hold_logit_shift(gh.p_game_vec(p1), hold_shift_flat)
        h2 = _apply_hold_logit_shift(gh.p_game_vec(p2), hold_shift_flat)
        p_tb_win = gh.p_tiebreak_vec(p1, p2)
        p_s1_notb, p_tb_set, _ = _set_dist_vec(h1, h2)
        ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0).reshape(n, q)
    qs = 1.0 - ps
    pm3 = (ps ** 2) * (1.0 + 2.0 * qs)
    pm5 = (ps ** 3) * (1.0 + 3.0 * qs + 6.0 * (qs ** 2))
    return np.where((bo == 5)[:, None], pm5, pm3) @ wij


def price_tennis_derivatives(
    d1_mean: np.ndarray,
    d1_var: np.ndarray,
    d2_mean: np.ndarray,
    d2_var: np.ndarray,
    best_of: np.ndarray | int = 3,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
    n_quad: int = 5,
    sigma_sum_override: np.ndarray | float | None = None,
    sigma_diff_override: np.ndarray | float | None = None,
    sigma_diff_set_override: np.ndarray | float | None = None,
    hold_shift_override: np.ndarray | float | None = None,
) -> pd.DataFrame:
    """Price coherent Tennis Match Odds + Set Betting + Number of Sets + Win-a-Set + Tiebreak + Total Games."""
    m1 = np.atleast_1d(np.asarray(d1_mean, dtype=float))
    v1 = np.atleast_1d(np.asarray(d1_var, dtype=float))
    m2 = np.atleast_1d(np.asarray(d2_mean, dtype=float))
    v2 = np.atleast_1d(np.asarray(d2_var, dtype=float))
    n = len(m1)
    bo = np.broadcast_to(np.asarray(best_of, dtype=int), (n,))
    zi, zj, wij = _gh_2d_grid(n_quad)
    q = len(wij)

    if sigma_sum_override is not None and sigma_diff_override is not None:
        sig_sum = np.broadcast_to(np.asarray(sigma_sum_override, dtype=float), (n,))
        sig_diff = np.broadcast_to(np.asarray(sigma_diff_override, dtype=float), (n,))
        l1_2d = m1[:, None] + sig_sum[:, None] * zi[None, :] + sig_diff[:, None] * zj[None, :]
        l2_2d = m2[:, None] + sig_sum[:, None] * zi[None, :] - sig_diff[:, None] * zj[None, :]
    else:
        s1 = np.sqrt(np.maximum(v1 + sigma_form ** 2, 1e-9))
        s2 = np.sqrt(np.maximum(v2 + sigma_form ** 2, 1e-9))
        rho_eff = np.clip(rho_form * (sigma_form ** 2) / np.maximum(s1 * s2, 1e-9), -0.99, 0.99)
        a_pos = np.sqrt(0.5 * (1.0 + rho_eff))
        a_neg = np.sqrt(0.5 * (1.0 - rho_eff))

        l1_2d = m1[:, None] + s1[:, None] * (a_pos[:, None] * zi[None, :] + a_neg[:, None] * zj[None, :])
        l2_2d = m2[:, None] + s2[:, None] * (a_pos[:, None] * zi[None, :] - a_neg[:, None] * zj[None, :])

    sig_diff_set = (
        np.broadcast_to(np.asarray(sigma_diff_set_override, dtype=float), (n,))
        if sigma_diff_set_override is not None
        else None
    )
    has_set_disp = sig_diff_set is not None and bool(np.any(sig_diff_set > 1e-9))
    hold_shift_flat = (
        np.repeat(np.broadcast_to(np.asarray(hold_shift_override, dtype=float), (n,)), q)
        if (hold_shift_override is not None and bool(np.any(np.abs(np.asarray(hold_shift_override, dtype=float)) > 1e-9)))
        else None
    )

    if has_set_disp:
        zs_set, ws_set = _gh_1d_grid(3)
        ps = np.zeros((n, q), dtype=float)
        p_tb_set_2d = np.zeros((n, q), dtype=float)
        eg_set_2d = np.zeros((n, q), dtype=float)
        sds_2d = sig_diff_set[:, None]
        for k in range(len(zs_set)):
            dz = sds_2d * zs_set[k]
            p1 = gh.sigmoid_vec((l1_2d + dz).ravel())
            p2 = gh.sigmoid_vec((l2_2d - dz).ravel())
            h1 = _apply_hold_logit_shift(gh.p_game_vec(p1), hold_shift_flat)
            h2 = _apply_hold_logit_shift(gh.p_game_vec(p2), hold_shift_flat)
            p_tb_win = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, eg_set = _set_dist_vec(h1, h2)
            ps += ws_set[k] * np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0).reshape(n, q)
            p_tb_set_2d += ws_set[k] * p_tb_set.reshape(n, q)
            eg_set_2d += ws_set[k] * eg_set.reshape(n, q)
    else:
        p1 = gh.sigmoid_vec(l1_2d.ravel())
        p2 = gh.sigmoid_vec(l2_2d.ravel())
        h1 = _apply_hold_logit_shift(gh.p_game_vec(p1), hold_shift_flat)
        h2 = _apply_hold_logit_shift(gh.p_game_vec(p2), hold_shift_flat)
        p_tb_win = gh.p_tiebreak_vec(p1, p2)
        p_s1_notb, p_tb_set, eg_set = _set_dist_vec(h1, h2)
        ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0).reshape(n, q)
        p_tb_set_2d = p_tb_set.reshape(n, q)
        eg_set_2d = eg_set.reshape(n, q)
    qs = 1.0 - ps

    p20 = ps ** 2
    p21 = 2.0 * p20 * qs
    p12 = 2.0 * ps * (qs ** 2)
    p02 = qs ** 2

    p30 = ps ** 3
    p31 = 3.0 * p30 * qs
    p32 = 6.0 * p30 * (qs ** 2)
    p23 = 6.0 * p20 * (qs ** 3)
    p13 = 3.0 * ps * (qs ** 3)
    p03 = qs ** 3

    is5 = (bo == 5)[:, None]
    pm = np.where(is5, p30 + p31 + p32, p20 + p21)
    p_str = np.where(is5, p30 + p03, p20 + p02)
    p_dec = np.where(is5, p32 + p23, p21 + p12)
    e_sets = np.where(
        is5,
        3.0 * (p30 + p03) + 4.0 * (p31 + p13) + 5.0 * (p32 + p23),
        2.0 * (p20 + p02) + 3.0 * (p21 + p12),
    )
    qtb = 1.0 - p_tb_set_2d
    p_tb_m = np.where(
        is5,
        (p30 + p03) * (1.0 - qtb ** 3) + (p31 + p13) * (1.0 - qtb ** 4) + (p32 + p23) * (1.0 - qtb ** 5),
        (p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3),
    )

    p_2_0_out = np.where(is5, 0.0, p20) @ wij
    p_2_1_out = np.where(is5, 0.0, p21) @ wij
    p_1_2_out = np.where(is5, 0.0, p12) @ wij
    p_0_2_out = np.where(is5, 0.0, p02) @ wij
    p_3_0_out = np.where(is5, p30, 0.0) @ wij
    p_3_1_out = np.where(is5, p31, 0.0) @ wij
    p_3_2_out = np.where(is5, p32, 0.0) @ wij
    p_2_3_out = np.where(is5, p23, 0.0) @ wij
    p_1_3_out = np.where(is5, p13, 0.0) @ wij
    p_0_3_out = np.where(is5, p03, 0.0) @ wij
    is5_1d = bo == 5

    out = {
        "p_match": pm @ wij,
        "p_2_0": p_2_0_out,
        "p_2_1": p_2_1_out,
        "p_1_2": p_1_2_out,
        "p_0_2": p_0_2_out,
        "p_3_0": p_3_0_out,
        "p_3_1": p_3_1_out,
        "p_3_2": p_3_2_out,
        "p_2_3": p_2_3_out,
        "p_1_3": p_1_3_out,
        "p_0_3": p_0_3_out,
        "p_straight_sets": p_str @ wij,
        "p_deciding_set": p_dec @ wij,
        "p_2_sets": np.where(is5_1d, 0.0, p_2_0_out + p_0_2_out),
        "p_3_sets": np.where(is5_1d, p_3_0_out + p_0_3_out, p_2_1_out + p_1_2_out),
        "p_4_sets": np.where(is5_1d, p_3_1_out + p_1_3_out, 0.0),
        "p_5_sets": np.where(is5_1d, p_3_2_out + p_2_3_out, 0.0),
        "p_p1_wins_set": np.where(is5_1d, 1.0 - p_0_3_out, 1.0 - p_0_2_out),
        "p_p2_wins_set": np.where(is5_1d, 1.0 - p_3_0_out, 1.0 - p_2_0_out),
        "p_tiebreak_match": p_tb_m @ wij,
        "exp_total_games": (e_sets * eg_set_2d) @ wij,
    }
    return pd.DataFrame(out)


def price_set_betting_from_match_prob(
    p_match_target: np.ndarray | float,
    base_spw: np.ndarray | float = 0.635,
    epistemic_var: np.ndarray | float = 0.04,
    best_of: np.ndarray | int = 3,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
    n_quad: int = 5,
    n_iter: int = 24,
    sigma_sum_override: np.ndarray | float | None = None,
    sigma_diff_override: np.ndarray | float | None = None,
    sigma_diff_set_override: np.ndarray | float | None = None,
    hold_shift_override: np.ndarray | float | None = None,
) -> pd.DataFrame:
    """Seed exact 2D/2-Level GH derivative markets from any calibrated Match Odds probability.

    Pass optional `(sigma_sum_override, sigma_diff_override, sigma_diff_set_override, hold_shift_override)`
    to price Market-Anchored Set Betting / Number of Sets without duplicating the bisection solver;
    when omitted, uses exact legacy `(sigma_form, rho_form, epistemic_var)` eigen-rotated dispersion.
    """
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=float)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=float), (n,)), 0.40, 0.80)
    ev = np.broadcast_to(np.asarray(epistemic_var, dtype=float), (n,))
    bo = np.broadcast_to(np.asarray(best_of, dtype=int), (n,))
    mu0 = np.log(bs / (1.0 - bs))

    lo = np.zeros(n, dtype=float)
    hi = np.full(n, 2.5, dtype=float)
    p_hi = np.maximum(pt, 1.0 - pt)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = _price_tennis_p_match_only(
            mu0 + mid, ev, mu0 - mid, ev,
            best_of=bo, sigma_form=sigma_form, rho_form=rho_form, n_quad=n_quad,
            sigma_sum_override=sigma_sum_override, sigma_diff_override=sigma_diff_override,
            sigma_diff_set_override=sigma_diff_set_override, hold_shift_override=hold_shift_override,
        )
        go_up = pm < p_hi
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)

    delta_pos = np.where(np.abs(pt - 0.5) < 1e-12, 0.0, 0.5 * (lo + hi))
    delta = np.where(pt >= 0.5, delta_pos, -delta_pos)
    return price_tennis_derivatives(
        mu0 + delta, ev, mu0 - delta, ev,
        best_of=bo, sigma_form=sigma_form, rho_form=rho_form, n_quad=n_quad,
        sigma_sum_override=sigma_sum_override, sigma_diff_override=sigma_diff_override,
        sigma_diff_set_override=sigma_diff_set_override, hold_shift_override=hold_shift_override,
    )
