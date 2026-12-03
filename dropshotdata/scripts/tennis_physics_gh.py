"""Fast NumPy-vectorized exact tennis match physics + 2D Gauss-Hermite integration.

Implements exact closed-form game, 7-pt / 10-pt tiebreak (Newton & Keller geometric
tail), set DP, and Bo3 / Bo5 match probability — integrated over bivariate Normal
epistemic + match-day form uncertainty using tensor Gauss-Hermite quadrature.

Key physics insight (from C:/dev/MODELING-PLAYBOOK.md):
  - Plugging point estimates (sigmoid(d1_mean), sigmoid(d2_mean)) into p_match()
    causes massive Jensen's-inequality overconfidence (standalone LL ~0.70, worse
    than coin flip).
  - Match-day form shock delta_form ~ N(0, sigma_form^2) shifts Player A's serve
    logit UP (+delta_form) and Player B's serve logit DOWN (-delta_form), inducing
    negative covariance (-rho * sigma_form^2) between (d1, d2), while epistemic
    serve/return posterior variances (d1_var, d2_var) add independent uncertainty.
  - Using Cholesky-transformed 2D Gauss-Hermite quadrature integrates both
    deterministically in milliseconds across 100k+ matches.
"""
from __future__ import annotations

import numpy as np


def sigmoid_vec(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def p_game_vec(p: np.ndarray) -> np.ndarray:
    """Vectorized exact probability server wins a standard service game."""
    p = np.clip(p, 0.0, 1.0)
    q = 1.0 - p
    p2 = p * p
    p3 = p2 * p
    p4 = p2 * p2
    denom = np.maximum(1e-15, 1.0 - 2.0 * p * q)
    base = p4 * (1.0 + 4.0 * q + 10.0 * q * q)
    deuce = 20.0 * p3 * (q * q * q) * p2 / denom
    return np.clip(base + deuce, 0.0, 1.0)


def p_tiebreak_vec(p_a: np.ndarray, p_b: np.ndarray, target: int = 7) -> np.ndarray:
    """Vectorized exact probability A wins a `target`-point tiebreak (7 or 10).

    Uses backward DP over (a, b) with alternating serve A, B, B, A, A, ... and
    exact geometric tail from (target-1, target-1).
    """
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    shape = np.broadcast_shapes(p_a.shape, p_b.shape)
    pa = np.broadcast_to(p_a, shape)
    pb = np.broadcast_to(p_b, shape)
    qa = 1.0 - pb  # P(A wins point when B serves)

    # Exact deuce tail from (target-1, target-1)
    num = pa * qa
    den = num + (1.0 - pa) * pb
    p_deuce = np.where(den > 1e-15, num / np.maximum(den, 1e-15), 0.5)

    m = target - 1
    # dp[(a, b)] = P(A wins tiebreak from score (a, b))
    dp = np.empty((target + 1, target + 1) + shape, dtype=np.float64)
    dp[target, :m] = 1.0
    dp[:m, target] = 0.0
    dp[m, m] = p_deuce

    # Fill backward by total points k = a + b from 2*m - 1 down to 0
    for k in range(2 * m - 1, -1, -1):
        a_serves = (k % 4) in (0, 3)
        p_pt = pa if a_serves else qa
        a_lo = max(0, k - m)
        a_hi = min(m, k)
        for a in range(a_lo, a_hi + 1):
            b = k - a
            # Check transitions to (a+1, b) and (a, b+1)
            v_win = 1.0 if (a + 1 == target and b <= target - 2) else dp[a + 1, b]
            v_los = 0.0 if (b + 1 == target and a <= target - 2) else dp[a, b + 1]
            dp[a, b] = p_pt * v_win + (1.0 - p_pt) * v_los
    return dp[0, 0]


def p_set_vec(p_a: np.ndarray, p_b: np.ndarray, tb_target: int = 7) -> np.ndarray:
    """Vectorized exact probability A wins a standard tiebreak set.

    Newton & Keller (1994) proved P(A wins set) is invariant to who serves first,
    so a single backward DP with A serving game 0 is exact.
    """
    ga = p_game_vec(p_a)          # P(A holds serve)
    gb_break = 1.0 - p_game_vec(p_b)  # P(A breaks B's serve)
    tb = p_tiebreak_vec(p_a, p_b, target=tb_target)

    shape = tb.shape
    dp = np.empty((7, 7) + shape, dtype=np.float64)
    dp[6, 6] = tb
    # Terminal boundaries reached from 5-5 -> 6-5 or 5-6
    # Fill 6-5 and 5-6 explicitly (game 11: k=11 -> B serves since 11%2==1)
    # Wait: at (6, 5), k=11 (odd -> B serves): A wins if breaks (7-5), else 6-6 (tb)
    dp[6, 5] = gb_break * 1.0 + (1.0 - gb_break) * tb
    # At (5, 6), k=11 (odd -> B serves): A reaches 6-6 if breaks (tb), else 5-7 (0)
    dp[5, 6] = gb_break * tb

    # Fill backward by total games k = a + b from 10 down to 0
    for k in range(10, -1, -1):
        p_g = ga if (k % 2 == 0) else gb_break
        a_lo = max(0, k - 5)
        a_hi = min(5, k)
        for a in range(a_lo, a_hi + 1):
            b = k - a
            v_win = 1.0 if (a + 1 == 6 and b <= 4) else dp[a + 1, b]
            v_los = 0.0 if (b + 1 == 6 and a <= 4) else dp[a, b + 1]
            dp[a, b] = p_g * v_win + (1.0 - p_g) * v_los
    return dp[0, 0]


def p_match_vec(p_a: np.ndarray,
                p_b: np.ndarray,
                best_of: np.ndarray | int,
                deciding_tb_10: np.ndarray | bool = False) -> np.ndarray:
    """Vectorized exact Bo3 / Bo5 match win probability (with optional 10-pt deciding TB)."""
    q = p_set_vec(p_a, p_b, tb_target=7)
    bo = np.broadcast_to(np.asarray(best_of), q.shape)
    dt10 = np.broadcast_to(np.asarray(deciding_tb_10, dtype=bool), q.shape)

    if np.any(dt10):
        q_dec = p_set_vec(p_a, p_b, tb_target=10)
        q_dec = np.where(dt10, q_dec, q)
    else:
        q_dec = q

    # Bo3: win 2-0 (q^2) or reach 1-1 (2*q*(1-q)) and win deciding set (q_dec)
    p_bo3 = q * q + 2.0 * q * (1.0 - q) * q_dec
    # Bo5: win 3-0 (q^3), 3-1 (3*q^3*(1-q)), or reach 2-2 (6*q^2*(1-q)^2) and win deciding set (q_dec)
    p_bo5 = (q ** 3) * (1.0 + 3.0 * (1.0 - q)) + 6.0 * (q * q) * ((1.0 - q) ** 2) * q_dec
    return np.where(bo == 5, p_bo5, p_bo3)


def p_match_gh_vec(d1_mean: np.ndarray,
                   d1_var: np.ndarray,
                   d2_mean: np.ndarray,
                   d2_var: np.ndarray,
                   best_of: np.ndarray | int,
                   sigma_form: float = 0.12,
                   rho_form: float = 0.85,
                   epistemic_scale: float = 1.0,
                   bo5_dampen_exp: float = 0.0,
                   n_quad: int = 5,
                   deciding_tb_10: np.ndarray | bool = False) -> np.ndarray:
    """2D Gauss-Hermite integrated match win probability over epistemic + match-day variance.

    Parameters
    ----------
    d1_mean, d2_mean : array-like
        Expected serve-point log-odds for Player A serving (d1) and Player B serving (d2).
    d1_var, d2_var : array-like
        Posterior epistemic variance on d1 and d2.
    best_of : array-like or int
        3 or 5.
    sigma_form : float
        SD of correlated match-day form shock on the serve-point logit scale.
    rho_form : float
        Anti-correlation in [0, 1] of match-day form between d1 and d2
        (good day for A raises d1 and lowers d2 -> cov = -rho_form * sigma_form^2).
    epistemic_scale : float
        Multiplier on epistemic variance (default 1.0).
    bo5_dampen_exp : float
        Optional long-format form-variance dampening: sigma_form * (3 / best_of)^bo5_dampen_exp.
    n_quad : int
        Gauss-Hermite nodes per axis (5 -> 25 points, exact to degree 9; 7 -> 49 points).
    deciding_tb_10 : array-like or bool
        Whether the deciding set uses a 10-point match tiebreak (post-2022 Slams).
    """
    m1 = np.asarray(d1_mean, dtype=np.float64)
    m2 = np.asarray(d2_mean, dtype=np.float64)
    v1 = np.maximum(0.0, np.asarray(d1_var, dtype=np.float64)) * (epistemic_scale ** 2)
    v2 = np.maximum(0.0, np.asarray(d2_var, dtype=np.float64)) * (epistemic_scale ** 2)
    bo = np.broadcast_to(np.asarray(best_of), m1.shape)
    dt10 = np.broadcast_to(np.asarray(deciding_tb_10, dtype=bool), m1.shape)

    sf = sigma_form * np.power(3.0 / np.maximum(bo, 3.0), bo5_dampen_exp) if bo5_dampen_exp != 0.0 else sigma_form
    sf2 = sf * sf

    s11 = v1 + sf2
    s22 = v2 + sf2
    s12 = -rho_form * sf2

    # 2x2 Cholesky L such that L @ L^T = [[s11, s12], [s12, s22]]
    l11 = np.sqrt(np.maximum(s11, 1e-12))
    l21 = s12 / l11
    l22 = np.sqrt(np.maximum(s22 - l21 * l21, 1e-12))

    # Probabilists' Gauss-Hermite nodes: z = sqrt(2)*x, w = w_raw / sqrt(pi)
    x_gh, w_gh = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x_gh
    w = w_gh / np.sqrt(np.pi)

    out = np.zeros_like(m1, dtype=np.float64)
    for ia in range(n_quad):
        za = z[ia]
        wa = w[ia]
        d1_k = m1 + l11 * za
        p1_k = sigmoid_vec(d1_k)
        for ib in range(n_quad):
            zb = z[ib]
            wb = w[ib]
            d2_k = m2 + l21 * za + l22 * zb
            p2_k = sigmoid_vec(d2_k)
            out += (wa * wb) * p_match_vec(p1_k, p2_k, bo, deciding_tb_10=dt10)

    return np.clip(out, 1e-7, 1.0 - 1e-7)
