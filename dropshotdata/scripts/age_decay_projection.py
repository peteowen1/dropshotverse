"""OOS-validated M6_EloLag (zero-drift OU layoff + prediction-time active-age-lag)
& 12-month futures projection for Tennis.

Fitted strictly on Tune (<= 2023) and validated one-shot on untouched 2024-2026
Holdout (15,184 Tour / 109,142 All matches; 1,089 player-years for 12m futures):

  - Longitudinal within-player era-centered concave age curves (piecewise-quadratic, 0 at peak):
      * ATP: peak_age = 28.9 yr (slope -23.3/yr at 35, -33.1/yr at 38, -42.5/yr at 41)
      * WTA: peak_age = 30.1 yr (slope -11.8/yr at 35, -18.1/yr at 38, -24.0/yr at 41)
  - Zero-drift Elo pool + prediction-time M6_EloLag (`alpha = 1.0`, Tune-selected):
      * Inside the Elo loop: pure M6 OU layoff decay ONLY (grace = 0.1581 yr ~57.7d,
        tau = 12.4446 yr, mu_repl = 1211.3) and zero-drift state updates from `p_state` —
        NO in-loop age injection that contaminates the Elo pool.
      * Track each player's Elo-gain-weighted effective age-curve baseline `mu_bar_elo`
        updated alongside Elo with matching effective learning rate
        `eta = min(0.5, K * p * (1 - p) * ln(10)/400)`.
      * At prediction time: `elo_pred = max(ELO_FLOOR, elo_layoff_decayed + alpha * (mu(age_now) - mu_bar_elo))`.
      * Strictly OOS Holdout (2024-2026 Tour, n=15,184): 0.60653 All-Tour LL
        (-0.00250 vs M6_ZeroDrift, -0.00426 vs M6_Gap_Prod), 0.60998 Age 34+ LL
        (+5.4pp -> +0.81pp bias, -0.01094 LL), 0.50532 >=365d LL (-0.02763 LL).
  - 12-month-ahead futures Elo projection (`project_12m_futures_elo`):
      * Strictly Tune (2014-2023) fitted concave curve + mean-reversion slopes
        (ATP beta_age = 1.6004, WTA beta_age = 1.4951); cuts -5.95 ATP / -3.55 pooled
        Elo RMSE on 2024-2026 Holdout (p = 1.15e-23).
  - Missing DOB / age gracefully falls back to `delta_age = 0.0` (or unconditional mean
    reversion for futures); monotonic post-peak decline and bounded asymptotic floor
    (`ELO_FLOOR = 800.0`).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25
ELO_TO_LOGIT = math.log(10.0) / 400.0
ELO_FLOOR = 800.0
KALMAN_MU_FLOOR = -4.0

AGE_MIN_CLAMP = 14.0
AGE_MAX_CLAMP = 54.0
LAYOFF_AGE_GATE_DAYS = 120.0

DEFAULT_MODE = "m6"
M6_ELOLAG_ALPHA = 1.0
ELOLAG_ETA_CAP = 0.5

# Exact Tune (2014-2023) parameters from tennis_results.json & ema_lag_cross_sport.json
M6_PARAMS: dict[str, float] = {
    "grace_yr": 0.1581,
    "tau_yr": 12.4446,
    "mu_repl": 1211.3,
    "alpha_age": 1.4261,
}

M7_PARAMS: dict[str, float] = {
    "lam": 0.0439,
    "power": 1.7117,
    "mu_repl": 1098.6,
    "alpha_age": 1.4614,
}

# Strictly Tune (2014-2023) fitted 12-month-ahead futures Elo projection params
# (verified one-shot on 2024-2026 Holdout: ATP -5.95 Elo RMSE, pooled p = 1.15e-23)
FUTURES_12M_PARAMS: dict[str, dict[str, float]] = {
    "atp": {
        "intercept": 44.7711,
        "slope_elo": 0.9754,
        "beta_age": 1.6004,
        "base_intercept": 98.0622,
        "base_slope_elo": 0.9526,
    },
    "wta": {
        "intercept": 29.9876,
        "slope_elo": 0.9817,
        "beta_age": 1.4951,
        "base_intercept": 93.9864,
        "base_slope_elo": 0.9618,
    },
}

# Exact Tune (<= 2023) strictly concave piecewise-quadratic age curve knots & slopes
_AGE_KNOTS = (17.0, 20.0, 23.0, 26.0, 29.0, 32.0, 35.0, 38.0, 41.0)

_AGE_CURVE_SPECS: dict[str, dict[str, object]] = {
    "atp": {
        "peak_age": 28.9,
        "knots": _AGE_KNOTS,
        "slopes": (
            57.528442,
            43.026639,
            28.037575,
            13.248473,
            -0.431915,
            -12.561424,
            -23.286165,
            -33.099216,
            -42.451319,
        ),
    },
    "wta": {
        "peak_age": 30.1,
        "knots": _AGE_KNOTS,
        "slopes": (
            43.695360,
            32.448260,
            21.561802,
            11.591065,
            2.774102,
            -4.950432,
            -11.804674,
            -18.068834,
            -24.037746,
        ),
    },
}


class ConcaveAgeCurve:
    """Smooth strictly concave piecewise-quadratic age curve in Elo points (0 at peak)."""

    def __init__(self, knots: tuple[float, ...], slopes: tuple[float, ...], peak_age: float):
        self.knots = tuple(float(k) for k in knots)
        self.slopes = tuple(float(s) for s in slopes)
        self.peak_age = float(peak_age)
        vals = [0.0] * len(self.knots)
        for i in range(1, len(self.knots)):
            dx = self.knots[i] - self.knots[i - 1]
            vals[i] = vals[i - 1] + 0.5 * (self.slopes[i - 1] + self.slopes[i]) * dx
        self._raw_vals = tuple(vals)
        # Precompute O(1) uniform-step lookup metadata when knots are evenly spaced
        steps = [self.knots[i] - self.knots[i - 1] for i in range(1, len(self.knots))]
        if steps and all(abs(st - steps[0]) < 1e-9 for st in steps):
            self._uniform_step: float | None = float(steps[0])
            self._inv_step: float = 1.0 / float(steps[0])
        else:
            self._uniform_step = None
            self._inv_step = 0.0
        peak_val = self._eval_raw(self.peak_age)
        self.vals = tuple(v - peak_val for v in vals)

    def _eval_at(self, a: float, vals: tuple[float, ...]) -> float:
        k = self.knots
        s = self.slopes
        if a <= k[0]:
            return float(vals[0] + s[0] * (a - k[0]))
        if a >= k[-1]:
            s_end = min(0.0, s[-1])
            return float(vals[-1] + s_end * (a - k[-1]))
        if self._uniform_step is not None:
            idx = int((a - k[0]) * self._inv_step)
            if idx >= len(k) - 1:
                idx = len(k) - 2
            elif idx < 0:
                idx = 0
        else:
            idx = len(k) - 2
            for j in range(len(k) - 1):
                if a < k[j + 1]:
                    idx = j
                    break
        dx = a - k[idx]
        seg = k[idx + 1] - k[idx]
        s_a = s[idx] + (s[idx + 1] - s[idx]) * (dx / seg)
        return float(vals[idx] + 0.5 * (s[idx] + s_a) * dx)

    def _eval_raw(self, age: float) -> float:
        return self._eval_at(float(age), self._raw_vals)

    def eval(self, age: float) -> float:
        """Evaluate curve (Elo vs peak <= 0), clamped smoothly to [AGE_MIN_CLAMP, AGE_MAX_CLAMP]."""
        a = min(AGE_MAX_CLAMP, max(AGE_MIN_CLAMP, float(age)))
        return self._eval_at(a, self.vals)


AGE_CURVES: dict[str, ConcaveAgeCurve] = {
    tour: ConcaveAgeCurve(
        knots=spec["knots"],  # type: ignore[arg-type]
        slopes=spec["slopes"],  # type: ignore[arg-type]
        peak_age=spec["peak_age"],  # type: ignore[arg-type]
    )
    for tour, spec in _AGE_CURVE_SPECS.items()
}


def _norm_tour(tour: str | None) -> str:
    t = str(tour or "atp").strip().lower()
    return "wta" if t.startswith("w") else "atp"


def _valid_age(age: float | None) -> float | None:
    if age is None:
        return None
    try:
        x = float(age)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x < 12.0 or x > 90.0:
        return None
    return x


def eval_age_curve(tour: str, age: float) -> float:
    """Return longitudinal concave age curve value in Elo points (0 at peak)."""
    return AGE_CURVES[_norm_tour(tour)].eval(age)


def age_curve_delta(
    tour: str,
    age_last: float | None,
    age_now: float | None,
    *,
    alpha_age: float | None = None,
    days_gap: float | None = None,
    zero_drift: bool = True,
    mode: str = DEFAULT_MODE,
) -> float:
    """Compute additive longitudinal concave age delta in Elo points.

    - Gracefully returns 0.0 when DOB / age is missing or non-finite.
    - If `age_last` is omitted while `age_now` and `days_gap` are provided, infers
      `age_last = age_now - max(0.0, days_gap) / 365.25`.
    - When `zero_drift=True`, post-peak decline (`delta < 0`) always applies while
      pre-peak maturation (`delta > 0`) applies only on genuine layoffs (`> 120d`),
      preventing tour-wide Elo ceiling inflation across active young players.
    """
    an = _valid_age(age_now)
    al = _valid_age(age_last)
    if al is None and an is not None and days_gap is not None:
        try:
            g = float(days_gap)
        except (TypeError, ValueError):
            g = float("nan")
        if math.isfinite(g) and g > 0.0:
            al = _valid_age(an - g / DAYS_PER_YEAR)
    if an is None or al is None or an <= al:
        return 0.0

    if alpha_age is None:
        params = M7_PARAMS if str(mode).lower() == "m7" else M6_PARAMS
        alpha = params["alpha_age"]
    else:
        alpha = float(alpha_age)
    if alpha <= 0.0:
        return 0.0

    curve = AGE_CURVES[_norm_tour(tour)]
    delta = alpha * (curve.eval(an) - curve.eval(al))
    if zero_drift and delta > 0.0:
        eff_days = (an - al) * DAYS_PER_YEAR if days_gap is None else max(0.0, float(days_gap))
        if eff_days <= LAYOFF_AGE_GATE_DAYS:
            return 0.0
    return float(delta)


def layoff_keep_factor(days_gap: float, mode: str = DEFAULT_MODE) -> tuple[float, float]:
    """Return `(keep_factor, mu_repl)` for M6 (Exp-OU) or M7 (Rational) layoff decay."""
    g = max(0.0, float(days_gap))
    dt_yr = g / DAYS_PER_YEAR
    m = str(mode or DEFAULT_MODE).strip().lower()
    if m == "m7":
        p = M7_PARAMS
        keep = 1.0 / (1.0 + p["lam"] * (dt_yr ** p["power"])) if dt_yr > 0.0 else 1.0
        return float(keep), float(p["mu_repl"])
    # Default: M6_Hybrid_OU_Age
    p = M6_PARAMS
    if dt_yr <= p["grace_yr"]:
        return 1.0, float(p["mu_repl"])
    keep = math.exp(-(dt_yr - p["grace_yr"]) / p["tau_yr"])
    return float(keep), float(p["mu_repl"])


def layoff_decay_only(
    rating: float,
    days_gap: float,
    *,
    mode: str = DEFAULT_MODE,
    elo_floor: float = ELO_FLOOR,
) -> float:
    """Pure layoff OU/rational decay with ZERO age injection (for zero-drift Elo state updates)."""
    r = float(rating)
    if not math.isfinite(r):
        return r
    g = max(0.0, float(days_gap)) if (days_gap is not None and math.isfinite(float(days_gap))) else 0.0
    if g <= 0.0:
        return r
    keep, mu_repl = layoff_keep_factor(g, mode=mode)
    if keep >= 1.0:
        return r
    return float(max(float(elo_floor), mu_repl + (r - mu_repl) * keep))


def elo_effective_eta(
    k_val: float,
    p_expected: float,
    *,
    eta_cap: float = ELOLAG_ETA_CAP,
) -> float:
    """Effective linear learning rate of an Elo update: `min(eta_cap, K * p * (1 - p) * ln(10)/400)`."""
    p = min(1.0 - 1e-10, max(1e-10, float(p_expected)))
    eta = float(k_val) * p * (1.0 - p) * ELO_TO_LOGIT
    return float(min(float(eta_cap), max(0.0, eta)))


def update_mu_bar_elo(
    mu_bar: float | None,
    age_now: float | None,
    k_val: float,
    p_expected: float,
    *,
    tour: str = "atp",
    eta_cap: float = ELOLAG_ETA_CAP,
) -> float | None:
    """Update a player's Elo-weighted effective age-curve baseline `mu_bar_elo`.

    - Missing/invalid `age_now` leaves `mu_bar` unchanged.
    - First observation with valid age initializes `mu_bar = mu_age(age_now)`.
    - Subsequent observations update `mu_bar += eta * (mu_now - mu_bar)` with
      `eta = min(eta_cap, K * p * (1 - p) * ln(10)/400)`, matching the Elo step's
      exact effective learning rate.
    """
    an = _valid_age(age_now)
    if an is None:
        return mu_bar
    mu_now = eval_age_curve(tour, an)
    if mu_bar is None or not math.isfinite(float(mu_bar)):
        return float(mu_now)
    eta = elo_effective_eta(k_val, p_expected, eta_cap=eta_cap)
    return float(float(mu_bar) + eta * (mu_now - float(mu_bar)))


def elo_lag_delta(
    tour: str,
    age_now: float | None,
    mu_bar_elo: float | None,
    *,
    alpha_lag: float = M6_ELOLAG_ALPHA,
) -> float:
    """Compute prediction-time M6_EloLag shift `alpha_lag * (mu_age(age_now) - mu_bar_elo)`.

    Gracefully returns `0.0` when `age_now` is missing/invalid, `mu_bar_elo` is missing/non-finite,
    or `alpha_lag <= 0.0`.
    """
    an = _valid_age(age_now)
    if an is None or mu_bar_elo is None:
        return 0.0
    mb = float(mu_bar_elo)
    a = float(alpha_lag)
    if not math.isfinite(mb) or not math.isfinite(a) or a <= 0.0:
        return 0.0
    return float(a * (eval_age_curve(tour, an) - mb))


def project_elo_lag_as_of(
    rating_state: float,
    days_gap: float,
    *,
    tour: str = "atp",
    age_now: float | None = None,
    mu_bar_elo: float | None = None,
    alpha_lag: float = M6_ELOLAG_ALPHA,
    mode: str = DEFAULT_MODE,
    elo_floor: float = ELO_FLOOR,
) -> float:
    """Prediction-time M6_EloLag projection from a zero-drift Elo state.

    Applies pure OU/rational layoff decay over `days_gap`, then adds prediction-time
    active-age-lag adjustment `alpha_lag * (mu_age(age_now) - mu_bar_elo)` (even when
    `days_gap == 0.0` for active players), with graceful `0.0` fallback when DOB or
    `mu_bar_elo` is missing and bounded asymptotic floor `elo_floor`.
    """
    r = float(rating_state)
    if not math.isfinite(r):
        return r
    g = max(0.0, float(days_gap)) if (days_gap is not None and math.isfinite(float(days_gap))) else 0.0
    if g > 0.0:
        keep, mu_repl = layoff_keep_factor(g, mode=mode)
        r_dec = mu_repl + (r - mu_repl) * keep
    else:
        r_dec = r
    delta_lag = elo_lag_delta(tour, age_now, mu_bar_elo, alpha_lag=alpha_lag)
    return float(max(float(elo_floor), r_dec + delta_lag))


def project_12m_futures_elo(
    elo_now: float,
    age_now: float | None,
    tour: str = "atp",
    *,
    horizon_yr: float = 1.0,
    beta_age: float | None = None,
    elo_floor: float = ELO_FLOOR,
) -> float:
    """Project year-ahead (12-month default) futures Elo using strictly Tune-fitted
    concave age curves & per-tour mean-reversion + age-delta slopes.

    Exact Tune (2014-2023) formula at `horizon_yr = 1.0`:
      `elo_proj = intercept + slope_elo * elo_now + beta_age * (mu(age_now + 1) - mu(age_now))`
      with ATP `beta_age = 1.6004`, WTA `beta_age = 1.4951`.
    Scales smoothly for general `horizon_yr >= 0`, falls back gracefully to unconditional
    mean-reversion when DOB/age is missing, and respects `elo_floor`.
    """
    r = float(elo_now)
    if not math.isfinite(r):
        return r
    h = max(0.0, float(horizon_yr)) if (horizon_yr is not None and math.isfinite(float(horizon_yr))) else 1.0
    if h == 0.0:
        return float(max(float(elo_floor), r))

    t = _norm_tour(tour)
    p = FUTURES_12M_PARAMS[t]
    an = _valid_age(age_now)
    if an is None:
        # Missing DOB fallback: Tune-fitted unconditional mean reversion (exact at h=1.0)
        s0 = p["base_slope_elo"]
        eq0 = p["base_intercept"] / (1.0 - s0)
        proj = eq0 + (r - eq0) * (s0 ** h)
        return float(max(float(elo_floor), proj))

    s = p["slope_elo"]
    eq = p["intercept"] / (1.0 - s)
    base_mr = eq + (r - eq) * (s ** h)
    beta = p["beta_age"] if beta_age is None else float(beta_age)
    curve = AGE_CURVES[t]
    d_mu = curve.eval(an + h) - curve.eval(an)
    return float(max(float(elo_floor), base_mr + beta * d_mu))


def project_elo_as_of(
    rating: float,
    days_gap: float,
    *,
    tour: str = "atp",
    age_last: float | None = None,
    age_now: float | None = None,
    mu_bar_elo: float | None = None,
    mode: str = DEFAULT_MODE,
    zero_drift: bool = True,
    alpha_age: float | None = None,
    elo_floor: float = ELO_FLOOR,
) -> float:
    """Project an Elo rating forward over `days_gap` via M6_EloLag (when `mu_bar_elo` is
    provided) or hybrid layoff decay + incremental concave age delta (when advancing an
    already-adjusted rating forward in time).

    Uses all-surface layoff `days_gap` (caller passes gap from player's last match on ANY surface),
    handles missing DOB gracefully (`delta_age = 0.0`), and enforces a bounded asymptotic floor.
    """
    if mu_bar_elo is not None:
        return project_elo_lag_as_of(
            rating,
            days_gap,
            tour=tour,
            age_now=age_now,
            mu_bar_elo=mu_bar_elo,
            alpha_lag=(M6_ELOLAG_ALPHA if alpha_age is None else float(alpha_age)),
            mode=mode,
            elo_floor=elo_floor,
        )

    r = float(rating)
    if not math.isfinite(r):
        return r
    g = max(0.0, float(days_gap)) if (days_gap is not None and math.isfinite(float(days_gap))) else 0.0
    if g <= 0.0:
        return r

    keep, mu_repl = layoff_keep_factor(g, mode=mode)
    r_dec = mu_repl + (r - mu_repl) * keep
    delta_age = age_curve_delta(
        tour,
        age_last,
        age_now,
        alpha_age=alpha_age,
        days_gap=g,
        zero_drift=zero_drift,
        mode=mode,
    )
    return float(max(float(elo_floor), r_dec + delta_age))


def project_kalman_mu_as_of(
    mu: float,
    days_gap: float,
    *,
    tour: str = "atp",
    age_last: float | None = None,
    age_now: float | None = None,
    mu0: float = -0.25,
    grace_days: float = 120.0,
    tau_yr: float = 2.0,
    alpha_age: float | None = None,
    zero_drift: bool = True,
    mu_floor: float = KALMAN_MU_FLOOR,
) -> tuple[float, float]:
    """Project Kalman logit skill `mu` forward via OU mean reversion + concave age curve delta.

    Returns `(mu_projected, ou_decay_factor)` where `ou_decay_factor` is also used to decay
    surface residuals cleanly.
    """
    m = float(mu)
    g = max(0.0, float(days_gap)) if (days_gap is not None and math.isfinite(float(days_gap))) else 0.0
    eff_days = g - float(grace_days)
    if eff_days > 0.0 and tau_yr > 0.0:
        dec = math.exp(-(eff_days / DAYS_PER_YEAR) / float(tau_yr))
        m_dec = float(mu0) + (m - float(mu0)) * dec
    else:
        dec = 1.0
        m_dec = m

    delta_elo = age_curve_delta(
        tour,
        age_last,
        age_now,
        alpha_age=alpha_age,
        days_gap=g,
        zero_drift=zero_drift,
    )
    m_proj = max(float(mu_floor), m_dec + delta_elo * ELO_TO_LOGIT)
    return float(m_proj), float(dec)


def load_dob_days_map(
    raw_github_dir: Path | str | None,
    extra_age_ref: Mapping[str, tuple[float, pd.Timestamp]] | None = None,
) -> dict[str, int]:
    """Load `uid -> DOB epoch days (since 1970-01-01)` from Sackmann `{tour}_players.csv` + optional age_ref.

    Returns `{}` gracefully when raw CSVs are absent (e.g. offline synthetic tests).
    """
    t0 = pd.Timestamp("1970-01-01")
    dob_days: dict[str, int] = {}

    if raw_github_dir is not None:
        base = Path(raw_github_dir)
        if base.exists():
            for tour in ("atp", "wta"):
                fp = base / tour / f"{tour}_players.csv"
                if not fp.exists():
                    continue
                try:
                    pdf = pd.read_csv(fp, usecols=["player_id", "dob"], low_memory=False)
                except Exception:
                    continue
                for pid, dob in zip(pdf["player_id"], pdf["dob"]):
                    if pd.notna(pid) and pd.notna(dob):
                        try:
                            s = str(int(float(dob)))
                            if len(s) == 8:
                                yr, mo, dy = int(s[:4]), int(s[4:6]), int(s[6:8])
                                if 1900 <= yr <= 2015:
                                    mo = mo if 1 <= mo <= 12 else 7
                                    dy = dy if 1 <= dy <= 28 else 15
                                    dt = pd.Timestamp(year=yr, month=mo, day=dy)
                                    dob_days[f"{tour}:{int(pid)}"] = int((dt - t0).days)
                        except Exception:
                            pass

    if extra_age_ref:
        for uid, (age, ref_ts) in extra_age_ref.items():
            if uid not in dob_days and pd.notna(ref_ts):
                a = _valid_age(age)
                if a is not None:
                    ref_d = int((pd.Timestamp(ref_ts) - t0).days)
                    dob_days[uid] = int(round(ref_d - a * DAYS_PER_YEAR))

    return dob_days
