"""2027 Grand Slam & Year-End #1 Futures Pricer + 2024-2026 Zero-Leakage Backtest.

Powered by OOS-validated M6_EloLag live ratings (`v7_ratings.parquet`) and Tune-fitted
12-month futures projection (`age_decay_projection.project_12m_futures_elo`,
dropshotverse#85: -5.95 ATP Elo RMSE, p = 1.15e-23).

Core methodology:
  1. Time-horizon Elo projection (`project_horizon_elo`):
     - Combines surface-specific Elo (`0.50 * elo_overall + 0.50 * elo_surface`,
       matching the validated Tour blend; `elo_overall` alone for Year-End #1).
     - Smoothly interpolates `project_12m_futures_elo()` for any horizon
       `h_months in [0, 18]` (mean reversion + longitudinal concave age curve).
     - Scales future latent-skill uncertainty `sigma_h = sigma_12m * sqrt(h / 12)`
       calibrated strictly on Tune (2014-2022, <= 2023; ATP 71.7, WTA 71.6 Elo).
  2. Vectorized Seeded 128-Draw Grand Slam Monte Carlo (`N = 20,000` trials):
     - Exact 32-seed Grand Slam bracket structure (Seeds 1 & 2 opposite halves,
       3-4 random halves, 5-8 random quarters, 9-16, 17-32, 96 unseeded).
     - Per-trial latent skill draw `Elo_i(t) ~ N(Elo_proj_i(t), sigma_h^2)`.
     - Exact analytical closed-form BO3 -> BO5 conversion (Viète cubic inversion)
       for ATP Slams; BO3 for WTA Slams.
     - Prices all 4 2027 Slams + 2027 Year-End #1 under BOTH Age-Projected
       (`M6_EloLag + Futures Age`) and Frozen Baseline side-by-side.
  3. Strict Zero-Leakage Historical Backtest (2024-2026: 12 Slams x 2 Tours = 24 Slams):
     - Starting from Jan 1 of each year using ONLY `elo_raw_ratings_full.parquet`
       strictly `< YYYY-01-01`, prices all 4 Slams of that year under Age-Projected
       vs Frozen Baseline (both static `sigma=0` and diffusion `sigma=sigma_h`)
       and compares Winner Log-Loss, Finalist Brier, and Top-8 Hit Rate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common
import age_decay_projection as adp

DD = _common.DD
BLOG = _common.BLOG
SCRATCH = _common.SCRATCH
RAW = _common.RAW

# Strictly Tune-calibrated (2014-2022, <= 2023) 12-month Elo residual std around
# `project_12m_futures_elo` across Top-128 Tour players (ATP n=1,096; WTA n=1,085).
SIGMA_12M_BY_TOUR: dict[str, float] = {
    "atp": 71.7,
    "wta": 71.6,
}
# Forensically clean Betfair Exchange TOURNAMENT_WINNER OOS calibration (<=2023 Tune n=54 -> 2024-2026 Locked n=34):
# Shared tournament-week latent form/court-speed shock floor (50 Elo) combined in quadrature with horizon diffusion
# cut locked 2024-2026 Runner LL gap vs Betfair Close by 31% (+0.00423 -> +0.00290) and Winner LL by -344 bps.
TOURNAMENT_WEEK_SIGMA_FLOOR: float = 50.0

SURFACE_BLEND_WEIGHT = 0.50
DAYS_PER_MONTH = adp.DAYS_PER_YEAR / 12.0  # 30.4375
DEFAULT_TRIALS = 20_000
DEFAULT_SEED = 2027
DRAW_SIZE = 128
N_SEEDS = 32
DEFAULT_SURFACE_ELO = 1500.0
ACTIVE_LOOKBACK_DAYS_2027 = 365
ACTIVE_LOOKBACK_DAYS_HIST = 400

DEFAULT_OUTPUT_PATH = Path(
    r"C:\Users\peteo\.gemini\antigravity\brain\1932a77c-6412-47c4-93e4-cee4562dc3be"
    r"\scratch\tennis_2027_futures\tennis_2027_slam_futures.json"
)

EVENTS_2027: tuple[dict[str, Any], ...] = (
    {
        "event_id": "ao_2027",
        "name": "Australian Open 2027",
        "surface": "Hard",
        "h_months": 1.5,
        "target_date": "2027-01-24",
        "kind": "slam",
    },
    {
        "event_id": "rg_2027",
        "name": "Roland Garros 2027",
        "surface": "Clay",
        "h_months": 5.5,
        "target_date": "2027-05-30",
        "kind": "slam",
    },
    {
        "event_id": "wimbledon_2027",
        "name": "Wimbledon 2027",
        "surface": "Grass",
        "h_months": 7.0,
        "target_date": "2027-07-04",
        "kind": "slam",
    },
    {
        "event_id": "us_open_2027",
        "name": "US Open 2027",
        "surface": "Hard",
        "h_months": 8.5,
        "target_date": "2027-09-05",
        "kind": "slam",
    },
    {
        "event_id": "year_end_2027",
        "name": "Year-End 2027 #1",
        "surface": "Overall",
        "h_months": 11.0,
        "target_date": "2027-11-15",
        "kind": "year_end_no1",
    },
)


# ---------------------------------------------------------------------------
# Core probability & time-horizon projection math
# ---------------------------------------------------------------------------


_LN10_OVER_400 = math.log(10.0) / 400.0


def elo_win_prob_bo3(elo_diff: float | np.ndarray) -> float | np.ndarray:
    """Standard Elo BO3 win probability `1 / (1 + 10^(-diff / 400))`."""
    if isinstance(elo_diff, np.ndarray):
        scaled = np.clip(-elo_diff * _LN10_OVER_400, -69.07755278982137, 69.07755278982137)
        return 1.0 / (1.0 + np.exp(scaled))
    scaled_f = max(-30.0, min(30.0, -float(elo_diff) / 400.0))
    return 1.0 / (1.0 + (10.0 ** scaled_f))


def bo3_to_bo5(p3: float | np.ndarray) -> float | np.ndarray:
    """Exact analytical BO3 -> BO5 conversion assuming i.i.d. set win prob `q`.

    Inverts `p3 = q^2 * (3 - 2*q)` in closed form via Viète's trigonometric cubic:
        `q = 0.5 + sin(arcsin(2*p3 - 1) / 3)`
    and returns `p5 = q^3 * (10 - 15*q + 6*q^2)`.

    Properties:
      - Exact symmetry: `bo3_to_bo5(1 - p) == 1 - bo3_to_bo5(p)` to machine precision.
      - Fixed points at 0.0, 0.5, 1.0; strictly increasing; `p5 > p3` for `p3 in (0.5, 1)`.
    """
    is_scalar = not isinstance(p3, np.ndarray)
    arr = np.asarray(p3, dtype=np.float64)
    p3_c = np.clip(arr, 0.0, 1.0)
    arg = np.clip(2.0 * p3_c - 1.0, -1.0, 1.0)
    q = 0.5 + np.sin(np.arcsin(arg) / 3.0)
    p5 = (q ** 3) * (10.0 - 15.0 * q + 6.0 * (q ** 2))
    p5 = np.clip(p5, 0.0, 1.0)
    return float(p5) if is_scalar else p5


def blend_surface_elo(
    elo_overall: float,
    elo_surface: float | None = None,
    *,
    surface_weight: float = SURFACE_BLEND_WEIGHT,
) -> float:
    """Validated Tour surface blend: `(1 - w) * elo_overall + w * elo_surface` (w=0.50)."""
    ro = float(elo_overall)
    if elo_surface is None:
        return ro
    rs = float(elo_surface)
    if not math.isfinite(rs):
        return ro
    w = float(surface_weight)
    return float((1.0 - w) * ro + w * rs)


def horizon_sigma(
    h_months: float,
    tour: str = "atp",
    *,
    sigma_12m: float | None = None,
) -> float:
    """Future latent-Elo diffusion std `sigma_h = sigma_12m * sqrt(h_months / 12)`."""
    h = max(0.0, float(h_months))
    if h == 0.0:
        return 0.0
    t = adp._norm_tour(tour)
    s12 = SIGMA_12M_BY_TOUR[t] if sigma_12m is None else max(0.0, float(sigma_12m))
    return float(s12 * math.sqrt(h / 12.0))


def project_horizon_elo(
    elo_overall: float,
    age_now: float | None,
    tour: str = "atp",
    *,
    h_months: float = 0.0,
    elo_surface: float | None = None,
    surface_weight: float = SURFACE_BLEND_WEIGHT,
    sigma_12m: float | None = None,
    elo_floor: float = adp.ELO_FLOOR,
) -> tuple[float, float]:
    """Smoothly project surface-blended Elo forward `h_months` via `project_12m_futures_elo()`.

    Returns `(elo_proj, sigma_h)`:
      - At `h_months == 0.0`: exact identity `(max(elo_floor, elo_blend), 0.0)`.
      - At `h_months == 12.0`: exact Tune-fitted `project_12m_futures_elo()` & `sigma_12m`.
      - For any `h_months in [0, 18]`: smoothly compounds mean reversion (`slope_elo ** (h/12)`)
        and integrates concave age-curve drift `beta_age * (mu(age + h/12) - mu(age))`.
    """
    h = max(0.0, float(h_months))
    elo_base = blend_surface_elo(elo_overall, elo_surface, surface_weight=surface_weight)
    elo_proj = adp.project_12m_futures_elo(
        elo_base,
        age_now,
        tour=tour,
        horizon_yr=h / 12.0,
        elo_floor=elo_floor,
    )
    sig_h = horizon_sigma(h, tour=tour, sigma_12m=sigma_12m)
    return float(elo_proj), float(sig_h)


def fair_decimal_odds(prob: float) -> float | None:
    """Return fair decimal odds `1 / prob` (rounded to 2 dp), or `None` if `prob <= 0`."""
    p = float(prob)
    if not math.isfinite(p) or p <= 0.0:
        return None
    return round(1.0 / p, 2)


# ---------------------------------------------------------------------------
# Seeded 128-draw Grand Slam & Year-End #1 vectorized Monte Carlo engine
# ---------------------------------------------------------------------------


def _raw_seed_positions(n: int) -> list[int]:
    if n == 1:
        return [1]
    prev = _raw_seed_positions(n // 2)
    out: list[int] = []
    for s in prev:
        out.append(s)
        out.append(n + 1 - s)
    return out


def standard_seed_positions(n: int = DRAW_SIZE) -> list[int]:
    """Return canonical Grand Slam bracket seed numbers by slot index (len `n`).

    Mirrors the bottom half (`[n//2:]`) so that for `n=128`:
      - slot 0 holds Seed 1 (line 1, top half) and slot 127 holds Seed 2 (line 128, bottom half),
      - Seeds 3-4 occupy opposite halves' SF anchors (slots 32 & 95),
      - Seeds 5-8 occupy the 4 quarters, Seeds 9-16 the 8 eighths, Seeds 17-32 the 16 sixteenths.
    Mirroring the second half is a binary-tree automorphism (100% identical round pairings).
    """
    raw = _raw_seed_positions(n)
    if n >= 4:
        half = n // 2
        return raw[:half] + list(reversed(raw[half:]))
    return raw


def _tier_slot_groups(n: int = DRAW_SIZE, n_seeds: int = N_SEEDS) -> tuple[list[tuple[int, int, np.ndarray]], np.ndarray]:
    """Precompute `(seed_lo, seed_hi, slot_indices)` for seeded tiers + unseeded slots."""
    slot_seeds = standard_seed_positions(n)
    tier_slots: dict[int, list[int]] = {}
    unseeded_slots: list[int] = []
    for slot_idx, s_num in enumerate(slot_seeds):
        if s_num <= n_seeds:
            tier_hi = 1 if s_num == 1 else 2 ** math.ceil(math.log2(s_num))
            tier_slots.setdefault(tier_hi, []).append(slot_idx)
        else:
            unseeded_slots.append(slot_idx)

    groups: list[tuple[int, int, np.ndarray]] = []
    for tier_hi in sorted(tier_slots.keys()):
        tier_lo = 1 if tier_hi == 1 else (tier_hi // 2) + 1
        groups.append((tier_lo, min(tier_hi, n_seeds), np.array(tier_slots[tier_hi], dtype=np.int32)))
    return groups, np.array(unseeded_slots, dtype=np.int32)


def build_seeded_brackets(
    n_players: int,
    seed_order: np.ndarray,
    n_trials: int,
    rng: np.random.Generator,
    *,
    n_seeds: int = N_SEEDS,
) -> np.ndarray:
    """Build `(n_trials, n_players)` seeded Grand Slam brackets with randomized tier placement.

    `seed_order` is a permutation of `0..n_players-1` ordered from Seed 1 -> Seed `n_players`:
      - `seed_order[0]` (Seed 1) is always placed in slot 0 (top half).
      - `seed_order[1]` (Seed 2) is always placed in slot `n_players - 1` (bottom half).
      - Seeds 3-4, 5-8, 9-16, 17-32 are shuffled uniformly across their respective tier anchor slots.
      - Remaining unseeded players (`seed_order[n_seeds:]`) are shuffled uniformly across remaining slots.
    """
    if n_players & (n_players - 1) != 0 or n_players < 2:
        raise ValueError(f"n_players must be a power of 2 >= 2, got {n_players}")
    eff_seeds = min(n_seeds, n_players)
    groups, unseeded_slots = _tier_slot_groups(n_players, eff_seeds)

    brackets = np.empty((n_trials, n_players), dtype=np.int32)
    for seed_lo, seed_hi, slots in groups:
        players = np.asarray(seed_order[seed_lo - 1 : seed_hi], dtype=np.int32)
        m = len(players)
        if m == 1:
            brackets[:, slots[0]] = players[0]
        else:
            perm = np.argsort(rng.random((n_trials, m)), axis=1)
            brackets[:, slots] = players[perm]

    unseeded_players = np.asarray(seed_order[eff_seeds:], dtype=np.int32)
    if len(unseeded_players) > 0:
        perm_u = np.argsort(rng.random((n_trials, len(unseeded_players))), axis=1)
        brackets[:, unseeded_slots] = unseeded_players[perm_u]
    return brackets


def _run_slam_mc_with_crn(
    elos_arr: np.ndarray,
    sigmas_arr: np.ndarray,
    brackets: np.ndarray,
    z: np.ndarray,
    round_uniforms: list[np.ndarray],
    *,
    best_of: int,
    elo_floor: float,
) -> dict[str, np.ndarray]:
    """Run one Slam MC scenario on shared CRN arrays (brackets, latent shocks z, round uniforms)."""
    n_trials, n_players = brackets.shape
    if np.any(sigmas_arr > 0.0):
        elo_trial = np.maximum(float(elo_floor), elos_arr[None, :] + z * sigmas_arr[None, :])
    else:
        elo_trial = np.broadcast_to(elos_arr[None, :], (n_trials, n_players))

    row_idx = np.arange(n_trials, dtype=np.int32)[:, None]
    curr = brackets
    qf_counts = np.zeros(n_players, dtype=np.int64)
    sf_counts = np.zeros(n_players, dtype=np.int64)
    f_counts = np.zeros(n_players, dtype=np.int64)
    w_counts = np.zeros(n_players, dtype=np.int64)
    is_bo5 = int(best_of) == 5

    for u in round_uniforms:
        a = curr[:, 0::2]
        b = curr[:, 1::2]
        diff = elo_trial[row_idx, a] - elo_trial[row_idx, b]
        p3 = elo_win_prob_bo3(diff)
        p_a = bo3_to_bo5(p3) if is_bo5 else p3
        curr = np.where(u < p_a, a, b)

        rem = curr.shape[1]
        if rem == 8:
            qf_counts = np.bincount(curr.ravel(), minlength=n_players)
        elif rem == 4:
            sf_counts = np.bincount(curr.ravel(), minlength=n_players)
        elif rem == 2:
            f_counts = np.bincount(curr.ravel(), minlength=n_players)
        elif rem == 1:
            w_counts = np.bincount(curr.ravel(), minlength=n_players)

    inv_n = 1.0 / float(n_trials)
    return {
        "win_prob": w_counts * inv_n,
        "final_prob": f_counts * inv_n,
        "semi_prob": sf_counts * inv_n,
        "qf_prob": qf_counts * inv_n,
    }


def _simulate_slam_mc_crn_batch(
    scenarios: list[tuple[np.ndarray, np.ndarray]],
    *,
    best_of: int = 5,
    seed_order: np.ndarray | None = None,
    n_trials: int = DEFAULT_TRIALS,
    rng_seed: int = DEFAULT_SEED,
    n_seeds: int = N_SEEDS,
    elo_floor: float = adp.ELO_FLOOR,
) -> list[dict[str, np.ndarray]]:
    """Run multiple Slam scenarios sharing one CRN draw (bit-identical to separate calls with same rng_seed)."""
    n_players = len(scenarios[0][0])
    if n_players & (n_players - 1) != 0 or n_players < 8:
        raise ValueError(f"Draw size must be a power of 2 >= 8, got {n_players}")
    seed_arr = np.arange(n_players, dtype=np.int32) if seed_order is None else np.asarray(seed_order, dtype=np.int32)
    rng = np.random.default_rng(int(rng_seed))
    brackets = build_seeded_brackets(n_players, seed_arr, n_trials, rng, n_seeds=n_seeds)
    z = rng.standard_normal((n_trials, n_players))
    round_uniforms: list[np.ndarray] = []
    width = n_players
    while width > 1:
        width //= 2
        round_uniforms.append(rng.random((n_trials, width)))
    return [
        _run_slam_mc_with_crn(
            np.asarray(elos, dtype=np.float64),
            np.asarray(sigmas, dtype=np.float64),
            brackets,
            z,
            round_uniforms,
            best_of=best_of,
            elo_floor=elo_floor,
        )
        for elos, sigmas in scenarios
    ]


def simulate_slam_mc(
    elos: np.ndarray,
    sigmas: np.ndarray,
    *,
    best_of: int = 5,
    seed_order: np.ndarray | None = None,
    n_trials: int = DEFAULT_TRIALS,
    rng_seed: int = DEFAULT_SEED,
    n_seeds: int = N_SEEDS,
    elo_floor: float = adp.ELO_FLOOR,
) -> dict[str, np.ndarray]:
    """Run vectorized `n_trials` seeded Grand Slam Monte Carlo simulations.

    Each trial draws a latent tournament skill vector `Elo_i(t) ~ N(elos[i], sigmas[i]^2)`,
    samples a valid 32-seed Grand Slam draw, and simulates all 7 knockout rounds using
    BO5 (via exact `bo3_to_bo5`) or BO3 match probabilities.

    Returns dict with arrays of shape `(n_players,)`:
      `win_prob` (sum == 1.0), `final_prob` (sum == 2.0), `semi_prob` (sum == 4.0), `qf_prob` (sum == 8.0).
    """
    elos_arr = np.asarray(elos, dtype=np.float64)
    sigmas_arr = np.asarray(sigmas, dtype=np.float64)
    if len(sigmas_arr) != len(elos_arr):
        raise ValueError("elos and sigmas must have identical length")
    return _simulate_slam_mc_crn_batch(
        [(elos_arr, sigmas_arr)],
        best_of=best_of,
        seed_order=seed_order,
        n_trials=n_trials,
        rng_seed=rng_seed,
        n_seeds=n_seeds,
        elo_floor=elo_floor,
    )[0]


def simulate_year_end_no1_mc(
    elos: np.ndarray,
    sigmas: np.ndarray,
    *,
    n_trials: int = DEFAULT_TRIALS,
    rng_seed: int = DEFAULT_SEED,
    elo_floor: float = adp.ELO_FLOOR,
) -> dict[str, np.ndarray]:
    """Simulate Year-End #1 probability as P(highest latent end-of-year Elo across trials)."""
    elos_arr = np.asarray(elos, dtype=np.float64)
    sigmas_arr = np.asarray(sigmas, dtype=np.float64)
    n_players = len(elos_arr)
    rng = np.random.default_rng(int(rng_seed))

    z = rng.standard_normal((n_trials, n_players))
    if np.any(sigmas_arr > 0.0):
        elo_trial = np.maximum(float(elo_floor), elos_arr[None, :] + z * sigmas_arr[None, :])
    else:
        elo_trial = np.broadcast_to(elos_arr[None, :], (n_trials, n_players))

    no1_idx = np.argmax(elo_trial, axis=1)
    win_counts = np.bincount(no1_idx, minlength=n_players)

    top2_idx = np.argpartition(elo_trial, -2, axis=1)[:, -2:]
    top2_counts = np.bincount(top2_idx.ravel(), minlength=n_players)

    top4_k = min(4, n_players)
    top4_idx = np.argpartition(elo_trial, -top4_k, axis=1)[:, -top4_k:]
    top4_counts = np.bincount(top4_idx.ravel(), minlength=n_players)

    inv_n = 1.0 / float(n_trials)
    return {
        "win_prob": win_counts * inv_n,
        "top2_prob": top2_counts * inv_n,
        "top4_prob": top4_counts * inv_n,
    }


# ---------------------------------------------------------------------------
# 2027 Grand Slams & Year-End #1 Pricing
# ---------------------------------------------------------------------------


def _surface_col(surface: str) -> str | None:
    s = str(surface).strip().lower()
    if s == "hard":
        return "elo_hard"
    if s == "clay":
        return "elo_clay"
    if s == "grass":
        return "elo_grass"
    return None


def _select_2027_field(v7_df: pd.DataFrame, tour: str, *, kind: str = "slam") -> pd.DataFrame:
    """Select active 128-player field for 2027 pricing.

    - Slams: Top 128 active (`days_since_last <= 365`) sorted by `rank_points` (tie-break `elo_overall`),
      with Seeds 1..32 matching official ranking order.
    - Year-End #1: Top 128 active sorted by `elo_overall` so all rising contenders are captured.
    """
    sub = v7_df[v7_df["tour"].str.lower() == tour].copy()
    if "days_since_last" in sub.columns:
        active = sub[sub["days_since_last"].fillna(9999.0) <= ACTIVE_LOOKBACK_DAYS_2027].copy()
        if len(active) >= DRAW_SIZE:
            sub = active
    sub["rank_points_fill"] = sub["rank_points"].fillna(0.0)
    sub["elo_overall_fill"] = sub["elo_overall"].fillna(DEFAULT_SURFACE_ELO)

    if kind == "year_end_no1":
        sub = sub.sort_values(["elo_overall_fill", "rank_points_fill"], ascending=[False, False])
    else:
        sub = sub.sort_values(["rank_points_fill", "elo_overall_fill"], ascending=[False, False])

    field = sub.head(DRAW_SIZE).reset_index(drop=True)
    field["seed_num"] = np.arange(1, len(field) + 1, dtype=int)
    return field


def price_2027_futures(
    v7_df: pd.DataFrame,
    *,
    n_trials: int = DEFAULT_TRIALS,
    base_seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Price all 4 2027 Grand Slams + Year-End #1 for both ATP and WTA."""
    ratings_as_of = str(v7_df["ratings_as_of"].dropna().max()) if "ratings_as_of" in v7_df.columns else "unknown"
    results: dict[str, Any] = {
        "ratings_as_of": ratings_as_of,
        "n_trials": int(n_trials),
        "sigma_12m_by_tour": dict(SIGMA_12M_BY_TOUR),
        "surface_blend_weight": SURFACE_BLEND_WEIGHT,
        "tours": {},
    }

    for t_idx, tour in enumerate(("atp", "wta")):
        best_of = 5 if tour == "atp" else 3
        tour_out: dict[str, Any] = {"best_of": best_of, "events": {}}

        for e_idx, ev in enumerate(EVENTS_2027):
            ev_id = ev["event_id"]
            surface = ev["surface"]
            h_months = float(ev["h_months"])
            kind = ev["kind"]
            s_col = _surface_col(surface)

            field = _select_2027_field(v7_df, tour, kind=kind)
            n_p = len(field)
            elos_age = np.empty(n_p, dtype=np.float64)
            elos_frozen = np.empty(n_p, dtype=np.float64)
            sigmas_h = np.empty(n_p, dtype=np.float64)
            sigmas_zero = np.zeros(n_p, dtype=np.float64)

            for i, row in enumerate(field.itertuples(index=False)):
                ro = float(row.elo_overall)
                rs = float(getattr(row, s_col)) if s_col is not None and pd.notna(getattr(row, s_col)) else None
                age_now = float(row.player_age) if pd.notna(row.player_age) else None
                elo_blend = blend_surface_elo(ro, rs)
                elo_proj, sig_h = project_horizon_elo(
                    ro,
                    age_now,
                    tour=tour,
                    h_months=h_months,
                    elo_surface=rs,
                )
                elos_frozen[i] = elo_blend
                elos_age[i] = elo_proj
                sigmas_h[i] = sig_h

            ev_seed = int(base_seed + t_idx * 1000 + e_idx * 17)
            seed_order = np.arange(n_p, dtype=np.int32)

            if kind == "slam":
                sigmas_slam = np.hypot(sigmas_h, TOURNAMENT_WEEK_SIGMA_FLOOR)
                sim_age, sim_frz_diff, sim_frz_stat = _simulate_slam_mc_crn_batch(
                    [
                        (elos_age, sigmas_slam),
                        (elos_frozen, sigmas_slam),
                        (elos_frozen, sigmas_zero),
                    ],
                    best_of=best_of,
                    seed_order=seed_order,
                    n_trials=n_trials,
                    rng_seed=ev_seed,
                )
            else:
                sim_age = simulate_year_end_no1_mc(elos_age, sigmas_h, n_trials=n_trials, rng_seed=ev_seed)
                sim_frz_diff = simulate_year_end_no1_mc(elos_frozen, sigmas_h, n_trials=n_trials, rng_seed=ev_seed)
                sim_frz_stat = sim_frz_diff  # Year-End #1 requires sigma_h for non-degenerate frozen odds

            players_out: list[dict[str, Any]] = []
            for i, row in enumerate(field.itertuples(index=False)):
                age_now = float(row.player_age) if pd.notna(row.player_age) else None
                age_at_event = round(age_now + h_months / 12.0, 2) if age_now is not None else None
                p_win = float(sim_age["win_prob"][i])
                p_win_frz_diff = float(sim_frz_diff["win_prob"][i])
                p_win_frz_stat = float(sim_frz_stat["win_prob"][i])

                entry: dict[str, Any] = {
                    "player_id": str(row.player_id),
                    "player_name": str(row.player_name),
                    "seed": int(row.seed_num) if int(row.seed_num) <= N_SEEDS else None,
                    "age_now": round(age_now, 2) if age_now is not None else None,
                    "age_at_event": age_at_event,
                    "rank_points": round(float(row.rank_points), 1) if pd.notna(row.rank_points) else None,
                    "elo_overall_now": round(float(row.elo_overall), 1),
                    "elo_frozen_blend": round(float(elos_frozen[i]), 1),
                    "elo_projected": round(float(elos_age[i]), 1),
                    "elo_drift": round(float(elos_age[i] - elos_frozen[i]), 1),
                    "win_prob": round(p_win, 5),
                    "win_pct": round(100.0 * p_win, 2),
                    "fair_odds": fair_decimal_odds(p_win),
                    "frozen_win_prob": round(p_win_frz_diff, 5),
                    "frozen_win_pct": round(100.0 * p_win_frz_diff, 2),
                    "frozen_fair_odds": fair_decimal_odds(p_win_frz_diff),
                    "delta_vs_frozen_pp": round(100.0 * (p_win - p_win_frz_diff), 2),
                    "frozen_static_win_pct": round(100.0 * p_win_frz_stat, 2),
                    "frozen_static_fair_odds": fair_decimal_odds(p_win_frz_stat),
                    "delta_vs_frozen_static_pp": round(100.0 * (p_win - p_win_frz_stat), 2),
                }
                if kind == "slam":
                    entry.update(
                        {
                            "final_prob": round(float(sim_age["final_prob"][i]), 5),
                            "final_pct": round(100.0 * float(sim_age["final_prob"][i]), 2),
                            "semi_prob": round(float(sim_age["semi_prob"][i]), 5),
                            "semi_pct": round(100.0 * float(sim_age["semi_prob"][i]), 2),
                            "qf_pct": round(100.0 * float(sim_age["qf_prob"][i]), 2),
                            "frozen_final_pct": round(100.0 * float(sim_frz_diff["final_prob"][i]), 2),
                            "frozen_semi_pct": round(100.0 * float(sim_frz_diff["semi_prob"][i]), 2),
                        }
                    )
                else:
                    entry.update(
                        {
                            "top2_pct": round(100.0 * float(sim_age["top2_prob"][i]), 2),
                            "top4_pct": round(100.0 * float(sim_age["top4_prob"][i]), 2),
                        }
                    )
                players_out.append(entry)

            players_out.sort(key=lambda r: (-r["win_prob"], -r["elo_projected"]))
            for rk, rec in enumerate(players_out, start=1):
                rec["rank"] = rk

            tour_out["events"][ev_id] = {
                "event_id": ev_id,
                "name": ev["name"],
                "surface": surface,
                "kind": kind,
                "h_months": h_months,
                "sigma_h": round(float(sigmas_h[0]), 2),
                "target_date": ev["target_date"],
                "win_prob_sum": round(float(sim_age["win_prob"].sum()), 6),
                "top_32": players_out[:32],
                "all_players": players_out,
            }

        results["tours"][tour] = tour_out

    return results


# ---------------------------------------------------------------------------
# Strict Zero-Leakage 2024-2026 Historical Grand Slam Backtest (24 Slams)
# ---------------------------------------------------------------------------


def _load_real_slams_for_year(tour: str, year: int, bridge_cache: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Return all 4 real Grand Slams for `(tour, year)` with start date, surface, winner, finalist."""
    slams_meta: list[dict[str, Any]] = []
    if year <= 2025:
        raw_path = RAW / "github" / tour / f"{tour}_matches_{year}.csv"
        df = pd.read_csv(raw_path, low_memory=False)
        slams = df[df["tourney_level"] == "G"].copy()
        slams["date"] = pd.to_datetime(slams["tourney_date"], format="%Y%m%d", errors="coerce")
        code_order = {"580": 0, "520": 1, "540": 2, "560": 3}
        for tid, g in sorted(slams.groupby("tourney_id"), key=lambda kv: code_order.get(str(kv[0]).split("-")[-1], 9)):
            f_rows = g[g["round"] == "F"]
            if f_rows.empty:
                continue
            f = f_rows.iloc[0]
            slams_meta.append(
                {
                    "tour": tour,
                    "year": year,
                    "slam_id": f"{year}_{tour}_{str(tid).split('-')[-1]}",
                    "name": str(g["tourney_name"].iloc[0]),
                    "surface": str(g["surface"].iloc[0]).strip().title(),
                    "start_date": pd.Timestamp(g["date"].min()),
                    "winner_uid": f"{tour}:{int(f['winner_id'])}",
                    "winner_name": str(f["winner_name"]),
                    "finalist_uid": f"{tour}:{int(f['loser_id'])}",
                    "finalist_name": str(f["loser_name"]),
                }
            )
        return slams_meta

    # 2026: sourced from live TML/WTA bridge (cached locally; offline-safe if network unavailable)
    if tour not in bridge_cache:
        import bridge_tennismylife as bridge

        prev_offline = os.environ.get("DSV_LIVE_FEED_OFFLINE")
        try:
            # Prefer local cached files so backtest runs deterministically & fast without network flakiness
            if (RAW / "tml").exists():
                os.environ.setdefault("DSV_LIVE_FEED_OFFLINE", "1")
            bridge_cache[tour] = bridge.build_bridge(tour, include_lower=False)
        finally:
            if prev_offline is None:
                os.environ.pop("DSV_LIVE_FEED_OFFLINE", None)
            else:
                os.environ["DSV_LIVE_FEED_OFFLINE"] = prev_offline

    br = bridge_cache[tour].copy()
    br["date"] = pd.to_datetime(br["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    g_all = br[(br["date"] >= f"{year}-01-01") & (br["date"] < f"{year + 1}-01-01") & (br["tourney_level"] == "G") & (br["level_file"] == "tour")].copy()
    g_all["surface"] = g_all["surface"].astype(str).str.strip().str.title()

    specs = [
        ("580", "Australian Open", "Hard", (g_all["surface"] == "Hard") & (g_all["date"].dt.month <= 3)),
        ("520", "Roland Garros", "Clay", g_all["surface"] == "Clay"),
        ("540", "Wimbledon", "Grass", g_all["surface"] == "Grass"),
        ("560", "US Open", "Hard", (g_all["surface"] == "Hard") & (g_all["date"].dt.month >= 8)),
    ]
    for code, name, surface, mask in specs:
        g = g_all[mask]
        f_rows = g[g["round"] == "F"]
        if f_rows.empty:
            continue
        f = f_rows.iloc[0]
        slams_meta.append(
            {
                "tour": tour,
                "year": year,
                "slam_id": f"{year}_{tour}_{code}",
                "name": name,
                "surface": surface,
                "start_date": pd.Timestamp(g["date"].min()),
                "winner_uid": f"{tour}:{int(f['winner_id'])}",
                "winner_name": str(f["winner_name"]),
                "finalist_uid": f"{tour}:{int(f['loser_id'])}",
                "finalist_name": str(f["loser_name"]),
            }
        )
    return slams_meta


def _build_jan1_snapshot(
    long_elo: pd.DataFrame,
    tour: str,
    as_of: pd.Timestamp,
    dob_days: dict[str, int],
) -> pd.DataFrame:
    """Strictly causal Jan-1 player Elo snapshot using ONLY matches `< as_of`."""
    t0 = pd.Timestamp("1970-01-01")
    as_of_d = int((as_of - t0).days)
    sub = long_elo[(long_elo["tour"] == tour) & (long_elo["date"] < as_of)]

    # Latest overall Elo + last match date strictly < as_of
    active_cutoff = as_of - pd.Timedelta(days=ACTIVE_LOOKBACK_DAYS_HIST)
    latest_all = sub.drop_duplicates(subset="uid", keep="last").set_index("uid")
    active = latest_all[latest_all["date"] >= active_cutoff].copy()

    # Latest per-surface Elo strictly < as_of (across player's entire history < as_of)
    surf_maps: dict[str, dict[str, float]] = {}
    for surf in ("Hard", "Clay", "Grass"):
        s_sub = sub[sub["surface"] == surf].drop_duplicates(subset="uid", keep="last")
        surf_maps[surf] = dict(zip(s_sub["uid"], s_sub["rs"].astype(float)))

    # Project active ratings to Jan 1 via pure layoff + zero-drift age (matching export_v7_live_ratings.py)
    rows = []
    for uid, r in active.iterrows():
        last_dt = pd.Timestamp(r["date"])
        gap_d = max(0.0, float((as_of - last_dt).days))
        dob_d = dob_days.get(uid)
        age_now = (as_of_d - dob_d) / adp.DAYS_PER_YEAR if dob_d is not None else None
        last_d = int((last_dt - t0).days)
        age_last = (last_d - dob_d) / adp.DAYS_PER_YEAR if dob_d is not None else None

        def _proj(val: float) -> float:
            return adp.project_elo_as_of(
                val,
                gap_d,
                tour=tour,
                age_last=age_last,
                age_now=age_now,
                alpha_age=adp.M6_ELOLAG_ALPHA,
                mode=adp.DEFAULT_MODE,
                zero_drift=True,
            )

        ro = _proj(float(r["ro"]))
        rows.append(
            {
                "uid": uid,
                "player_name": str(r["name"]),
                "age_jan1": age_now,
                "elo_overall": ro,
                "elo_Hard": _proj(surf_maps["Hard"].get(uid, DEFAULT_SURFACE_ELO)),
                "elo_Clay": _proj(surf_maps["Clay"].get(uid, DEFAULT_SURFACE_ELO)),
                "elo_Grass": _proj(surf_maps["Grass"].get(uid, DEFAULT_SURFACE_ELO)),
            }
        )

    snap = pd.DataFrame(rows).sort_values("elo_overall", ascending=False).head(DRAW_SIZE).reset_index(drop=True)
    return snap


def _score_arm_on_slam(
    uids: list[str],
    sim_out: dict[str, np.ndarray],
    winner_uid: str,
    finalist_uid: str,
) -> dict[str, Any]:
    """Compute strictly proper Winner Log-Loss, Finalist Brier, and Top-8/Top-4 Hit Rate."""
    n = len(uids)
    uid_to_idx = {u: i for i, u in enumerate(uids)}
    p_win = sim_out["win_prob"]
    p_fin = sim_out["final_prob"]

    # Winner probability & rank
    order = np.argsort(-p_win)
    rank_of = {uids[int(idx)]: rk + 1 for rk, idx in enumerate(order)}

    if winner_uid in uid_to_idx:
        pw = float(p_win[uid_to_idx[winner_uid]])
        w_rank = int(rank_of[winner_uid])
    else:
        pw = 0.0
        w_rank = n + 1

    winner_ll = float(-math.log(max(1e-6, pw)))
    top8_hit = 1 if w_rank <= 8 else 0
    top4_hit = 1 if w_rank <= 4 else 0

    y_fin = np.zeros(n, dtype=np.float64)
    if winner_uid in uid_to_idx:
        y_fin[uid_to_idx[winner_uid]] = 1.0
    if finalist_uid in uid_to_idx:
        y_fin[uid_to_idx[finalist_uid]] = 1.0
    sq_err = (p_fin - y_fin) ** 2
    finalist_brier_mean = float(np.mean(sq_err))
    finalist_brier_sum = float(np.sum(sq_err))

    # Also track winner + finalist combined Brier / prob
    pf_w = float(p_fin[uid_to_idx[winner_uid]]) if winner_uid in uid_to_idx else 0.0
    pf_f = float(p_fin[uid_to_idx[finalist_uid]]) if finalist_uid in uid_to_idx else 0.0

    return {
        "winner_prob": round(pw, 5),
        "winner_rank": w_rank,
        "winner_ll": round(winner_ll, 5),
        "finalist_brier_mean": round(finalist_brier_mean, 6),
        "finalist_brier_sum": round(finalist_brier_sum, 5),
        "winner_final_prob": round(pf_w, 5),
        "runnerup_final_prob": round(pf_f, 5),
        "top8_hit": top8_hit,
        "top4_hit": top4_hit,
    }


def _aggregate_backtest_rows(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    w_lls = [r["arms"][arm]["winner_ll"] for r in rows]
    f_bm = [r["arms"][arm]["finalist_brier_mean"] for r in rows]
    f_bs = [r["arms"][arm]["finalist_brier_sum"] for r in rows]
    t8 = [r["arms"][arm]["top8_hit"] for r in rows]
    t4 = [r["arms"][arm]["top4_hit"] for r in rows]
    rks = [r["arms"][arm]["winner_rank"] for r in rows]
    return {
        "n_slams": n,
        "winner_ll": round(float(np.mean(w_lls)), 5),
        "finalist_brier_mean": round(float(np.mean(f_bm)), 6),
        "finalist_brier_sum": round(float(np.mean(f_bs)), 5),
        "top8_hit_rate": round(float(np.mean(t8)), 4),
        "top8_hits": int(sum(t8)),
        "top4_hit_rate": round(float(np.mean(t4)), 4),
        "top4_hits": int(sum(t4)),
        "median_winner_rank": round(float(np.median(rks)), 2),
        "mean_winner_rank": round(float(np.mean(rks)), 2),
    }


def run_historical_backtest(
    elo_raw_path: Path,
    *,
    years: tuple[int, ...] = (2024, 2025, 2026),
    n_trials: int = DEFAULT_TRIALS,
    base_seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Strict zero-leakage Jan-1 backtest across all 24 Grand Slams (2024-2026 x ATP/WTA)."""
    elo = pd.read_parquet(
        elo_raw_path,
        columns=[
            "date",
            "tour",
            "surface",
            "winner_uid",
            "loser_uid",
            "winner_name",
            "loser_name",
            "ro_winner",
            "ro_loser",
            "rs_winner",
            "rs_loser",
        ],
    )
    elo["date"] = pd.to_datetime(elo["date"])
    elo["surface"] = elo["surface"].astype(str).str.strip().str.title()

    lw = elo[["date", "tour", "surface", "winner_uid", "winner_name", "ro_winner", "rs_winner"]].rename(
        columns={"winner_uid": "uid", "winner_name": "name", "ro_winner": "ro", "rs_winner": "rs"}
    )
    ll = elo[["date", "tour", "surface", "loser_uid", "loser_name", "ro_loser", "rs_loser"]].rename(
        columns={"loser_uid": "uid", "loser_name": "name", "ro_loser": "ro", "rs_loser": "rs"}
    )
    long_elo = pd.concat([lw, ll], ignore_index=True).sort_values("date", kind="mergesort")

    dob_days = adp.load_dob_days_map(RAW / "github")
    bridge_cache: dict[str, pd.DataFrame] = {}

    slam_rows: list[dict[str, Any]] = []
    for yr in years:
        as_of = pd.Timestamp(f"{yr}-01-01")
        for t_idx, tour in enumerate(("atp", "wta")):
            best_of = 5 if tour == "atp" else 3
            snap = _build_jan1_snapshot(long_elo, tour, as_of, dob_days)
            uids = snap["uid"].tolist()
            n_p = len(uids)
            seed_order = np.arange(n_p, dtype=np.int32)

            slams = _load_real_slams_for_year(tour, yr, bridge_cache)
            for s_idx, slam in enumerate(slams):
                surface = slam["surface"]
                s_col = f"elo_{surface}" if f"elo_{surface}" in snap.columns else "elo_Hard"
                h_months = max(0.0, float((slam["start_date"] - as_of).days) / DAYS_PER_MONTH)

                elos_age = np.empty(n_p, dtype=np.float64)
                elos_frz = np.empty(n_p, dtype=np.float64)
                sigmas_h = np.empty(n_p, dtype=np.float64)
                sigmas_zero = np.zeros(n_p, dtype=np.float64)

                for i, r in enumerate(snap.itertuples(index=False)):
                    ro = float(r.elo_overall)
                    rs = float(getattr(r, s_col))
                    age_j1 = float(r.age_jan1) if pd.notna(r.age_jan1) else None
                    elos_frz[i] = blend_surface_elo(ro, rs)
                    e_proj, sig_h = project_horizon_elo(ro, age_j1, tour=tour, h_months=h_months, elo_surface=rs)
                    elos_age[i] = e_proj
                    sigmas_h[i] = sig_h

                rng_seed = int(base_seed + yr * 100 + t_idx * 31 + s_idx * 7)
                sim_age = simulate_slam_mc(
                    elos_age, sigmas_h, best_of=best_of, seed_order=seed_order, n_trials=n_trials, rng_seed=rng_seed
                )
                sim_frz_stat = simulate_slam_mc(
                    elos_frz, sigmas_zero, best_of=best_of, seed_order=seed_order, n_trials=n_trials, rng_seed=rng_seed
                )
                sim_frz_diff = simulate_slam_mc(
                    elos_frz, sigmas_h, best_of=best_of, seed_order=seed_order, n_trials=n_trials, rng_seed=rng_seed
                )

                arms_scored = {
                    "age_projected": _score_arm_on_slam(uids, sim_age, slam["winner_uid"], slam["finalist_uid"]),
                    "frozen_static": _score_arm_on_slam(uids, sim_frz_stat, slam["winner_uid"], slam["finalist_uid"]),
                    "frozen_diffusion": _score_arm_on_slam(uids, sim_frz_diff, slam["winner_uid"], slam["finalist_uid"]),
                }
                slam_rows.append(
                    {
                        "slam_id": slam["slam_id"],
                        "year": yr,
                        "tour": tour,
                        "name": slam["name"],
                        "surface": surface,
                        "as_of": str(as_of.date()),
                        "start_date": str(slam["start_date"].date()),
                        "h_months": round(h_months, 2),
                        "sigma_h": round(float(sigmas_h[0]), 2),
                        "winner_uid": slam["winner_uid"],
                        "winner_name": slam["winner_name"],
                        "finalist_uid": slam["finalist_uid"],
                        "finalist_name": slam["finalist_name"],
                        "winner_in_jan1_top128": slam["winner_uid"] in uids,
                        "finalist_in_jan1_top128": slam["finalist_uid"] in uids,
                        "arms": arms_scored,
                    }
                )

    arms = ("age_projected", "frozen_static", "frozen_diffusion")
    summary: dict[str, Any] = {
        "pooled": {a: _aggregate_backtest_rows(slam_rows, a) for a in arms},
        "by_tour": {
            t: {a: _aggregate_backtest_rows([r for r in slam_rows if r["tour"] == t], a) for a in arms}
            for t in ("atp", "wta")
        },
        "by_year": {
            str(yr): {a: _aggregate_backtest_rows([r for r in slam_rows if r["year"] == yr], a) for a in arms}
            for yr in years
        },
    }
    # Convenience deltas (negative LL/Brier delta = Age-Projected beats Frozen)
    for scope_key, block in [("pooled", summary["pooled"])]:
        p_age = block["age_projected"]
        p_fs = block["frozen_static"]
        p_fd = block["frozen_diffusion"]
        summary[f"{scope_key}_deltas"] = {
            "age_vs_frozen_static": {
                "winner_ll_delta": round(p_age["winner_ll"] - p_fs["winner_ll"], 5),
                "finalist_brier_mean_delta": round(p_age["finalist_brier_mean"] - p_fs["finalist_brier_mean"], 6),
                "finalist_brier_sum_delta": round(p_age["finalist_brier_sum"] - p_fs["finalist_brier_sum"], 5),
                "top8_hit_rate_delta": round(p_age["top8_hit_rate"] - p_fs["top8_hit_rate"], 4),
            },
            "age_vs_frozen_diffusion": {
                "winner_ll_delta": round(p_age["winner_ll"] - p_fd["winner_ll"], 5),
                "finalist_brier_mean_delta": round(p_age["finalist_brier_mean"] - p_fd["finalist_brier_mean"], 6),
                "finalist_brier_sum_delta": round(p_age["finalist_brier_sum"] - p_fd["finalist_brier_sum"], 5),
                "top8_hit_rate_delta": round(p_age["top8_hit_rate"] - p_fd["top8_hit_rate"], 4),
            },
        }

    return {
        "n_slams": len(slam_rows),
        "n_trials": int(n_trials),
        "years": list(years),
        "summary": summary,
        "per_slam": slam_rows,
    }


# ---------------------------------------------------------------------------
# Pretty console summary & CSV export
# ---------------------------------------------------------------------------


def _export_csvs(futures: dict[str, Any], backtest: dict[str, Any] | None, csv_dir: Path) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for tour, tdata in futures["tours"].items():
        for ev_id, edata in tdata["events"].items():
            for rec in edata["top_32"]:
                rows.append({"tour": tour, "event_id": ev_id, "event_name": edata["name"], "surface": edata["surface"], "h_months": edata["h_months"], **rec})
    pd.DataFrame(rows).to_csv(csv_dir / "tennis_2027_slam_futures_top32.csv", index=False)
    if backtest and backtest.get("per_slam"):
        bt_rows = []
        for r in backtest["per_slam"]:
            flat = {k: v for k, v in r.items() if k != "arms"}
            for arm, metrics in r["arms"].items():
                for mk, mv in metrics.items():
                    flat[f"{arm}_{mk}"] = mv
            bt_rows.append(flat)
        pd.DataFrame(bt_rows).to_csv(csv_dir / "backtest_2024_2026_24slams.csv", index=False)


def _print_summary(futures: dict[str, Any], backtest: dict[str, Any] | None) -> None:
    print(f"\n=== 2027 GRAND SLAM & YEAR-END #1 FUTURES (as of {futures['ratings_as_of']}, N={futures['n_trials']:,}) ===")
    for tour in ("atp", "wta"):
        print(f"\n--- {tour.upper()} ---")
        for ev_id, edata in futures["tours"][tour]["events"].items():
            print(f"\n  {edata['name']} ({edata['surface']}, h={edata['h_months']}m, sigma_h={edata['sigma_h']:.1f} Elo):")
            print(f"    {'Rk':>2} {'Player':<24} {'Age':>5} {'EloP':>6} {'Drift':>6} {'Win%':>6} {'Odds':>6} {'Frz%':>6} {'dFrz':>6} {'dStat':>6}")
            for rec in edata["top_32"][:8]:
                odds_s = f"{rec['fair_odds']:6.2f}" if rec["fair_odds"] is not None else "   N/A"
                age_s = f"{rec['age_at_event']:5.1f}" if rec["age_at_event"] is not None else "  N/A"
                print(
                    f"    {rec['rank']:2d} {rec['player_name']:<24} {age_s} "
                    f"{rec['elo_projected']:6.1f} {rec['elo_drift']:+6.1f} "
                    f"{rec['win_pct']:5.2f}% {odds_s} {rec['frozen_win_pct']:5.2f}% "
                    f"{rec['delta_vs_frozen_pp']:+5.2f} {rec['delta_vs_frozen_static_pp']:+5.2f}"
                )

    if backtest:
        print(f"\n=== STRICT ZERO-LEAKAGE 2024-2026 BACKTEST ({backtest['n_slams']} Slams, Jan-1 Snapshot) ===")
        s = backtest["summary"]
        for scope, block in [("POOLED (24 Slams)", s["pooled"]), ("ATP (12 Slams)", s["by_tour"]["atp"]), ("WTA (12 Slams)", s["by_tour"]["wta"])]:
            print(f"\n  {scope}:")
            print(f"    {'Arm':<18} {'WinLL':>8} {'FinBrier(mean)':>15} {'FinBrier(sum)':>14} {'Top8':>10} {'Top4':>10} {'MedRk':>6}")
            for arm in ("age_projected", "frozen_diffusion", "frozen_static"):
                m = block[arm]
                print(
                    f"    {arm:<18} {m['winner_ll']:8.4f} {m['finalist_brier_mean']:15.6f} "
                    f"{m['finalist_brier_sum']:14.4f} {m['top8_hits']:2d}/{m['n_slams']:<2d} ({100*m['top8_hit_rate']:4.1f}%) "
                    f"{m['top4_hits']:2d}/{m['n_slams']:<2d} ({100*m['top4_hit_rate']:4.1f}%) {m['median_winner_rank']:6.1f}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Price 2027 Grand Slam & Year-End #1 futures + 2024-2026 backtest.")
    parser.add_argument("--v7-ratings", type=Path, default=BLOG / "v7_ratings.parquet", help="Path to v7_ratings.parquet")
    parser.add_argument(
        "--elo-raw",
        type=Path,
        default=SCRATCH / "elo_raw_ratings_full.parquet",
        help="Path to elo_raw_ratings_full.parquet for historical backtest",
    )
    parser.add_argument("--n-trials", type=int, default=DEFAULT_TRIALS, help="Monte Carlo trials per event")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG base seed")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON path")
    parser.add_argument("--csv-dir", type=Path, default=None, help="Optional directory to also export summary CSVs")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip the 2024-2026 historical backtest")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    v7_df = pd.read_parquet(args.v7_ratings)
    futures = price_2027_futures(v7_df, n_trials=args.n_trials, base_seed=args.seed)

    backtest = None
    if not args.skip_backtest:
        backtest = run_historical_backtest(args.elo_raw, n_trials=args.n_trials, base_seed=args.seed)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "model": "M6_EloLag + project_12m_futures_elo (dropshotverse#85)",
        "futures_2027": futures,
        "backtest_2024_2026": backtest,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.csv_dir is not None:
        _export_csvs(futures, backtest, args.csv_dir)

    _print_summary(futures, backtest)
    print(f"\nWrote {args.output} in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
