"""Unit tests for OOS-validated hybrid layoff decay + longitudinal concave age curve projection."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import age_decay_projection as adp
import elo_raw_ratings_for_xgb as elo_xgb
import export_v7_live_ratings as ev7


def test_concave_age_curves_match_tune_peaks_and_anchor_values() -> None:
    assert abs(adp.AGE_CURVES["atp"].peak_age - 28.9) < 1e-6
    assert abs(adp.AGE_CURVES["wta"].peak_age - 30.1) < 1e-6

    # Peak is 0.0 and strictly concave on both sides
    assert abs(adp.eval_age_curve("atp", 28.9)) < 1e-6
    assert abs(adp.eval_age_curve("wta", 30.1)) < 1e-6

    # Anchor values from strictly OOS Tune (<= 2023) in tennis_results.json
    assert abs(adp.eval_age_curve("atp", 18.0) - (-283.5)) < 0.2
    assert abs(adp.eval_age_curve("atp", 36.0) - (-98.2)) < 0.2
    assert abs(adp.eval_age_curve("atp", 45.0) - (-441.0)) < 0.2

    assert abs(adp.eval_age_curve("wta", 18.0) - (-226.2)) < 0.2
    assert abs(adp.eval_age_curve("wta", 36.0) - (-42.7)) < 0.2
    assert abs(adp.eval_age_curve("wta", 45.0) - (-234.0)) < 0.2


def test_young_vs_veteran_comeback_differentiation_450d_layoff() -> None:
    """26yo vs 40yo returning from identical 450d layoff at identical starting Elo."""
    start_elo = 2250.0
    gap_days = 450.0

    for tour in ("atp", "wta"):
        for mode in ("m6", "m7"):
            young = adp.project_elo_as_of(
                start_elo, gap_days, tour=tour, age_now=26.0, mode=mode, zero_drift=True
            )
            missing_dob = adp.project_elo_as_of(
                start_elo, gap_days, tour=tour, age_now=None, mode=mode, zero_drift=True
            )
            veteran = adp.project_elo_as_of(
                start_elo, gap_days, tour=tour, age_now=40.0, mode=mode, zero_drift=True
            )
            # Young peak-age returner (e.g. Osaka at 26) retains substantially more Elo
            # than a 40yo veteran after the exact same 450-day layoff; missing DOB sits cleanly in between.
            assert young > missing_dob > veteran
            assert (young - veteran) > 50.0, f"{tour}/{mode}: expected >50 Elo gap, got {young - veteran:.1f}"

    # Same differentiation in Kalman logit skill space
    kal_young, _ = adp.project_kalman_mu_as_of(4.0, gap_days, tour="wta", age_now=26.0)
    kal_nodob, _ = adp.project_kalman_mu_as_of(4.0, gap_days, tour="wta", age_now=None)
    kal_vet, _ = adp.project_kalman_mu_as_of(4.0, gap_days, tour="wta", age_now=40.0)
    assert kal_young > kal_nodob > kal_vet


def test_missing_dob_graceful_fallback_delta_age_zero() -> None:
    """Missing, NaN, or out-of-range DOB/age must yield exact delta_age == 0.0."""
    for bad_age in (None, float("nan"), float("inf"), -5.0, 0.0, 5.0):
        assert adp.age_curve_delta("atp", 25.0, bad_age, days_gap=400.0) == 0.0
        assert adp.age_curve_delta("wta", bad_age, bad_age, days_gap=400.0) == 0.0

    # With missing DOB, project_elo_as_of equals pure layoff decay (no age shift)
    for mode in ("m6", "m7"):
        keep, mu_repl = adp.layoff_keep_factor(450.0, mode=mode)
        expected = mu_repl + (2200.0 - mu_repl) * keep
        got = adp.project_elo_as_of(2200.0, 450.0, tour="wta", age_last=None, age_now=None, mode=mode)
        assert abs(got - expected) < 1e-10

    # Same for Kalman projection with missing DOB
    mu_none, dec_none = adp.project_kalman_mu_as_of(3.5, 450.0, tour="atp", age_last=None, age_now=None)
    mu_nan, dec_nan = adp.project_kalman_mu_as_of(3.5, 450.0, tour="atp", age_last=float("nan"), age_now=float("nan"))
    assert abs(mu_none - mu_nan) < 1e-12
    assert abs(dec_none - dec_nan) < 1e-12


def test_monotonic_post_peak_decline_and_bounded_asymptotic_serena_case() -> None:
    """Post-peak decline is strictly monotonic and stays bounded even for extreme layoffs/ages."""
    # 1. Curve is strictly decreasing past peak up to AGE_MAX_CLAMP, then flat (never jumps back to 0)
    for tour, start_age in (("atp", 29.0), ("wta", 30.5)):
        ages = [start_age + 0.5 * k for k in range(50)]  # up to ~54-55
        vals = [adp.eval_age_curve(tour, a) for a in ages]
        for a0, a1, v0, v1 in zip(ages, ages[1:], vals, vals[1:]):
            if a1 <= adp.AGE_MAX_CLAMP:
                assert v1 < v0, f"{tour}: curve not strictly decreasing at {a0}->{a1}"
            else:
                assert v1 <= v0
        # Above AGE_MAX_CLAMP (e.g. age 60, 80) must NEVER jump back to 0.0
        assert adp.eval_age_curve(tour, 60.0) == adp.eval_age_curve(tour, adp.AGE_MAX_CLAMP)
        assert adp.eval_age_curve(tour, 80.0) < -200.0

    # 2. Serena Williams 2026 Wimbledon case: 44.8yo after 1400d off from ~2450 Elo
    serena_m6 = adp.project_elo_as_of(2450.0, 1400.0, tour="wta", age_now=44.8, mode="m6")
    serena_m7 = adp.project_elo_as_of(2450.0, 1400.0, tour="wta", age_now=44.8, mode="m7")
    assert 1700.0 < serena_m6 < 2050.0  # Substantial drop (-400 to -500 pts) from frozen 2450
    assert 1650.0 < serena_m7 < 1950.0

    # 3. Monotonic decay across increasing layoffs for a 41yo veteran and bounded asymptotic limit
    for mode in ("m6", "m7"):
        gaps = [0.0, 90.0, 180.0, 365.0, 730.0, 1400.0, 3650.0, 10000.0]
        projs = [
            adp.project_elo_as_of(2450.0, g, tour="wta", age_last=41.0, age_now=41.0 + g / 365.25, mode=mode)
            for g in gaps
        ]
        for p0, p1 in zip(projs, projs[1:]):
            assert p1 <= p0 + 1e-12
        # Asymptotic lower bound respected, finite, never negative
        assert math.isfinite(projs[-1])
        assert projs[-1] >= adp.ELO_FLOOR
        assert projs[-1] < 1300.0


def test_zero_drift_active_young_player_and_all_surface_layoff_dt() -> None:
    """Active young players incur zero upward Elo drift; off-season surfaces use all-surface last match date."""
    # Active 22yo playing every 14 days gets zero layoff decay AND zero free upward age drift
    r_young_active = adp.project_elo_as_of(2300.0, 14.0, tour="atp", age_now=22.0, mode="m6", zero_drift=True)
    assert r_young_active == 2300.0

    # Verify run_elo_raw uses all-surface last_all (not last_surf) so Grass Elo does NOT decay
    # when a player stays active on Hard/Clay (<=45d cadence, inside M6's 57.75d grace) between
    # Wimbledon editions, even though 359 days elapsed between Grass matches.
    dates = pd.date_range("2025-07-01", "2026-06-25", periods=10)
    surfs = ["Grass"] + ["Hard", "Hard", "Hard", "Hard", "Clay", "Clay", "Clay", "Clay"] + ["Grass"]
    df = pd.DataFrame({
        "date": dates,
        "tour": ["atp"] * 10,
        "level_file": ["tour"] * 10,
        "surface": surfs,
        "round": ["R32"] * 10,
        "best_of": [3] * 10,
        "winner_uid": ["atp:1"] * 10,
        "loser_uid": [f"atp:{(k % 4) + 2}" for k in range(10)],
        "winner_name": ["ActiveStar"] * 10,
        "loser_name": [f"Opp{(k % 4) + 2}" for k in range(10)],
    })
    # Born 2002-01-01 (~23-24yo: pre-peak, active every ~40d < 57.75d grace)
    t0 = pd.Timestamp("1970-01-01")
    dob_map = {f"atp:{k}": int((pd.Timestamp("2002-01-01") - t0).days) for k in range(1, 6)}
    res = elo_xgb.run_elo_raw(df, blend=0.0, decay=0.3, dob_days=dob_map)
    rs_after_m0 = 1500.0 + elo_xgb.k_factor(0) * 0.5
    rs_before_m9 = float(res["rs_winner"].iloc[9])
    assert abs(rs_before_m9 - rs_after_m0) < 1e-9, (
        f"Active player's Grass Elo falsely decayed over off-season: {rs_before_m9:.2f} vs {rs_after_m0:.2f}"
    )


def test_price_v7_matchup_future_layoff_differentiates_young_vs_veteran_antisymmetrically() -> None:
    """Future-dated v7 matchup differentiates 26yo vs 40yo returner with exact antisymmetry."""
    base = {
        "tour": "wta",
        "ridge_bt_overall": 0.45,
        "ridge_bt_hard": 0.0,
        "ridge_bt_clay": 0.0,
        "ridge_bt_grass": 0.0,
        "ridge_bt_fast_delta": 0.0,
        "ridge_bt_var": 0.03,
        "ridge_bt_surf_var_hard": 0.02,
        "elo_overall": 2250.0,
        "elo_hard": 2250.0,
        "elo_clay": 2250.0,
        "elo_grass": 2250.0,
        "set_elo": 2200.0,
        "game_elo": 1800.0,
        "kal_mu": 4.2,
        "kal_var": 0.05,
        "kal_surf_hard": 0.0,
        "n_prior": 250,
        "last_match_date": "2026-01-01",
        "ratings_as_of": "2026-01-01",
        "recent_load_tau21": 0.0,
        "rank_points": 3000.0,
        "min_3d_asof": 0.0,
        "min_14d_asof": 0.0,
        "surf30_hard": 0,
        "rsr_beta_hard": 0.27,
        "rsr_a": 0.05,
        "rsr_av": 0.02,
        "rsr_b": 0.05,
        "rsr_bv": 0.02,
        "rsr_as_hard": 0.0,
        "rsr_asv_hard": 0.01,
        "rsr_bs_hard": 0.0,
        "rsr_bsv_hard": 0.01,
    }
    p_young = dict(base, player_name="YoungReturner", player_age=24.77)
    p_vet = dict(base, player_name="VetReturner", player_age=38.77)
    # 450 days later: 26.0yo vs 40.0yo
    r_yv = ev7.price_v7_matchup(p_young, p_vet, tour="wta", surface="Hard", best_of=3, match_date="2027-03-27")
    r_vy = ev7.price_v7_matchup(p_vet, p_young, tour="wta", surface="Hard", best_of=3, match_date="2027-03-27")
    assert r_yv["p_win_1"] > 0.55
    assert abs(r_yv["p_win_1"] + r_vy["p_win_1"] - 1.0) < 1e-12
