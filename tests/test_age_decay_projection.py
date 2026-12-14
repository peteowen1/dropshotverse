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
    res, state = elo_xgb.run_elo_raw(df, blend=0.0, decay=0.3, dob_days=dob_map, return_state=True)
    rs_after_m0 = 1500.0 + elo_xgb.k_factor(0) * 0.5
    # Before m9, underlying Grass state had ZERO off-season decay; prediction-time M6_EloLag adds
    # exact pre-peak maturation lift mu(age_m9) - mu(age_m0) > 0 without contaminating underlying state.
    age_m0 = (dates[0] - pd.Timestamp("2002-01-01")).days / adp.DAYS_PER_YEAR
    age_m9 = (dates[9] - pd.Timestamp("2002-01-01")).days / adp.DAYS_PER_YEAR
    expected_lag_m9 = adp.M6_ELOLAG_ALPHA * (adp.eval_age_curve("atp", age_m9) - adp.eval_age_curve("atp", age_m0))
    rs_before_m9 = float(res["rs_winner"].iloc[9])
    assert expected_lag_m9 > 15.0
    assert abs(rs_before_m9 - (rs_after_m0 + expected_lag_m9)) < 1e-9, (
        f"Active player's Grass Elo mismatch under M6_EloLag: {rs_before_m9:.2f} vs {rs_after_m0 + expected_lag_m9:.2f}"
    )
    # Underlying zero-drift state after m9 updates purely from rs_after_m0 (zero age drift injected)
    p_s9 = 1.0 / (1.0 + 10.0 ** (-(rs_after_m0 - 1500.0) / 400.0))
    expected_surf_after_m9 = rs_after_m0 + elo_xgb.k_factor(1) * (1.0 - p_s9)
    assert abs(state["surf"][("atp:1", "Grass")] - expected_surf_after_m9) < 1e-9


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


def test_mu_bar_elo_lag_tracking_and_effective_eta() -> None:
    """Verify exact Elo linear learning rate eta and mu_bar_elo lag tracking."""
    # Exact formula & symmetry in p vs 1-p
    eta_50 = adp.elo_effective_eta(16.0, 0.5)
    assert abs(eta_50 - (16.0 * 0.25 * adp.ELO_TO_LOGIT)) < 1e-12
    assert abs(adp.elo_effective_eta(24.0, 0.75) - adp.elo_effective_eta(24.0, 0.25)) < 1e-12
    # Cap at ELOLAG_ETA_CAP (0.5) for very large debut K
    assert adp.elo_effective_eta(1000.0, 0.5) == adp.ELOLAG_ETA_CAP

    # First valid observation initializes mu_bar_elo to mu(age_0); missing age leaves unchanged
    mb0 = adp.update_mu_bar_elo(None, 32.0, 16.0, 0.70, tour="atp")
    assert mb0 is not None and abs(mb0 - adp.eval_age_curve("atp", 32.0)) < 1e-12
    assert adp.update_mu_bar_elo(mb0, None, 16.0, 0.70, tour="atp") == mb0
    assert adp.update_mu_bar_elo(mb0, float("nan"), 16.0, 0.70, tour="atp") == mb0

    # Advancing a veteran from age 32.0 -> 38.5 at established K=16 (~35 matches/yr, p~0.75):
    # mu_bar_elo lags ~1.5-2.0 years behind current age, giving a Djokovic-like ~-60 Elo lag shift!
    mb = mb0
    n_matches = 228  # ~6.5 years at 35 matches/yr
    for i in range(1, n_matches + 1):
        age_i = 32.0 + 6.5 * (i / n_matches)
        mb = adp.update_mu_bar_elo(mb, age_i, 16.0, 0.75, tour="atp")
    djok_lag = adp.elo_lag_delta("atp", 38.5, mb)
    assert -85.0 < djok_lag < -40.0, f"Expected Djokovic-like ~-60 Elo lag, got {djok_lag:.1f}"

    # Active 20yo climber (18.0 -> 20.5, ~40 matches/yr, K stepping down from debut):
    # mu_bar_elo lags behind current age on the rising side -> positive prediction-time lift!
    mb_y = None
    for i in range(100):
        age_i = 18.0 + 2.5 * (i / 99.0)
        k_i = elo_xgb.k_factor(i)
        mb_y = adp.update_mu_bar_elo(mb_y, age_i, k_i, 0.55, tour="atp")
    young_lag = adp.elo_lag_delta("atp", 20.5, mb_y)
    # Higher K-factor at n=100 (~39 vs veteran K_MIN=16) tracks faster (~0.45yr lag -> ~+17 Elo)
    assert 10.0 < young_lag < 30.0, f"Expected positive climber lag lift (+10..+30 Elo), got {young_lag:.1f}"


def test_zero_drift_elo_pool_stability_in_run_elo_raw() -> None:
    """Underlying Elo pool under M6_EloLag has EXACT zero age drift vs pure M6_ZeroDrift."""
    t0 = pd.Timestamp("1970-01-01")
    # 60 matches over 4 years across young (20yo), peak (28yo), and veteran (38yo) players
    dates = pd.date_range("2022-01-10", periods=60, freq="21D")
    uids = ["atp:young1", "atp:young2", "atp:peak1", "atp:peak2", "atp:vet1", "atp:vet2"]
    dob_map = {
        "atp:young1": int((pd.Timestamp("2004-01-01") - t0).days),
        "atp:young2": int((pd.Timestamp("2004-06-01") - t0).days),
        "atp:peak1": int((pd.Timestamp("1996-01-01") - t0).days),
        "atp:peak2": int((pd.Timestamp("1996-06-01") - t0).days),
        "atp:vet1": int((pd.Timestamp("1986-01-01") - t0).days),
        "atp:vet2": int((pd.Timestamp("1986-06-01") - t0).days),
    }
    rows = []
    for k, dt in enumerate(dates):
        w = uids[k % len(uids)]
        l = uids[(k + 1 + (k // len(uids)) % 4) % len(uids)]
        if w == l:
            l = uids[(k + 2) % len(uids)]
        rows.append({
            "date": dt,
            "tour": "atp",
            "level_file": "tour",
            "surface": "Hard" if k % 2 == 0 else "Clay",
            "round": "R32",
            "best_of": 3,
            "winner_uid": w,
            "loser_uid": l,
            "winner_name": w,
            "loser_name": l,
        })
    df = pd.DataFrame(rows)

    res_lag, st_lag = elo_xgb.run_elo_raw(df, blend=0.0, decay=0.3, dob_days=dob_map, alpha_lag=1.0, return_state=True)
    res_zero, st_zero = elo_xgb.run_elo_raw(df, blend=0.0, decay=0.3, dob_days=dob_map, alpha_lag=0.0, return_state=True)

    # Underlying zero-drift Elo states must be BIT-FOR-BIT identical (exact zero age drift in pool!)
    for u in uids:
        assert abs(st_lag["overall"][u] - st_zero["overall"][u]) < 1e-12
    for key in st_lag["surf"]:
        assert abs(st_lag["surf"][key] - st_zero["surf"][key]) < 1e-12

    # Meanwhile, prediction-time ratings differentiate rising young (+) vs declining veteran (-)
    last_young_pred = float(res_lag.loc[res_lag["winner_uid"] == "atp:young1", "ro_winner"].iloc[-1])
    last_young_zero = float(res_zero.loc[res_zero["winner_uid"] == "atp:young1", "ro_winner"].iloc[-1])
    last_vet_pred = float(res_lag.loc[res_lag["winner_uid"] == "atp:vet1", "ro_winner"].iloc[-1])
    last_vet_zero = float(res_zero.loc[res_zero["winner_uid"] == "atp:vet1", "ro_winner"].iloc[-1])
    assert last_young_pred > last_young_zero + 10.0
    assert last_vet_pred < last_vet_zero - 10.0


def test_m6_elolag_active_veteran_vs_climber_vs_osaka_maternity_and_missing_dob() -> None:
    """Compare M6_EloLag across active 38yo veteran, active 20yo climber, 26yo Osaka returner, and missing DOB."""
    # Active (days_gap == 0.0): veteran gets negative lag shift, climber gets positive lift, missing DOB gets 0.0
    mb_vet = adp.eval_age_curve("atp", 36.8)  # ~1.7yr Elo lag for 38.5yo veteran (Djokovic-like)
    mb_young = adp.eval_age_curve("atp", 19.0)  # ~1.5yr Elo lag for 20.5yo climber
    r_vet = adp.project_elo_lag_as_of(2300.0, 0.0, tour="atp", age_now=38.5, mu_bar_elo=mb_vet)
    r_young = adp.project_elo_lag_as_of(2300.0, 0.0, tour="atp", age_now=20.5, mu_bar_elo=mb_young)
    r_nodob = adp.project_elo_lag_as_of(2300.0, 0.0, tour="atp", age_now=None, mu_bar_elo=mb_vet)
    r_nomubar = adp.project_elo_lag_as_of(2300.0, 0.0, tour="atp", age_now=38.5, mu_bar_elo=None)

    assert -75.0 < (r_vet - 2300.0) < -45.0
    assert (r_young - 2300.0) > 40.0
    assert r_nodob == 2300.0
    assert r_nomubar == 2300.0

    # 26yo WTA maternity returner (Naomi Osaka: 450d layoff, pre-layoff mu_bar ~ age 23.8 -> returning at 26.0)
    # vs 40yo WTA veteran returning from identical 450d layoff (mu_bar ~ age 37.3 -> returning at 40.0)
    mb_osaka = adp.eval_age_curve("wta", 23.8)
    mb_vet40 = adp.eval_age_curve("wta", 37.3)
    osaka = adp.project_elo_lag_as_of(2250.0, 450.0, tour="wta", age_now=26.0, mu_bar_elo=mb_osaka)
    no_dob_450 = adp.project_elo_lag_as_of(2250.0, 450.0, tour="wta", age_now=None, mu_bar_elo=mb_osaka)
    vet40 = adp.project_elo_lag_as_of(2250.0, 450.0, tour="wta", age_now=40.0, mu_bar_elo=mb_vet40)
    layoff_only = adp.layoff_decay_only(2250.0, 450.0, mode="m6")
    assert abs(no_dob_450 - layoff_only) < 1e-12
    assert osaka > no_dob_450 > vet40
    assert (osaka - vet40) > 75.0

    # Bounded asymptotic floor even for extreme age + layoff
    r_extreme = adp.project_elo_lag_as_of(1100.0, 5000.0, tour="atp", age_now=52.0, mu_bar_elo=0.0)
    assert math.isfinite(r_extreme) and r_extreme == adp.ELO_FLOOR

    # Missing DOB in run_elo_raw collapses M6_EloLag identically to M6_ZeroDrift
    df_min = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2026-03-01"]),
        "tour": ["atp", "atp"],
        "level_file": ["tour", "tour"],
        "surface": ["Hard", "Hard"],
        "round": ["R32", "R32"],
        "best_of": [3, 3],
        "winner_uid": ["atp:1", "atp:1"],
        "loser_uid": ["atp:2", "atp:2"],
        "winner_name": ["A", "A"],
        "loser_name": ["B", "B"],
    })
    r_a = elo_xgb.run_elo_raw(df_min, blend=0.0, decay=0.3, dob_days={}, alpha_lag=1.0)
    r_b = elo_xgb.run_elo_raw(df_min, blend=0.0, decay=0.3, dob_days={}, alpha_lag=0.0)
    assert (r_a["ro_winner"] - r_b["ro_winner"]).abs().max() < 1e-12
    assert (r_a["p_winner_recomputed"] - r_b["p_winner_recomputed"]).abs().max() < 1e-12


def test_project_12m_futures_elo_curves_slopes_and_fallbacks() -> None:
    """Verify Tune-fitted 12-month futures helper across ages, tours, horizons, and missing DOB."""
    # Exact Tune-fitted formula at horizon_yr=1.0 for ATP (beta=1.6004) and WTA (beta=1.4951)
    for tour, age in (("atp", 20.0), ("atp", 37.0), ("wta", 20.0), ("wta", 37.0)):
        p = adp.FUTURES_12M_PARAMS[tour]
        d_mu = adp.eval_age_curve(tour, age + 1.0) - adp.eval_age_curve(tour, age)
        expected = p["intercept"] + p["slope_elo"] * 2100.0 + p["beta_age"] * d_mu
        got = adp.project_12m_futures_elo(2100.0, age, tour=tour)
        assert abs(got - expected) < 1e-9

    # Young riser > peak > aging veteran at identical starting Elo (both tours)
    for tour in ("atp", "wta"):
        y_20 = adp.project_12m_futures_elo(2000.0, 20.0, tour=tour)
        p_29 = adp.project_12m_futures_elo(2000.0, 29.0, tour=tour)
        v_37 = adp.project_12m_futures_elo(2000.0, 37.0, tour=tour)
        assert y_20 > p_29 > v_37
        assert y_20 > 2020.0
    # ATP 37yo veteran at 2250 Elo drops substantially over 12 months
    atp_vet = adp.project_12m_futures_elo(2250.0, 37.0, tour="atp")
    assert atp_vet < 2200.0

    # Horizon 0 is identity; missing DOB falls back cleanly to Tune unconditional mean reversion
    assert adp.project_12m_futures_elo(2150.0, 25.0, tour="atp", horizon_yr=0.0) == 2150.0
    p_atp = adp.FUTURES_12M_PARAMS["atp"]
    expected_nodob = p_atp["base_intercept"] + p_atp["base_slope_elo"] * 2150.0
    assert abs(adp.project_12m_futures_elo(2150.0, None, tour="atp") - expected_nodob) < 1e-9
    assert abs(adp.project_12m_futures_elo(2150.0, float("nan"), tour="atp") - expected_nodob) < 1e-9

    # Floor respected for extreme inputs
    assert adp.project_12m_futures_elo(820.0, 44.0, tour="atp", horizon_yr=3.0) == adp.ELO_FLOOR


def test_v7_ratings_emits_mu_bar_elo_and_projects_exact_m6_elolag_zero_double_count(tmp_path, monkeypatch) -> None:
    """Verify v7_ratings emits mu_bar_elo + elo_state_*, dt=0 identity (<1e-6), and exact M6_EloLag future projection."""
    # Seed a tiny synthetic Sackmann players CSV (2 players with DOB, 1 player missing DOB)
    raw_atp = tmp_path / "dd" / "raw" / "github" / "atp"
    raw_atp.mkdir(parents=True)
    (raw_atp / "atp_players.csv").write_text(
        "player_id,dob\n"
        "101,19880101\n"   # Veteran (~38yo in 2026)
        "102,20060101\n"   # Young climber (~20yo in 2026)
        "103,\n",          # Missing DOB
        encoding="utf-8",
    )
    monkeypatch.setattr(ev7, "DD", tmp_path / "dd")
    monkeypatch.setattr(ev7, "SCRATCH_DIR", tmp_path / "scratch")

    # Build a multi-year synthetic match sequence so veteran & young climber both accumulate non-zero Elo lag
    dates = pd.date_range("2022-01-10", "2026-06-15", periods=24)
    rows = []
    for k, dt in enumerate(dates):
        if k % 3 == 0:
            w, l, wn, ln = (101, 102, "Vet", "Young")
        elif k % 3 == 1:
            w, l, wn, ln = (102, 103, "Young", "NoDob")
        else:
            w, l, wn, ln = (101, 103, "Vet", "NoDob")
        rows.append({
            "tour": "atp",
            "tourney_date": int(dt.strftime("%Y%m%d")),
            "date": dt,
            "surface": ("Hard" if k % 2 == 0 else "Clay"),
            "level_file": "tour",
            "tourney_level": "A",
            "best_of": 3,
            "round": "R32",
            "score": "6-4 6-3",
            "winner_id": w,
            "loser_id": l,
            "winner_uid": f"atp:{w}",
            "loser_uid": f"atp:{l}",
            "winner_name": wn,
            "loser_name": ln,
        })
    df_matches = pd.DataFrame(rows)
    tbl = ev7.build_v7_ratings_table(df_matches, raw_matches=df_matches).set_index("player_id")

    # 1. All 8 new M6_EloLag state columns exist alongside all 65 legacy columns (73 total)
    new_cols = (
        "elo_state_overall", "elo_state_hard", "elo_state_clay", "elo_state_grass",
        "mu_bar_elo", "mu_bar_hard", "mu_bar_clay", "mu_bar_grass",
    )
    for c in new_cols:
        assert c in tbl.columns, f"Missing column {c}"
    assert len(tbl.columns) + 1 >= 73  # +1 for player_id index

    # 2. 0 NaN/Inf on mu_bar_elo for players with DOB; graceful NaN for missing DOB
    vet = tbl.loc["atp:101"]
    young = tbl.loc["atp:102"]
    nodob = tbl.loc["atp:103"]
    assert pd.notna(vet["mu_bar_elo"]) and math.isfinite(float(vet["mu_bar_elo"]))
    assert pd.notna(young["mu_bar_elo"]) and math.isfinite(float(young["mu_bar_elo"]))
    assert pd.isna(nodob["player_age"]) and pd.isna(nodob["mu_bar_elo"])
    assert abs(float(nodob["elo_overall"]) - float(nodob["elo_state_overall"])) < 1e-12

    # 3. Veteran's stored elo_overall sits strictly BELOW zero-drift elo_state_overall (negative lag),
    #    while young climber's sits strictly ABOVE zero-drift elo_state_overall (positive maturation lag)
    assert float(vet["elo_overall"]) < float(vet["elo_state_overall"]) - 5.0
    assert float(young["elo_overall"]) > float(young["elo_state_overall"]) + 5.0

    # 4. Exact dt_d == 0 identity (< 1e-6) across overall + all surfaces (ZERO double-counting!)
    for uid in ("atp:101", "atp:102", "atp:103"):
        row = tbl.loc[uid]
        age_v = float(row["player_age"]) if pd.notna(row["player_age"]) else None
        for val_c, st_c, mb_c in (
            ("elo_overall", "elo_state_overall", "mu_bar_elo"),
            ("elo_hard", "elo_state_hard", "mu_bar_hard"),
            ("elo_clay", "elo_state_clay", "mu_bar_clay"),
            ("elo_grass", "elo_state_grass", "mu_bar_grass"),
        ):
            proj_0 = ev7.project_v7_elo_rating(
                float(row[val_c]),
                0.0,
                tour="atp",
                age_last=age_v,
                age_now=age_v,
                elo_state=float(row[st_c]),
                mu_bar_elo=(float(row[mb_c]) if pd.notna(row[mb_c]) else None),
            )
            assert abs(proj_0 - float(row[val_c])) < 1e-6, f"{uid} {val_c}: dt=0 mismatch {proj_0} vs {row[val_c]}"

    # 5. Exact M6_EloLag future-date projection (dt_d = 180d) matches project_elo_lag_as_of bit-for-bit
    dt_fut = 180.0
    for uid in ("atp:101", "atp:102", "atp:103"):
        row = tbl.loc[uid]
        age_last = float(row["player_age"]) if pd.notna(row["player_age"]) else None
        age_now = (age_last + dt_fut / adp.DAYS_PER_YEAR) if age_last is not None else None
        mb = float(row["mu_bar_elo"]) if pd.notna(row["mu_bar_elo"]) else None
        got = ev7.project_v7_elo_rating(
            float(row["elo_overall"]),
            dt_fut,
            tour="atp",
            age_last=age_last,
            age_now=age_now,
            elo_state=float(row["elo_state_overall"]),
            mu_bar_elo=mb,
        )
        expected = adp.project_elo_lag_as_of(
            float(row["elo_state_overall"]),
            dt_fut,
            tour="atp",
            age_now=age_now,
            mu_bar_elo=mb,
            alpha_lag=ev7.ELO_ELOLAG_ALPHA,
            mode=ev7.ELO_DECAY_MODE,
        )
        assert abs(got - expected) < 1e-12

    # 6. Legacy fallback without elo_state_overall NEVER double-counts at dt_d == 0 even if mu_bar_elo is passed
    legacy_0 = ev7.project_v7_elo_rating(
        float(vet["elo_overall"]),
        0.0,
        tour="atp",
        age_last=float(vet["player_age"]),
        age_now=float(vet["player_age"]),
        elo_state=None,
        mu_bar_elo=float(vet["mu_bar_elo"]),
    )
    assert abs(legacy_0 - float(vet["elo_overall"])) < 1e-12

    # 7. End-to-end price_v7_matchup antisymmetry with full v7_ratings state rows at dt=0 and dt=365d
    r_vet = vet.to_dict()
    r_young = young.to_dict()
    for mdate in ("2026-06-15", "2027-06-15"):
        p_vy = ev7.price_v7_matchup(r_vet, r_young, tour="atp", surface="Hard", best_of=3, match_date=mdate)
        p_yv = ev7.price_v7_matchup(r_young, r_vet, tour="atp", surface="Hard", best_of=3, match_date=mdate)
        assert abs(p_vy["p_win_1"] + p_yv["p_win_1"] - 1.0) < 1e-12
    # Over 365 future days, young climber gains relative to 38yo veteran
    p_now = ev7.price_v7_matchup(r_young, r_vet, tour="atp", surface="Hard", best_of=3, match_date="2026-06-15")
    p_1yr = ev7.price_v7_matchup(r_young, r_vet, tour="atp", surface="Hard", best_of=3, match_date="2027-06-15")
    assert p_1yr["p_win_1"] > p_now["p_win_1"]
