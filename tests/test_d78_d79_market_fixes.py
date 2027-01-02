"""Unit & invariant tests for D-78 (Challenger/Indoor/Clay-Weather Derivatives) & D-79 (WTA v5)."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import deriv_dispersion_model as ddm
import export_v7_live_ratings as exp
import sportweather_bridge as swb


def _mock_player(
    *,
    tour: str = "wta",
    kal_mu: float = 0.20,
    ka_mu: float = 0.35,
    ka_var: float = 0.18,
    ks_mu: float = 0.15,
    gm_mu: float = 0.03,
    wt_gm: float = 0.05,
    lpts: float = 5.2,
    dob_days: float = 13500.0,
    n_prior: float = 65.0,
    n_hard: float = 40.0,
    prev_ret: float = 0.0,
) -> dict:
    return {
        "tour": tour,
        "ratings_as_of": "2026-06-15",
        "kal_mu": kal_mu,
        "kal_var": 0.12,
        "kal_surf_hard": kal_mu + 0.05,
        "kal_surf_clay": kal_mu - 0.04,
        "kal_surf_grass": kal_mu + 0.02,
        "rf_gm_mu": gm_mu,
        "rf_gm_var": 0.012,
        "rf_wt_gm_res": wt_gm,
        "rf_wt_days": 20618.0,
        "ch5_has_state": 1.0,
        "ch5_ka_mu": ka_mu,
        "ch5_ka_var": ka_var,
        "ch5_ka_hard": ka_mu + 0.06,
        "ch5_ka_clay": ka_mu - 0.05,
        "ch5_ka_grass": ka_mu + 0.03,
        "ch5_ks_mu": ks_mu,
        "ch5_lpts": lpts,
        "ch5_rk_mom90": 0.45,
        "ch5_rk_best": lpts + 0.25,
        "ch5_dob_days": dob_days,
        "ch5_n_prior": n_prior,
        "ch5_n_hard": n_hard,
        "ch5_n_clay": 20.0,
        "ch5_n_grass": 5.0,
        "ch5_m14": 4.0,
        "ch5_prev_ret": prev_ret,
        "days_since_last": 6.0,
        "prev_retired": prev_ret,
        "ridge_bt_overall": 0.3,
        "ridge_bt_hard": 0.3,
        "ridge_bt_clay": 0.2,
        "ridge_bt_grass": 0.2,
        "ridge_bt_var": 0.05,
        "ridge_bt_fast_delta": 0.0,
    }


def test_wta_v5_exact_antisymmetry_and_scoping():
    p1 = _mock_player(ka_mu=0.55, gm_mu=0.045, lpts=6.1, dob_days=14200.0)
    p2 = _mock_player(ka_mu=-0.10, gm_mu=-0.015, lpts=3.8, dob_days=11200.0, prev_ret=1.0)

    for surf in ("Hard", "Clay", "Grass"):
        for lvl in ("C", "Q", "CHALL"):
            l12 = exp.compute_wta_lower_v5_logit(p1, p2, tour="wta", surface=surf, tourney_level=lvl, match_date="2026-06-18")
            l21 = exp.compute_wta_lower_v5_logit(p2, p1, tour="wta", surface=surf, tourney_level=lvl, match_date="2026-06-18")
            assert l12 is not None and l21 is not None
            assert abs(l12 + l21) < 1e-12
            assert l12 > 0.0  # Stronger, higher-ranked, healthier player favored

    # Must NOT activate on WTA Main Tour or ATP
    assert exp.compute_wta_lower_v5_logit(p1, p2, tour="wta", surface="Hard", tourney_level="M") is None
    assert exp.compute_wta_lower_v5_logit(p1, p2, tour="wta", surface="Hard", tourney_level="G") is None
    assert exp.compute_wta_lower_v5_logit(p1, p2, tour="atp", surface="Hard", tourney_level="C") is None

    # Graceful fallback when ch5_has_state is absent
    p_no = dict(p2, ch5_has_state=0.0)
    assert exp.compute_wta_lower_v5_logit(p1, p_no, tour="wta", surface="Hard", tourney_level="C") is None


def test_price_v7_matchup_dispatches_wta_v5_only_on_lower_tiers():
    p1 = _mock_player(ka_mu=0.50, gm_mu=0.04, lpts=5.8)
    p2 = _mock_player(ka_mu=-0.20, gm_mu=-0.02, lpts=3.5)

    res_lo = exp.price_v7_matchup(p1, p2, tour="wta", surface="Hard", tourney_level="C", match_date="2026-06-18")
    res_lo_rev = exp.price_v7_matchup(p2, p1, tour="wta", surface="Hard", tourney_level="C", match_date="2026-06-18")
    assert res_lo["engine"] == "wta_v5_ridge"
    assert res_lo["wta_v5_applied"] is True
    assert abs((res_lo["p_win_1"] + res_lo_rev["p_win_1"]) - 1.0) < 1e-12

    res_main = exp.price_v7_matchup(p1, p2, tour="wta", surface="Hard", tourney_level="P", match_date="2026-06-18")
    assert res_main["wta_v5_applied"] is False
    assert res_main["engine"] != "wta_v5_ridge"


def _sample_model_json() -> dict:
    n_disp = len(ddm.B1_B2_DISP_COLS)
    return {
        "schema_version": 2,
        "group_order": list(ddm.GROUP_KEYS),
        "groups": {
            "atp_bo3": {"log_sigma_sum": math.log(0.2211), "log_sigma_diff": math.log(0.1814), "sigma_sum": 0.2211, "sigma_diff": 0.1814},
            "atp_bo5": {"log_sigma_sum": math.log(0.1130), "log_sigma_diff": math.log(0.1497), "sigma_sum": 0.1130, "sigma_diff": 0.1497},
            "wta_bo3": {"log_sigma_sum": math.log(0.1795), "log_sigma_diff": math.log(0.1772), "sigma_sum": 0.1795, "sigma_diff": 0.1772},
        },
        "surface_groups": {k: dict(v) for k, v in ddm.DEFAULT_SURFACE_GROUPS.items()},
        "market_anchored_groups": {k: dict(v) for k, v in ddm.DEFAULT_MARKET_ANCHORED_GROUPS.items()},
        "tier_groups": {k: dict(v) for k, v in ddm.DEFAULT_TIER_GROUPS.items()},
        "base_spw_challenger": {f"{t}_{s}": float(v) for (t, s), v in ddm.BASE_SPW_BY_TOUR_SURFACE_CHALLENGER.items()},
        "indoor_hard_venue_spw": dict(ddm.DEFAULT_INDOOR_HARD_VENUE_SPW),
        "clay_venue_spw": {t: dict(m) for t, m in ddm.DEFAULT_CLAY_VENUE_SPW.items()},
        "clay_weather_spw_weights": {t: dict(m) for t, m in ddm.DEFAULT_CLAY_WEATHER_SPW_WEIGHTS.items()},
        "feature_names": list(ddm.B1_B2_DISP_COLS),
        "mu_x": [0.0] * n_disp,
        "sd_x": [1.0] * n_disp,
        "w_log_sigma_sum": [0.0] * n_disp,
        "w_log_sigma_diff": [0.0] * n_disp,
    }


def test_d78_dispersion_tier_and_indoor_backward_compat():
    mj = _sample_model_json()
    ddm.validate_deriv_dispersion_model_json(mj)
    if ddm.DERIV_DISP_MODEL_PATH.exists():
        ddm.validate_deriv_dispersion_model_json(json.loads(ddm.DERIV_DISP_MODEL_PATH.read_text(encoding="utf-8")))

    # 1. Legacy calls remain 100% bit-for-bit unchanged
    s_leg = ddm.predict_deriv_sigmas(None, None, tour="atp", best_of=3, model_json=mj)
    assert math.isclose(s_leg[0], mj["groups"]["atp_bo3"]["sigma_sum"], rel_tol=1e-12)
    assert math.isclose(s_leg[1], mj["groups"]["atp_bo3"]["sigma_diff"], rel_tol=1e-12)

    # 2. Challenger tier dispersion (D-78)
    s_ch = ddm.predict_deriv_sigmas(None, None, tour="atp", best_of=3, model_json=mj, tier="challenger")
    assert math.isclose(s_ch[0], 0.1654, rel_tol=1e-4)
    assert math.isclose(s_ch[1], 0.2284, rel_tol=1e-4)

    # 3. Indoor Hard Market-Anchored dispersion (D-78)
    s_ind = ddm.predict_deriv_sigmas(None, None, tour="atp", best_of=3, model_json=mj, surface="Hard", market_anchored=True, indoor=True)
    assert math.isclose(s_ind[0], 0.2280, rel_tol=1e-4)
    assert math.isclose(s_ind[1], 0.2104, rel_tol=1e-4)

    # Outdoor Hard MA stays at D-77 (0.2211 / 0.1660)
    s_out = ddm.predict_deriv_sigmas(None, None, tour="atp", best_of=3, model_json=mj, surface="Hard", market_anchored=True, indoor=False)
    assert math.isclose(s_out[1], 0.1660, rel_tol=1e-4)


def test_d78_base_spw_challenger_venue_and_clay_weather():
    mj = _sample_model_json()

    # Challenger base_spw is strictly lower than Main Tour on all 3 surfaces
    for surf in ("Hard", "Clay", "Grass"):
        spw_mt = ddm.predict_deriv_base_spw(None, None, tour="atp", surface=surf, best_of=3, model_json=mj)
        spw_ch = ddm.predict_deriv_base_spw(None, None, tour="atp", surface=surf, best_of=3, model_json=mj, tier="challenger")
        assert spw_ch < spw_mt - 0.012

    # Clay venues: high-altitude Caja Magica faster than Monte-Carlo & Roland Garros
    spw_mad = ddm.predict_deriv_base_spw(None, None, tour="atp", surface="Clay", model_json=mj, tourney_name="Madrid Masters")
    spw_mc = ddm.predict_deriv_base_spw(None, None, tour="atp", surface="Clay", model_json=mj, tourney_name="Monte Carlo Masters")
    assert spw_mad > spw_mc + 0.025

    # Indoor Hard venues: ATP Finals / Basel faster than Rotterdam
    spw_bas = ddm.predict_deriv_base_spw(None, None, tour="atp", surface="Hard", model_json=mj, is_indoor=1.0, tourney_name="Basel")
    spw_rot = ddm.predict_deriv_base_spw(None, None, tour="atp", surface="Hard", model_json=mj, is_indoor=1.0, tourney_name="Rotterdam")
    assert spw_bas > spw_rot + 0.010

    # Clay weather delta: warm calm day > cool windy day; NaN-safe & clamped
    d_hot = swb.predict_clay_weather_spw_delta(temp_max_c=32.0, wind_max_kmh=5.0, carry_index=1.05, tour="atp")
    d_cold = swb.predict_clay_weather_spw_delta(temp_max_c=12.0, wind_max_kmh=35.0, carry_index=0.96, tour="atp")
    assert d_hot > d_cold
    assert swb.predict_clay_weather_spw_delta(None, None, None, tour="atp") == 0.0
    assert -0.035 <= swb.predict_clay_weather_spw_delta(temp_max_c=999.0, tour="atp") <= 0.035

    spw_rg_hot = ddm.predict_deriv_base_spw(None, None, tour="atp", surface="Clay", model_json=mj, tourney_name="Roland Garros", weather_spw_delta=d_hot)
    spw_rg_cold = ddm.predict_deriv_base_spw(None, None, tour="atp", surface="Clay", model_json=mj, tourney_name="Roland Garros", weather_spw_delta=d_cold)
    assert spw_rg_hot > spw_rg_cold
