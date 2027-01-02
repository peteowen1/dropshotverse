"""Comprehensive unit tests for the production Tennis Derivatives Dispersion model (dropshotverse#93)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import base_layer_model as blm  # noqa: E402
import deriv_dispersion_model as ddm  # noqa: E402
import export_v7_live_ratings as ev7  # noqa: E402


def _synthetic_deriv_model_json(seed: int = 93) -> dict:
    rng = np.random.default_rng(seed)
    n_feat = len(ddm.B1_B2_DISP_COLS)
    groups = {
        "atp_bo3": {
            "log_sigma_sum": math.log(0.2248),
            "log_sigma_diff": math.log(0.1799),
            "sigma_sum": 0.2248,
            "sigma_diff": 0.1799,
        },
        "atp_bo5": {
            "log_sigma_sum": math.log(0.1148),
            "log_sigma_diff": math.log(0.1497),
            "sigma_sum": 0.1148,
            "sigma_diff": 0.1497,
        },
        "wta_bo3": {
            "log_sigma_sum": math.log(0.1701),
            "log_sigma_diff": math.log(0.1752),
            "sigma_sum": 0.1701,
            "sigma_diff": 0.1752,
        },
    }
    return {
        "model_version": "v7.2_deriv_dispersion_h4_b1b2",
        "source_pr": "dropshotverse#93",
        "champion_tag": "h4_b1_b2_fatigue_layoff_dispersion",
        "trained_years": "2019-2026",
        "n_train_matches": 30022,
        "lam_disp": 10000.0,
        "updated_at": "2026-12-16T00:00:00+00:00",
        "baseline_legacy_defaults": {
            "sigma_form": ddm.LEGACY_SIGMA_FORM,
            "rho_form": ddm.LEGACY_RHO_FORM,
            "epistemic_var": ddm.LEGACY_EPISTEMIC_VAR,
            "sigma_sum": ddm.BASELINE_SIGMA_SUM,
            "sigma_diff": ddm.BASELINE_SIGMA_DIFF,
        },
        "bounds": {
            "delta_log_sigma_min": ddm.DELTA_LOG_SIGMA_MIN,
            "delta_log_sigma_max": ddm.DELTA_LOG_SIGMA_MAX,
            "sigma_min": ddm.SIGMA_MIN,
            "sigma_max": ddm.SIGMA_MAX,
        },
        "group_order": list(ddm.GROUP_KEYS),
        "groups": groups,
        "feature_names": list(ddm.B1_B2_DISP_COLS),
        "mu_x": [float(v) for v in rng.uniform(0.05, 2.0, size=n_feat)],
        "sd_x": [float(v) for v in rng.uniform(0.1, 2.5, size=n_feat)],
        "w_log_sigma_sum": [float(v) for v in rng.normal(0.0, 0.02, size=n_feat)],
        "w_log_sigma_diff": [float(v) for v in rng.normal(0.0, 0.025, size=n_feat)],
        "locked_oos_2025_2026_verification": {},
    }


def _sample_player_state(
    tour: str = "atp",
    days_off: float = 8.0,
    first_back_ret: float = 0.0,
    days_ret: float = 999.0,
    mins_3d: float = 95.0,
    sets_3d: float = 2.0,
    games_7d: float = 42.0,
    prior_5set_tb: float = 0.0,
    prior_heavy_min: float = 0.0,
    prev_wk_deep: float = 0.0,
    include_optional: bool = False,
) -> dict:
    d = blm.default_player_base_layer_state(tour)
    d.update({
        "tour": tour,
        "ratings_as_of": "2026-12-10",
        "bl_has_state": 1.0,
        "bl_days_since_last_comp": days_off,
        "bl_first_back_ret": first_back_ret,
        "bl_days_since_self_ret": days_ret,
        "bl_ret_decay_21d": math.exp(-max(1.0, days_ret) / 21.0) if days_ret <= 365.0 else 0.0,
        "bl_mins_3d": mins_3d,
        "bl_sets_3d": sets_3d,
        "bl_games_7d": games_7d,
        "bl_prior_5set_tb": prior_5set_tb,
        "bl_prior_heavy_min": prior_heavy_min,
        "bl_prev_wk_deep": prev_wk_deep,
    })
    if include_optional:
        d["bl_st_sets"] = sets_3d
        d["bl_kal_unc"] = 0.034
        d["bl_kal_w_unc"] = 0.41
    return d


def test_predict_deriv_sigmas_exact_player_swap_symmetry() -> None:
    model = _synthetic_deriv_model_json(seed=93)
    p1 = _sample_player_state(
        tour="atp", days_off=4.0, mins_3d=210.0, sets_3d=5.0, games_7d=92.0,
        prior_5set_tb=1.0, prior_heavy_min=0.9, prev_wk_deep=1.0, include_optional=True,
    )
    p2 = _sample_player_state(
        tour="atp", days_off=75.0, first_back_ret=1.0, days_ret=14.0,
        mins_3d=0.0, sets_3d=0.0, games_7d=0.0, include_optional=False,
    )

    for tour, bo in (("atp", 3), ("atp", 5), ("wta", 3)):
        for mdate in (None, "2026-12-10", "2026-12-12", "2026-12-20"):
            for e1, e2 in (("", ""), ("WC", ""), ("PR", "WC")):
                s_ab = ddm.predict_deriv_sigmas(
                    p1, p2, tour=tour, best_of=bo, model_json=model,
                    match_date=mdate, p1_entry=e1, p2_entry=e2,
                )
                s_ba = ddm.predict_deriv_sigmas(
                    p2, p1, tour=tour, best_of=bo, model_json=model,
                    match_date=mdate, p1_entry=e2, p2_entry=e1,
                )
                assert s_ab == s_ba, f"Swap symmetry failed ({tour}/Bo{bo}/{mdate}): {s_ab} vs {s_ba}"
                assert math.isfinite(s_ab[0]) and math.isfinite(s_ab[1])
                assert ddm.SIGMA_MIN <= s_ab[0] <= ddm.SIGMA_MAX
                assert ddm.SIGMA_MIN <= s_ab[1] <= ddm.SIGMA_MAX

    # Verify modulation actively shifts away from the static group baseline
    s_mod = ddm.predict_deriv_sigmas(p1, p2, tour="atp", best_of=3, model_json=model, p1_entry="WC")
    g_base = (model["groups"]["atp_bo3"]["sigma_sum"], model["groups"]["atp_bo3"]["sigma_diff"])
    assert abs(s_mod[0] - g_base[0]) > 1e-6 or abs(s_mod[1] - g_base[1]) > 1e-6


def test_predict_deriv_sigmas_bounded_under_extreme_and_corrupted_inputs() -> None:
    model = _synthetic_deriv_model_json(seed=17)
    p1 = _sample_player_state("wta", days_off=5000.0, mins_3d=99999.0, sets_3d=999.0, games_7d=99999.0)
    p2 = _sample_player_state("wta", days_off=1.0, mins_3d=float("nan"), sets_3d=float("inf"), games_7d=float("-inf"))
    p1["bl_ret_decay_21d"] = float("nan")
    p2["bl_prev_wk_deep"] = None

    s_ab = ddm.predict_deriv_sigmas(p1, p2, tour="wta", best_of=3, model_json=model)
    s_ba = ddm.predict_deriv_sigmas(p2, p1, tour="wta", best_of=3, model_json=model)
    assert s_ab == s_ba
    assert ddm.SIGMA_MIN <= s_ab[0] <= ddm.SIGMA_MAX
    assert ddm.SIGMA_MIN <= s_ab[1] <= ddm.SIGMA_MAX

    # Also verify clipping when weights are huge
    huge_model = _synthetic_deriv_model_json(seed=19)
    huge_model["w_log_sigma_sum"] = [100.0] * len(ddm.B1_B2_DISP_COLS)
    huge_model["w_log_sigma_diff"] = [-100.0] * len(ddm.B1_B2_DISP_COLS)
    s_hi = ddm.predict_deriv_sigmas(p1, p1, tour="atp", best_of=3, model_json=huge_model)
    exp_max_ss = min(ddm.SIGMA_MAX, math.exp(huge_model["groups"]["atp_bo3"]["log_sigma_sum"] + ddm.DELTA_LOG_SIGMA_MAX))
    exp_min_sd = max(ddm.SIGMA_MIN, math.exp(huge_model["groups"]["atp_bo3"]["log_sigma_diff"] + ddm.DELTA_LOG_SIGMA_MIN))
    assert s_hi[0] == pytest.approx(exp_max_ss, rel=1e-12)
    assert s_hi[1] == pytest.approx(exp_min_sd, rel=1e-12)


def test_predict_deriv_sigmas_missing_player_or_json_graceful_fallback() -> None:
    model = _synthetic_deriv_model_json(seed=7)
    seen = _sample_player_state("atp")
    unseen = blm.default_player_base_layer_state("atp")
    legacy_only = {"player_name": "Legacy", "ridge_bt_overall": 0.4, "elo_overall": 1900.0}

    # Missing or malformed model_json -> legacy baseline (sigma_form=0.22, rho_form=0.85, ev=0.04)
    legacy_pair = (ddm.BASELINE_SIGMA_SUM, ddm.BASELINE_SIGMA_DIFF)
    assert ddm.predict_deriv_sigmas(seen, seen, "atp", 3, None) == legacy_pair
    assert ddm.predict_deriv_sigmas(seen, seen, "atp", 5, {}) == legacy_pair
    assert ddm.predict_deriv_sigmas(None, None, "wta", 3, None) == legacy_pair

    # Valid model_json + missing/unseen player -> calibrated (tour, best_of) group baseline
    for tour, bo, gkey in (("atp", 3, "atp_bo3"), ("atp", 5, "atp_bo5"), ("wta", 3, "wta_bo3")):
        exp_grp = (model["groups"][gkey]["sigma_sum"], model["groups"][gkey]["sigma_diff"])
        assert ddm.predict_deriv_sigmas(None, seen, tour, bo, model) == pytest.approx(exp_grp, rel=1e-12)
        assert ddm.predict_deriv_sigmas(seen, None, tour, bo, model) == pytest.approx(exp_grp, rel=1e-12)
        assert ddm.predict_deriv_sigmas(seen, unseen, tour, bo, model) == pytest.approx(exp_grp, rel=1e-12)
        assert ddm.predict_deriv_sigmas(unseen, seen, tour, bo, model) == pytest.approx(exp_grp, rel=1e-12)
        assert ddm.predict_deriv_sigmas(seen, legacy_only, tour, bo, model) == pytest.approx(exp_grp, rel=1e-12)


def test_write_load_validate_and_ensure_deriv_dispersion_model_json(tmp_path) -> None:
    src = _synthetic_deriv_model_json(seed=101)
    target = tmp_path / "v7_deriv_dispersion_model.json"

    written = ddm.write_deriv_dispersion_model_json(src, out_path=target)
    assert written == target and target.exists()

    loaded = ddm.load_deriv_dispersion_model(model_path=target, allow_remote=False)
    assert loaded is not None
    assert loaded["feature_names"] == ddm.B1_B2_DISP_COLS
    assert set(loaded["groups"].keys()) == set(ddm.GROUP_KEYS)

    ensured = ev7.ensure_deriv_dispersion_model_json(out_path=target, allow_remote=False)
    assert ensured["model_version"] == "v7.2_deriv_dispersion_h4_b1b2"
    assert "updated_at" in ensured

    # Schema validation catches bad weights/groups
    bad = json.loads(json.dumps(src))
    bad["w_log_sigma_sum"][0] = float("nan")
    with pytest.raises(ValueError):
        ddm.validate_deriv_dispersion_model_json(bad)

    bad2 = json.loads(json.dumps(src))
    del bad2["groups"]["atp_bo5"]
    with pytest.raises(ValueError):
        ddm.validate_deriv_dispersion_model_json(bad2)


def test_fit_deriv_dispersion_model_synthetic_end_to_end() -> None:
    rng = np.random.default_rng(2026)
    n = 60
    tours = np.array(["atp"] * 40 + ["wta"] * 20)
    bos = np.array([3] * 24 + [5] * 16 + [3] * 20, dtype=np.int32)
    surfs = rng.choice(["Hard", "Clay", "Grass"], size=n)
    years = rng.choice([2022, 2023, 2024], size=n)
    p_win = rng.uniform(0.25, 0.75, size=n)

    y_codes = []
    tot_games = []
    for bo, pw in zip(bos, p_win):
        win_a = rng.random() < pw
        if bo == 5:
            ls = int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.20]))
            y_codes.append(f"3-{ls}" if win_a else f"{ls}-3")
            tot_games.append(float((3 + ls) * 10 + rng.integers(-2, 4)))
        else:
            ls = int(rng.choice([0, 1], p=[0.65, 0.35]))
            y_codes.append(f"2-{ls}" if win_a else f"{ls}-2")
            tot_games.append(float((2 + ls) * 10 + rng.integers(-2, 4)))

    df = pd.DataFrame({
        "year": years,
        "tour": tours,
        "is_wta": (tours == "wta").astype(np.float64),
        "surface": surfs,
        "best_of": bos,
        "y_set_code": y_codes,
        "total_games": np.array(tot_games, dtype=np.float64),
        "over_22_5": (np.array(tot_games) > 22.5).astype(np.float64),
    })
    X_disp = rng.normal(0.0, 1.0, size=(n, len(ddm.B1_B2_DISP_COLS)))
    X_mu0 = rng.normal(0.0, 1.0, size=(n, len(ddm.MU0_ENET_FEATURE_NAMES)))
    fitted = ddm.fit_deriv_dispersion_model(
        df=df,
        X_disp=X_disp,
        p_win=p_win,
        X_mu0=X_mu0,
        fixed_lam_disp=2500.0,
        fixed_mu0_l1=0.10,
        fixed_mu0_l2=2000.0,
        verify_oos=False,
    )
    ddm.validate_deriv_dispersion_model_json(fitted)
    assert fitted["n_train_matches"] == n
    assert fitted["lam_disp"] == 2500.0
    assert fitted["model_version"] == "v7.3_deriv_dispersion_h8_enet_mu0"
    assert "mu0_hold_model" in fitted

    p1 = _sample_player_state("atp")
    p2 = _sample_player_state("atp", days_off=45.0)
    p1["bl_kal_s"] = 0.04
    p1["bl_ewm_ace_rate"] = 0.06
    p1["bl_height_cm"] = 198.0
    p2["bl_kal_s"] = -0.02
    p2["bl_ewm_ace_rate"] = -0.01
    p2["bl_height_cm"] = 180.0

    s_ab = ddm.predict_deriv_sigmas(p1, p2, "atp", 5, fitted)
    s_ba = ddm.predict_deriv_sigmas(p2, p1, "atp", 5, fitted)
    assert s_ab == s_ba
    assert ddm.SIGMA_MIN <= s_ab[0] <= ddm.SIGMA_MAX
    assert ddm.SIGMA_MIN <= s_ab[1] <= ddm.SIGMA_MAX

    spw_ab = ddm.predict_deriv_base_spw(
        p1, p2, "atp", "Hard", 3, fitted, is_indoor=1.0, elevation_km=0.5, tourney_cpi=0.3
    )
    spw_ba = ddm.predict_deriv_base_spw(
        p2, p1, "atp", "Hard", 3, fitted, is_indoor=1.0, elevation_km=0.5, tourney_cpi=0.3
    )
    assert spw_ab == spw_ba
    assert ddm.BASE_SPW_MIN <= spw_ab <= ddm.BASE_SPW_MAX

    # Graceful fallback when mu0_hold_model or player state is absent
    legacy_only = json.loads(json.dumps(fitted))
    del legacy_only["mu0_hold_model"]
    ddm.validate_deriv_dispersion_model_json(legacy_only)
    assert ddm.predict_deriv_base_spw(p1, p2, "atp", "Hard", 3, legacy_only) == pytest.approx(0.642)
    assert ddm.predict_deriv_base_spw(p1, p2, "wta", "Clay", 3, None) == pytest.approx(0.541)
    assert ddm.predict_deriv_base_spw({}, p2, "atp", "Grass", 5, fitted) == pytest.approx(0.669)

    # Validation catches corrupted mu0_hold_model
    bad_mu0 = json.loads(json.dumps(fitted))
    bad_mu0["mu0_hold_model"]["w_mu0"][0] = float("nan")
    with pytest.raises(ValueError):
        ddm.validate_deriv_dispersion_model_json(bad_mu0)


def test_locked_2025_2026_oos_parity_and_exported_artifact_contract() -> None:
    wf_p = ddm.SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet"
    dv_p = ddm.SCRATCH_DIR / "base_layer_deriv_features_2019_2026.parquet"
    bl_p = ddm.SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet"
    elo_p = ddm.SCRATCH_DIR / "elo_raw_ratings_full.parquet"
    if not (ddm.DERIV_DISP_MODEL_PATH.exists() and wf_p.exists() and dv_p.exists() and bl_p.exists() and elo_p.exists()):
        pytest.skip("Local exported artifact or scratch parquets absent (CI runner)")

    mj = json.loads(ddm.DERIV_DISP_MODEL_PATH.read_text(encoding="utf-8"))
    ddm.validate_deriv_dispersion_model_json(mj)
    assert "mu0_hold_model" in mj

    ver = mj["locked_oos_2025_2026_verification"]
    assert ver["n_oos"] == 6495
    assert abs(ver["joint_loss"] - 0.954846) < 5e-6
    assert abs(ver["total_games_crps"] - 3.47307) < 5e-5
    assert abs(ver["set_betting_mll"] - 1.258505) < 5e-6
    assert abs(ver["total_games_mae"] - 5.1139) < 2e-4
    assert abs(ver["ou_22_5_ll"] - 0.607761) < 5e-6

    # Independently re-evaluate <=2024 OOS fit params on all 6,495 locked holdout matches (~3s)
    full_df, X_base, X_ext, y, full_X_disp = ddm.load_completed_derivatives_dataset()
    full_X_mu0 = ddm.load_mu0_features_for_df(full_df)
    years = full_df["year"].to_numpy(dtype=np.int32)
    tr_m = years <= 2024
    ho_m = (years == 2025) | (years == 2026)
    ho_df = full_df.loc[ho_m].reset_index(drop=True)

    w_j, sd_bj, sd_ej = blm.fit_mirrored_ridge_joint(X_base[tr_m], X_ext[tr_m], y[tr_m], lam_ext=2000.0)
    L_ho_b5 = np.column_stack([X_base[ho_m, :2], X_base[ho_m, 2:] / sd_bj, X_ext[ho_m] / sd_ej]) @ w_j
    p_ho_b5 = ddm._clip_p(blm._sig_vec(L_ho_b5))

    oos_p = ver["oos_fit_params"]
    fit_params = {
        "log_ss_grp": [oos_p["groups"][gk]["log_sigma_sum"] for gk in ddm.GROUP_KEYS],
        "log_sd_grp": [oos_p["groups"][gk]["log_sigma_diff"] for gk in ddm.GROUP_KEYS],
        "mu_x": oos_p["mu_x"],
        "sd_x": oos_p["sd_x"],
        "w_u": oos_p["w_log_sigma_sum"],
        "w_v": oos_p["w_log_sigma_diff"],
    }
    sig_sum_ho, sig_diff_ho = ddm._apply_dispersion_batch(fit_params, ho_df, full_X_disp[ho_m])
    spw_ho = ddm._apply_mu0_batch(oos_p["mu0_hold_model"], ho_df, full_X_mu0[ho_m])
    pr_ho = ddm.price_joint_derivatives(
        p_match_target=p_ho_b5,
        base_spw=spw_ho,
        best_of=ho_df["best_of"].to_numpy(dtype=np.int32),
        sigma_sum_override=sig_sum_ho,
        sigma_diff_override=sig_diff_ho,
        n_quad=5,
        n_iter=24,
    )
    losses = ddm.compute_derivative_losses(ho_df, pr_ho)
    assert abs(float(losses["joint_loss"].mean()) - 0.954846) < 5e-6
    assert abs(float(losses["tg_crps"].mean()) - 3.47307) < 5e-5
    assert abs(float(losses["sb_mll"].mean()) - 1.258505) < 5e-6
    assert abs(float(losses["ou225_ll"].mean()) - 0.607761) < 5e-6

    # Smoke-check live v7_ratings.parquet top players with predict_deriv_sigmas & predict_deriv_base_spw
    if ev7.OUT_PATH.exists():
        v7 = pd.read_parquet(ev7.OUT_PATH)
        low_names = v7["player_name"].astype(str).str.lower()
        sinner = v7[(v7["tour"] == "atp") & (low_names == "jannik sinner")].iloc[0].to_dict()
        alcaraz = v7[(v7["tour"] == "atp") & (low_names == "carlos alcaraz")].iloc[0].to_dict()
        for bo in (3, 5):
            sa = ddm.predict_deriv_sigmas(sinner, alcaraz, "atp", bo, mj)
            sb = ddm.predict_deriv_sigmas(alcaraz, sinner, "atp", bo, mj)
            assert sa == sb
            assert ddm.SIGMA_MIN <= sa[0] <= ddm.SIGMA_MAX
            assert ddm.SIGMA_MIN <= sa[1] <= ddm.SIGMA_MAX
            spw_a = ddm.predict_deriv_base_spw(sinner, alcaraz, "atp", "Hard", bo, mj)
            spw_b = ddm.predict_deriv_base_spw(alcaraz, sinner, "atp", "Hard", bo, mj)
            assert spw_a == spw_b
            assert ddm.BASE_SPW_MIN <= spw_a <= ddm.BASE_SPW_MAX


def test_ratings_refresh_and_upload_blog_data_contract() -> None:
    wf_txt = (REPO_ROOT / ".github" / "workflows" / "ratings-refresh.yml").read_text(encoding="utf-8")
    assert "v7_deriv_dispersion_model.json" in wf_txt
    assert "validate_deriv_dispersion_model_json" in wf_txt
    assert (
        'wrangler r2 object put inthegame-data/tennis/v7_deriv_dispersion_model.json '
        '--file dropshotdata/blog/v7_deriv_dispersion_model.json '
        '--content-type "application/json" --cache-control "public, max-age=300" --remote'
    ) in wf_txt

    up_txt = (REPO_ROOT / "dropshotdata" / "scripts" / "upload_blog_data.py").read_text(encoding="utf-8")
    assert "v7_deriv_dispersion_model.json" in up_txt


def test_predict_deriv_sigmas_surface_and_market_anchored_d77() -> None:
    """D-77: Hard Bo5 < Clay/Grass Bo5 sigma_diff, MA < B5-fit on ATP, exact swap symmetry, 100% legacy compat."""
    model = _synthetic_deriv_model_json(seed=93)
    model["surface_groups"] = {k: dict(v) for k, v in ddm.DEFAULT_SURFACE_GROUPS.items()}
    model["market_anchored_groups"] = {k: dict(v) for k, v in ddm.DEFAULT_MARKET_ANCHORED_GROUPS.items()}
    ddm.validate_deriv_dispersion_model_json(model)

    p1 = _sample_player_state(tour="atp", days_off=5.0, mins_3d=140.0, include_optional=True)
    p2 = _sample_player_state(tour="atp", days_off=12.0, mins_3d=60.0, include_optional=True)

    # 1. Exact legacy backward compatibility when surface="" and market_anchored=False
    leg_only = _synthetic_deriv_model_json(seed=93)
    assert ddm.predict_deriv_sigmas(p1, p2, "atp", 5, model) == ddm.predict_deriv_sigmas(p1, p2, "atp", 5, leg_only)
    assert ddm.predict_deriv_sigmas(p1, p2, "atp", 3, model) == ddm.predict_deriv_sigmas(p1, p2, "atp", 3, leg_only)

    # 2. Hard Bo5 has strictly lower sigma_diff than Clay/Grass Bo5 (both B5-anchored & Market-Anchored)
    _, sd_b5_hard = ddm.predict_deriv_sigmas(p1, p2, "atp", 5, model, surface="Hard", market_anchored=False)
    _, sd_b5_clay = ddm.predict_deriv_sigmas(p1, p2, "atp", 5, model, surface="Clay", market_anchored=False)
    _, sd_b5_grass = ddm.predict_deriv_sigmas(p1, p2, "atp", 5, model, surface="Grass", market_anchored=False)
    assert sd_b5_hard < sd_b5_clay
    assert abs(sd_b5_clay - sd_b5_grass) < 1e-12

    _, sd_ma_hard = ddm.predict_deriv_sigmas(p1, p2, "atp", 5, model, surface="Hard", market_anchored=True)
    _, sd_ma_clay = ddm.predict_deriv_sigmas(p1, p2, "atp", 5, model, surface="Clay", market_anchored=True)
    assert sd_ma_hard < sd_b5_hard
    assert sd_ma_hard < sd_ma_clay

    # 3. Market-Anchored ATP Bo3 < B5-Anchored ATP Bo3; WTA Bo3 unchanged
    _, sd_b5_bo3 = ddm.predict_deriv_sigmas(p1, p2, "atp", 3, model, surface="Hard", market_anchored=False)
    _, sd_ma_bo3 = ddm.predict_deriv_sigmas(p1, p2, "atp", 3, model, surface="Hard", market_anchored=True)
    assert sd_ma_bo3 < sd_b5_bo3

    # 4. Exact bit-for-bit player-swap symmetry across all surface/anchor combinations
    for surf in ("Hard", "Clay", "Grass"):
        for ma in (False, True):
            for bo in (3, 5):
                s_ab = ddm.predict_deriv_sigmas(p1, p2, "atp", bo, model, surface=surf, market_anchored=ma, p1_entry="WC", p2_entry="")
                s_ba = ddm.predict_deriv_sigmas(p2, p1, "atp", bo, model, surface=surf, market_anchored=ma, p1_entry="", p2_entry="WC")
                assert s_ab == s_ba

    # 5. Live production JSON carries validated surface_groups and market_anchored_groups
    live_mj = json.loads(ddm.DERIV_DISP_MODEL_PATH.read_text(encoding="utf-8"))
    ddm.validate_deriv_dispersion_model_json(live_mj)
    assert "atp_bo5_hard" in live_mj["market_anchored_groups"]
    assert abs(live_mj["market_anchored_groups"]["atp_bo5_hard"]["sigma_diff"] - 0.1219) < 1e-4
    assert abs(live_mj["market_anchored_groups"]["atp_bo5_nonhard"]["sigma_diff"] - 0.1479) < 1e-4
    assert abs(live_mj["market_anchored_groups"]["atp_bo3"]["sigma_diff"] - 0.1660) < 1e-4
