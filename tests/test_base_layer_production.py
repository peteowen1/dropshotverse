"""Comprehensive unit tests for the production 64-feature causal base-layer module (dropshotverse#91)."""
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
AR_DIR = REPO_ROOT / "scripts" / "autoresearch"
for p in (SCRIPTS_DIR, AR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import base_layer_model as blm  # noqa: E402
import export_v7_live_ratings as ev7  # noqa: E402


def _synthetic_model_json(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_ext = len(blm.EXT_FEATURE_NAMES)
    n_aux = len(blm.AUX_LEAN)
    return {
        "model_version": "v7.2_base_layer_b5_all64",
        "lam_ext": 2000.0,
        "aux_lean_cols": list(blm.AUX_LEAN),
        "feature_names": list(blm.EXT_FEATURE_NAMES),
        "sd_base": [0.45, 1.15, 68.0, 67.0, 3.2, 0.40],
        "sd_ext": [float(v) for v in rng.uniform(0.1, 2.0, size=n_ext)],
        "joint_head": {
            "w_base": [0.796, 0.141] + [float(v) for v in rng.normal(0.0, 0.04, size=n_aux)],
            "w_ext": [float(v) for v in rng.normal(0.0, 0.03, size=n_ext)],
        },
        "scaled_offset_head": {
            "alpha_base": 0.908,
            "w_ext": [float(v) for v in rng.normal(0.0, 0.03, size=n_ext)],
        },
        "pure_offset_head": {
            "w_ext": [float(v) for v in rng.normal(0.0, 0.025, size=n_ext)],
        },
        "tour_surface_baselines": blm.DEFAULT_TOUR_SURFACE_BASELINES,
    }


def _sample_bl_player(
    tour: str = "atp",
    kal_s: float = 0.06,
    kal_r: float = 0.04,
    kal_g: float = 0.10,
    ht: float = 191.0,
    age: float = 24.5,
    ret_10d: float = 0.0,
    days_ret: float = 999.0,
) -> dict:
    d = blm.default_player_base_layer_state(tour)
    d.update({
        "tour": tour,
        "player_age": age,
        "ratings_as_of": "2026-12-10",
        "bl_has_state": 1.0,
        "bl_days_since_last_comp": 12.0,
        "bl_first_back_ret": 1.0 if ret_10d > 0.0 else 0.0,
        "bl_days_since_self_ret": days_ret,
        "bl_ret_decay_10d": ret_10d,
        "bl_ret_decay_21d": ret_10d ** 0.5 if ret_10d > 0 else 0.0,
        "bl_ret_decay_60d": ret_10d ** 0.2 if ret_10d > 0 else 0.0,
        "bl_mins_3d": 115.0,
        "bl_mins_7d": 240.0,
        "bl_sets_3d": 3.0,
        "bl_sets_7d": 7.0,
        "bl_games_3d": 28.0,
        "bl_games_7d": 64.0,
        "bl_prior_5set_tb": 1.0,
        "bl_prior_heavy_min": 0.4,
        "bl_prev_wk_deep": 1.0,
        "bl_ewm_s1_in": 0.025,
        "bl_ewm_s1_won": 0.045,
        "bl_ewm_s2_won": 0.030,
        "bl_ewm_ace_rate": 0.035,
        "bl_ewm_df_rate": -0.008,
        "bl_ewm_rpw": 0.028,
        "bl_ewm_r1_won": 0.022,
        "bl_ewm_r2_won": 0.034,
        "bl_bp_saved_num": 18.0,
        "bl_bp_saved_den": 25.0,
        "bl_bp_conv_num": 14.0,
        "bl_bp_conv_den": 30.0,
        "bl_kal_s": kal_s,
        "bl_kal_r": kal_r,
        "bl_kal_s_hard": 0.015,
        "bl_kal_s_clay": -0.010,
        "bl_kal_s_grass": 0.020,
        "bl_kal_r_hard": 0.010,
        "bl_kal_r_clay": 0.012,
        "bl_kal_r_grass": -0.005,
        "bl_kal_s1": kal_s * 0.9,
        "bl_kal_r1": kal_r * 0.8,
        "bl_kal_s2": kal_s * 0.7,
        "bl_kal_r2": kal_r * 1.1,
        "bl_kal_g": kal_g,
        "bl_rank_mom_90d": 0.18,
        "bl_rank_mom_180d": 0.35,
        "bl_career_best_lpts": 9.3,
        "bl_off_career_peak": -0.05,
        "bl_height_cm": ht,
        "bl_indoor_perf": 0.025,
        "bl_alt_perf": -0.012,
    })
    return d


def test_predict_base_layer_exact_antisymmetry_across_modes_surfaces_and_contexts() -> None:
    model = _synthetic_model_json(seed=91)
    p1 = _sample_bl_player("atp", kal_s=0.07, kal_r=0.05, kal_g=0.11, ht=191.0, age=24.5)
    p2 = _sample_bl_player("atp", kal_s=-0.02, kal_r=0.01, kal_g=0.02, ht=180.0, age=31.0, ret_10d=0.6, days_ret=5.0)

    for tour in ("atp", "wta"):
        p1_t = dict(p1, tour=tour)
        p2_t = dict(p2, tour=tour)
        for surf in ("Hard", "Clay", "Grass"):
            for bo in (3, 5):
                for ind, alt, cpi in ((False, 0.0, 0.0), (True, 655.0, 0.42), (False, 2640.0, -0.35)):
                    for mode, blgt in (("joint_ext", None), ("pure", None), ("scaled", 0.85)):
                        o_ab = blm.predict_base_layer_logit_offset(
                            p1_t, p2_t, surface=surf, is_indoor=ind, altitude_m=alt, tourney_cpi=cpi,
                            model_json=model, tour=tour, best_of=bo, match_date="2026-12-12",
                            p1_entry="Q", p2_entry="WC", base_logit=blgt, mode=mode,
                        )
                        o_ba = blm.predict_base_layer_logit_offset(
                            p2_t, p1_t, surface=surf, is_indoor=ind, altitude_m=alt, tourney_cpi=cpi,
                            model_json=model, tour=tour, best_of=bo, match_date="2026-12-12",
                            p1_entry="WC", p2_entry="Q",
                            base_logit=(-blgt if blgt is not None else None), mode=mode,
                        )
                        assert math.isfinite(o_ab) and math.isfinite(o_ba)
                        assert abs(o_ab + o_ba) < 1e-12, f"Antisymmetry fail ({tour}/{surf}/{mode}): {o_ab} vs {o_ba}"
                        assert abs(o_ab) > 1e-6


def test_unseen_or_missing_player_graceful_fallback_zero() -> None:
    model = _synthetic_model_json(seed=7)
    seen = _sample_bl_player("atp")
    unseen = blm.default_player_base_layer_state("atp")
    legacy_only = {"player_name": "Legacy", "ridge_bt_overall": 0.4, "elo_overall": 1900.0}

    assert blm.predict_base_layer_logit_offset(None, seen, "Hard", False, 0.0, 0.0, model) == 0.0
    assert blm.predict_base_layer_logit_offset(seen, None, "Hard", False, 0.0, 0.0, model) == 0.0
    assert blm.predict_base_layer_logit_offset(seen, unseen, "Hard", False, 0.0, 0.0, model) == 0.0
    assert blm.predict_base_layer_logit_offset(unseen, seen, "Hard", False, 0.0, 0.0, model) == 0.0
    assert blm.predict_base_layer_logit_offset(seen, legacy_only, "Hard", False, 0.0, 0.0, model) == 0.0
    assert blm.predict_base_layer_logit_offset(seen, seen, "Hard", False, 0.0, 0.0, None) == 0.0


def test_corrupted_nan_inf_inputs_stay_finite_and_antisymmetric() -> None:
    model = _synthetic_model_json(seed=11)
    p1 = _sample_bl_player("wta")
    p2 = _sample_bl_player("wta", kal_s=-0.03, kal_r=-0.01, kal_g=-0.04)
    p1["bl_ewm_ace_rate"] = float("nan")
    p1["bl_height_cm"] = float("inf")
    p2["bl_rank_mom_180d"] = None
    p2["bl_kal_s_hard"] = float("-inf")

    o_ab = blm.predict_base_layer_logit_offset(p1, p2, "Hard", True, float("nan"), float("inf"), model, tour="wta")
    o_ba = blm.predict_base_layer_logit_offset(p2, p1, "Hard", True, float("nan"), float("inf"), model, tour="wta")
    assert math.isfinite(o_ab) and math.isfinite(o_ba)
    assert abs(o_ab + o_ba) < 1e-12


def test_locked_2025_2026_oos_parity_bit_for_bit_with_candidate() -> None:
    wf_p = blm.SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet"
    bl_p = blm.SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet"
    if not (wf_p.exists() and bl_p.exists()):
        pytest.skip("Local autoresearch scratch parquets absent (CI runner)")

    import candidate as cand  # noqa: E402

    model_json = blm.fit_and_verify_base_layer_model(wf_path=wf_p, feat_path=bl_p, lam_ext=2000.0, verify_oos=True)
    ver = model_json["locked_oos_2025_2026_verification"]
    assert ver["n_oos"] == 6495
    assert abs(ver["baseline_ll"] - 0.590036) < 2e-6
    assert abs(ver["joint_oos_ll"] - 0.588879) < 2e-6
    assert ver["delta_ll"] < -0.0011
    assert ver["scaled_offset_oos_ll"] < 0.58891
    assert ver["pure_offset_oos_ll"] < 0.58930

    # Verify exact feature & weight vector alignment with candidate.py
    assert len(model_json["feature_names"]) == 64
    assert model_json["feature_names"][:62] == cand.ALL_RAW_DIFF_COLS
    assert len(model_json["sd_ext"]) == 64
    assert len(model_json["joint_head"]["w_base"]) == 8
    assert len(model_json["joint_head"]["w_ext"]) == 64
    assert len(model_json["scaled_offset_head"]["w_ext"]) == 64
    assert len(model_json["pure_offset_head"]["w_ext"]) == 64


def test_synthetic_end_to_end_v7_ratings_and_pricer_integration(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ev7, "DD", tmp_path / "empty_dd")
    monkeypatch.setattr(ev7, "SCRATCH_DIR", tmp_path / "empty_scratch")

    raw = pd.DataFrame({
        "tour": ["atp", "atp", "atp", "atp", "wta", "wta"],
        "tourney_date": [20261101, 20261105, 20261109, 20261110, 20261102, 20261108],
        "date": pd.to_datetime(["2026-11-01", "2026-11-05", "2026-11-09", "2026-11-10", "2026-11-02", "2026-11-08"]),
        "tourney_name": ["Paris Masters", "Paris Masters", "Madrid Masters", "Madrid Masters", "Bogota", "Bogota"],
        "surface": ["Hard", "Hard", "Clay", "Clay", "Clay", "Clay"],
        "level_file": ["tour", "tour", "tour", "tour", "tour", "tour"],
        "tourney_level": ["M", "M", "M", "M", "I", "I"],
        "best_of": [3, 3, 3, 3, 3, 3],
        "round": ["R32", "R16", "QF", "SF", "R32", "QF"],
        "score": ["6-4 6-3", "7-6(4) 3-6 7-6(5)", "6-2 3-1 RET", "6-4 6-2", "6-1 6-2", "6-4 4-6 6-3"],
        "minutes": [88.0, 165.0, 52.0, 95.0, 68.0, 142.0],
        "winner_id": [101, 101, 102, 101, 201, 202],
        "loser_id": [102, 103, 103, 102, 202, 203],
        "winner_uid": ["atp:101", "atp:101", "atp:102", "atp:101", "wta:201", "wta:202"],
        "loser_uid": ["atp:102", "atp:103", "atp:103", "atp:102", "wta:202", "wta:203"],
        "winner_name": ["Alpha", "Alpha", "Beta", "Alpha", "WAlpha", "WBeta"],
        "loser_name": ["Beta", "Gamma", "Gamma", "Beta", "WBeta", "WGamma"],
        "winner_ht": [191.0, 191.0, 183.0, 191.0, 178.0, 170.0],
        "loser_ht": [183.0, 186.0, 186.0, 183.0, 170.0, 174.0],
        "w_svpt": [60, 95, 42, 66, 52, 84],
        "w_ace": [8, 12, 3, 9, 4, 5],
        "w_df": [2, 3, 2, 1, 3, 4],
        "w_1stIn": [39, 60, 27, 43, 34, 53],
        "w_1stWon": [31, 46, 20, 35, 25, 36],
        "w_2ndWon": [12, 19, 8, 13, 9, 14],
        "w_bpSaved": [3, 5, 1, 2, 2, 4],
        "w_bpFaced": [4, 7, 2, 3, 3, 6],
        "l_svpt": [64, 98, 45, 62, 58, 86],
        "l_ace": [4, 7, 2, 3, 1, 3],
        "l_df": [3, 4, 3, 2, 4, 5],
        "l_1stIn": [38, 61, 26, 37, 35, 51],
        "l_1stWon": [25, 42, 15, 24, 19, 31],
        "l_2ndWon": [11, 16, 7, 10, 8, 13],
        "l_bpSaved": [2, 4, 1, 2, 1, 3],
        "l_bpFaced": [5, 7, 4, 5, 5, 7],
    })
    completed = raw[~raw["score"].str.contains("RET")].reset_index(drop=True)
    tbl = ev7.build_v7_ratings_table(completed, raw_matches=raw)

    # All 48 bl_* cols exist with 0 NaNs/Infs and model_version keeps v7.2_r1_lean
    assert (tbl["model_version"] == "v7.2_r1_lean").all()
    for col in blm.BL_PLAYER_STATE_COLS:
        assert col in tbl.columns, f"Missing {col}"
        assert np.all(np.isfinite(tbl[col].to_numpy(dtype=float))), f"Non-finite in {col}"

    idx = tbl.set_index("player_id")
    # Gamma retired on 2026-11-09 vs as_of 2026-11-10 -> non-zero retirement decay!
    assert idx.loc["atp:103", "bl_first_back_ret"] == 1.0
    assert idx.loc["atp:103", "bl_ret_decay_10d"] > 0.8
    assert idx.loc["atp:101", "bl_height_cm"] == 191.0
    assert idx.loc["atp:101", "bl_kal_g"] > idx.loc["atp:102", "bl_kal_g"]

    # End-to-end price_v7_matchup with synthetic base-layer model JSON
    model = _synthetic_model_json(seed=99)
    r1 = idx.loc["atp:101"].to_dict()
    r2 = idx.loc["atp:102"].to_dict()
    pr_ab = ev7.price_v7_matchup(
        r1, r2, tour="atp", surface="Clay", best_of=3, tourney_name="Madrid Masters",
        tourney_cpi=0.25, match_date="2026-11-12", base_layer_model=model,
    )
    pr_ba = ev7.price_v7_matchup(
        r2, r1, tour="atp", surface="Clay", best_of=3, tourney_name="Madrid Masters",
        tourney_cpi=0.25, match_date="2026-11-12", base_layer_model=model,
    )
    assert pr_ab["base_layer_applied"] is True
    assert pr_ba["base_layer_applied"] is True
    assert abs(pr_ab["p_win_1"] + pr_ba["p_win_1"] - 1.0) < 1e-12
    assert abs(pr_ab["base_layer_logit_offset"] + pr_ba["base_layer_logit_offset"]) < 1e-12


def test_exported_r2_artifacts_contract_and_top_players() -> None:
    if not (ev7.OUT_PATH.exists() and blm.BASE_LAYER_MODEL_PATH.exists()):
        pytest.skip("Exported blog artifacts not built locally yet")

    v7 = pd.read_parquet(ev7.OUT_PATH)
    # 1. Backward compatibility: version token + all bl_* columns with zero NaNs
    assert "v7.2_r1_lean" in set(v7["model_version"].dropna().unique())
    missing_bl = [c for c in blm.BL_PLAYER_STATE_COLS if c not in v7.columns]
    if missing_bl:
        pytest.skip(f"v7_ratings.parquet not yet re-exported with bl_* columns ({len(missing_bl)} missing)")

    for col in blm.BL_PLAYER_STATE_COLS:
        vals = v7[col].to_numpy(dtype=float)
        assert np.all(np.isfinite(vals)), f"Non-finite values in exported v7_ratings.parquet:{col}"

    # 2. Top ATP & WTA stars carry realistic non-zero base-layer states
    names_low = v7["player_name"].astype(str).str.lower()
    for star, exp_tour in (
        ("jannik sinner", "atp"),
        ("carlos alcaraz", "atp"),
        ("aryna sabalenka", "wta"),
        ("iga swiatek", "wta"),
    ):
        hit = v7[(v7["tour"] == exp_tour) & (names_low == star)]
        assert len(hit) >= 1, f"Missing star player {star} ({exp_tour})"
        row = hit.iloc[0]
        assert row["bl_has_state"] == 1.0
        assert row["bl_kal_g"] > 0.05, f"{star} bl_kal_g unexpectedly low: {row['bl_kal_g']}"
        assert row["bl_career_best_lpts"] > 7.5, f"{star} bl_career_best_lpts unexpectedly low"
        assert 165.0 <= row["bl_height_cm"] <= 210.0

    # 3. Validate v7_base_layer_model.json schema & finite weights
    mj = json.loads(blm.BASE_LAYER_MODEL_PATH.read_text(encoding="utf-8"))
    assert len(mj["feature_names"]) == 64
    assert len(mj["sd_ext"]) == 64
    assert np.all(np.isfinite(mj["sd_ext"]))
    assert np.all(np.isfinite(mj["joint_head"]["w_base"]))
    assert np.all(np.isfinite(mj["joint_head"]["w_ext"]))
    assert np.all(np.isfinite(mj["scaled_offset_head"]["w_ext"]))
    assert np.all(np.isfinite(mj["pure_offset_head"]["w_ext"]))

    # 4. Validate v7_tourney_cpi.parquet if present
    if ev7.CPI_OUT_PATH.exists():
        cpi = pd.read_parquet(ev7.CPI_OUT_PATH)
        for req_c in ("tour", "tourney_name", "surface", "n_matches", "cpi_spw_eb", "cpi_spw_delta", "bl_tourney_cpi", "altitude_m", "is_indoor"):
            assert req_c in cpi.columns
        assert np.all(np.isfinite(cpi["bl_tourney_cpi"].to_numpy(dtype=float)))
        assert np.all(np.isfinite(cpi["altitude_m"].to_numpy(dtype=float)))


def test_ensure_base_layer_model_json_refreshes_baselines_and_validates(tmp_path) -> None:
    src_model = _synthetic_model_json(seed=123)
    target = tmp_path / "v7_base_layer_model.json"
    target.write_text(json.dumps(src_model), encoding="utf-8")

    custom_bases = json.loads(json.dumps(blm.DEFAULT_TOUR_SURFACE_BASELINES))
    custom_bases["atp"]["hard"]["spw"] = 0.6475
    out = ev7.ensure_base_layer_model_json(out_path=target, sf_bases=custom_bases, allow_remote=False)

    assert len(out["feature_names"]) == 64
    assert out["tour_surface_baselines"]["atp"]["hard"]["spw"] == pytest.approx(0.6475)
    assert "updated_at" in out
    reloaded = json.loads(target.read_text(encoding="utf-8"))
    assert reloaded["tour_surface_baselines"]["atp"]["hard"]["spw"] == pytest.approx(0.6475)


def test_ratings_refresh_workflow_validates_and_uploads_all_v7_artifacts() -> None:
    wf_txt = (REPO_ROOT / ".github" / "workflows" / "ratings-refresh.yml").read_text(encoding="utf-8")
    for obj_key in (
        "inthegame-data/tennis/v7_ratings.parquet",
        "inthegame-data/tennis/v7_tourney_cpi.parquet",
        "inthegame-data/tennis/v7_base_layer_model.json",
    ):
        assert obj_key in wf_txt, f"ratings-refresh.yml missing R2 upload for {obj_key}"
    assert "BL_PLAYER_STATE_COLS" in wf_txt
    assert "v7_tourney_cpi.parquet" in wf_txt
    assert "v7_base_layer_model.json" in wf_txt
