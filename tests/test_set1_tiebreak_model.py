"""Unit tests for Tennis First-Set Winner & Tiebreak Props model and autoresearch harness."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "dropshotdata" / "scripts"
AR_DIR = REPO_ROOT / "scripts" / "autoresearch"
for p in (SCRIPTS_DIR, AR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_set1_tb_causal_features as bs1tb  # noqa: E402
import eval_set1_and_tiebreak as ev  # noqa: E402
import set1_tiebreak_model as s1m  # noqa: E402


def _synthetic_model_json() -> dict:
    return {
        "model_version": "tennis_set1_tb_v1",
        "set1_model": {
            "feature_names": list(s1m.SET1_FEATURE_NAMES),
            "l2": 5000.0,
            "rms": [1.0] * len(s1m.SET1_FEATURE_NAMES),
            "w": [-0.01, -0.008, 0.015, 0.004, 0.002, 0.001, -0.005, -0.008, -0.007, -0.008],
        },
        "tb_match_model": {
            "feature_names": list(s1m.TB_FEATURE_NAMES),
            "l2": 15.0,
            "intercept": -0.03,
            "mu": [0.0] * len(s1m.TB_FEATURE_NAMES),
            "sd": [1.0] * len(s1m.TB_FEATURE_NAMES),
            "w": [0.02, 0.01, 0.015, -0.01, -0.02, 0.005, -0.01, -0.03, 0.01, 0.02, 0.02, -0.01, 0.01, 0.01, -0.01],
        },
        "tb_set1_model": {
            "feature_names": list(s1m.TB_FEATURE_NAMES),
            "l2": 50.0,
            "intercept": 0.01,
            "mu": [0.0] * len(s1m.TB_FEATURE_NAMES),
            "sd": [1.0] * len(s1m.TB_FEATURE_NAMES),
            "w": [0.015, 0.01, 0.01, -0.005, -0.015, 0.004, -0.005, -0.01, 0.005, 0.015, 0.015, -0.005, 0.005, 0.005, -0.005],
        },
    }


def test_swap_symmetry_and_coherence_across_formats() -> None:
    model_json = _synthetic_model_json()
    p_m = np.array([0.72, 0.31, 0.84, 0.50, 0.63, 0.22])
    base_spw = np.array([0.642, 0.618, 0.669, 0.568, 0.541, 0.642])
    sig_sum = np.array([0.22, 0.11, 0.11, 0.18, 0.18, 0.22])
    sig_diff = np.array([0.18, 0.15, 0.15, 0.17, 0.17, 0.18])
    tours = np.array(["atp", "atp", "atp", "wta", "wta", "atp"])
    surfs = np.array(["Hard", "Clay", "Grass", "Hard", "Clay", "Hard"])
    bos = np.array([3, 5, 5, 3, 3, 3])
    ind = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    spw_ab = np.array([0.70, 0.58, 0.72, 0.59, 0.56, 0.61])
    spw_ba = np.array([0.61, 0.65, 0.62, 0.55, 0.52, 0.68])

    out_ab = s1m.predict_set1_and_tiebreak(
        p_m, base_spw, sig_sum, sig_diff,
        tour=tours, surface=surfs, best_of=bos, is_indoor=ind,
        spw_a_vs_b=spw_ab, spw_b_vs_a=spw_ba, model_json=model_json,
    )
    out_ba = s1m.predict_set1_and_tiebreak(
        1.0 - p_m, base_spw, sig_sum, sig_diff,
        tour=tours, surface=surfs, best_of=bos, is_indoor=ind,
        spw_a_vs_b=spw_ba, spw_b_vs_a=spw_ab, model_json=model_json,
    )

    assert np.max(np.abs(out_ab["p_set1"].to_numpy() + out_ba["p_set1"].to_numpy() - 1.0)) < 1e-9
    assert np.max(np.abs(out_ab["p_tb_match"].to_numpy() - out_ba["p_tb_match"].to_numpy())) < 1e-9
    assert np.max(np.abs(out_ab["p_tb_set1"].to_numpy() - out_ba["p_tb_set1"].to_numpy())) < 1e-9
    assert np.all(out_ab["p_tb_match"].to_numpy() + 1e-9 >= out_ab["p_tb_set1"].to_numpy())
    for col in ("p_set1", "p_tb_match", "p_tb_set1"):
        v = out_ab[col].to_numpy()
        assert np.all(np.isfinite(v)) and np.all((v > 0.0) & (v < 1.0))


def test_monotonicity_and_graceful_fallback() -> None:
    # Graceful fallback when model_json is None or malformed
    out_none = s1m.predict_set1_and_tiebreak(
        np.array([0.50, 0.80]), np.array([0.64, 0.64]), np.array([0.22, 0.22]), np.array([0.18, 0.18]),
        model_json=None,
    )
    out_bad = s1m.predict_set1_and_tiebreak(
        np.array([0.50, 0.80]), np.array([0.64, 0.64]), np.array([0.22, 0.22]), np.array([0.18, 0.18]),
        model_json={"model_version": "broken"},
    )
    assert np.allclose(out_none["p_set1"], out_bad["p_set1"])
    assert np.allclose(out_none["p_tb_match"], out_bad["p_tb_match"])
    assert out_none["p_set1"].iloc[1] > out_none["p_set1"].iloc[0]
    assert abs(out_none["p_set1"].iloc[0] - 0.5) < 1e-9

    # Higher base_spw & Bo5 -> higher TB probability
    out_surf = s1m.predict_set1_and_tiebreak(
        np.array([0.55, 0.55, 0.55]),
        np.array([0.56, 0.68, 0.68]),
        np.array([0.20, 0.20, 0.20]),
        np.array([0.17, 0.17, 0.17]),
        best_of=np.array([3, 3, 5]),
        model_json=None,
    )
    assert out_surf["p_tb_set1"].iloc[1] > out_surf["p_tb_set1"].iloc[0]
    assert out_surf["p_tb_match"].iloc[2] > out_surf["p_tb_match"].iloc[1]


def test_score_parsers_completed_vs_incomplete() -> None:
    ws, ls, wg, lg, ntb, w_s1, s1_tb, ok = ev._parse_score_set1_tb("4-6 7-6(5) 6-3", 3)
    assert ok and ws == 2 and ls == 1 and ntb == 1 and w_s1 == 0 and s1_tb == 0 and (wg + lg) == 32

    ws2, ls2, _, _, ntb2, w_s1_2, s1_tb_2, ok2 = ev._parse_score_set1_tb("7-6(4) 7-6(8)", 3)
    assert ok2 and ws2 == 2 and ls2 == 0 and ntb2 == 2 and w_s1_2 == 1 and s1_tb_2 == 1

    # Retirements, walkovers, and super-tiebreaks must be rejected
    assert not ev._parse_score_set1_tb("6-4 3-2 RET", 3)[7]
    assert not ev._parse_score_set1_tb("W/O", 3)[7]
    assert not ev._parse_score_set1_tb("6-4 4-6 [10-7]", 3)[7]

    sb = bs1tb._parse_set_breakdown("6-7(4) 6-4 6-3", 3)
    assert sb["valid"] and (not sb["w_won_s1"]) and sb["s1_tb"] and sb["n_tb"] == 1 and sb["l_tb_won"] == 1 and sb["is_decider"]


def test_validate_json_and_production_artifact() -> None:
    s1m.validate_set1_tb_model_json(_synthetic_model_json())
    with pytest.raises(ValueError):
        s1m.validate_set1_tb_model_json({"model_version": "wrong"})

    if s1m.SET1_TB_MODEL_PATH.exists():
        prod = json.loads(s1m.SET1_TB_MODEL_PATH.read_text(encoding="utf-8"))
        s1m.validate_set1_tb_model_json(prod)
        ver = prod["locked_oos_2025_2026_verification"]
        assert ver["n_oos"] == 6495
        assert ver["set1_delta_ll"] < 0.0 and ver["set1_p_value"] < 0.05
        assert ver["tb_joint_delta_ll"] < 0.0 and ver["tb_joint_p_value"] < 0.05
