"""Unit tests for the Dropshotverse Derivatives (Set Betting & Total Games) autoresearch harness."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DERIV_DIR = REPO_ROOT / "scripts" / "autoresearch_derivatives"
if str(DERIV_DIR) not in sys.path:
    sys.path.insert(0, str(DERIV_DIR))

import eval_oos as deriv_eval  # noqa: E402
import gh_joint  # noqa: E402


def test_gh_joint_exact_symmetry_and_coherence_bo3_and_bo5() -> None:
    p_a = np.array([0.72, 0.34, 0.50, 0.65, 0.25], dtype=np.float64)
    bspw = np.array([0.642, 0.568, 0.669, 0.642, 0.618], dtype=np.float64)
    bo = np.array([3, 3, 3, 5, 5], dtype=np.int32)
    sig_sum = np.array([0.20, 0.18, 0.24, 0.17, 0.21], dtype=np.float64)
    sig_diff = np.array([0.15, 0.14, 0.16, 0.09, 0.11], dtype=np.float64)

    fwd = gh_joint.price_joint_derivatives(
        p_a, base_spw=bspw, best_of=bo, sigma_sum_override=sig_sum, sigma_diff_override=sig_diff
    )
    rev = gh_joint.price_joint_derivatives(
        1.0 - p_a, base_spw=bspw, best_of=bo, sigma_sum_override=sig_sum, sigma_diff_override=sig_diff
    )

    # Exact match-prob anchoring and Side A <-> Side B symmetry
    assert np.max(np.abs(fwd["p_match"].to_numpy() - p_a)) < 1e-5
    assert np.max(np.abs(fwd["p_match"].to_numpy() + rev["p_match"].to_numpy() - 1.0)) < 1e-10
    assert np.max(np.abs(fwd["exp_total_games"].to_numpy() - rev["exp_total_games"].to_numpy())) < 1e-10
    assert np.max(np.abs(fwd["sd_total_games"].to_numpy() - rev["sd_total_games"].to_numpy())) < 1e-10
    assert np.max(np.abs(fwd["p_over_22_5"].to_numpy() - rev["p_over_22_5"].to_numpy())) < 1e-10

    # Bo3 swap symmetry and probability simplex
    b3 = bo == 3
    assert np.max(np.abs(fwd.loc[b3, "p_2_0"].to_numpy() - rev.loc[b3, "p_0_2"].to_numpy())) < 1e-10
    assert np.max(np.abs(fwd.loc[b3, "p_2_1"].to_numpy() - rev.loc[b3, "p_1_2"].to_numpy())) < 1e-10
    b3_sum = fwd.loc[b3, ["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].sum(axis=1).to_numpy()
    assert np.max(np.abs(b3_sum - 1.0)) < 1e-10

    # Bo5 swap symmetry and probability simplex
    b5 = bo == 5
    assert np.max(np.abs(fwd.loc[b5, "p_3_0"].to_numpy() - rev.loc[b5, "p_0_3"].to_numpy())) < 1e-10
    assert np.max(np.abs(fwd.loc[b5, "p_3_1"].to_numpy() - rev.loc[b5, "p_1_3"].to_numpy())) < 1e-10
    assert np.max(np.abs(fwd.loc[b5, "p_3_2"].to_numpy() - rev.loc[b5, "p_2_3"].to_numpy())) < 1e-10
    b5_sum = fwd.loc[b5, ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]].sum(axis=1).to_numpy()
    assert np.max(np.abs(b5_sum - 1.0)) < 1e-10


def test_parse_completed_score_excludes_retirements_walkovers_and_incomplete() -> None:
    assert deriv_eval._parse_completed_score("6-4 6-3", 3) == (2, 0, 12, 7, 0, True)
    assert deriv_eval._parse_completed_score("7-6(4) 3-6 7-6(5)", 3) == (2, 1, 17, 18, 2, True)
    assert deriv_eval._parse_completed_score("6-3 4-6 6-4 7-5", 5) == (3, 1, 23, 18, 0, True)
    assert deriv_eval._parse_completed_score("6-2 3-1 RET", 3)[-1] is False
    assert deriv_eval._parse_completed_score("W/O", 3)[-1] is False
    assert deriv_eval._parse_completed_score("6-4 1-6 [11-9]", 3)[-1] is False
    assert deriv_eval._parse_completed_score("6-1 1-0", 3)[-1] is False
    assert deriv_eval._parse_completed_score(None, 3)[-1] is False


def test_gaussian_crps_strictly_proper_minimum_at_true_mean() -> None:
    y = np.array([22.0, 26.0, 19.0, 34.0], dtype=np.float64)
    sd = np.full_like(y, 5.5)
    c_exact = deriv_eval.gaussian_crps(y, y, sd).mean()
    c_shift = deriv_eval.gaussian_crps(y, y + 2.0, sd).mean()
    assert c_exact < c_shift
    assert c_exact > 0.0
