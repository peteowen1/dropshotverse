"""Regression tests for Issue #1: hierarchical_model.py tail-calibration fix."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import hierarchical_model as hm  # noqa: E402


def test_p_match_posterior_matches_exact_plugin_at_zero_variance():
    """With zero epistemic and form variance, 2D-GH equals exact p_match()."""
    for d1, d2, bo in [(0.6, 0.2, 3), (0.9, 0.3, 5), (0.4, 0.4, 3), (0.1, 0.7, 5)]:
        exact = hm.p_match(hm.sigmoid(d1), hm.sigmoid(d2), bo)
        gh_p = hm.p_match_posterior(d1, 0.0, d2, 0.0, bo, sigma_form=0.0, rho_form=0.0)
        assert abs(gh_p - exact) < 1e-6


def test_p_match_posterior_antisymmetry():
    """Swapping players (d1, v1) <-> (d2, v2) must sum to 1.0."""
    p_a = hm.p_match_posterior(0.85, 0.08, 0.30, 0.14, 3)
    p_b = hm.p_match_posterior(0.30, 0.14, 0.85, 0.08, 3)
    assert abs((p_a + p_b) - 1.0) < 1e-9

    p_a5 = hm.p_match_posterior(1.10, 0.05, 0.20, 0.22, 5)
    p_b5 = hm.p_match_posterior(0.20, 0.22, 1.10, 0.05, 5)
    assert abs((p_a5 + p_b5) - 1.0) < 1e-9


def test_p_match_posterior_widens_tails_for_uncertain_state():
    """Higher posterior variance (thin history / layoff) softens extreme odds."""
    p_tight = hm.p_match_posterior(0.95, 0.02, 0.25, 0.02, 3, sigma_form=0.0, rho_form=0.0)
    p_wide = hm.p_match_posterior(0.95, 0.35, 0.25, 0.35, 3, sigma_form=0.0, rho_form=0.0)
    p_plugin = hm.p_match(hm.sigmoid(0.95), hm.sigmoid(0.25), 3)
    assert p_plugin > p_tight > p_wide > 0.5


def test_p_match_posterior_has_no_flat_floor_for_lopsided_bo5():
    """Peak Djokovic vs rank 200 (large gap, tight state, Bo5) must still exceed 99%."""
    p_lopsided = hm.p_match_posterior(1.55, 0.02, -0.05, 0.03, 5)
    assert p_lopsided > 0.99


def test_run_emits_calibrated_posterior_predictive_columns(monkeypatch):
    """run() writes p_winner_hier = p_winner_hier_pp while keeping plugin and epistemic."""
    monkeypatch.setattr(hm, "EVAL_YEARS", (2025,))
    monkeypatch.setattr(hm, "HIER_POSTERIOR_GH", True)

    rows = []
    dt = pd.Timestamp("2024-01-10")
    for k in range(20):
        rows.append(
            {
                "date": dt + pd.Timedelta(days=10 * k),
                "tour": "atp",
                "level_file": "tour",
                "tourney_level": "A",
                "surface": "Hard",
                "best_of": 3,
                "round": "R32",
                "winner_uid": "atp:1",
                "loser_uid": "atp:2",
                "winner_name": "Strong Player",
                "loser_name": "Weak Player",
                "score": "6-2 6-2",
                "w_svpt": 55.0,
                "w_won": 42.0,
                "l_svpt": 60.0,
                "l_won": 28.0,
                "has_points": True,
                "total_games_w": 12.0,
                "total_games_l": 4.0,
            }
        )
    # 2025 upset match: weak beats strong
    rows.append(
        {
            "date": pd.Timestamp("2025-01-20"),
            "tour": "atp",
            "level_file": "tour",
            "tourney_level": "G",
            "surface": "Hard",
            "best_of": 5,
            "round": "R128",
            "winner_uid": "atp:2",
            "loser_uid": "atp:1",
            "winner_name": "Weak Player",
            "loser_name": "Strong Player",
            "score": "7-6 6-4 6-4",
            "w_svpt": 90.0,
            "w_won": 62.0,
            "l_svpt": 95.0,
            "l_won": 58.0,
            "has_points": True,
            "total_games_w": 19.0,
            "total_games_l": 14.0,
        }
    )
    df = pd.DataFrame(rows)
    preds, _ = hm.run(df)
    assert len(preds) == 1
    for col in ("p_winner_hier", "p_winner_hier_plugin", "p_winner_hier_epistemic", "p_winner_hier_pp"):
        assert col in preds.columns
    row = preds.iloc[0]
    assert row["p_winner_hier"] == pytest.approx(row["p_winner_hier_pp"])
    # On an upset, posterior-predictive probability must be strictly less catastrophic than plug-in
    assert row["p_winner_hier"] > row["p_winner_hier_epistemic"] > row["p_winner_hier_plugin"]
