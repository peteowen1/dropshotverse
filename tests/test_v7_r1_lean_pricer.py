"""Unit tests for Dropshotverse v7.2 R1_L2_Offset_Lean live matchup pricer."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_v7_live_ratings as ev7


def _sample_player(elo: float, bt: float, age: float, rp: float) -> dict:
    return {
        "player_name": f"P_{int(elo)}",
        "tour": "atp",
        "player_age": age,
        "ridge_bt_overall": bt,
        "ridge_bt_hard": 0.05,
        "ridge_bt_clay": -0.02,
        "ridge_bt_grass": 0.01,
        "ridge_bt_fast_delta": 0.02,
        "ridge_bt_var": 0.03,
        "ridge_bt_surf_var_hard": 0.02,
        "elo_overall": elo,
        "elo_hard": elo + 10.0,
        "elo_clay": elo - 10.0,
        "elo_grass": elo,
        "set_elo": elo - 50.0,
        "game_elo": 1750.0 + (elo - 2000.0) * 0.2,
        "n_prior": 300,
        "last_match_date": "2026-11-10",
        "recent_load_tau21": 2.0,
        "rank_points": rp,
        "min_3d_asof": 90.0,
        "min_14d_asof": 320.0,
        "surf30_hard": 4,
        "rsr_beta_hard": 0.58,
        "rsr_a": 0.15 * bt,
        "rsr_av": 0.02,
        "rsr_b": -0.15 * bt,
        "rsr_bv": 0.02,
        "rsr_as_hard": 0.01,
        "rsr_asv_hard": 0.01,
        "rsr_bs_hard": -0.01,
        "rsr_bsv_hard": 0.01,
        "ratings_as_of": "2026-11-22",
    }


def test_price_v7_matchup_exact_antisymmetry_and_bo5_slam() -> None:
    p1 = _sample_player(2550.0, 0.75, 24.0, 11000.0)
    p2 = _sample_player(2350.0, 0.35, 27.0, 5000.0)

    r_ab = ev7.price_v7_matchup(p1, p2, tour="atp", surface="Hard", best_of=5, tourney_level="G", match_date="2027-01-20")
    r_ba = ev7.price_v7_matchup(p2, p1, tour="atp", surface="Hard", best_of=5, tourney_level="G", match_date="2027-01-20")

    assert r_ab["p_win_1"] > 0.55
    assert abs(r_ab["p_win_1"] + r_ba["p_win_1"] - 1.0) < 1e-12
    set_sum = sum(r_ab[k] for k in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"))
    assert abs(set_sum - 1.0) < 1e-6


def test_price_v7_matchup_fallback_without_rich_elo_columns() -> None:
    p1 = {"ridge_bt_overall": 0.5, "ridge_bt_hard": 0.1, "ridge_bt_fast_delta": 0.05, "ridge_bt_var": 0.03}
    p2 = {"ridge_bt_overall": 0.1, "ridge_bt_hard": 0.0, "ridge_bt_fast_delta": -0.02, "ridge_bt_var": 0.04}
    r_ab = ev7.price_v7_matchup(p1, p2, tour="wta", surface="Hard", best_of=3)
    r_ba = ev7.price_v7_matchup(p2, p1, tour="wta", surface="Hard", best_of=3)
    assert r_ab["engine"] == "ridge_bt_v71"
    assert abs(r_ab["p_win_1"] + r_ba["p_win_1"] - 1.0) < 1e-12
    assert abs(r_ab["p_2_0"] + r_ab["p_2_1"] + r_ab["p_1_2"] + r_ab["p_0_2"] - 1.0) < 1e-6


def test_market_overlay_antisymmetry() -> None:
    p_a = ev7.adjust_tennis_market_overlay(0.60, age_diff=5.0, qual_diff=1.0, ll_diff=0.0)
    p_b = ev7.adjust_tennis_market_overlay(0.40, age_diff=-5.0, qual_diff=-1.0, ll_diff=0.0)
    assert abs(p_a + p_b - 1.0) < 1e-12
