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
        "rsr_b": 0.15 * bt,
        "rsr_bv": 0.02,
        "rsr_as_hard": 0.01,
        "rsr_asv_hard": 0.01,
        "rsr_bs_hard": 0.01,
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


def test_atp_servebot_matchup_base_spw_tiebreak_skew_and_symmetry() -> None:
    # Ridge SR convention: rsr_a > 0 = strong server, rsr_b > 0 = strong returner (subtracted from opp serve logit).
    # Equal-skill ATP matchup: two serve-bots (rsr_a > 0, weak return rsr_b < 0) vs two grinders (rsr_a < 0, strong return rsr_b > 0)
    bot1 = {"ridge_bt_overall": 0.40, "ridge_bt_hard": 0.0, "ridge_bt_var": 0.03, "rsr_a": 0.22, "rsr_b": -0.12, "rsr_as_hard": 0.04, "rsr_bs_hard": -0.02}
    bot2 = {"ridge_bt_overall": 0.40, "ridge_bt_hard": 0.0, "ridge_bt_var": 0.03, "rsr_a": 0.18, "rsr_b": -0.08, "rsr_as_hard": 0.03, "rsr_bs_hard": -0.01}
    grd1 = {"ridge_bt_overall": 0.40, "ridge_bt_hard": 0.0, "ridge_bt_var": 0.03, "rsr_a": -0.18, "rsr_b": 0.12, "rsr_as_hard": -0.03, "rsr_bs_hard": 0.02}
    grd2 = {"ridge_bt_overall": 0.40, "ridge_bt_hard": 0.0, "ridge_bt_var": 0.03, "rsr_a": -0.14, "rsr_b": 0.08, "rsr_as_hard": -0.02, "rsr_bs_hard": 0.01}

    m_bots = ev7.price_v7_matchup(bot1, bot2, tour="atp", surface="Hard", best_of=3)
    m_bots_rev = ev7.price_v7_matchup(bot2, bot1, tour="atp", surface="Hard", best_of=3)
    m_grds = ev7.price_v7_matchup(grd1, grd2, tour="atp", surface="Hard", best_of=3)

    # Exact P1 <-> P2 symmetry on base_spw and all set-betting outputs
    assert abs(m_bots["base_spw"] - m_bots_rev["base_spw"]) < 1e-12
    assert abs(m_bots["p_2_0"] - m_bots_rev["p_0_2"]) < 1e-10
    assert abs(m_bots["p_2_1"] - m_bots_rev["p_1_2"]) < 1e-10
    assert abs(m_bots["p_2_0"] + m_bots["p_2_1"] + m_bots["p_1_2"] + m_bots["p_0_2"] - 1.0) < 1e-10

    # Serve-bot tiebreak skew at identical p_win_1 == 0.50: higher base_spw, more tiebreaks, more games, more 3-setters (lower straight-sets)
    assert abs(m_bots["p_win_1"] - 0.5) < 1e-12 and abs(m_grds["p_win_1"] - 0.5) < 1e-12
    assert m_bots["base_spw"] > ev7.BASE_SPW_BY_TOUR_SURFACE[("atp", "hard")] + 0.03
    assert m_grds["base_spw"] < ev7.BASE_SPW_BY_TOUR_SURFACE[("atp", "hard")] - 0.03
    assert m_bots["p_tiebreak_match"] > m_grds["p_tiebreak_match"] + 0.15
    assert m_bots["exp_total_games"] > m_grds["exp_total_games"] + 1.5
    assert m_bots["p_straight_sets"] < m_grds["p_straight_sets"] - 0.01

    # Indoor hard raises ATP base_spw when tourney_cpi_spw is absent, and does not double-count when CPI is provided
    m_ind = ev7.price_v7_matchup(bot1, bot2, tour="atp", surface="Hard", best_of=3, is_indoor=True)
    assert m_ind["base_spw"] > m_bots["base_spw"]
    m_cpi_out = ev7.price_v7_matchup(bot1, bot2, tour="atp", surface="Hard", best_of=3, tourney_cpi_spw=0.655, is_indoor=False)
    m_cpi_in = ev7.price_v7_matchup(bot1, bot2, tour="atp", surface="Hard", best_of=3, tourney_cpi_spw=0.655, is_indoor=True)
    assert abs(m_cpi_out["base_spw"] - m_cpi_in["base_spw"]) < 1e-12

    # WTA keeps base_spw invariant to rsr_a/rsr_b (w_wta=0.0 preserves zero WTA drift)
    w_bots = ev7.compute_matchup_base_spw(bot1, bot2, tour="wta", surface="Hard")
    w_grds = ev7.compute_matchup_base_spw(grd1, grd2, tour="wta", surface="Hard")
    assert abs(w_bots - ev7.BASE_SPW_BY_TOUR_SURFACE[("wta", "hard")]) < 1e-12
    assert abs(w_grds - ev7.BASE_SPW_BY_TOUR_SURFACE[("wta", "hard")]) < 1e-12


def test_price_v7_matchup_uses_calibrated_epistemic_var_004(monkeypatch) -> None:
    captured: list[float] = []
    orig = ev7.dmg.price_set_betting_from_match_prob

    def _spy(*args, **kwargs):
        captured.append(float(kwargs["epistemic_var"]))
        return orig(*args, **kwargs)

    monkeypatch.setattr(ev7.dmg, "price_set_betting_from_match_prob", _spy)
    # High ridge_bt_var players previously inflated epistemic_var to min(0.25, var1+var2) = 0.25
    p1 = {"ridge_bt_overall": 0.40, "ridge_bt_hard": 0.0, "ridge_bt_var": 0.18}
    p2 = {"ridge_bt_overall": 0.40, "ridge_bt_hard": 0.0, "ridge_bt_var": 0.16}
    ev7.price_v7_matchup(p1, p2, tour="atp", surface="Hard", best_of=3)
    assert captured == [0.04]


def test_ridge_prepare_archive_maps_lower_and_qual_chall_to_challenger_tier() -> None:
    import pandas as pd
    import ridge_tennis_ratings as rtr

    arc = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-10", "2026-01-11", "2026-01-12", "2026-01-13"]),
        "surface": ["Hard", "Hard", "Hard", "Hard"],
        "level_file": ["tour", "qual_chall", "lower", "futures"],
        "tourney_level": ["A", "C", "C", "S"],
        "best_of": [3, 3, 3, 3],
        "winner_uid": ["atp:1", "atp:1", "atp:1", "atp:1"],
        "loser_uid": ["atp:2", "atp:2", "atp:2", "atp:2"],
    })
    prep = rtr.prepare_ridge_archive(arc)
    assert list(prep["tier_w"]) == [1.0, 0.55, 0.55, 0.30]
    assert list(prep["tier_mu"]) == [0.20, -0.35, -0.35, -0.90]


def test_load_atp_futures_matches_handles_missing_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ev7, "DD", tmp_path / "nonexistent_dd")
    df = ev7._load_atp_futures_matches(min_year=2019)
    assert df.empty
    assert "level_file" in df.columns and "tour" in df.columns
