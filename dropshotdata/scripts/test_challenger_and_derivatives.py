"""Unit tests for challenger_serve_priors.py and derivative_markets_gh.py."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import challenger_serve_priors as csp
import derivative_markets_gh as dmg
import ingest_tml_2026 as tml
import ingest_tennis_pbp as pbp
import ingest_livetennisapi as lta
import inplay_setbreak_gh as isb
import export_v7_live_ratings as ev7


def test_derivatives_conservation_and_symmetry():
    d1 = np.array([0.65, 0.45, 0.85, 0.30])
    d2 = np.array([0.45, 0.65, 0.30, 0.85])
    v = np.full(4, 0.04)
    # Best of 3
    b3 = dmg.price_tennis_derivatives(d1, v, d2, v, best_of=3)
    s3 = b3["p_2_0"] + b3["p_2_1"] + b3["p_1_2"] + b3["p_0_2"]
    assert np.allclose(s3, 1.0, atol=1e-10)
    assert np.allclose(b3["p_2_0"] + b3["p_2_1"], b3["p_match"], atol=1e-10)
    # Exact orientation symmetry between rows (0,1) and (2,3)
    assert abs(b3["p_2_0"].iloc[0] - b3["p_0_2"].iloc[1]) < 1e-10
    assert abs(b3["p_2_1"].iloc[0] - b3["p_1_2"].iloc[1]) < 1e-10
    assert abs(b3["p_tiebreak_match"].iloc[0] - b3["p_tiebreak_match"].iloc[1]) < 1e-10
    assert abs(b3["exp_total_games"].iloc[0] - b3["exp_total_games"].iloc[1]) < 1e-10
    assert (b3["exp_total_games"] > 16.0).all() and (b3["exp_total_games"] < 34.0).all()

    # Best of 5
    b5 = dmg.price_tennis_derivatives(d1, v, d2, v, best_of=5)
    s5 = b5["p_3_0"] + b5["p_3_1"] + b5["p_3_2"] + b5["p_2_3"] + b5["p_1_3"] + b5["p_0_3"]
    assert np.allclose(s5, 1.0, atol=1e-10)
    assert np.allclose(b5["p_3_0"] + b5["p_3_1"] + b5["p_3_2"], b5["p_match"], atol=1e-10)
    assert abs(b5["p_3_0"].iloc[2] - b5["p_0_3"].iloc[3]) < 1e-10
    assert (b5["exp_total_games"] > b3["exp_total_games"]).all()


def test_match_seeded_set_betting_recovery_and_symmetry():
    p_target = np.array([0.75, 0.25, 0.62, 0.38, 0.50])
    base_spw = np.array([0.65, 0.65, 0.59, 0.59, 0.635])
    ev = np.full(5, 0.04)

    # Best of 3
    sb3 = dmg.price_set_betting_from_match_prob(p_target, base_spw=base_spw, epistemic_var=ev, best_of=3)
    s3 = sb3["p_2_0"] + sb3["p_2_1"] + sb3["p_1_2"] + sb3["p_0_2"]
    assert np.allclose(s3, 1.0, atol=1e-10)
    assert np.allclose(sb3["p_match"], p_target, atol=1e-5)
    assert np.allclose(sb3["p_2_0"] + sb3["p_2_1"], p_target, atol=1e-5)
    # Exact P1 <-> P2 orientation symmetry
    assert abs(sb3["p_2_0"].iloc[0] - sb3["p_0_2"].iloc[1]) < 1e-10
    assert abs(sb3["p_2_1"].iloc[0] - sb3["p_1_2"].iloc[1]) < 1e-10
    assert abs(sb3["p_2_0"].iloc[2] - sb3["p_0_2"].iloc[3]) < 1e-10
    assert abs(sb3["p_2_0"].iloc[4] - sb3["p_0_2"].iloc[4]) < 1e-10

    # Best of 5
    sb5 = dmg.price_set_betting_from_match_prob(p_target, base_spw=base_spw, epistemic_var=ev, best_of=5)
    s5 = sb5["p_3_0"] + sb5["p_3_1"] + sb5["p_3_2"] + sb5["p_2_3"] + sb5["p_1_3"] + sb5["p_0_3"]
    assert np.allclose(s5, 1.0, atol=1e-10)
    assert np.allclose(sb5["p_match"], p_target, atol=1e-5)
    assert abs(sb5["p_3_0"].iloc[0] - sb5["p_0_3"].iloc[1]) < 1e-10
    assert abs(sb5["p_3_1"].iloc[0] - sb5["p_1_3"].iloc[1]) < 1e-10
    assert abs(sb5["p_3_2"].iloc[0] - sb5["p_2_3"].iloc[1]) < 1e-10


def test_exact_discrete_games_and_handicaps_symmetry():
    p_target = np.array([0.75, 0.25, 0.50])
    # Swapping P1 <-> P2 with negated game handicap must give identical cover probability and identical total games!
    g3 = dmg.price_tennis_games_and_handicaps(
        p_target, total_line=22.5, handicap_p1=np.array([-3.5, 3.5, -2.5]),
        base_spw=0.635, epistemic_var=0.04, best_of=3,
    )
    assert abs(g3["exp_total_games"].iloc[0] - g3["exp_total_games"].iloc[1]) < 1e-10
    assert abs(g3["p_over_games"].iloc[0] - g3["p_over_games"].iloc[1]) < 1e-10
    assert abs(g3["p_over_games"].iloc[0] + g3["p_under_games"].iloc[0] - 1.0) < 1e-12
    assert abs(g3["exp_game_margin"].iloc[0] + g3["exp_game_margin"].iloc[1]) < 1e-10
    # P(M1 - 3.5 > 0) for p=0.75 == 1 - P(M2 + 3.5 > 0) for p=0.25 (since M2 = -M1 and half-integer has zero push!)
    assert abs(g3["p_cover_handicap"].iloc[0] - (1.0 - g3["p_cover_handicap"].iloc[1])) < 1e-10
    assert abs(g3["exp_game_margin"].iloc[2]) < 1e-10
    assert 18.0 < g3["exp_total_games"].iloc[2] < 27.0

    # Bo5 must produce more expected games than Bo3
    g5 = dmg.price_tennis_games_and_handicaps(
        p_target, total_line=37.5, handicap_p1=np.array([-4.5, 4.5, -2.5]),
        base_spw=0.635, epistemic_var=0.04, best_of=5,
    )
    assert (g5["exp_total_games"] > g3["exp_total_games"] + 8.0).all()
    assert abs(g5["p_cover_handicap"].iloc[0] - (1.0 - g5["p_cover_handicap"].iloc[1])) < 1e-10


def test_v7_live_matchup_pricer_antisymmetry_and_setbetting():
    r1 = {"ridge_bt_overall": 1.60, "ridge_bt_hard": 0.25, "ridge_bt_clay": -0.10, "ridge_bt_grass": 0.15, "ridge_bt_fast_delta": 0.08, "ridge_bt_var": 0.03}
    r2 = {"ridge_bt_overall": 0.85, "ridge_bt_hard": -0.05, "ridge_bt_clay": 0.30, "ridge_bt_grass": -0.10, "ridge_bt_fast_delta": -0.04, "ridge_bt_var": 0.05}
    m12 = ev7.price_v7_matchup(r1, r2, tour="wta", surface="Hard", best_of=3)
    m21 = ev7.price_v7_matchup(r2, r1, tour="wta", surface="Hard", best_of=3)
    assert abs(m12["p_win_1"] + m21["p_win_1"] - 1.0) < 1e-12
    assert abs(m12["p_2_0"] + m12["p_2_1"] + m12["p_1_2"] + m12["p_0_2"] - 1.0) < 1e-10
    assert abs(m12["p_2_0"] - m21["p_0_2"]) < 1e-10
    assert abs(m12["p_2_1"] - m21["p_1_2"]) < 1e-10
    # Calibrated ~2.03x logit scale + fast_delta should price a +1.05 ridge gap well above 85% (not ~73% unscaled)
    assert m12["p_win_1"] > 0.85
    # Clay should narrow the gap since r2 is stronger on clay
    m_clay = ev7.price_v7_matchup(r1, r2, tour="wta", surface="Clay", best_of=3)
    assert m_clay["p_win_1"] < m12["p_win_1"]
    # Positive fast_delta form boosts win prob monotonically
    r1_cold = dict(r1, ridge_bt_fast_delta=-0.08)
    assert ev7.price_v7_matchup(r1, r2, tour="atp", surface="Hard")["p_win_1"] > ev7.price_v7_matchup(r1_cold, r2, tour="atp", surface="Hard")["p_win_1"]
    # Faster surface / CPI proxy (Grass / fast Hard CPI) increases tiebreak prob & expected games over Clay
    eq1 = {"ridge_bt_overall": 0.50, "ridge_bt_hard": 0.0, "ridge_bt_clay": 0.0, "ridge_bt_grass": 0.0, "ridge_bt_var": 0.04}
    m_clay_eq = ev7.price_v7_matchup(eq1, eq1, tour="atp", surface="Clay", best_of=3)
    m_grass_eq = ev7.price_v7_matchup(eq1, eq1, tour="atp", surface="Grass", best_of=3)
    assert m_grass_eq["p_tiebreak_match"] > m_clay_eq["p_tiebreak_match"]
    assert m_grass_eq["exp_total_games"] > m_clay_eq["exp_total_games"]
    m_fast_cpi = ev7.price_v7_matchup(eq1, eq1, tour="atp", surface="Hard", tourney_cpi_spw=0.665)
    m_slow_cpi = ev7.price_v7_matchup(eq1, eq1, tour="atp", surface="Hard", tourney_cpi_spw=0.620)
    assert m_fast_cpi["p_tiebreak_match"] > m_slow_cpi["p_tiebreak_match"]


def test_v7_market_overlay_antisymmetry_and_direction():
    p_a = ev7.adjust_tennis_market_overlay(0.55, age_diff=-6.0, qual_diff=1.0, ll_diff=0.0)
    p_b = ev7.adjust_tennis_market_overlay(0.45, age_diff=6.0, qual_diff=-1.0, ll_diff=0.0)
    assert abs(p_a + p_b - 1.0) < 1e-12
    # Younger player + qualifier sharpness should lift prob above market
    assert p_a > 0.55
    # Zero diffs must be an exact identity
    assert abs(ev7.adjust_tennis_market_overlay(0.62) - 0.62) < 1e-12


def test_challenger_serve_priors_causal():
    if not csp.DEFAULT_CHALL_DIR.exists():
        return
    p_early = csp.build_challenger_serve_priors("2025-01-01", min_year=2024)
    p_later = csp.build_challenger_serve_priors("2026-01-01", min_year=2024)
    assert len(p_early) > 200
    assert len(p_later) >= len(p_early)
    for v in list(p_later.values())[:50]:
        assert 0.35 < v["spw"] < 0.85
        assert 0.15 < v["rpw"] < 0.65
        assert v["n"] >= 1


def test_inplay_setbreak_symmetry_and_updating():
    # Exact P1 <-> P2 symmetry at 1-0 vs 0-1 sets with swapped priors and serve stats
    r1 = isb.update_setbreak_win_prob(
        p1_prior=0.66, p2_prior=0.60, s1=1, s2=0,
        sv_won_1=24, sv_tot_1=32, sv_won_2=18, sv_tot_2=34, best_of=3,
    )
    r2 = isb.update_setbreak_win_prob(
        p1_prior=0.60, p2_prior=0.66, s1=0, s2=1,
        sv_won_1=18, sv_tot_1=34, sv_won_2=24, sv_tot_2=32, best_of=3,
    )
    assert abs(r1["p_match_win"] - (1.0 - r2["p_match_win"])) < 1e-10
    assert abs(r1["p_next_set"] - (1.0 - r2["p_next_set"])) < 1e-10

    # Better observed serve performance raises posterior serve rate & win prob
    r_hot = isb.update_setbreak_win_prob(
        p1_prior=0.63, p2_prior=0.63, s1=1, s2=0,
        sv_won_1=28, sv_tot_1=32, sv_won_2=18, sv_tot_2=32, best_of=3,
    )
    r_lucky = isb.update_setbreak_win_prob(
        p1_prior=0.63, p2_prior=0.63, s1=1, s2=0,
        sv_won_1=19, sv_tot_1=32, sv_won_2=22, sv_tot_2=32, best_of=3,
    )
    assert r_hot["p_match_win"] > r_lucky["p_match_win"]
    assert r_hot["p1_post"] > 0.63
    assert r_lucky["p1_post"] < 0.63
    # Terminal bounds
    assert isb.update_setbreak_win_prob(0.63, 0.63, s1=2, s2=0, best_of=3)["p_match_win"] == 1.0
    assert isb.update_setbreak_win_prob(0.63, 0.63, s1=0, s2=3, best_of=5)["p_match_win"] == 0.0


def test_tml_validator():
    import pandas as pd
    df = pd.DataFrame({
        "tourney_date": [20260115, 20261122],
        "surface": ["Hard", "Hard"],
        "winner_name": ["A", "B"],
        "loser_name": ["C", "D"],
        "w_svpt": [70, 80], "w_1stWon": [40, 45], "w_2ndWon": [15, 18],
        "l_svpt": [72, 76], "l_1stWon": [35, 38], "l_2ndWon": [14, 15],
    })
    st = tml.validate_tml_dataframe(df, tour="atp")
    assert st["n_matches"] == 2
    assert st["serve_coverage"] == 1.0
    assert st["max_date"] == "2026-11-22"
    assert len(pbp.MCP_CORE_FILES) >= 6
    assert "tennis_MatchChartingProject" in pbp.MCP_BASE
    pt_df = pd.DataFrame({
        "match_id": [101], "sets_p1": [0], "sets_p2": [0],
        "games_p1": ["[1]"], "games_p2": ["[0]"], "points_p1": ["0"], "points_p2": ["15"],
        "server": [2], "is_tiebreak": [False], "timestamp_utc": ["2026-06-25 11:45:58"],
    })
    norm_pt = lta.normalise_points_df(pt_df)
    assert norm_pt["match_id"].iloc[0] == "101"
    assert bool(norm_pt["is_tiebreak"].iloc[0]) is False


if __name__ == "__main__":
    test_derivatives_conservation_and_symmetry()
    test_match_seeded_set_betting_recovery_and_symmetry()
    test_exact_discrete_games_and_handicaps_symmetry()
    test_v7_live_matchup_pricer_antisymmetry_and_setbetting()
    test_v7_market_overlay_antisymmetry_and_direction()
    test_challenger_serve_priors_causal()
    test_inplay_setbreak_symmetry_and_updating()
    test_tml_validator()
    print("test_challenger_and_derivatives.py: ALL TESTS PASSED!")
