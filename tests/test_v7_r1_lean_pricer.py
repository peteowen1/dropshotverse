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

    # Indoor hard raises ATP base_spw when tourney_cpi_spw is absent, and centers sr_shift by environment
    # when CPI is provided so indoor serve strength is never double-counted on top of tourney_cpi_spw.
    m_ind = ev7.price_v7_matchup(bot1, bot2, tour="atp", surface="Hard", best_of=3, is_indoor=True)
    assert m_ind["base_spw"] > m_bots["base_spw"]
    m_cpi_out = ev7.price_v7_matchup(bot1, bot2, tour="atp", surface="Hard", best_of=3, tourney_cpi_spw=0.655, is_indoor=False)
    m_cpi_in = ev7.price_v7_matchup(bot1, bot2, tour="atp", surface="Hard", best_of=3, tourney_cpi_spw=0.655, is_indoor=True)
    assert m_cpi_in["base_spw"] < m_cpi_out["base_spw"]
    # An indoor-average ATP matchup (sr_shift == ATP_SR_SHIFT_CPI_MEAN_BY_ENV["hard_indoor"]) lands exactly on CPI
    avg_ind = {"rsr_a": ev7.ATP_SR_SHIFT_CPI_MEAN_BY_ENV["hard_indoor"], "rsr_b": 0.0}
    spw_avg_ind = ev7.compute_matchup_base_spw(avg_ind, avg_ind, tour="atp", surface="Hard", tourney_cpi_spw=0.665, is_indoor=True)
    assert abs(spw_avg_ind - 0.665) < 1e-9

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


def test_load_wta_itf_matches_handles_missing_dir_and_tags_tiers(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ev7, "DD", tmp_path / "nonexistent_dd")
    df_empty = ev7._load_wta_itf_matches(min_year=2019)
    assert df_empty.empty
    assert "level_file" in df_empty.columns and "tour" in df_empty.columns

    # Synthetic WTA qual_itf CSV verifying WTA 125 ('C') / Quali ('I') -> 'lower' and ITF ('25','60') -> 'futures'
    wta_dir = tmp_path / "dd" / "raw" / "github" / "wta"
    wta_dir.mkdir(parents=True)
    csv_path = wta_dir / "wta_matches_qual_itf_2025.csv"
    csv_path.write_text(
        "tourney_date,tourney_level,surface,score,best_of,round,winner_id,loser_id,winner_name,loser_name\n"
        "20250501,C,Clay,6-4 6-3,3,R32,201,202,Alice,Beth\n"
        "20250502,I,Hard,6-2 6-1,3,Q1,201,203,Alice,Cara\n"
        "20250503,25,Clay,7-5 6-4,3,R16,202,203,Beth,Cara\n"
        "20250504,60,Hard,6-3 6-4,3,QF,201,203,Alice,Cara\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ev7, "DD", tmp_path / "dd")
    df = ev7._load_wta_itf_matches(min_year=2019)
    assert len(df) == 4
    assert list(df["tour"]) == ["wta", "wta", "wta", "wta"]
    assert list(df["level_file"]) == ["lower", "lower", "futures", "futures"]


def test_kalman_and_causal_fatigue_columns_in_v7_ratings_table(tmp_path, monkeypatch) -> None:
    import pandas as pd

    monkeypatch.setattr(ev7, "DD", tmp_path / "empty_dd")
    monkeypatch.setattr(ev7, "SCRATCH_DIR", tmp_path / "empty_scratch")

    raw = pd.DataFrame({
        "tour": ["atp", "atp", "atp", "wta", "wta"],
        "tourney_date": ["20260501", "20260505", "20260508", "20260502", "20260507"],
        "date": pd.to_datetime(["2026-05-01", "2026-05-05", "2026-05-08", "2026-05-02", "2026-05-07"]),
        "surface": ["Hard", "Hard", "Clay", "Clay", "Clay"],
        "level_file": ["lower", "lower", "futures", "lower", "futures"],
        "tourney_level": ["C", "C", "S", "C", "25"],
        "best_of": [3, 3, 3, 3, 3],
        "round": ["R32", "R16", "R32", "R32", "R16"],
        "score": ["6-4 6-3", "6-2 3-1 RET", "6-4 6-4", "6-1 6-2", "7-5 6-4"],
        "winner_id": [101, 101, 102, 201, 202],
        "loser_id": [102, 103, 104, 202, 203],
        "winner_uid": ["atp:101", "atp:101", "atp:102", "wta:201", "wta:202"],
        "loser_uid": ["atp:102", "atp:103", "atp:104", "wta:202", "wta:203"],
        "winner_name": ["P1", "P1", "P2", "W1", "W2"],
        "loser_name": ["P2", "P3", "P4", "W2", "W3"],
    })
    # Completed matches (simulating hm.prepare dropping RET)
    completed = raw[~raw["score"].str.contains("RET")].reset_index(drop=True)
    tbl = ev7.build_v7_ratings_table(completed, raw_matches=raw)

    for col in ("kal_mu", "kal_var", "kal_surf_hard", "kal_surf_clay", "kal_surf_grass", "days_since_last", "matches_7d", "prev_retired", "prev_match_3set"):
        assert col in tbl.columns
        assert tbl[col].notna().all(), f"NaN detected in {col}"

    # Verify Kalman uncertainty stays in valid bounds and winner outranks loser
    p1 = tbl.set_index("player_id").loc["atp:101"]
    p2 = tbl.set_index("player_id").loc["atp:102"]
    assert 0.015 <= p1["kal_var"] <= 1.20
    assert p1["kal_mu"] > p2["kal_mu"]
    # Verify fatigue/retirement state captured from raw_matches (atp:103 retired on May 5; atp:101 played 2 matches in 7d)
    assert int(p1["matches_7d"]) == 2
    assert int(p1["prev_retired"]) == 0
    assert float(p2["days_since_last"]) == 0.0


def test_challenger_fatigue_adjustment_and_main_tour_noop() -> None:
    fresh = {
        "ridge_bt_overall": 0.30,
        "ridge_bt_hard": 0.0,
        "ridge_bt_var": 0.03,
        "days_since_last": 2.0,
        "matches_7d": 1,
        "prev_retired": 0,
        "prev_match_3set": 0,
    }
    retired_recent = {
        "ridge_bt_overall": 0.30,
        "ridge_bt_hard": 0.0,
        "ridge_bt_var": 0.03,
        "days_since_last": 5.0,
        "matches_7d": 5,
        "prev_retired": 1,
        "prev_match_3set": 0,
    }
    retired_stale = {
        "ridge_bt_overall": 0.30,
        "ridge_bt_hard": 0.0,
        "ridge_bt_var": 0.03,
        "days_since_last": 185.0,
        "matches_7d": 0,
        "prev_retired": 1,
        "prev_match_3set": 0,
    }
    tired_3set = {
        "ridge_bt_overall": 0.30,
        "ridge_bt_hard": 0.0,
        "ridge_bt_var": 0.03,
        "days_since_last": 1.0,
        "matches_7d": 1,
        "prev_retired": 0,
        "prev_match_3set": 1,
    }

    # ATP Challenger ('C'): fresh player gets positive edge over recently retired/tired player, exact antisymmetry
    c_ab = ev7.price_v7_matchup(fresh, retired_recent, tour="atp", surface="Hard", best_of=3, tourney_level="C")
    c_ba = ev7.price_v7_matchup(retired_recent, fresh, tour="atp", surface="Hard", best_of=3, tourney_level="C")
    assert c_ab["challenger_fatigue_logit_shift"] > 0.14
    assert c_ab["p_win_1"] > 0.53
    assert abs(c_ab["p_win_1"] + c_ba["p_win_1"] - 1.0) < 1e-12
    assert abs(c_ab["challenger_fatigue_logit_shift"] + c_ba["challenger_fatigue_logit_shift"]) < 1e-12

    # Retirement penalty decays with time: 185d stale retirement does not apply full retirement penalty
    c_stale = ev7.compute_challenger_fatigue_logit_shift(fresh, retired_stale, tour="atp", tourney_level="C")
    assert 0.0 < c_stale < c_ab["challenger_fatigue_logit_shift"]

    # Acute deciding-set penalty applies when d_last <= 3d
    c_3s = ev7.compute_challenger_fatigue_logit_shift(fresh, tired_3set, tour="atp", tourney_level="C")
    assert c_3s > 0.02

    # WTA 125K ('C'): guaranteed no-op (OOS holdout showed +0.00136 regression on WTA 125K+Quali)
    w_125 = ev7.price_v7_matchup(fresh, retired_recent, tour="wta", surface="Hard", best_of=3, tourney_level="C")
    assert w_125["challenger_fatigue_logit_shift"] == 0.0
    assert abs(w_125["p_win_1"] - 0.5) < 1e-12

    # Main Tour ('A', 'M', 'G', 'I'): guaranteed exact no-op (zero shift, p_win_1 == 0.50)
    for lvl in ("A", "M", "G", "I"):
        m_ab = ev7.price_v7_matchup(fresh, retired_recent, tour="atp", surface="Hard", best_of=3, tourney_level=lvl)
        assert m_ab["challenger_fatigue_logit_shift"] == 0.0
        assert abs(m_ab["p_win_1"] - 0.5) < 1e-12


def test_wta_main_kalman_blend_antisymmetry_and_atp_noop() -> None:
    p1 = _sample_player(2200.0, 0.45, 22.0, 3200.0)
    p2 = _sample_player(2100.0, 0.25, 25.0, 1800.0)
    p1["tour"] = "wta"
    p2["tour"] = "wta"
    # Give P1 a stronger ITF+Kalman rating so blend moves p_win_1 upward
    p1_k = dict(p1, kal_mu=1.40, kal_var=0.05, kal_surf_hard=0.15)
    p2_k = dict(p2, kal_mu=0.20, kal_var=0.06, kal_surf_hard=-0.05)

    r_no_kal = ev7.price_v7_matchup(p1, p2, tour="wta", surface="Hard", best_of=3, tourney_level="P", match_date="2027-01-20")
    r_ab = ev7.price_v7_matchup(p1_k, p2_k, tour="wta", surface="Hard", best_of=3, tourney_level="P", match_date="2027-01-20")
    r_ba = ev7.price_v7_matchup(p2_k, p1_k, tour="wta", surface="Hard", best_of=3, tourney_level="P", match_date="2027-01-20")

    assert r_no_kal["wta_kalman_blend_applied"] is False
    if r_ab["engine"] == "r1_l2_lean":
        assert r_ab["wta_kalman_blend_applied"] is True
        assert abs(r_ab["p_win_1"] - r_no_kal["p_win_1"]) > 1e-4
    assert abs(r_ab["p_win_1"] + r_ba["p_win_1"] - 1.0) < 1e-12

    # ATP Main Tour does not apply WTA Kalman blend
    r_atp = ev7.price_v7_matchup(p1_k, p2_k, tour="atp", surface="Hard", best_of=3, tourney_level="A", match_date="2027-01-20")
    assert r_atp["wta_kalman_blend_applied"] is False


def test_live_feed_bridge_frozen_sackmann_cutoff_and_hispanic_surname_keys() -> None:
    import pandas as pd
    import bridge_tennismylife as bridge

    # Frozen Sackmann archive cutoff: strictly <= 2025-12-31
    arch = pd.DataFrame({
        "tourney_date": [20251228, 20251231, 20260104, 20260601],
        "tour": ["atp", "atp", "atp", "atp"],
        "level_file": ["tour", "lower", "tour", "lower"],
    })
    kept = bridge.filter_frozen_archive(arch)
    assert list(kept["tourney_date"]) == [20251228, 20251231]

    # Hispanic double surname matching: "Luis Carlos Alvarez Valdes" shares loose key with "Luis Carlos Alvarez"
    k_sack = set(bridge.loose_keys("Luis Carlos Alvarez Valdes"))
    k_tml = set(bridge.loose_keys("Luis Carlos Alvarez"))
    assert "luiscarlosalvarez" in (k_sack & k_tml)

    # Per-tier freshness reporting
    raw = pd.DataFrame({
        "tour": ["atp", "atp", "wta", "wta"],
        "level_file": ["tour", "lower", "tour", "lower"],
        "tourney_date": [20261210, 20261207, 20261122, 20261206],
    })
    fresh = bridge.compute_feed_freshness(raw)
    assert fresh["max_dates"]["atp_tour"] == "2026-12-10"
    assert fresh["max_dates"]["atp_lower"] == "2026-12-07"
    assert fresh["max_dates"]["wta_tour"] == "2026-11-22"
    assert fresh["max_dates"]["wta_lower"] == "2026-12-06"
    assert fresh["rows_2026_plus"]["atp_lower"] == 1


def test_fetch_wta_lower_matches_parser_codes_and_filtering() -> None:
    import fetch_wta_lower_matches as fwta

    t_125 = {
        "tournamentGroup": {"id": 1128},
        "year": 2026,
        "title": "Mallorca 125",
        "startDate": "2026-10-12",
        "surface": "Clay",
        "singlesDrawSize": 32,
        "level": "WTA 125",
    }
    payload_125 = {
        "matches": [
            # Normal A win (Winner=2)
            {"DrawMatchType": "S", "MatchState": "F", "DrawLevelType": "M", "RoundID": "1",
             "Winner": "2", "PlayerNameFirstA": "Alice", "PlayerNameLastA": "Smith",
             "PlayerNameFirstB": "Beth", "PlayerNameLastB": "Jones",
             "ScoreString": "6-4,6-2", "MatchTimeStamp": "2026-10-12T10:00:00+00:00"},
            # RET B win (Winner=5)
            {"DrawMatchType": "S", "MatchState": "F", "DrawLevelType": "M", "RoundID": "Q",
             "Winner": "5", "PlayerNameFirstA": "Andrea", "PlayerNameLastA": "Garcia",
             "PlayerNameFirstB": "Laura", "PlayerNameLastB": "Samson",
             "ScoreString": "6-0,0-0 Ret'd", "MatchTimeStamp": "2026-10-15T10:00:00+00:00"},
            # W/O B win (Winner=7) in Q
            {"DrawMatchType": "S", "MatchState": "F", "DrawLevelType": "Q", "RoundID": "2",
             "Winner": "7", "PlayerNameFirstA": "Cara", "PlayerNameLastA": "Lee",
             "PlayerNameFirstB": "Dana", "PlayerNameLastB": "Kim",
             "ScoreString": " W/O", "MatchTimeStamp": "2026-10-11T10:00:00+00:00"},
            # Doubles must be excluded
            {"DrawMatchType": "D", "MatchState": "F", "DrawLevelType": "M", "RoundID": "F",
             "Winner": "2", "PlayerNameFirstA": "A", "PlayerNameLastA": "B",
             "PlayerNameFirstB": "C", "PlayerNameLastB": "D",
             "ScoreString": "6-1,6-1", "MatchTimeStamp": "2026-10-16T10:00:00+00:00"},
        ]
    }
    rows_125 = fwta.parse_tournament_matches(t_125, payload_125)
    assert len(rows_125) == 3
    assert rows_125[0]["winner_name"] == "Alice Smith" and rows_125[0]["round"] == "R32" and rows_125[0]["score"] == "6-4 6-2"
    assert rows_125[1]["winner_name"] == "Laura Samson" and rows_125[1]["round"] == "QF" and "RET" in rows_125[1]["score"]
    assert rows_125[2]["winner_name"] == "Dana Kim" and rows_125[2]["round"] == "Q2" and rows_125[2]["score"] == "W/O"
    assert all(r["tourney_level"] == "C" for r in rows_125)

    # WTA 500 keeps ONLY qualifying (Q), never main draw (M) which TML supplies
    t_500 = dict(t_125, level="WTA 500", title="Brisbane 500", singlesDrawSize=48)
    rows_500 = fwta.parse_tournament_matches(t_500, payload_125)
    assert len(rows_500) == 1
    assert rows_500[0]["round"] == "Q2" and rows_500[0]["tourney_level"] == "P"


def test_v7_ratings_table_includes_data_freshness_column(tmp_path, monkeypatch) -> None:
    import json
    import pandas as pd

    monkeypatch.setattr(ev7, "DD", tmp_path / "empty_dd")
    monkeypatch.setattr(ev7, "SCRATCH_DIR", tmp_path / "empty_scratch")
    raw = pd.DataFrame({
        "tour": ["atp", "atp", "wta", "wta"],
        "tourney_date": [20261210, 20261207, 20261122, 20261206],
        "date": pd.to_datetime(["2026-12-10", "2026-12-07", "2026-11-22", "2026-12-06"]),
        "surface": ["Hard", "Clay", "Hard", "Hard"],
        "level_file": ["tour", "lower", "tour", "lower"],
        "tourney_level": ["A", "C", "P", "C"],
        "best_of": [3, 3, 3, 3],
        "round": ["R32", "R16", "R32", "QF"],
        "score": ["6-4 6-3", "6-2 6-4", "6-1 6-2", "7-5 6-4"],
        "winner_id": [101, 102, 201, 202],
        "loser_id": [103, 104, 203, 204],
        "winner_uid": ["atp:101", "atp:102", "wta:201", "wta:202"],
        "loser_uid": ["atp:103", "atp:104", "wta:203", "wta:204"],
        "winner_name": ["P1", "P2", "W1", "W2"],
        "loser_name": ["P3", "P4", "W3", "W4"],
    })
    tbl = ev7.build_v7_ratings_table(raw, raw_matches=raw)
    assert "data_freshness" in tbl.columns
    assert tbl["data_freshness"].notna().all()
    fresh = json.loads(tbl["data_freshness"].iloc[0])
    assert fresh["atp_tour"] == "2026-12-10"
    assert fresh["atp_lower"] == "2026-12-07"
    assert fresh["wta_tour"] == "2026-11-22"
    assert fresh["wta_lower"] == "2026-12-06"


def test_wta_lower_tier_and_fallback_kalman_blend_antisymmetry() -> None:
    """WTA 125K/Quali uses WTA_LOWER_KALMAN_BLEND_WEIGHT (0.70) and fallback uses 0.93 with exact symmetry."""
    # Fallback path (no elo_overall -> engine='ridge_bt_v71') with strong Kalman advantage for P1
    r1_fb = {
        "ridge_bt_overall": 0.0,
        "ridge_bt_hard": 0.0,
        "ridge_bt_fast_delta": 0.0,
        "ridge_bt_var": 0.08,
        "kal_mu": 1.20,
        "kal_var": 0.12,
        "kal_surf_hard": 0.10,
        "ratings_as_of": "2026-12-06",
    }
    r2_fb = {
        "ridge_bt_overall": 0.0,
        "ridge_bt_hard": 0.0,
        "ridge_bt_fast_delta": 0.0,
        "ridge_bt_var": 0.08,
        "kal_mu": -0.60,
        "kal_var": 0.15,
        "kal_surf_hard": -0.05,
        "ratings_as_of": "2026-12-06",
    }
    pr_f = ev7.price_v7_matchup(r1_fb, r2_fb, tour="wta", surface="Hard", tourney_level="C", match_date="2026-12-08")
    pr_r = ev7.price_v7_matchup(r2_fb, r1_fb, tour="wta", surface="Hard", tourney_level="C", match_date="2026-12-08")
    assert pr_f["engine"] == "ridge_bt_v71"
    assert pr_f["wta_kalman_blend_applied"] is True
    assert pr_f["p_win_1"] > 0.70  # Driven by WTA ITF Kalman (0.93 weight), not flat 0.50 Ridge
    assert abs((pr_f["p_win_1"] + pr_r["p_win_1"]) - 1.0) < 1e-12

    # ATP fallback uses ATP_FALLBACK_KALMAN_BLEND_WEIGHT (0.75) with exact antisymmetry (wta flag stays False)
    pr_atp = ev7.price_v7_matchup(r1_fb, r2_fb, tour="atp", surface="Hard", tourney_level="C", match_date="2026-12-08")
    pr_atp_rev = ev7.price_v7_matchup(r2_fb, r1_fb, tour="atp", surface="Hard", tourney_level="C", match_date="2026-12-08")
    assert pr_atp["wta_kalman_blend_applied"] is False
    assert pr_atp["atp_kalman_blend_applied"] is True
    assert pr_atp["kalman_blend_applied"] is True
    assert abs(pr_atp["kalman_blend_weight"] - ev7.ATP_FALLBACK_KALMAN_BLEND_WEIGHT) < 1e-12
    assert pr_atp["p_win_1"] > 0.65
    assert abs((pr_atp["p_win_1"] + pr_atp_rev["p_win_1"]) - 1.0) < 1e-12

    # Rich path: WTA 125K ('C') / Quali ('Q') must weight Kalman more strongly than WTA Main ('A')
    r1_rich = _sample_player(1850.0, 0.10, 22.0, 400.0)
    r1_rich.update({"tour": "wta", "kal_mu": 1.40, "kal_var": 0.10, "kal_surf_hard": 0.05})
    r2_rich = _sample_player(1850.0, 0.10, 22.0, 400.0)
    r2_rich.update({"tour": "wta", "kal_mu": -0.80, "kal_var": 0.10, "kal_surf_hard": -0.05})
    p_main = ev7.price_v7_matchup(r1_rich, r2_rich, tour="wta", surface="Hard", tourney_level="A", match_date="2026-12-08")
    p_125 = ev7.price_v7_matchup(r1_rich, r2_rich, tour="wta", surface="Hard", tourney_level="C", match_date="2026-12-08")
    p_125_rev = ev7.price_v7_matchup(r2_rich, r1_rich, tour="wta", surface="Hard", tourney_level="C", match_date="2026-12-08")
    assert p_main["wta_kalman_blend_applied"] is True
    assert p_125["wta_kalman_blend_applied"] is True
    assert p_125["p_win_1"] > p_main["p_win_1"] + 0.10
    assert abs((p_125["p_win_1"] + p_125_rev["p_win_1"]) - 1.0) < 1e-12


def test_v7_ratings_never_fabricates_days_since_last_21_for_inactive_players(tmp_path, monkeypatch) -> None:
    """Players inactive 401-545 days must carry true days_since_last (capped at 365), NEVER fabricated 21.0."""
    import pandas as pd

    monkeypatch.setattr(ev7, "DD", tmp_path / "empty_dd")
    monkeypatch.setattr(ev7, "SCRATCH_DIR", tmp_path / "empty_scratch")
    raw = pd.DataFrame({
        "tour": ["wta", "wta"],
        "tourney_date": [20250825, 20261206],
        "date": pd.to_datetime(["2025-08-25", "2026-12-06"]),
        "surface": ["Hard", "Hard"],
        "level_file": ["tour", "tour"],
        "tourney_level": ["G", "P"],
        "best_of": [3, 3],
        "round": ["R64", "F"],
        "score": ["6-4 6-3", "6-2 6-4"],
        "winner_id": [201, 203],
        "loser_id": [202, 204],
        "winner_uid": ["wta:201", "wta:203"],
        "loser_uid": ["wta:202", "wta:204"],
        "winner_name": ["Inactive Star", "Active One"],
        "loser_name": ["Inactive Two", "Active Two"],
    })
    tbl = ev7.build_v7_ratings_table(raw, raw_matches=raw).set_index("player_id")
    # 2025-08-25 to 2026-12-06 is 468 days -> capped at 365.0, NEVER 21.0!
    assert tbl.loc["wta:201", "days_since_last"] == 365.0
    assert tbl.loc["wta:202", "days_since_last"] == 365.0
    assert tbl.loc["wta:203", "days_since_last"] == 0.0
    assert tbl.loc["wta:204", "days_since_last"] == 0.0


def test_atp_lower_tier_kalman_blend_and_main_tour_noop() -> None:
    """ATP Challengers/Quali blend 126k ITF Kalman at 0.70 (rich) / 0.75 (fallback); ATP Main Tour stays untouched."""
    r1_rich = _sample_player(1900.0, 0.15, 23.0, 600.0)
    r1_rich.update({"tour": "atp", "kal_mu": 1.30, "kal_var": 0.10, "kal_surf_hard": 0.10})
    r2_rich = _sample_player(1900.0, 0.15, 23.0, 600.0)
    r2_rich.update({"tour": "atp", "kal_mu": -0.70, "kal_var": 0.10, "kal_surf_hard": -0.10})

    # ATP Main Tour ('A', 'M', 'G'): rich path does NOT apply ATP ITF Kalman (verified null OOS)
    for lvl in ("A", "M", "G"):
        p_main = ev7.price_v7_matchup(r1_rich, r2_rich, tour="atp", surface="Hard", tourney_level=lvl, match_date="2026-12-08")
        if p_main["engine"] == "r1_l2_lean":
            assert p_main["atp_kalman_blend_applied"] is False
            assert p_main["kalman_blend_applied"] is False
            assert p_main["kalman_blend_weight"] == 0.0

    # ATP Lower-Tier ('C', 'Q'): applies ATP_LOWER_KALMAN_BLEND_WEIGHT (0.70) with exact antisymmetry
    for lvl in ("C", "Q"):
        p_ab = ev7.price_v7_matchup(r1_rich, r2_rich, tour="atp", surface="Hard", tourney_level=lvl, match_date="2026-12-08")
        p_ba = ev7.price_v7_matchup(r2_rich, r1_rich, tour="atp", surface="Hard", tourney_level=lvl, match_date="2026-12-08")
        assert p_ab["atp_kalman_blend_applied"] is True
        assert p_ab["wta_kalman_blend_applied"] is False
        assert p_ab["kalman_blend_applied"] is True
        expected_w = ev7.ATP_LOWER_KALMAN_BLEND_WEIGHT if p_ab["engine"] == "r1_l2_lean" else ev7.ATP_FALLBACK_KALMAN_BLEND_WEIGHT
        assert abs(p_ab["kalman_blend_weight"] - expected_w) < 1e-12
        assert p_ab["p_win_1"] > 0.65
        assert abs((p_ab["p_win_1"] + p_ba["p_win_1"]) - 1.0) < 1e-12

    # Fallback dicts WITHOUT kal_mu stay an exact no-op (backward compatibility)
    r_nokal = {"ridge_bt_overall": 0.1, "ridge_bt_hard": 0.0, "ridge_bt_fast_delta": 0.0, "ridge_bt_var": 0.05}
    p_nk = ev7.price_v7_matchup(r_nokal, r_nokal, tour="atp", surface="Hard", tourney_level="C", match_date="2026-12-08")
    assert p_nk["atp_kalman_blend_applied"] is False
    assert p_nk["kalman_blend_applied"] is False
    assert abs(p_nk["p_win_1"] - 0.50) < 1e-12


def test_derivative_number_of_sets_and_win_a_set_coherence_and_sigma_overrides() -> None:
    """Coherent Number-of-Sets / Win-a-Set columns & optional (sigma_sum, sigma_diff) overrides in 2D-GH."""
    import numpy as np
    import deriv_dispersion_model as ddm
    import derivative_markets_gh as dmg

    # 1. Bo3 & Bo5 coherence, even symmetry for Number of Sets, swap symmetry for Win-a-Set
    for bo in (3, 5):
        df_f = dmg.price_set_betting_from_match_prob(np.array([0.68, 0.50]), base_spw=0.64, best_of=bo)
        df_r = dmg.price_set_betting_from_match_prob(np.array([0.32, 0.50]), base_spw=0.64, best_of=bo)
        if bo == 3:
            assert np.allclose(df_f["p_2_sets"] + df_f["p_3_sets"], 1.0, atol=1e-12)
            assert np.allclose(df_f["p_4_sets"], 0.0, atol=1e-12)
            assert np.allclose(df_f["p_5_sets"], 0.0, atol=1e-12)
            assert np.allclose(df_f["p_2_sets"], df_r["p_2_sets"], atol=1e-12)
            assert np.allclose(df_f["p_3_sets"], df_r["p_3_sets"], atol=1e-12)
        else:
            assert np.allclose(df_f["p_3_sets"] + df_f["p_4_sets"] + df_f["p_5_sets"], 1.0, atol=1e-12)
            assert np.allclose(df_f["p_2_sets"], 0.0, atol=1e-12)
            assert np.allclose(df_f["p_3_sets"], df_r["p_3_sets"], atol=1e-12)
            assert np.allclose(df_f["p_4_sets"], df_r["p_4_sets"], atol=1e-12)
            assert np.allclose(df_f["p_5_sets"], df_r["p_5_sets"], atol=1e-12)
        assert np.allclose(df_f["p_p1_wins_set"], df_r["p_p2_wins_set"], atol=1e-12)
        assert np.allclose(df_f["p_p2_wins_set"], df_r["p_p1_wins_set"], atol=1e-12)

    # 2. Passing legacy BASELINE_SIGMA_SUM / BASELINE_SIGMA_DIFF matches legacy (sigma_form, rho_form) bit-for-bit
    df_leg = dmg.price_set_betting_from_match_prob(np.array([0.72, 0.41]), base_spw=0.635, best_of=3)
    df_ovr = dmg.price_set_betting_from_match_prob(
        np.array([0.72, 0.41]),
        base_spw=0.635,
        best_of=3,
        sigma_sum_override=ddm.BASELINE_SIGMA_SUM,
        sigma_diff_override=ddm.BASELINE_SIGMA_DIFF,
    )
    for col in ("p_match", "p_2_0", "p_2_1", "p_1_2", "p_0_2", "p_2_sets", "p_3_sets", "p_p1_wins_set", "p_p2_wins_set"):
        assert np.allclose(df_leg[col], df_ovr[col], atol=1e-12)

    # 3. Higher sigma_diff (H4 Bo3) increases straight-sets (p_2_sets) monotonically at identical p_match
    df_leg_62 = dmg.price_set_betting_from_match_prob(np.array([0.62]), base_spw=0.635, best_of=3)
    df_h4 = dmg.price_set_betting_from_match_prob(
        np.array([0.62]),
        base_spw=0.635,
        best_of=3,
        sigma_sum_override=0.221,
        sigma_diff_override=0.181,
    )
    assert float(df_h4["p_2_sets"].iloc[0]) > float(df_leg_62["p_2_sets"].iloc[0]) + 0.005

    # 4. price_v7_matchup exposes coherent p_2_sets/p_3_sets/p_p1_wins_set/p_p2_wins_set
    r1 = _sample_player(2050.0, 0.30, 24.0, 2200.0)
    r2 = _sample_player(1950.0, 0.10, 25.0, 1200.0)
    m3 = ev7.price_v7_matchup(r1, r2, tour="atp", surface="Hard", best_of=3)
    assert abs((m3["p_2_sets"] + m3["p_3_sets"]) - 1.0) < 1e-12
    assert abs(m3["p_p1_wins_set"] - (1.0 - m3["p_0_2"])) < 1e-12
    m5 = ev7.price_v7_matchup(r1, r2, tour="atp", surface="Hard", best_of=5)
    assert abs((m5["p_3_sets"] + m5["p_4_sets"] + m5["p_5_sets"]) - 1.0) < 1e-12
    assert abs(m5["p_p2_wins_set"] - (1.0 - m5["p_3_0"])) < 1e-12


def test_games_and_handicaps_sigma_overrides_and_same_week_cpi_shock() -> None:
    """Wave 4 H4 (sigma_sum, sigma_diff) overrides in Total Games / Handicap & causal same-week CPI shock."""
    import numpy as np
    import deriv_dispersion_model as ddm
    import derivative_markets_gh as dmg

    # 1. Passing legacy BASELINE_SIGMA_SUM / BASELINE_SIGMA_DIFF matches legacy bit-for-bit
    p_m = np.array([0.74, 0.50, 0.31])
    tl = np.array([22.5, 22.5, 21.5])
    hc = np.array([-3.5, -0.5, 3.5])
    for bo in (3, 5):
        df_leg = dmg.price_tennis_games_and_handicaps(p_m, total_line=tl, handicap_p1=hc, base_spw=0.642, best_of=bo)
        df_ovr = dmg.price_tennis_games_and_handicaps(
            p_m, total_line=tl, handicap_p1=hc, base_spw=0.642, best_of=bo,
            sigma_sum_override=ddm.BASELINE_SIGMA_SUM,
            sigma_diff_override=ddm.BASELINE_SIGMA_DIFF,
        )
        for col in ("exp_total_games", "sd_total_games", "p_over_games", "exp_game_margin", "sd_game_margin", "p_cover_handicap"):
            assert np.allclose(df_leg[col], df_ovr[col], atol=1e-12)

    # 2. Exact P1 <-> P2 symmetry under H4 overrides (even Totals, antisymmetric Handicap margin)
    df_f = dmg.price_tennis_games_and_handicaps(
        np.array([0.68]), total_line=22.5, handicap_p1=-2.5, base_spw=0.642, best_of=3,
        sigma_sum_override=0.2211, sigma_diff_override=0.1814,
    )
    df_r = dmg.price_tennis_games_and_handicaps(
        np.array([0.32]), total_line=22.5, handicap_p1=2.5, base_spw=0.642, best_of=3,
        sigma_sum_override=0.2211, sigma_diff_override=0.1814,
    )
    assert np.allclose(df_f["p_over_games"], df_r["p_over_games"], atol=1e-10)
    assert np.allclose(df_f["exp_total_games"], df_r["exp_total_games"], atol=1e-10)
    assert np.allclose(df_f["p_cover_handicap"], 1.0 - df_r["p_cover_handicap"], atol=1e-10)
    assert np.allclose(df_f["exp_game_margin"], -df_r["exp_game_margin"], atol=1e-10)

    # 3. Same-week CPI shock helper: gated by min_matches, EB-shrunk, bounded, NaN-safe, symmetric
    assert ev7.compute_same_week_cpi_shock(None) == 0.0
    assert ev7.compute_same_week_cpi_shock([0.20, 0.25]) == 0.0  # < min_matches=3
    s_fast = ev7.compute_same_week_cpi_shock([0.18, 0.14, float("nan"), 0.22, 0.16])
    s_slow = ev7.compute_same_week_cpi_shock([-0.18, -0.14, -0.22, -0.16])
    assert s_fast > 0.0 and abs(s_fast + s_slow) < 1e-12
    assert ev7.compute_same_week_cpi_shock([5.0, 5.0, 5.0, 5.0]) == ev7.SAME_WEEK_CPI_MAX_SHIFT
    assert ev7.compute_same_week_cpi_shock([-5.0, -5.0, -5.0, -5.0]) == -ev7.SAME_WEEK_CPI_MAX_SHIFT

    # Default same_week_cpi_logit_shift=0.0 is exact no-op; positive shock lifts base_spw symmetrically
    r1 = {"rsr_a": 0.10, "rsr_b": -0.05}
    r2 = {"rsr_a": 0.02, "rsr_b": 0.08}
    b0 = ev7.compute_matchup_base_spw(r1, r2, tour="atp", surface="Hard")
    bf = ev7.compute_matchup_base_spw(r1, r2, tour="atp", surface="Hard", same_week_cpi_logit_shift=s_fast)
    br = ev7.compute_matchup_base_spw(r2, r1, tour="atp", surface="Hard", same_week_cpi_logit_shift=s_fast)
    assert bf > b0 and abs(bf - br) < 1e-12


def test_d71_atp_challenger_rf_shift_antisymmetry_gating_and_expiry() -> None:
    """D-71 RF_WT_GM_SRGM_DeL ATP-Challenger-only offset: antisymmetry, gating, direction & same-week expiry."""
    import pandas as pd

    t0_d = float((pd.Timestamp("2027-01-12") - pd.Timestamp("1970-01-01")).days)
    base_p = {
        "ridge_bt_overall": 0.15,
        "ridge_bt_hard": 0.0,
        "ridge_bt_var": 0.03,
        "ratings_as_of": "2027-01-12",
        "days_since_last": 2.0,
        "matches_7d": 1,
        "prev_retired": 0,
        "prev_match_3set": 0,
    }
    # Hot within-tournament games winner, uninflated by TB/BP luck
    p_hot = dict(
        base_p,
        rf_gm_mu=0.06, rf_gm_var=0.005,
        rf_sr_a=0.04, rf_sr_av=0.02, rf_sr_b=-0.04, rf_sr_bv=0.02,
        rf_deluck_tb_bp=-0.04, rf_wt_gm_res=0.08, rf_wt_days=t0_d,
    )
    # Lucky TB/BP overperformer, cold within-tournament games
    p_lucky = dict(
        base_p,
        rf_gm_mu=0.01, rf_gm_var=0.005,
        rf_sr_a=0.04, rf_sr_av=0.02, rf_sr_b=-0.04, rf_sr_bv=0.02,
        rf_deluck_tb_bp=+0.08, rf_wt_gm_res=-0.05, rf_wt_days=t0_d,
    )

    # 1. ATP Challenger ('C') within same tournament week -> positive edge + exact <1e-12 swap antisymmetry
    r_ab = ev7.price_v7_matchup(p_hot, p_lucky, tour="atp", surface="Hard", best_of=3, tourney_level="C", match_date="2027-01-14")
    r_ba = ev7.price_v7_matchup(p_lucky, p_hot, tour="atp", surface="Hard", best_of=3, tourney_level="C", match_date="2027-01-14")
    assert r_ab["challenger_rf_logit_shift"] > 0.25
    assert r_ab["p_win_1"] > 0.56
    assert abs(r_ab["challenger_rf_logit_shift"] + r_ba["challenger_rf_logit_shift"]) < 1e-12
    assert abs(r_ab["p_win_1"] + r_ba["p_win_1"] - 1.0) < 1e-12

    # 2. Within-tournament rf_wt_gm_res expires cleanly after >10 days (new event week)
    s_same_wk = ev7.compute_atp_challenger_rf_logit_shift(p_hot, p_lucky, tour="atp", surface="Hard", tourney_level="C", match_date="2027-01-14")
    s_next_mo = ev7.compute_atp_challenger_rf_logit_shift(p_hot, p_lucky, tour="atp", surface="Hard", tourney_level="C", match_date="2027-02-01")
    assert 0.0 < s_next_mo < s_same_wk - 0.10

    # 3. Strictly zero on ATP Main Tour, WTA Main, WTA 125K, and legacy dicts without rf_* columns
    for tr, lvl in (("atp", "A"), ("atp", "M"), ("atp", "G"), ("wta", "C"), ("wta", "P")):
        res = ev7.price_v7_matchup(p_hot, p_lucky, tour=tr, surface="Hard", best_of=3, tourney_level=lvl, match_date="2027-01-14")
        assert res["challenger_rf_logit_shift"] == 0.0
    assert ev7.compute_atp_challenger_rf_logit_shift(base_p, base_p, tour="atp", surface="Hard", tourney_level="C", match_date="2027-01-14") == 0.0


def test_atp_challenger_v5_antisymmetry_and_gating() -> None:
    """D-76: ATP Challengers v5 Ridge exact < 1e-12 antisymmetry, rising-teen lift, and strict Challenger-only gating."""
    base = {
        "ratings_as_of": "2027-01-02",
        "kal_mu": 0.15, "kal_var": 0.18, "kal_surf_hard": 0.18, "kal_surf_clay": 0.10, "kal_surf_grass": 0.12,
        "rf_gm_mu": 0.02, "rf_gm_var": 0.005, "rf_sr_a": 0.02, "rf_sr_av": 0.02, "rf_sr_b": -0.02, "rf_sr_bv": 0.02,
        "rf_deluck_tb_bp": 0.0, "rf_wt_gm_res": 0.04, "rf_wt_days": 20820.0,
        "days_since_last": 5.0, "matches_7d": 2.0, "prev_retired": 0.0, "prev_match_3set": 0.0,
        "ridge_bt_overall": 0.10, "ridge_bt_hard": 0.05, "ridge_bt_fast_delta": 0.01, "ridge_bt_var": 0.04,
        "ch5_has_state": 1.0,
        "ch5_ka_mu": 0.25, "ch5_ka_var": 0.20, "ch5_ka_hard": 0.28, "ch5_ka_clay": 0.15, "ch5_ka_grass": 0.18,
        "ch5_ks_mu": 0.10, "ch5_lpts": 5.6, "ch5_rk_mom90": 0.65, "ch5_rk_best": 5.6,
        "ch5_dob_days": 13900.0,  # ~19yo prodigy in Jan 2027 (epoch day ~20820)
        "ch5_n_prior": 45.0, "ch5_n_hard": 38.0, "ch5_n_clay": 5.0, "ch5_n_grass": 2.0,
        "ch5_m14": 4.0, "ch5_prev_ret": 0.0,
    }
    prodigy = dict(base)
    journeyman = dict(
        base,
        ch5_ka_mu=0.10, ch5_ka_hard=0.10, ch5_ks_mu=0.10,
        ch5_lpts=5.1, ch5_rk_mom90=-0.15, ch5_rk_best=5.9,
        ch5_dob_days=9400.0,  # ~31yo veteran
        ch5_n_prior=420.0, ch5_n_hard=120.0, ch5_n_clay=280.0,
        rf_wt_gm_res=-0.03, ch5_prev_ret=1.0,
    )

    # 1. Exact < 1e-12 P1 <-> P2 antisymmetry across all surfaces and rounds
    for surf in ("Hard", "Clay", "Grass"):
        for rnd in ("Q1", "R32", "SF"):
            l_ab = ev7.compute_atp_challenger_v5_logit(
                prodigy, journeyman, tour="atp", surface=surf, tourney_level="C", round_label=rnd, match_date="2027-01-05"
            )
            l_ba = ev7.compute_atp_challenger_v5_logit(
                journeyman, prodigy, tour="atp", surface=surf, tourney_level="C", round_label=rnd, match_date="2027-01-05"
            )
            assert l_ab is not None and l_ba is not None
            assert abs(l_ab + l_ba) < 1e-12
            p_ab = ev7.price_v7_matchup(
                prodigy, journeyman, tour="atp", surface=surf, tourney_level="C", round_label=rnd, match_date="2027-01-05"
            )
            p_ba = ev7.price_v7_matchup(
                journeyman, prodigy, tour="atp", surface=surf, tourney_level="C", round_label=rnd, match_date="2027-01-05"
            )
            assert p_ab["challenger_v5_applied"] is True
            assert p_ab["engine"] == "chall_v5_ridge"
            assert abs(p_ab["p_win_1"] + p_ba["p_win_1"] - 1.0) < 1e-12

    # 2. Rising hard-court prodigy strongly favored over aging clay journeyman on Hard
    pr_hard = ev7.price_v7_matchup(prodigy, journeyman, tour="atp", surface="Hard", tourney_level="C", match_date="2027-01-05")
    assert pr_hard["p_win_1"] > 0.65

    # 3. Strictly gated OFF on ATP Main Tour, WTA Main, WTA 125K, and legacy dicts without ch5_has_state
    for tr, lvl in (("atp", "A"), ("atp", "M"), ("atp", "G"), ("wta", "C"), ("wta", "P")):
        res = ev7.price_v7_matchup(prodigy, journeyman, tour=tr, surface="Hard", tourney_level=lvl, match_date="2027-01-05")
        assert res["challenger_v5_applied"] is False
        assert res["engine"] != "chall_v5_ridge"
    legacy = dict(prodigy, ch5_has_state=0.0)
    assert ev7.compute_atp_challenger_v5_logit(legacy, journeyman, tour="atp", surface="Hard", tourney_level="C") is None
