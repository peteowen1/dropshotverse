"""Unit tests for native 2-Level Set Dispersion & Hold Clutch inside derivative_markets_gh.py."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg


def test_2level_zero_override_matches_legacy_bit_for_bit() -> None:
    p = np.array([0.52, 0.72, 0.88, 0.31])
    bo = np.array([3, 3, 5, 5])
    spw = np.array([0.62, 0.64, 0.615, 0.65])
    tl = np.array([22.5, 21.5, 34.5, 37.5])
    hc = np.array([-1.5, -3.5, -5.5, 3.5])

    g0 = dmg.price_tennis_games_and_handicaps(
        p, total_line=tl, handicap_p1=hc, base_spw=spw, best_of=bo,
        sigma_sum_override=0.20, sigma_diff_override=0.16,
    )
    g1 = dmg.price_tennis_games_and_handicaps(
        p, total_line=tl, handicap_p1=hc, base_spw=spw, best_of=bo,
        sigma_sum_override=0.20, sigma_diff_override=0.16,
        sigma_diff_set_override=0.0, hold_shift_override=0.0,
    )
    for col in ("p_over_games", "p_cover_handicap", "exp_total_games", "exp_game_margin"):
        assert np.max(np.abs(g0[col].values - g1[col].values)) < 1e-12

    s0 = dmg.price_set_betting_from_match_prob(
        p, base_spw=spw, best_of=bo,
        sigma_sum_override=0.20, sigma_diff_override=0.16,
    )
    s1 = dmg.price_set_betting_from_match_prob(
        p, base_spw=spw, best_of=bo,
        sigma_sum_override=0.20, sigma_diff_override=0.16,
        sigma_diff_set_override=0.0, hold_shift_override=0.0,
    )
    for col in ("p_match", "p_straight_sets", "p_deciding_set", "exp_total_games"):
        assert np.max(np.abs(s0[col].values - s1[col].values)) < 1e-12


def test_2level_exact_p1_p2_symmetry_and_clay_bo5_physics() -> None:
    p = np.array([0.55, 0.78, 0.92, 0.22])
    bo = np.array([3, 3, 5, 5])
    spw = np.array([0.615, 0.618, 0.614, 0.620])
    tl = np.array([22.5, 21.5, 31.5, 35.5])
    hc = np.array([-1.5, -3.5, -6.5, 4.5])
    ss = np.array([0.20, 0.20, 0.14, 0.14])
    sdm = np.array([0.14, 0.14, 0.13, 0.13])
    sds = np.array([0.06, 0.06, 0.08, 0.08])

    g_ab = dmg.price_tennis_games_and_handicaps(
        p, total_line=tl, handicap_p1=hc, base_spw=spw, best_of=bo,
        sigma_sum_override=ss, sigma_diff_override=sdm, sigma_diff_set_override=sds,
        hold_shift_override=0.022,
    )
    g_ba = dmg.price_tennis_games_and_handicaps(
        1.0 - p, total_line=tl, handicap_p1=-hc, base_spw=spw, best_of=bo,
        sigma_sum_override=ss, sigma_diff_override=sdm, sigma_diff_set_override=sds,
        hold_shift_override=0.022,
    )
    assert np.max(np.abs(g_ab["p_over_games"].values - g_ba["p_over_games"].values)) < 1e-12
    assert np.max(np.abs(g_ab["p_cover_handicap"].values + g_ba["p_cover_handicap"].values - 1.0)) < 1e-12
    assert np.max(np.abs(g_ab["exp_total_games"].values - g_ba["exp_total_games"].values)) < 1e-10
    assert np.max(np.abs(g_ab["exp_game_margin"].values + g_ba["exp_game_margin"].values)) < 1e-10

    s_ab = dmg.price_set_betting_from_match_prob(
        p, base_spw=spw, best_of=bo,
        sigma_sum_override=ss, sigma_diff_override=sdm, sigma_diff_set_override=sds,
        hold_shift_override=0.022,
    )
    s_ba = dmg.price_set_betting_from_match_prob(
        1.0 - p, base_spw=spw, best_of=bo,
        sigma_sum_override=ss, sigma_diff_override=sdm, sigma_diff_set_override=sds,
        hold_shift_override=0.022,
    )
    assert np.max(np.abs(s_ab["p_match"].values + s_ba["p_match"].values - 1.0)) < 1e-9
    assert np.max(np.abs(s_ab["p_straight_sets"].values - s_ba["p_straight_sets"].values)) < 1e-12

    # Heavy Bo5 Clay favorite (p=0.92): 2-level set dispersion reduces over-confident 3-0 sweeps
    s_1l = dmg.price_set_betting_from_match_prob(
        0.92, base_spw=0.614, best_of=5,
        sigma_sum_override=0.115, sigma_diff_override=0.168, sigma_diff_set_override=0.0,
    )
    s_2l = dmg.price_set_betting_from_match_prob(
        0.92, base_spw=0.614, best_of=5,
        sigma_sum_override=0.140, sigma_diff_override=0.130, sigma_diff_set_override=0.080,
    )
    assert float(s_2l["p_straight_sets"].iloc[0]) < float(s_1l["p_straight_sets"].iloc[0])
    assert float(s_2l["exp_total_games"].iloc[0]) > float(s_1l["exp_total_games"].iloc[0])
