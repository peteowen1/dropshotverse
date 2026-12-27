"""Unit tests for Task 2 strictly causal pre-match features and antisymmetric Ridge evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_task2_pinnacle_betfair as ev2  # noqa: E402
import prematch_causal_features as pcf  # noqa: E402


def test_venue_geo_lookup_continents_and_timezones() -> None:
    assert pcf.lookup_venue_geo("Australian Open") == ("OC", 11.0)
    assert pcf.lookup_venue_geo("Wimbledon") == ("EU", 1.0)
    assert pcf.lookup_venue_geo("Us Open") == ("NA", -4.0)
    assert pcf.lookup_venue_geo("Tokyo") == ("AS", 9.0)
    assert pcf.lookup_venue_geo("Dubai") == ("ME", 4.0)
    assert pcf.lookup_venue_geo("Buenos Aires") == ("SA", -3.0)
    cont, tz = pcf.lookup_venue_geo("Unknown Exhibition")
    assert cont == "UNK" and np.isnan(tz)


def test_parse_score_details_deciders_5setters_tiebreaks_and_ret() -> None:
    s_straight = pcf.parse_score_details("6-3 6-4", 3)
    assert s_straight["total_sets"] == 2
    assert s_straight["total_games"] == 19
    assert s_straight["went_distance"] == 0
    assert s_straight["is_5setter"] == 0
    assert s_straight["tb_won_w"] == 0 and s_straight["tb_won_l"] == 0

    s_dec3 = pcf.parse_score_details("7-6(5) 4-6 7-6(3)", 3)
    assert s_dec3["total_sets"] == 3
    assert s_dec3["went_distance"] == 1
    assert s_dec3["is_5setter"] == 0
    assert s_dec3["tb_won_w"] == 2 and s_dec3["tb_won_l"] == 0

    s_5s = pcf.parse_score_details("6-4 3-6 7-6(4) 6-7(2) 6-4", 5)
    assert s_5s["total_sets"] == 5
    assert s_5s["went_distance"] == 1
    assert s_5s["is_5setter"] == 1
    assert s_5s["tb_won_w"] == 1 and s_5s["tb_won_l"] == 1

    s_ret = pcf.parse_score_details("6-4 2-1 RET", 3)
    assert s_ret["is_ret"] == 1 and s_ret["is_wo"] == 0 and s_ret["went_distance"] == 0

    s_wo = pcf.parse_score_details("W/O", 3)
    assert s_wo["is_wo"] == 1 and s_wo["total_sets"] == 0


def test_market_free_and_frozen_2027_guard() -> None:
    forbidden = ("odds", "mkt", "market", "pinnacle", "betfair", "ps_", "bf_")
    for col in pcf.ALL_TASK2_NEW_COLS:
        cl = col.lower()
        for pat in forbidden:
            assert pat not in cl, f"Forbidden market substring {pat!r} in {col!r}"

    with pytest.raises(ValueError, match="2027"):
        pcf.build_task2_causal_features(start_year=2025, end_year=2027)


def test_expanding_ridge_exact_orientation_antisymmetry() -> None:
    rng = np.random.default_rng(7)
    n_tr, n_te = 2200, 40
    # Synthetic 2-year dataset (year 2019 train, year 2020 test)
    df = pd.DataFrame({
        "year": np.concatenate([np.full(n_tr, 2019), np.full(n_te, 2020)]),
        "L_v6": rng.normal(0.0, 1.0, n_tr + n_te),
        "L_m3": rng.normal(0.0, 1.0, n_tr + n_te),
        **{c: rng.normal(0.0, 1.0, n_tr + n_te) for c in ev2.AUX_LEAN},
        "travel_tz_shift_diff": rng.normal(0.0, 1.0, n_tr + n_te),
        "b2b_decider_diff": rng.normal(0.0, 1.0, n_tr + n_te),
    })
    p_true = ev2._sig(0.7 * df["L_v6"].to_numpy() + 0.3 * df["L_m3"].to_numpy() - 0.1 * df["travel_tz_shift_diff"].to_numpy())
    df["y"] = (rng.random(len(df)) < p_true).astype(float)

    # Swap Side A <-> Side B on test rows
    df_flip = df.copy()
    te_mask = df_flip["year"] == 2020
    for c in ["L_v6", "L_m3", *ev2.AUX_LEAN, "travel_tz_shift_diff", "b2b_decider_diff"]:
        df_flip.loc[te_mask, c] = -df_flip.loc[te_mask, c]

    p_ab, _ = ev2.fit_predict_expanding_ridge(df, ["travel_tz_shift_diff", "b2b_decider_diff"], lam_ext=500.0)
    p_ba, _ = ev2.fit_predict_expanding_ridge(df_flip, ["travel_tz_shift_diff", "b2b_decider_diff"], lam_ext=500.0)
    assert np.max(np.abs((p_ab[te_mask] + p_ba[te_mask]) - 1.0)) < 1e-12
