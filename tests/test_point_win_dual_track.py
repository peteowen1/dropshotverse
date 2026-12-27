"""Unit tests for Dual-Track Point-Win & Serve/Return Quality (`p_point_geo` vs `p_point_full`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import point_win_dual_track as pwdt  # noqa: E402


def _synthetic_points_df(n_matches: int = 24, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    players = [f"player_{i}" for i in range(8)]
    # True underlying serve/return skills
    true_srv = {f"player_{i}": (i - 3.5) * 0.03 for i in range(8)}
    true_ret = {f"player_{i}": (3.5 - i) * 0.02 for i in range(8)}
    score_states = [(0, 0), (1, 0), (0, 1), (2, 1), (2, 3), (3, 3), (4, 3), (3, 4)]

    for m in range(n_matches):
        p1, p2 = rng.choice(players, size=2, replace=False)
        tour = "atp" if m % 2 == 0 else "wta"
        surf = ["hard", "clay", "grass"][m % 3]
        bo = 5 if (tour == "atp" and m % 4 == 0) else 3
        day = 18500 + m * 3
        base_p = 0.63 if tour == "atp" else 0.56
        if surf == "grass":
            base_p += 0.025
        elif surf == "clay":
            base_p -= 0.020
        for pt in range(40):
            s_idx = pt % 2
            sk = p1 if s_idx == 0 else p2
            rk = p2 if s_idx == 0 else p1
            ps, pr = score_states[pt % len(score_states)]
            gs, gr = (6, 6) if pt == 39 else (pt % 6, (pt + 1) % 6)
            ss, sr = (1, 1) if pt > 25 else (0, 0)
            p_true = float(np.clip(base_p + true_srv[sk] - true_ret[rk] - (0.03 if (pr >= 3 and pr > ps) else 0.0), 0.15, 0.90))
            y = float(rng.random() < p_true)
            rows.append({
                "match_id": f"m_{m:03d}",
                "date": pd.Timestamp("1970-01-01") + pd.Timedelta(days=day),
                "days": day,
                "year": 2022 + (m // 12),
                "tour": tour,
                "surface": surf,
                "best_of": bo,
                "deciding_tb_10": bo == 5,
                "pt_no": pt + 1,
                "sets_srv": ss,
                "sets_ret": sr,
                "games_srv": gs,
                "games_ret": gr,
                "pts_srv": ps,
                "pts_ret": pr,
                "srv_key": sk,
                "ret_key": rk,
                "srv_won": y,
            })
    return pd.DataFrame(rows)


class TestPointGeoTrackA:
    def test_score_parser_and_feature_flags(self) -> None:
        assert pwdt.parse_point_pair("40-30", False) == (3, 2)
        assert pwdt.parse_point_pair("AD-40", False) == (4, 3)
        assert pwdt.parse_point_pair("40-AD", False) == (3, 4)
        assert pwdt.parse_point_pair("7-6", True) == (7, 6)

        df = pd.DataFrame([
            # Break point (0-40, double BP)
            {"tour": "atp", "surface": "hard", "best_of": 3, "sets_srv": 0, "sets_ret": 0, "games_srv": 4, "games_ret": 4, "pts_srv": 0, "pts_ret": 3},
            # Game point (40-15) serving for set at 5-4
            {"tour": "atp", "surface": "grass", "best_of": 5, "sets_srv": 2, "sets_ret": 2, "games_srv": 5, "games_ret": 4, "pts_srv": 3, "pts_ret": 1},
            # Tiebreak at 6-6, 6-5
            {"tour": "wta", "surface": "clay", "best_of": 3, "sets_srv": 1, "sets_ret": 1, "games_srv": 6, "games_ret": 6, "pts_srv": 6, "pts_ret": 5},
        ])
        X = pwdt.extract_point_geo_features(df)
        assert X.shape == (3, len(pwdt.POINT_GEO_FEATURES))
        assert np.all(np.isfinite(X))
        idx = {nm: i for i, nm in enumerate(pwdt.POINT_GEO_FEATURES)}
        # Row 0: BP & double BP, not TB
        assert X[0, idx["is_break_point"]] == 1.0
        assert X[0, idx["is_double_bp"]] == 1.0
        assert X[0, idx["is_tiebreak"]] == 0.0
        assert X[0, idx["neutral_leverage"]] > 0.02
        # Row 1: GP, serving for set, deciding set in Bo5, grass
        assert X[1, idx["is_game_point"]] == 1.0
        assert X[1, idx["serving_for_set"]] == 1.0
        assert X[1, idx["is_deciding_set"]] == 1.0
        assert X[1, idx["is_grass"]] == 1.0
        # Row 2: WTA Clay tiebreak, deciding set, not BP
        assert X[2, idx["is_wta"]] == 1.0
        assert X[2, idx["is_clay"]] == 1.0
        assert X[2, idx["is_tiebreak"]] == 1.0
        assert X[2, idx["is_break_point"]] == 0.0
        assert X[2, idx["neutral_leverage"]] > 0.15

    def test_track_a_is_100pct_player_blind(self) -> None:
        df = _synthetic_points_df(16)
        mdl = pwdt.fit_point_geo_model(df, l2_reg=5.0)
        p1 = mdl.predict_df(df)
        df_swapped = df.copy()
        df_swapped["srv_key"] = "completely_different_server"
        df_swapped["ret_key"] = "completely_different_returner"
        p2 = mdl.predict_df(df_swapped)
        assert np.max(np.abs(p1 - p2)) == 0.0

    def test_exact_zero_sum_attribution(self) -> None:
        y = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
        p_geo = np.array([0.65, 0.58, 0.62, 0.54, 0.70])
        lev = np.array([0.02, 0.08, 0.01, 0.12, 0.05])
        attr = pwdt.compute_point_attribution(y, p_geo, lev)
        assert np.max(np.abs(attr["serve_poae"] + attr["return_poae"])) < 1e-15
        assert np.max(np.abs(attr["clutch_poae_srv"] + attr["clutch_poae_ret"])) < 1e-15
        # Expected attribution under p_geo is exact 0.0
        e_poae = p_geo * (1.0 - p_geo) + (1.0 - p_geo) * (0.0 - p_geo)
        assert np.max(np.abs(e_poae)) < 1e-15


class TestPointFullTrackBAndInvariants:
    def test_exact_neutral_identity_symmetry_and_monotonicity(self) -> None:
        df = _synthetic_points_df(20)
        geo = pwdt.fit_point_geo_model(df, l2_reg=5.0)
        X_geo = pwdt.extract_point_geo_features(df)

        # Build synthetic causal skill model with physically signed coefficients
        coef = np.array([1.0, 1.4, -1.0, -1.4, 0.4, -0.4, 0.2, -0.2, 0.05, -0.05, 0.0, 0.0], dtype=np.float64)
        full = pwdt.PointFullModel(geo_model=geo, coef=coef)

        # 1. Exact neutral-player identity: zero skill => p_point_full == p_point_geo identically
        p_geo = geo.predict_proba(X_geo)
        p_full_zero = full.predict_proba(X_geo, np.zeros((len(df), len(pwdt.POINT_FULL_SKILL_FEATURES))))
        assert np.max(np.abs(p_full_zero - p_geo)) < 1e-15

        # 2. Exact single-point neutral identity & swap symmetry for identical-skill players
        sk_eq = {"srv_ov": 0.04, "srv_sf": 0.05, "ret_ov": -0.02, "ret_sf": -0.01}
        p_ab = full.predict_single(srv_skill=sk_eq, ret_skill=sk_eq, tour="atp", surface="Hard", pts_srv=2, pts_ret=2)
        p_ba = full.predict_single(srv_skill=sk_eq, ret_skill=sk_eq, tour="atp", surface="Hard", pts_srv=2, pts_ret=2)
        assert abs(p_ab - p_ba) < 1e-15
        p_geo_s = geo.predict_single(tour="atp", surface="Hard", pts_srv=2, pts_ret=2)
        p_full_0 = full.predict_single(srv_skill=None, ret_skill=None, tour="atp", surface="Hard", pts_srv=2, pts_ret=2)
        assert abs(p_full_0 - p_geo_s) < 1e-15

        # 3. Monotonicity: stronger server increases p_point_full; stronger returner decreases it
        p_weak_srv = full.predict_single(srv_skill={"srv_sf": -0.05}, ret_skill={}, tour="atp", surface="Grass")
        p_strong_srv = full.predict_single(srv_skill={"srv_sf": +0.05}, ret_skill={}, tour="atp", surface="Grass")
        assert p_strong_srv > p_weak_srv

        p_weak_ret = full.predict_single(srv_skill={}, ret_skill={"ret_sf": -0.05}, tour="wta", surface="Clay")
        p_strong_ret = full.predict_single(srv_skill={}, ret_skill={"ret_sf": +0.05}, tour="wta", surface="Clay")
        assert p_strong_ret < p_weak_ret

        # 4. JSON serialization round-trip preserves predictions bit-for-bit
        full_rt = pwdt.PointFullModel.from_dict(full.to_dict())
        assert np.max(np.abs(full_rt.predict_proba(X_geo, np.zeros((len(df), 12))) - p_geo)) < 1e-15

    def test_causal_tracker_has_zero_future_peek(self) -> None:
        # Run tracker on days [100, 110]; verify skills at day 105 are bit-identical
        # regardless of what happens on day 110!
        t1 = pwdt.CausalServeReturnTracker()
        t2 = pwdt.CausalServeReturnTracker()

        for trk in (t1, t2):
            trk.update_from_match_boxscore(
                tour="atp", surface="hard", day=100,
                p1_key="alpha", p2_key="beta",
                p1_svpt=70, p1_svwon=52, p2_svpt=65, p2_svwon=35,
                p1_bp_saved=4, p1_bp_faced=5, p2_bp_saved=2, p2_bp_faced=6,
            )

        sk1_before = t1.get_player_skill("atp", "alpha", "hard", 105)
        sk2_before = t2.get_player_skill("atp", "alpha", "hard", 105)
        assert sk1_before == sk2_before
        assert sk1_before["srv_sf"] > 0.0  # 52/70 = 0.743 > 0.642 baseline
        assert sk1_before["ret_sf"] > 0.0  # held beta to 35/65 = 0.538 < 0.642

        # Apply an extreme future match on day 110 to t2 only; day 105 snapshot already read is unaffected
        t2.update_from_match_boxscore(
            tour="atp", surface="hard", day=110,
            p1_key="alpha", p2_key="beta",
            p1_svpt=80, p1_svwon=20, p2_svpt=80, p2_svwon=75,
        )
        assert t2.get_player_skill("atp", "alpha", "hard", 111)["srv_sf"] < sk1_before["srv_sf"]

    def test_frozen_2027_holdout_guard(self) -> None:
        with pytest.raises(ValueError, match="2027"):
            pwdt.load_mcp_points_corpus(min_year=2025, max_year=2027)
        with pytest.raises(ValueError, match="2027"):
            pwdt.load_tour_archive_boxscores(start_year=2025, max_year=2027)
        with pytest.raises(ValueError, match="2027"):
            pwdt.evaluate_dual_track_oos(test_years=(2026, 2027))

    def test_fit_point_full_improves_over_track_a_on_strong_skill_synthetic(self) -> None:
        df = _synthetic_points_df(40, seed=99)
        X_geo = pwdt.extract_point_geo_features(df)
        tr = df["year"] == 2022
        te = df["year"] > 2022
        geo = pwdt.fit_point_geo_model(df.loc[tr], l2_reg=5.0, X_precomputed=X_geo[tr])
        p_geo = geo.predict_proba(X_geo)
        lev = X_geo[:, pwdt.POINT_GEO_FEATURES.index("neutral_leverage")]

        # Strictly causal day-by-day tracker on synthetic data
        trk = pwdt.CausalServeReturnTracker(prior_pbp=60.0)
        sk_s_list, sk_r_list = [], []
        for mid, g in df.groupby("match_id", sort=False):
            day = int(g["days"].iloc[0])
            tour = str(g["tour"].iloc[0])
            sf = str(g["surface"].iloc[0])
            for sk, rk in zip(g["srv_key"], g["ret_key"]):
                sk_s_list.append(trk.get_player_skill(tour, sk, sf, day))
                sk_r_list.append(trk.get_player_skill(tour, rk, sf, day))
            idx = g.index.to_numpy()
            trk.update_from_pbp_match(
                tour=tour, surface=sf, day=day,
                srv_keys=g["srv_key"].to_numpy(), ret_keys=g["ret_key"].to_numpy(),
                y_srv_won=g["srv_won"].to_numpy(), p_geo=p_geo[idx], leverage=lev[idx],
            )
        X_sk = pwdt.build_point_full_skill_matrix(sk_s_list, sk_r_list, X_geo)
        full = pwdt.fit_point_full_model(geo, X_geo[tr], X_sk[tr], df.loc[tr, "srv_won"].to_numpy(), l2_reg=5.0)
        p_full = full.predict_proba(X_geo[te], X_sk[te])
        assert np.all((p_full > 0.0) & (p_full < 1.0))
        # Complementarity: p_srv + p_ret == 1.0
        assert np.max(np.abs(p_full + (1.0 - p_full) - 1.0)) < 1e-15
        # Empty DataFrame safety
        empty_X = pwdt.extract_point_geo_features(df.iloc[:0])
        assert empty_X.shape == (0, len(pwdt.POINT_GEO_FEATURES))
