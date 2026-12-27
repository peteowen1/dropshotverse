"""Unit tests for scoreboard-only ``wp_neutral``, ``wpa_neutral``, and ``wp_full``."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inmatch_seeding  # noqa: E402
from wp_neutral import (  # noqa: E402
    SURFACE_SERVE_AVG,
    TOUR_SERVE_AVG,
    resolve_neutral_serve_prob,
    wp_full,
    wp_neutral,
    wpa_neutral,
    wpa_neutral_sequence,
)


class TestSymmetryAndAntisymmetry:
    @pytest.mark.parametrize("tour", ["atp", "wta"])
    @pytest.mark.parametrize("surface", [None, "Hard", "Clay", "Grass"])
    @pytest.mark.parametrize("best_of", [3, 5])
    @pytest.mark.parametrize("deciding_tb_10", [False, True])
    @pytest.mark.parametrize("p1_serves", [True, False])
    def test_opening_state_is_exact_half(
        self, tour: str, surface: str | None, best_of: int,
        deciding_tb_10: bool, p1_serves: bool,
    ) -> None:
        p = wp_neutral(
            0, 0, 0, 0, p1_serves, best_of=best_of,
            tour=tour, surface=surface, deciding_tb_10=deciding_tb_10,
        )
        assert abs(p - 0.5) < 1e-12

    @pytest.mark.parametrize(
        "s1,s2,g1,g2,p1_srv,pt1,pt2,bo,tb10",
        [
            (0, 0, 3, 2, True, 2, 1, 3, False),
            (1, 0, 4, 4, False, 3, 4, 3, False),
            (1, 1, 5, 4, True, 3, 2, 3, True),
            (1, 1, 6, 6, True, 5, 3, 3, True),
            (1, 1, 6, 6, False, 8, 7, 3, True),
            (2, 1, 5, 5, True, 0, 3, 5, False),
            (2, 2, 6, 6, True, 9, 8, 5, True),
            (0, 2, 1, 4, False, 1, 3, 5, True),
        ],
    )
    def test_exact_player_swap_antisymmetry(
        self, s1: int, s2: int, g1: int, g2: int,
        p1_srv: bool, pt1: int, pt2: int, bo: int, tb10: bool,
    ) -> None:
        p_fwd = wp_neutral(
            s1, s2, g1, g2, p1_srv, best_of=bo, points1=pt1, points2=pt2,
            tour="atp", surface="Hard", deciding_tb_10=tb10,
        )
        p_rev = wp_neutral(
            s2, s1, g2, g1, not p1_srv, best_of=bo, points1=pt2, points2=pt1,
            tour="atp", surface="Hard", deciding_tb_10=tb10,
        )
        assert abs((p_fwd + p_rev) - 1.0) < 1e-10


class TestMonotonicity:
    def test_strictly_increasing_in_points_within_game(self) -> None:
        # Server going 0-0 -> 15-0 -> 30-0 -> 40-0
        vals = [
            wp_neutral(0, 0, 2, 2, True, best_of=3, points1=pt, points2=0, tour="atp", surface="Hard")
            for pt in (0, 1, 2, 3)
        ]
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))

        # Server falling behind 0-0 -> 0-15 -> 0-30 -> 0-40
        vals_dn = [
            wp_neutral(0, 0, 2, 2, True, best_of=3, points1=0, points2=pt, tour="atp", surface="Hard")
            for pt in (0, 1, 2, 3)
        ]
        assert all(vals_dn[i] > vals_dn[i + 1] for i in range(len(vals_dn) - 1))

    def test_strictly_increasing_in_games_and_sets(self) -> None:
        g_vals = [
            wp_neutral(0, 0, g, 2, True, best_of=3, tour="wta", surface="Clay")
            for g in (0, 1, 2, 3, 4, 5)
        ]
        assert all(g_vals[i] < g_vals[i + 1] for i in range(len(g_vals) - 1))

        # Bo5 sets: 0-2 < 0-1 < 0-0 < 1-0 < 2-0
        s_states = [(0, 2), (0, 1), (0, 0), (1, 0), (2, 0)]
        s_vals = [
            wp_neutral(s1, s2, 0, 0, True, best_of=5, tour="atp", surface="Grass")
            for s1, s2 in s_states
        ]
        assert all(s_vals[i] < s_vals[i + 1] for i in range(len(s_vals) - 1))

    def test_on_serve_vs_break_up_monotonicity(self) -> None:
        # At 4-3 in Set 1: if P1 serves (already up a break), P1 >> 0.5;
        # if P2 serves (on serve), P1 is only slightly > 0.5 (actually 0.5 at even games,
        # and at 4-3 P2 serving P1 holds the serve lead only if serving next -> wait:
        # 4-3 P1 serving = up a break! 4-3 P2 serving = on serve!)
        p_up_break = wp_neutral(0, 0, 4, 3, True, best_of=3, tour="atp", surface="Hard")
        p_on_serve = wp_neutral(0, 0, 4, 3, False, best_of=3, tour="atp", surface="Hard")
        assert p_up_break > p_on_serve > 0.5


class TestBoundariesAndFormats:
    def test_terminal_match_boundaries(self) -> None:
        # Bo3 match already won / lost
        assert wp_neutral(2, 0, 0, 0, True, best_of=3) == 1.0
        assert wp_neutral(2, 1, 0, 0, False, best_of=3) == 1.0
        assert wp_neutral(0, 2, 0, 0, True, best_of=3) == 0.0
        assert wp_neutral(1, 2, 0, 0, False, best_of=3) == 0.0
        # Bo5 match already won / lost
        assert wp_neutral(3, 2, 0, 0, True, best_of=5) == 1.0
        assert wp_neutral(2, 3, 0, 0, False, best_of=5) == 0.0

    def test_bo3_vs_bo5_one_set_lead_exact_closed_form(self) -> None:
        # With equal skill, each fresh set is won with prob 0.5.
        # Up 1-0 in Bo3: P1 needs 1 of next 2 sets -> 1 - 0.5^2 = 0.75 exactly.
        # Up 1-0 in Bo5: P1 needs 2 of next 4 sets -> 1 - (1 + 4)/16 = 11/16 = 0.6875 exactly.
        # Up 2-0 in Bo5: P1 needs 1 of next 3 sets -> 1 - 0.5^3 = 0.875 exactly.
        p_bo3_10 = wp_neutral(1, 0, 0, 0, True, best_of=3, tour="atp", surface="Hard")
        p_bo5_10 = wp_neutral(1, 0, 0, 0, True, best_of=5, tour="atp", surface="Hard")
        p_bo5_20 = wp_neutral(2, 0, 0, 0, True, best_of=5, tour="atp", surface="Hard")
        assert abs(p_bo3_10 - 0.75) < 1e-12
        assert abs(p_bo5_10 - 0.6875) < 1e-12
        assert abs(p_bo5_20 - 0.875) < 1e-12
        assert p_bo3_10 > p_bo5_10  # 1-set lead is bigger in Bo3 than Bo5

    def test_10pt_slam_deciding_tiebreak_vs_7pt(self) -> None:
        # At 6-6 in deciding set (2-2 in Bo5), score 6-4:
        # Under 7-pt TB, 6-4 is DOUBLE MATCH POINT (high WP, >0.88).
        # Under 10-pt Slam TB, 6-4 is only 2 pts ahead with 4 more needed (lower WP, ~0.755).
        p_7pt = wp_neutral(
            2, 2, 6, 6, True, best_of=5, points1=6, points2=4,
            tour="atp", surface="Hard", deciding_tb_10=False,
        )
        p_10pt = wp_neutral(
            2, 2, 6, 6, True, best_of=5, points1=6, points2=4,
            tour="atp", surface="Hard", deciding_tb_10=True,
        )
        assert p_7pt > 0.88
        assert 0.60 < p_10pt < 0.80
        assert p_7pt > p_10pt + 0.12

        # At 7-5 in deciding-set 10-pt TB, match is NOT over (< 1.0), whereas 7-pt TB IS won (= 1.0)!
        assert wp_neutral(2, 2, 6, 6, True, best_of=5, points1=7, points2=5, deciding_tb_10=False) == 1.0
        p_10pt_75 = wp_neutral(2, 2, 6, 6, True, best_of=5, points1=7, points2=5, deciding_tb_10=True)
        assert 0.60 < p_10pt_75 < 0.90

        # At 10-8 in deciding-set 10-pt TB, match IS won (= 1.0); at 9-9 it is exact 0.500.
        assert wp_neutral(2, 2, 6, 6, True, best_of=5, points1=10, points2=8, deciding_tb_10=True) == 1.0
        assert abs(
            wp_neutral(2, 2, 6, 6, True, best_of=5, points1=9, points2=9, deciding_tb_10=True) - 0.5
        ) < 1e-12

        # Non-deciding set (0-0 in Bo5) STILL uses 7-pt TB even when deciding_tb_10=True!
        p_set1_tb_win = wp_neutral(0, 0, 6, 6, True, best_of=5, points1=7, points2=5, deciding_tb_10=True)
        p_set1_up10 = wp_neutral(1, 0, 0, 0, True, best_of=5, deciding_tb_10=True)
        assert abs(p_set1_tb_win - p_set1_up10) < 1e-12

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="best_of"):
            wp_neutral(0, 0, 0, 0, True, best_of=7)
        with pytest.raises(ValueError, match="non-negative"):
            wp_neutral(-1, 0, 0, 0, True, best_of=3)
        with pytest.raises(ValueError, match="p_srv_avg"):
            resolve_neutral_serve_prob(p_srv_avg=1.0)
        with pytest.raises(ValueError, match="Unknown tour"):
            resolve_neutral_serve_prob(tour="itf_unknown")


class TestWpaNeutralAndDualTrack:
    @pytest.mark.parametrize(
        "s1,s2,g1,g2,p1_srv,pt1,pt2,bo,tb10",
        [
            (0, 0, 0, 0, True, 0, 0, 3, False),
            (0, 0, 4, 4, False, 2, 3, 3, False),
            (1, 1, 5, 4, True, 3, 3, 3, False),
            (1, 1, 6, 6, True, 5, 5, 3, True),
            (2, 2, 6, 6, False, 8, 9, 5, True),
            (2, 1, 5, 4, True, 3, 2, 5, True),
        ],
    )
    def test_zero_sum_and_exact_martingale(
        self, s1: int, s2: int, g1: int, g2: int,
        p1_srv: bool, pt1: int, pt2: int, bo: int, tb10: bool,
    ) -> None:
        p_srv = SURFACE_SERVE_AVG[("atp", "hard")]
        r_win = wpa_neutral(
            s1, s2, g1, g2, p1_srv, True, best_of=bo, points1=pt1, points2=pt2,
            p_srv_avg=p_srv, deciding_tb_10=tb10,
        )
        r_los = wpa_neutral(
            s1, s2, g1, g2, p1_srv, False, best_of=bo, points1=pt1, points2=pt2,
            p_srv_avg=p_srv, deciding_tb_10=tb10,
        )
        # Zero-sum conservation
        assert abs(r_win["wpa_p1"] + r_win["wpa_p2"]) < 1e-15
        assert abs(r_los["wpa_p1"] + r_los["wpa_p2"]) < 1e-15
        # Winning point increases WP, losing decreases WP
        assert r_win["wpa_p1"] > 0.0
        assert r_los["wpa_p1"] < 0.0
        assert abs((r_win["wpa_p1"] - r_los["wpa_p1"]) - r_win["leverage"]) < 1e-12
        # Exact martingale under p_srv: E[wpa_p1] == 0
        p_p1_pt = p_srv if p1_srv else (1.0 - p_srv)
        exp_wpa = p_p1_pt * r_win["wpa_p1"] + (1.0 - p_p1_pt) * r_los["wpa_p1"]
        assert abs(exp_wpa) < 1e-10

    def test_wpa_neutral_sequence_telescopes_over_match(self) -> None:
        # Simulate a full straight-sets 6-0, 6-0 Bo3 match (48 consecutive points won by P1)
        pts = []
        s1 = s2 = g1 = g2 = pt1 = pt2 = 0
        p1_srv = True
        for _ in range(48):
            pts.append({
                "sets1": s1, "sets2": s2, "games1": g1, "games2": g2,
                "p1_serves": p1_srv, "points1": pt1, "points2": pt2,
                "p1_won_point": True,
            })
            pt1 += 1
            if pt1 == 4:
                pt1 = 0
                g1 += 1
                p1_srv = not p1_srv
                if g1 == 6:
                    g1 = 0
                    s1 += 1
        out = wpa_neutral_sequence(pts, best_of=3, tour="wta", surface="Hard")
        assert len(out) == 48
        assert abs(out[0]["wp_before"] - 0.5) < 1e-12
        assert abs(out[-1]["wp_after"] - 1.0) < 1e-12
        # Exact telescoping sum from 0.500 to 1.000 -> total WPA = +0.500
        assert abs(sum(r["wpa_p1"] for r in out) - 0.5) < 1e-10
        assert abs(sum(r["wpa_p2"] for r in out) + 0.5) < 1e-10

    def test_dual_track_exports_and_wp_full_coherence(self) -> None:
        # Re-exported cleanly from inmatch_seeding alongside seeded_probability
        assert inmatch_seeding.wp_neutral is wp_neutral
        assert inmatch_seeding.wpa_neutral is wpa_neutral
        assert inmatch_seeding.wp_full is wp_full

        # When pre-match p_pre == 0.5, wp_full == wp_neutral identically
        n_val = wp_neutral(1, 0, 3, 2, True, best_of=3, points1=2, points2=1, tour="atp", surface="Hard")
        f_eq = wp_full(0.5, 1, 0, 3, 2, True, best_of=3, points1=2, points2=1, tour="atp", surface="Hard")
        assert abs(f_eq - n_val) < 1e-12

        # Heavy favourite (p_pre = 0.85) has wp_full > wp_neutral at 0-0 and mid-match,
        # while wp_neutral remains strictly player-agnostic (0.500 at 0-0).
        f_fav_0 = wp_full(0.85, 0, 0, 0, 0, True, best_of=3, tour="atp", surface="Hard")
        assert abs(f_fav_0 - 0.85) < 0.005
        f_fav_mid = wp_full(0.85, 0, 0, 3, 3, True, best_of=3, tour="atp", surface="Hard")
        n_mid = wp_neutral(0, 0, 3, 3, True, best_of=3, tour="atp", surface="Hard")
        assert f_fav_mid > n_mid + 0.25
        # Surface averages resolve properly
        assert resolve_neutral_serve_prob("atp", "Grass") > resolve_neutral_serve_prob("atp", "Clay")
        assert resolve_neutral_serve_prob("wta", None) == TOUR_SERVE_AVG["wta"]
