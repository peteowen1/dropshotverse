"""Unit tests for 2027 Grand Slam & Year-End #1 Futures Pricer."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import age_decay_projection as adp
import price_2027_slam_futures as psf


def test_bo3_to_bo5_symmetry_fixed_points_and_monotonicity() -> None:
    """BO3 -> BO5 conversion is exact, antisymmetric, strictly monotonic, and amplifies favorites."""
    # Exact fixed points
    assert abs(psf.bo3_to_bo5(0.0) - 0.0) < 1e-15
    assert abs(psf.bo3_to_bo5(0.5) - 0.5) < 1e-15
    assert abs(psf.bo3_to_bo5(1.0) - 1.0) < 1e-15

    # Exact analytical check at single-set win probability q = 0.70
    q = 0.70
    p3_exact = (q ** 2) * (3.0 - 2.0 * q)  # 0.784
    p5_exact = (q ** 3) * (10.0 - 15.0 * q + 6.0 * (q ** 2))  # 0.83692
    assert abs(psf.bo3_to_bo5(p3_exact) - p5_exact) < 1e-14

    # Grid checks: exact antisymmetry, monotonicity, favorite amplification (scalar + vectorized)
    grid = np.linspace(0.01, 0.99, 99)
    p5_vec = psf.bo3_to_bo5(grid)
    p5_rev = psf.bo3_to_bo5(1.0 - grid)
    assert np.max(np.abs(p5_vec + p5_rev - 1.0)) < 1e-12
    assert np.all(np.diff(p5_vec) > 0.0)

    # Favorites strictly stronger in BO5 than BO3; underdogs strictly weaker
    fav = grid > 0.5 + 1e-9
    dog = grid < 0.5 - 1e-9
    assert np.all(p5_vec[fav] > grid[fav])
    assert np.all(p5_vec[dog] < grid[dog])

    # Scalar matches vectorized
    for p in (0.15, 0.37, 0.5, 0.63, 0.88):
        assert abs(psf.bo3_to_bo5(p) - float(psf.bo3_to_bo5(np.array([p]))[0])) < 1e-15


def test_horizon_zero_identity_and_sigma_scaling() -> None:
    """Horizon 0 returns exact surface-blended Elo with sigma_h == 0; 12m matches project_12m_futures_elo."""
    for tour in ("atp", "wta"):
        for age in (19.5, 28.0, 39.5, None):
            elo_proj, sig0 = psf.project_horizon_elo(
                2400.0, age, tour=tour, h_months=0.0, elo_surface=2200.0
            )
            assert abs(elo_proj - 2300.0) < 1e-12
            assert sig0 == 0.0

            # Overall only (elo_surface=None) at h=0 is exact identity
            elo_o, sig_o = psf.project_horizon_elo(2350.0, age, tour=tour, h_months=0.0)
            assert abs(elo_o - 2350.0) < 1e-12
            assert sig_o == 0.0

            # At h=12m matches project_12m_futures_elo exactly and sigma_h == sigma_12m
            e12, s12 = psf.project_horizon_elo(2350.0, age, tour=tour, h_months=12.0)
            expected_e12 = adp.project_12m_futures_elo(2350.0, age, tour=tour, horizon_yr=1.0)
            assert abs(e12 - expected_e12) < 1e-10
            assert abs(s12 - psf.SIGMA_12M_BY_TOUR[tour]) < 1e-12

            # Square-root uncertainty growth: sigma(h) == sigma_12m * sqrt(h / 12)
            for h in (1.5, 5.5, 7.0, 8.5, 11.0, 18.0):
                _, sh = psf.project_horizon_elo(2350.0, age, tour=tour, h_months=h)
                assert abs(sh - psf.SIGMA_12M_BY_TOUR[tour] * math.sqrt(h / 12.0)) < 1e-12


def test_veteran_vs_youth_horizon_drift_direction() -> None:
    """Youth strictly out-projects peak and veteran across horizons; veteran declines monotonically."""
    start_elo = 2250.0
    horizons = (1.5, 5.5, 7.0, 8.5, 11.0, 15.0)

    for tour in ("atp", "wta"):
        vet_series = []
        gap_series = []
        for h in horizons:
            e_youth, _ = psf.project_horizon_elo(start_elo, 20.0, tour=tour, h_months=h)
            e_peak, _ = psf.project_horizon_elo(start_elo, 28.5, tour=tour, h_months=h)
            e_nodob, _ = psf.project_horizon_elo(start_elo, None, tour=tour, h_months=h)
            e_vet, _ = psf.project_horizon_elo(start_elo, 39.5, tour=tour, h_months=h)

            assert e_youth > e_peak > e_vet, f"{tour} h={h}: expected youth > peak > vet"
            assert e_youth > e_nodob > e_vet, f"{tour} h={h}: missing DOB must sit between youth and vet"
            vet_series.append(e_vet)
            gap_series.append(e_youth - e_vet)

        # Veteran declines strictly with horizon; youth-minus-veteran spread grows strictly
        for v0, v1 in zip(vet_series, vet_series[1:]):
            assert v1 < v0
        for g0, g1 in zip(gap_series, gap_series[1:]):
            assert g1 > g0

        # Djokovic-like 39.5yo ATP veteran drops substantially over 11 months
        if tour == "atp":
            assert (vet_series[4] - start_elo) < -50.0


def test_seeded_128_bracket_structure_and_probability_sums() -> None:
    """128-draw bracket respects exact 32-seed Grand Slam structure and exact probability conservation."""
    n_players = 128
    rng = np.random.default_rng(777)
    seed_order = np.arange(n_players, dtype=np.int32)
    brackets = psf.build_seeded_brackets(n_players, seed_order, n_trials=200, rng=rng)

    assert brackets.shape == (200, 128)
    # Every trial is a valid permutation of 0..127
    sorted_rows = np.sort(brackets, axis=1)
    assert np.all(sorted_rows == np.arange(128)[None, :])

    # Seed 1 always slot 0 (top half), Seed 2 always slot 127 (bottom half) -> opposite halves
    assert np.all(brackets[:, 0] == 0)
    assert np.all(brackets[:, 127] == 1)

    # Seeds 3 & 4 (indices 2, 3) always sit in opposite halves
    pos_s3 = np.where(brackets == 2)[1]
    pos_s4 = np.where(brackets == 3)[1]
    assert np.all((pos_s3 < 64) != (pos_s4 < 64))

    # Seeds 5..8 (indices 4..7) always occupy the 4 distinct 32-slot quarters
    for trial in range(50):
        quarters = {int(np.where(brackets[trial] == p)[0][0]) // 32 for p in (4, 5, 6, 7)}
        assert quarters == {0, 1, 2, 3}

    # Probability conservation on synthetic 128-player field (both BO5 and BO3)
    elos = np.linspace(2550.0, 1850.0, n_players)
    elos[0] = 2620.0  # Clear #1 favorite
    sigmas = np.full(n_players, 45.0)
    sims = {}
    for best_of in (5, 3):
        sim = psf.simulate_slam_mc(elos, sigmas, best_of=best_of, n_trials=4000, rng_seed=99)
        sims[best_of] = sim
        assert abs(float(sim["win_prob"].sum()) - 1.0) < 1e-12
        assert abs(float(sim["final_prob"].sum()) - 2.0) < 1e-12
        assert abs(float(sim["semi_prob"].sum()) - 4.0) < 1e-12
        assert abs(float(sim["qf_prob"].sum()) - 8.0) < 1e-12
        assert np.all(sim["win_prob"] >= 0.0)
        assert np.all(sim["win_prob"] <= sim["final_prob"] + 1e-12)
        assert np.all(sim["final_prob"] <= sim["semi_prob"] + 1e-12)
        assert np.all(sim["semi_prob"] <= sim["qf_prob"] + 1e-12)
        # Clear #1 favorite has far higher title odds than uniform 1/128 and bottom seed
        assert sim["win_prob"][0] > 0.15
        assert sim["win_prob"][0] > sim["win_prob"][-1]
    # BO5 amplifies favorite title probability vs BO3 on identical ratings & seeds
    assert sims[5]["win_prob"][0] > sims[3]["win_prob"][0]

    # Year-End #1 probability conservation
    ye = psf.simulate_year_end_no1_mc(elos, sigmas, n_trials=4000, rng_seed=99)
    assert abs(float(ye["win_prob"].sum()) - 1.0) < 1e-12
    assert abs(float(ye["top2_prob"].sum()) - 2.0) < 1e-12
    assert abs(float(ye["top4_prob"].sum()) - 4.0) < 1e-12


def test_deterministic_seed_reproducibility() -> None:
    """Identical RNG seeds produce bit-for-bit identical Monte Carlo outputs."""
    elos = np.linspace(2500.0, 1900.0, 128)
    sigmas = np.full(128, 50.0)

    r1 = psf.simulate_slam_mc(elos, sigmas, best_of=5, n_trials=1500, rng_seed=202701)
    r2 = psf.simulate_slam_mc(elos, sigmas, best_of=5, n_trials=1500, rng_seed=202701)
    for k in ("win_prob", "final_prob", "semi_prob", "qf_prob"):
        assert np.array_equal(r1[k], r2[k])

    y1 = psf.simulate_year_end_no1_mc(elos, sigmas, n_trials=1500, rng_seed=202701)
    y2 = psf.simulate_year_end_no1_mc(elos, sigmas, n_trials=1500, rng_seed=202701)
    for k in ("win_prob", "top2_prob", "top4_prob"):
        assert np.array_equal(y1[k], y2[k])
