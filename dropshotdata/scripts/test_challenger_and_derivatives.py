"""Unit tests for challenger_serve_priors.py and derivative_markets_gh.py."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import challenger_serve_priors as csp
import derivative_markets_gh as dmg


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


if __name__ == "__main__":
    test_derivatives_conservation_and_symmetry()
    test_challenger_serve_priors_causal()
    print("test_challenger_and_derivatives.py: ALL TESTS PASSED!")
