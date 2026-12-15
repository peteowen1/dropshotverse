"""Unit and anti-leakage tests for the causal base-layer tennis feature pipeline and B5 head."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = REPO_ROOT / "scripts" / "autoresearch"
if str(AR_DIR) not in sys.path:
    sys.path.insert(0, str(AR_DIR))

import build_base_layer_features as bbl  # noqa: E402
import candidate as cand  # noqa: E402


def test_barnett_clarke_symmetry_and_identities() -> None:
    assert abs(bbl.p_hold_exact(0.5) - 0.5) < 1e-12
    assert bbl.p_hold_exact(0.65) > 0.80
    assert abs(bbl.p_tiebreak_exact(0.60, 0.60, target=7) - 0.5) < 1e-12
    assert abs(bbl.p_set_exact(0.62, 0.62) - 0.5) < 1e-12

    for bo in (3, 5):
        l_ab = bbl.p_match_logit_exact(0.66, 0.61, best_of=bo)
        l_ba = bbl.p_match_logit_exact(0.61, 0.66, best_of=bo)
        assert l_ab > 0.0
        assert abs(l_ab + l_ba) < 1e-10
    # Bo5 amplifies skill advantage over Bo3
    assert bbl.p_match_logit_exact(0.66, 0.61, best_of=5) > bbl.p_match_logit_exact(0.66, 0.61, best_of=3)


def test_venue_environment_lookup() -> None:
    elev, ind, carry = bbl.lookup_venue_env("atp", "Madrid Masters", "Clay")
    assert elev == pytest.approx(655.0)
    assert ind == 0.0
    assert carry > 0.05

    elev_b, ind_b, carry_b = bbl.lookup_venue_env("wta", "Bogota", "Clay")
    assert elev_b == pytest.approx(2640.0)
    assert carry_b > carry

    elev_p, ind_p, _ = bbl.lookup_venue_env("atp", "Paris Masters", "Hard")
    assert elev_p == 0.0
    assert ind_p == 1.0

    _, ind_wta_stut, _ = bbl.lookup_venue_env("wta", "Stuttgart", "Clay")
    _, ind_atp_stut, _ = bbl.lookup_venue_env("atp", "Stuttgart", "Grass")
    assert ind_wta_stut == 1.0
    assert ind_atp_stut == 0.0


def test_score_parser_handles_ret_wo_and_marathons() -> None:
    ns, wg, lg, ntb, idec, iret, iwo = bbl.parse_score_full("W/O", 3)
    assert (ns, wg, lg, iwo, iret) == (0, 0, 0, True, False)

    ns, wg, lg, ntb, idec, iret, iwo = bbl.parse_score_full("6-4 2-1 RET", 3)
    assert iret is True and iwo is False and ns == 2 and wg == 8 and lg == 5

    ns, wg, lg, ntb, idec, iret, iwo = bbl.parse_score_full("7-6(5) 6-7(3) 6-4 3-6 7-6(8)", 5)
    assert ns == 5 and ntb == 3 and idec is True and iret is False and iwo is False

    ns, wg, lg, ntb, idec, iret, iwo = bbl.parse_score_full("6-2 6-3", 3)
    assert ns == 2 and wg == 12 and lg == 5 and ntb == 0 and idec is False


def test_base_layer_parquet_contract_and_antisymmetry() -> None:
    if not bbl.OUT_PATH.exists():
        pytest.skip("base_layer_causal_features_2019_2026.parquet not built locally")

    tbl = pd.read_parquet(bbl.OUT_PATH)
    assert len(tbl) == 30049
    assert tbl["pair_key"].is_unique

    # Zero forbidden winner/loser or market columns
    for col in tbl.columns:
        cl = col.lower()
        for pat in ("winner", "loser", "odds", "mkt", "market", "p_bf", "o_bf"):
            assert pat not in cl, f"Forbidden column: {col}"
        assert not cl.endswith("_w") and not cl.endswith("_l"), f"Forbidden suffix: {col}"

    num_cols = [c for c in tbl.columns if c != "pair_key"]
    assert np.all(np.isfinite(tbl[num_cols].to_numpy(dtype=np.float64)))

    # Verify candidate exact Side-A <-> Side-B antisymmetry and row independence
    sample_keys = tbl["pair_key"].iloc[:25].tolist()
    rows_ab = []
    rows_ba = []
    rng = np.random.default_rng(123)
    for k in sample_keys:
        d_s, tour, u1, u2 = k.split("|")
        lv6 = float(rng.normal(0.0, 1.0))
        lm3 = float(rng.normal(0.0, 1.0))
        aux_vals = {c: float(rng.normal(0.0, 1.0)) for c in cand.AUX_LEAN}
        is_wta = 1.0 if tour == "wta" else 0.0
        rows_ab.append({"match_key": f"{d_s}|{tour}|{u1}|{u2}", "L_v6": lv6, "L_m3": lm3, "is_wta": is_wta, **aux_vals})
        rows_ba.append({
            "match_key": f"{d_s}|{tour}|{u2}|{u1}",
            "L_v6": -lv6,
            "L_m3": -lm3,
            "is_wta": is_wta,
            **{c: -v for c, v in aux_vals.items()},
        })

    df_ab = pd.DataFrame(rows_ab)
    df_ba = pd.DataFrame(rows_ba)
    n_ext = len(cand.ALL_RAW_DIFF_COLS) + 2
    dummy_model = {
        "name": "test_antisym",
        "aux_cols": list(cand.AUX_LEAN),
        "sd_b": np.ones(len(cand.AUX_LEAN), dtype=np.float64),
        "sd_e": np.ones(n_ext, dtype=np.float64),
        "weights": rng.normal(0.0, 0.05, size=2 + len(cand.AUX_LEAN) + n_ext),
    }

    p_ab = cand.predict_candidate(dummy_model, df_ab)["pred_win"].to_numpy()
    p_ba = cand.predict_candidate(dummy_model, df_ba)["pred_win"].to_numpy()
    assert np.max(np.abs((p_ab + p_ba) - 1.0)) < 1e-10

    # Strict row independence (reversed slice gives identical predictions)
    p_rev = (
        cand.predict_candidate(dummy_model, df_ab.iloc[::-1].reset_index(drop=True))
        .set_index("match_key")
        .loc[df_ab["match_key"], "pred_win"]
        .to_numpy()
    )
    assert np.max(np.abs(p_ab - p_rev)) < 1e-12
