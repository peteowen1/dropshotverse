"""Production Tennis First-Set Winner & Tiebreak Props Model (`tennis_set1_tb_v1.json`).

Promotes the two strictly-gated locked 2025-2026 OOS champions (n=6,495 completed
ATP+WTA matches, 99 tour_week clusters, zero leakage, exact swap symmetry):

  - Target A (First-Set Winner, `s1_h1_format_temp_cal`):
      Set-1 LL: 0.626782 -> 0.626404 (-0.000379 vs Wave 4 Markov baseline, p=0.0385),
      Brier 0.218981 -> 0.218837, improving ATP Bo3, ATP Bo5 (-0.00067), and WTA Bo3 (-0.00063).
      10 strictly odd features with zero intercept and RMS scaling -> exact machine-precision
      Side A <-> Side B antisymmetry (`p_set1(A,B) + p_set1(B,A) == 1.0`).

  - Target B (Tiebreak in Match & First-Set Tiebreak, `tb_h1_markov_cal_asym_hold`):
      TB Joint LL: 0.515049 -> 0.513351 (-0.001698 vs Wave 4 Markov baseline, p=0.0080),
      Brier 0.168981 -> 0.168331; TB in Match LL 0.601001 -> 0.598987 (-0.002014, p=0.0060);
      First-Set TB LL 0.429098 -> 0.427715 (-0.001383, p=0.0510).
      15 strictly even features (Wave 4 Markov + direct asymmetric per-player hold Markov +
      mismatch curvature + tour/format/surface calibration) -> exact Side A <-> Side B symmetry
      and physical coherence (`p_tb_match >= p_tb_set1`).

Zero extra player-level state columns are required beyond existing live `v7_ratings.parquet`
and Wave 4 `v7_deriv_dispersion_model.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
DD = SCRIPTS_DIR.parent
REPO_ROOT = DD.parent
BLOG_DIR = DD / "blog"
AR_DIR = REPO_ROOT / "scripts" / "autoresearch"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg  # noqa: E402
import tennis_physics_gh as gh  # noqa: E402

SET1_TB_MODEL_FILENAME = "tennis_set1_tb_v1.json"
SET1_TB_MODEL_PATH = BLOG_DIR / SET1_TB_MODEL_FILENAME
SET1_TB_MODEL_R2_URL = "https://data.inthegame.blog/tennis/tennis_set1_tb_v1.json"

SET1_FEATURE_NAMES: tuple[str, ...] = (
    "L_s1",
    "L_pt_minus_L_s1",
    "L_asym_minus_L_s1",
    "L_s1_x_is_bo5",
    "L_s1_x_is_wta",
    "L_s1_x_is_clay",
    "L_s1_x_is_grass",
    "L_s1_x_is_indoor_hard",
    "L_s1_quad_abs",
    "L_match_minus_L_s1",
)

TB_FEATURE_NAMES: tuple[str, ...] = (
    "L_tb_w4",
    "L_tb_asym",
    "L_tb_asym_minus_w4",
    "L_tb_other_w4",
    "abs_L_match",
    "abs_L_match_sq",
    "is_wta",
    "is_bo5",
    "is_clay",
    "is_grass",
    "is_indoor_hard",
    "is_bo5_x_clay",
    "is_bo5_x_grass",
    "L_tb_x_is_wta",
    "L_tb_x_is_bo5",
)

_MODEL_CACHE: dict[str, Any] | None = None
_MODEL_CHECKED = False


def _clip_p(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    return np.log(pc / (1.0 - pc))


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _p_match_only_vec(
    m1: np.ndarray,
    m2: np.ndarray,
    sig_sum: np.ndarray,
    sig_diff: np.ndarray,
    bo: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    n = len(m1)
    nq = len(z)
    is5 = bo == 5
    pm_tot = np.zeros(n, dtype=np.float64)
    for i in range(nq):
        zi = sig_sum * z[i]
        wi = w[i]
        for j in range(nq):
            wij = wi * w[j]
            zj = sig_diff * z[j]
            p1 = gh.sigmoid_vec(m1 + zi + zj)
            p2 = gh.sigmoid_vec(m2 + zi - zj)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            p_tb_win = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
            ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0)
            qs = 1.0 - ps
            pm3 = ps * ps * (1.0 + 2.0 * qs)
            pm5 = (ps ** 3) * (1.0 + 3.0 * qs + 6.0 * qs * qs)
            pm_tot += wij * np.where(is5, pm5, pm3)
    return pm_tot


def price_markov_set1_tb_batch(
    p_match_target: np.ndarray,
    base_spw: np.ndarray,
    best_of: np.ndarray,
    sigma_sum: np.ndarray,
    sigma_diff: np.ndarray,
    spw_a_vs_b: np.ndarray | None = None,
    spw_b_vs_a: np.ndarray | None = None,
    n_quad: int = 5,
    n_iter: int = 24,
) -> dict[str, np.ndarray]:
    """Compute exact 2D-GH analytic Markov (Wave 4 symmetric + direct asymmetric) Set-1 & TB probs."""
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=np.float64)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=np.float64), (n,)), 0.42, 0.78)
    bo = np.broadcast_to(np.asarray(best_of, dtype=np.int32), (n,))
    sig_sum = np.clip(np.broadcast_to(np.asarray(sigma_sum, dtype=np.float64), (n,)), 0.01, 0.85)
    sig_diff = np.clip(np.broadcast_to(np.asarray(sigma_diff, dtype=np.float64), (n,)), 0.01, 0.85)
    mu0 = np.log(bs / (1.0 - bs))

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)

    lo = np.zeros(n, dtype=np.float64)
    hi = np.full(n, 2.5, dtype=np.float64)
    p_hi = np.maximum(pt, 1.0 - pt)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = _p_match_only_vec(mu0 + mid, mu0 - mid, sig_sum, sig_diff, bo, z, w)
        go_up = pm < p_hi
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)

    delta_pos = np.where(np.abs(pt - 0.5) < 1e-12, 0.0, 0.5 * (lo + hi))
    delta = np.where(pt >= 0.5, delta_pos, -delta_pos)
    m1 = mu0 + delta
    m2 = mu0 - delta

    def _integrate(ma: np.ndarray, mb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        is5 = bo == 5
        ps_tot = np.zeros(n, dtype=np.float64)
        tbs1_tot = np.zeros(n, dtype=np.float64)
        tbm_tot = np.zeros(n, dtype=np.float64)
        for i in range(n_quad):
            zi = sig_sum * z[i]
            wi = w[i]
            for j in range(n_quad):
                wij = wi * w[j]
                zj = sig_diff * z[j]
                p1 = gh.sigmoid_vec(ma + zi + zj)
                p2 = gh.sigmoid_vec(mb + zi - zj)
                h1 = gh.p_game_vec(p1)
                h2 = gh.p_game_vec(p2)
                p_tb_win = gh.p_tiebreak_vec(p1, p2)
                p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
                ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0)
                qs = 1.0 - ps
                qtb = 1.0 - np.clip(p_tb_set, 0.0, 1.0)
                ps_tot += wij * ps
                tbs1_tot += wij * p_tb_set
                p_tb3 = (ps * ps + qs * qs) * (1.0 - qtb ** 2) + (2.0 * ps * qs) * (1.0 - qtb ** 3)
                p_tb5 = (
                    (ps ** 3 + qs ** 3) * (1.0 - qtb ** 3)
                    + (3.0 * ps * qs * (ps * ps + qs * qs)) * (1.0 - qtb ** 4)
                    + (6.0 * (ps ** 2) * (qs ** 2)) * (1.0 - qtb ** 5)
                )
                tbm_tot += wij * np.where(is5, p_tb5, p_tb3)
        tbs1_c = np.clip(tbs1_tot, 1e-6, 1.0 - 1e-6)
        tbm_c = np.clip(np.maximum(tbm_tot, tbs1_c), 1e-6, 1.0 - 1e-6)
        return np.clip(ps_tot, 1e-6, 1.0 - 1e-6), tbm_c, tbs1_c

    p_s1_w4, p_tbm_w4, p_tbs1_w4 = _integrate(m1, m2)

    p1_0 = gh.sigmoid_vec(m1)
    p2_0 = gh.sigmoid_vec(m2)
    p_s1_notb0, p_tb_set0, _ = dmg._set_dist_vec(gh.p_game_vec(p1_0), gh.p_game_vec(p2_0))
    p_s1_pt = np.clip(p_s1_notb0 + p_tb_set0 * gh.p_tiebreak_vec(p1_0, p2_0), 1e-6, 1.0 - 1e-6)

    if spw_a_vs_b is not None and spw_b_vs_a is not None:
        pa = np.clip(np.broadcast_to(np.asarray(spw_a_vs_b, dtype=np.float64), (n,)), 0.35, 0.85)
        pb = np.clip(np.broadcast_to(np.asarray(spw_b_vs_a, dtype=np.float64), (n,)), 0.35, 0.85)
        p_s1_as, p_tbm_as, p_tbs1_as = _integrate(np.log(pa / (1.0 - pa)), np.log(pb / (1.0 - pb)))
    else:
        p_s1_as, p_tbm_as, p_tbs1_as = p_s1_w4, p_tbm_w4, p_tbs1_w4

    return {
        "p_set1_w4_markov": p_s1_w4,
        "p_tb_match_w4_markov": p_tbm_w4,
        "p_tb_set1_w4_markov": p_tbs1_w4,
        "p_set1_point_markov": p_s1_pt,
        "p_set1_asym_markov": p_s1_as,
        "p_tb_match_asym_markov": p_tbm_as,
        "p_tb_set1_asym_markov": p_tbs1_as,
    }


def validate_set1_tb_model_json(model_json: dict[str, Any]) -> None:
    """Validate structure, finiteness, and feature schemas of `tennis_set1_tb_v1.json`."""
    if not isinstance(model_json, dict):
        raise ValueError("model_json must be a dict")
    if model_json.get("model_version") != "tennis_set1_tb_v1":
        raise ValueError(f"unexpected model_version: {model_json.get('model_version')}")

    s1 = model_json.get("set1_model")
    if not isinstance(s1, dict):
        raise ValueError("missing set1_model block")
    if tuple(s1.get("feature_names", ())) != SET1_FEATURE_NAMES:
        raise ValueError("set1_model.feature_names mismatch")
    rms = np.asarray(s1.get("rms", []), dtype=np.float64)
    w_s1 = np.asarray(s1.get("w", []), dtype=np.float64)
    if len(rms) != len(SET1_FEATURE_NAMES) or len(w_s1) != len(SET1_FEATURE_NAMES):
        raise ValueError("set1_model vector length mismatch")
    if not (np.all(np.isfinite(rms)) and np.all(rms > 0.0) and np.all(np.isfinite(w_s1))):
        raise ValueError("set1_model contains invalid values")

    for blk_name in ("tb_match_model", "tb_set1_model"):
        blk = model_json.get(blk_name)
        if not isinstance(blk, dict):
            raise ValueError(f"missing {blk_name} block")
        if tuple(blk.get("feature_names", ())) != TB_FEATURE_NAMES:
            raise ValueError(f"{blk_name}.feature_names mismatch")
        mu = np.asarray(blk.get("mu", []), dtype=np.float64)
        sd = np.asarray(blk.get("sd", []), dtype=np.float64)
        w = np.asarray(blk.get("w", []), dtype=np.float64)
        b = float(blk.get("intercept", float("nan")))
        if len(mu) != len(TB_FEATURE_NAMES) or len(sd) != len(TB_FEATURE_NAMES) or len(w) != len(TB_FEATURE_NAMES):
            raise ValueError(f"{blk_name} vector length mismatch")
        if not (math.isfinite(b) and np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)) and np.all(sd > 0.0) and np.all(np.isfinite(w))):
            raise ValueError(f"{blk_name} contains invalid values")


def predict_set1_and_tiebreak(
    p_match: np.ndarray | float,
    base_spw: np.ndarray | float,
    sigma_sum: np.ndarray | float,
    sigma_diff: np.ndarray | float,
    *,
    tour: np.ndarray | str = "atp",
    surface: np.ndarray | str = "Hard",
    best_of: np.ndarray | int = 3,
    is_indoor: np.ndarray | float = 0.0,
    spw_a_vs_b: np.ndarray | float | None = None,
    spw_b_vs_a: np.ndarray | float | None = None,
    model_json: dict[str, Any] | None = None,
    n_quad: int = 5,
    n_iter: int = 24,
) -> pd.DataFrame:
    """Predict calibrated `(p_set1, p_tb_match, p_tb_set1)` with exact symmetry and safe fallback."""
    pt = np.clip(np.atleast_1d(np.asarray(p_match, dtype=np.float64)), 1e-4, 1.0 - 1e-4)
    n = len(pt)

    tour_arr = np.broadcast_to(np.atleast_1d(np.asarray(tour, dtype=str)), (n,))
    surf_arr = np.broadcast_to(np.atleast_1d(np.asarray(surface, dtype=str)), (n,))
    bo_arr = np.broadcast_to(np.atleast_1d(np.asarray(best_of, dtype=np.int32)), (n,))
    ind_arr = np.broadcast_to(np.atleast_1d(np.asarray(is_indoor, dtype=np.float64)), (n,))

    mk = price_markov_set1_tb_batch(
        p_match_target=pt,
        base_spw=np.broadcast_to(np.asarray(base_spw, dtype=np.float64), (n,)),
        best_of=bo_arr,
        sigma_sum=np.broadcast_to(np.asarray(sigma_sum, dtype=np.float64), (n,)),
        sigma_diff=np.broadcast_to(np.asarray(sigma_diff, dtype=np.float64), (n,)),
        spw_a_vs_b=None if spw_a_vs_b is None else np.broadcast_to(np.asarray(spw_a_vs_b, dtype=np.float64), (n,)),
        spw_b_vs_a=None if spw_b_vs_a is None else np.broadcast_to(np.asarray(spw_b_vs_a, dtype=np.float64), (n,)),
        n_quad=n_quad,
        n_iter=n_iter,
    )

    p_s1 = mk["p_set1_w4_markov"].copy()
    p_tbm = mk["p_tb_match_w4_markov"].copy()
    p_tbs1 = mk["p_tb_set1_w4_markov"].copy()

    valid_json = False
    if isinstance(model_json, dict):
        try:
            validate_set1_tb_model_json(model_json)
            valid_json = True
        except Exception:
            valid_json = False

    if valid_json and model_json is not None:
        is_wta = np.array([1.0 if str(t).strip().lower() == "wta" else 0.0 for t in tour_arr], dtype=np.float64)
        surf_low = np.array([str(s).strip().lower() for s in surf_arr], dtype=object)
        is_clay = (surf_low == "clay").astype(np.float64)
        is_grass = (surf_low == "grass").astype(np.float64)
        is_hard = ((surf_low != "clay") & (surf_low != "grass")).astype(np.float64)
        is_ind_h = is_hard * (ind_arr >= 0.5).astype(np.float64)
        is_bo5 = (bo_arr == 5).astype(np.float64)

        L_s1 = _logit(mk["p_set1_w4_markov"])
        L_pt = _logit(mk["p_set1_point_markov"])
        L_as = _logit(mk["p_set1_asym_markov"])
        L_m = _logit(pt)

        # Target A: 10 strictly odd features (zero intercept, RMS-scaled)
        X_s1 = np.column_stack([
            L_s1,
            L_pt - L_s1,
            L_as - L_s1,
            L_s1 * is_bo5,
            L_s1 * is_wta,
            L_s1 * is_clay,
            L_s1 * is_grass,
            L_s1 * is_ind_h,
            L_s1 * np.abs(L_s1),
            L_m - L_s1,
        ])
        s1_blk = model_json["set1_model"]
        rms_s1 = np.asarray(s1_blk["rms"], dtype=np.float64)
        w_s1 = np.asarray(s1_blk["w"], dtype=np.float64)
        p_s1 = _clip_p(_sig(L_s1 + np.clip(X_s1 / rms_s1, -6.0, 6.0) @ w_s1))

        # Target B: 15 strictly even features for TB_Set1 and TB_Match
        L_tbm_w4 = _logit(mk["p_tb_match_w4_markov"])
        L_tbs1_w4 = _logit(mk["p_tb_set1_w4_markov"])
        L_tbm_as = _logit(mk["p_tb_match_asym_markov"])
        L_tbs1_as = _logit(mk["p_tb_set1_asym_markov"])
        abs_Lm = np.abs(L_m)

        def _tb_mat(L_base: np.ndarray, L_asym: np.ndarray, L_other: np.ndarray) -> np.ndarray:
            return np.column_stack([
                L_base,
                L_asym,
                L_asym - L_base,
                L_other,
                abs_Lm,
                abs_Lm * abs_Lm,
                is_wta,
                is_bo5,
                is_clay,
                is_grass,
                is_ind_h,
                is_bo5 * is_clay,
                is_bo5 * is_grass,
                L_base * is_wta,
                L_base * is_bo5,
            ])

        X_tbs1 = _tb_mat(L_tbs1_w4, L_tbs1_as, L_tbm_w4)
        b1 = model_json["tb_set1_model"]
        p_tbs1 = _clip_p(_sig(
            L_tbs1_w4 + float(b1["intercept"])
            + np.clip((X_tbs1 - np.asarray(b1["mu"])) / np.asarray(b1["sd"]), -6.0, 6.0) @ np.asarray(b1["w"])
        ))

        X_tbm = _tb_mat(L_tbm_w4, L_tbm_as, L_tbs1_w4)
        bm = model_json["tb_match_model"]
        p_tbm_raw = _clip_p(_sig(
            L_tbm_w4 + float(bm["intercept"])
            + np.clip((X_tbm - np.asarray(bm["mu"])) / np.asarray(bm["sd"]), -6.0, 6.0) @ np.asarray(bm["w"])
        ))
        p_tbm = _clip_p(np.maximum(p_tbm_raw, p_tbs1))

    return pd.DataFrame({
        "p_set1": p_s1,
        "p_tb_match": p_tbm,
        "p_tb_set1": p_tbs1,
        "p_set1_markov_base": mk["p_set1_w4_markov"],
        "p_tb_match_markov_base": mk["p_tb_match_w4_markov"],
        "p_tb_set1_markov_base": mk["p_tb_set1_w4_markov"],
    })


def fit_set1_tb_model(verify_oos: bool = True) -> dict[str, Any]:
    """Fit and verify `tennis_set1_tb_v1.json` (locked 2025-2026 OOS parity + full 2019-2026 prod fit)."""
    if str(AR_DIR) not in sys.path:
        sys.path.insert(0, str(AR_DIR))
    import candidate_set1_tb as cand  # noqa: E402
    import eval_set1_and_tiebreak as ev  # noqa: E402

    df, _ = ev.load_oriented_set1_tb_dataset()
    tr_df = df[df["year"] <= 2024].copy().reset_index(drop=True)
    ho_df = df[df["year"].isin([2025, 2026])].copy().reset_index(drop=True)

    # 1. Fit strictly <= 2024 champions to lock OOS parity & LOYO-selected L2 penalties
    oos_s1 = cand.fit_candidate(tr_df, hypothesis_id="s1_h1_format_temp_cal")["set1_model"]
    oos_tb = cand.fit_candidate(tr_df, hypothesis_id="tb_h1_markov_cal_asym_hold")
    oos_tbm = oos_tb["tb_match_model"]
    oos_tbs1 = oos_tb["tb_set1_model"]

    oos_report: dict[str, Any] = {}
    if verify_oos:
        oos_json = {
            "model_version": "tennis_set1_tb_v1",
            "set1_model": {
                "feature_names": list(SET1_FEATURE_NAMES),
                "l2": float(oos_s1["l2"]),
                "rms": [float(x) for x in oos_s1["rms"]],
                "w": [float(x) for x in oos_s1["w"]],
            },
            "tb_match_model": {
                "feature_names": list(TB_FEATURE_NAMES),
                "l2": float(oos_tbm["l2"]),
                "intercept": float(oos_tbm["b"]),
                "mu": [float(x) for x in oos_tbm["mu"]],
                "sd": [float(x) for x in oos_tbm["sd"]],
                "w": [float(x) for x in oos_tbm["w"]],
            },
            "tb_set1_model": {
                "feature_names": list(TB_FEATURE_NAMES),
                "l2": float(oos_tbs1["l2"]),
                "intercept": float(oos_tbs1["b"]),
                "mu": [float(x) for x in oos_tbs1["mu"]],
                "sd": [float(x) for x in oos_tbs1["sd"]],
                "w": [float(x) for x in oos_tbs1["w"]],
            },
        }
        pr_ho = predict_set1_and_tiebreak(
            p_match=ho_df["p_match_b5"].to_numpy(dtype=np.float64),
            base_spw=ho_df["w4_base_spw"].to_numpy(dtype=np.float64),
            sigma_sum=ho_df["w4_sigma_sum"].to_numpy(dtype=np.float64),
            sigma_diff=ho_df["w4_sigma_diff"].to_numpy(dtype=np.float64),
            tour=ho_df["tour"].to_numpy(),
            surface=ho_df["surface"].to_numpy(),
            best_of=ho_df["best_of"].to_numpy(dtype=np.int32),
            is_indoor=ho_df["b4_is_indoor"].to_numpy(dtype=np.float64),
            spw_a_vs_b=ho_df["b3_spw_a_vs_b"].to_numpy(dtype=np.float64),
            spw_b_vs_a=ho_df["b3_spw_b_vs_a"].to_numpy(dtype=np.float64),
            model_json=oos_json,
        )
        pr_ho.insert(0, "match_key", ho_df["match_key"].to_numpy())
        base_ho = pd.DataFrame({
            "match_key": ho_df["match_key"].to_numpy(),
            "p_set1": ho_df["p_set1_w4_markov"].to_numpy(dtype=np.float64),
            "p_tb_match": ho_df["p_tb_match_w4_markov"].to_numpy(dtype=np.float64),
            "p_tb_set1": ho_df["p_tb_set1_w4_markov"].to_numpy(dtype=np.float64),
        })
        cand_l = ev.compute_losses(ho_df, pr_ho)
        base_l = ev.compute_losses(ho_df, base_ho)
        cl = ho_df["tour_week"].to_numpy()
        p_s1, n_cl = ev.cluster_bootstrap_p(cand_l["set1_ll"] - base_l["set1_ll"], cl, B=4000, seed=20261216)
        p_tbj, _ = ev.cluster_bootstrap_p(cand_l["tb_joint_ll"] - base_l["tb_joint_ll"], cl, B=4000, seed=20261216)
        p_tbm, _ = ev.cluster_bootstrap_p(cand_l["tb_match_ll"] - base_l["tb_match_ll"], cl, B=4000, seed=20261216)
        p_tbs1, _ = ev.cluster_bootstrap_p(cand_l["tb_set1_ll"] - base_l["tb_set1_ll"], cl, B=4000, seed=20261216)

        oos_report = {
            "n_oos": int(len(ho_df)),
            "n_clusters": int(n_cl),
            "set1_baseline_ll": round(float(base_l["set1_ll"].mean()), 6),
            "set1_ll": round(float(cand_l["set1_ll"].mean()), 6),
            "set1_delta_ll": round(float((cand_l["set1_ll"] - base_l["set1_ll"]).mean()), 6),
            "set1_p_value": round(float(p_s1), 6),
            "tb_joint_baseline_ll": round(float(base_l["tb_joint_ll"].mean()), 6),
            "tb_joint_ll": round(float(cand_l["tb_joint_ll"].mean()), 6),
            "tb_joint_delta_ll": round(float((cand_l["tb_joint_ll"] - base_l["tb_joint_ll"]).mean()), 6),
            "tb_joint_p_value": round(float(p_tbj), 6),
            "tb_match_baseline_ll": round(float(base_l["tb_match_ll"].mean()), 6),
            "tb_match_ll": round(float(cand_l["tb_match_ll"].mean()), 6),
            "tb_match_delta_ll": round(float((cand_l["tb_match_ll"] - base_l["tb_match_ll"]).mean()), 6),
            "tb_match_p_value": round(float(p_tbm), 6),
            "tb_set1_baseline_ll": round(float(base_l["tb_set1_ll"].mean()), 6),
            "tb_set1_ll": round(float(cand_l["tb_set1_ll"].mean()), 6),
            "tb_set1_delta_ll": round(float((cand_l["tb_set1_ll"] - base_l["tb_set1_ll"]).mean()), 6),
            "tb_set1_p_value": round(float(p_tbs1), 6),
        }

    # 2. Refit production artifact on full 2019-2026 dataset using LOYO-locked L2 penalties
    X_s1_full, _ = cand.build_set1_features(df, "s1_h1_format_temp_cal")
    rms_s1_full = np.maximum(np.sqrt(np.mean(X_s1_full * X_s1_full, axis=0)), 1e-6)
    X_s1_s = np.clip(X_s1_full / rms_s1_full, -6.0, 6.0)
    off_s1_full = _logit(df["p_set1_w4_markov"].to_numpy(dtype=np.float64))
    y_s1_full = df["y_set1_win"].to_numpy(dtype=np.float64)
    w_s1_prod, _ = cand._fit_logistic_ridge_offset(
        np.vstack([X_s1_s, -X_s1_s]),
        np.concatenate([y_s1_full, 1.0 - y_s1_full]),
        np.concatenate([off_s1_full, -off_s1_full]),
        lam_l2=2.0 * float(oos_s1["l2"]),
        fit_intercept=False,
    )

    X_tbm_full, _ = cand.build_tb_features(df, "tb_h1_markov_cal_asym_hold", sub_target="tb_match")
    mu_tbm_full = np.mean(X_tbm_full, axis=0)
    sd_tbm_full = np.maximum(np.std(X_tbm_full, axis=0), 1e-6)
    w_tbm_prod, b_tbm_prod = cand._fit_logistic_ridge_offset(
        np.clip((X_tbm_full - mu_tbm_full) / sd_tbm_full, -6.0, 6.0),
        df["y_tb_match"].to_numpy(dtype=np.float64),
        _logit(df["p_tb_match_w4_markov"].to_numpy(dtype=np.float64)),
        lam_l2=float(oos_tbm["l2"]),
        fit_intercept=True,
    )

    X_tbs1_full, _ = cand.build_tb_features(df, "tb_h1_markov_cal_asym_hold", sub_target="tb_set1")
    mu_tbs1_full = np.mean(X_tbs1_full, axis=0)
    sd_tbs1_full = np.maximum(np.std(X_tbs1_full, axis=0), 1e-6)
    w_tbs1_prod, b_tbs1_prod = cand._fit_logistic_ridge_offset(
        np.clip((X_tbs1_full - mu_tbs1_full) / sd_tbs1_full, -6.0, 6.0),
        df["y_tb_set1"].to_numpy(dtype=np.float64),
        _logit(df["p_tb_set1_w4_markov"].to_numpy(dtype=np.float64)),
        lam_l2=float(oos_tbs1["l2"]),
        fit_intercept=True,
    )

    model_json: dict[str, Any] = {
        "model_version": "tennis_set1_tb_v1",
        "set1_champion_tag": "s1_h1_format_temp_cal",
        "tb_champion_tag": "tb_h1_markov_cal_asym_hold",
        "base_engine": "v7.3_deriv_dispersion_h8_enet_mu0",
        "trained_years": f"{int(df['year'].min())}-{int(df['year'].max())}",
        "n_train_matches": int(len(df)),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "set1_model": {
            "feature_names": list(SET1_FEATURE_NAMES),
            "l2": float(oos_s1["l2"]),
            "rms": [float(x) for x in rms_s1_full],
            "w": [float(x) for x in w_s1_prod],
        },
        "tb_match_model": {
            "feature_names": list(TB_FEATURE_NAMES),
            "l2": float(oos_tbm["l2"]),
            "intercept": float(b_tbm_prod),
            "mu": [float(x) for x in mu_tbm_full],
            "sd": [float(x) for x in sd_tbm_full],
            "w": [float(x) for x in w_tbm_prod],
        },
        "tb_set1_model": {
            "feature_names": list(TB_FEATURE_NAMES),
            "l2": float(oos_tbs1["l2"]),
            "intercept": float(b_tbs1_prod),
            "mu": [float(x) for x in mu_tbs1_full],
            "sd": [float(x) for x in sd_tbs1_full],
            "w": [float(x) for x in w_tbs1_prod],
        },
        "locked_oos_2025_2026_verification": oos_report,
    }
    validate_set1_tb_model_json(model_json)
    return model_json


def write_set1_tb_model_json(model_json: dict[str, Any], out_path: Path = SET1_TB_MODEL_PATH) -> Path:
    validate_set1_tb_model_json(model_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(model_json, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_set1_tb_model(
    path: Path = SET1_TB_MODEL_PATH,
    *,
    allow_remote: bool = True,
    force_reload: bool = False,
) -> dict[str, Any] | None:
    global _MODEL_CACHE, _MODEL_CHECKED
    if _MODEL_CHECKED and not force_reload:
        return _MODEL_CACHE
    _MODEL_CHECKED = True

    if path.exists():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            validate_set1_tb_model_json(obj)
            _MODEL_CACHE = obj
            return _MODEL_CACHE
        except Exception:
            pass

    if allow_remote:
        try:
            req = urllib.request.Request(SET1_TB_MODEL_R2_URL, headers={"User-Agent": "dropshotverse/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            validate_set1_tb_model_json(obj)
            _MODEL_CACHE = obj
            return _MODEL_CACHE
        except Exception:
            pass

    _MODEL_CACHE = None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit, verify locked OOS parity, and export tennis_set1_tb_v1.json.")
    ap.add_argument("--no-verify-oos", action="store_true")
    ap.add_argument("--out", type=Path, default=SET1_TB_MODEL_PATH)
    args = ap.parse_args()

    t0 = time.time()
    print("=== Fitting & Verifying Tennis Set-1 & Tiebreak Production Model (tennis_set1_tb_v1) ===", flush=True)
    model_json = fit_set1_tb_model(verify_oos=not args.no_verify_oos)
    out_p = write_set1_tb_model_json(model_json, out_path=args.out)
    ver = model_json.get("locked_oos_2025_2026_verification") or {}
    if ver:
        print(
            f"  Locked 2025-2026 OOS (n={ver['n_oos']}, clusters={ver['n_clusters']}):\n"
            f"    Set-1 Winner : {ver['set1_baseline_ll']:.6f} -> {ver['set1_ll']:.6f} ({ver['set1_delta_ll']:+.6f}, p={ver['set1_p_value']:.4f})\n"
            f"    TB Joint     : {ver['tb_joint_baseline_ll']:.6f} -> {ver['tb_joint_ll']:.6f} ({ver['tb_joint_delta_ll']:+.6f}, p={ver['tb_joint_p_value']:.4f})\n"
            f"    TB in Match  : {ver['tb_match_baseline_ll']:.6f} -> {ver['tb_match_ll']:.6f} ({ver['tb_match_delta_ll']:+.6f}, p={ver['tb_match_p_value']:.4f})\n"
            f"    TB in Set 1  : {ver['tb_set1_baseline_ll']:.6f} -> {ver['tb_set1_ll']:.6f} ({ver['tb_set1_delta_ll']:+.6f}, p={ver['tb_set1_p_value']:.4f})",
            flush=True,
        )
    print(f"  Wrote {out_p} ({out_p.stat().st_size:,} bytes, n_train={model_json['n_train_matches']:,}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
