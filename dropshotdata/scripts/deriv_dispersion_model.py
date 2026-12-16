"""Production Tennis Derivatives Dispersion Model (dropshotverse#93, Wave 3 Champion).

Promotes the locked 2025-2026 OOS champion (`h4_b1_b2_fatigue_layoff_dispersion`,
n=6,495 completed ATP+WTA matches, Joint 0.957543 -> 0.955548, -0.001994, p=0.0025,
Total Games CRPS 3.50279 -> 3.48327 p<0.0001, TG MAE 5.2015 -> 5.1278,
Set Betting mLL 1.259908 -> 1.258524, O/U 22.5 LL 0.609795 -> 0.608491) into live
Dropshotverse production and Cloudflare R2 (`tennis/v7_deriv_dispersion_model.json`).

Provides:
  1. `fit_deriv_dispersion_model(...)`: fits format/tour-specific 2D Gauss-Hermite
     dispersion baselines `(sigma_sum, sigma_diff)` for ATP Bo3, ATP Bo5, and WTA Bo3
     plus second-order Newton-Ridge B1/B2/B3 dispersion modulation weights tuned via
     LOYO CV. Verifies locked 2025-2026 OOS parity (`Joint = 0.955548`,
     `TG CRPS = 3.48327`, `Set Betting mLL = 1.258524`) when fit on `<= 2024`, then
     fits the full production artifact on `2019-2026`.
  2. `predict_deriv_sigmas(p1_state, p2_state, tour, best_of, model_json)`: exact
     player-swap symmetric (`predict(A, B) == predict(B, A)` bit-for-bit), positive
     finite bounded `(sigma_sum, sigma_diff)` predictor with graceful fallback when
     `bl_*` columns or model JSON are absent.
  3. `write_deriv_dispersion_model_json(...)`, `load_deriv_dispersion_model(allow_remote=True)`,
     and `validate_deriv_dispersion_model_json(...)` for daily R2 durability.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erf

import base_layer_model as blm
import derivative_markets_gh as dmg
import tennis_physics_gh as gh

SCRIPTS_DIR = Path(__file__).resolve().parent
DD = SCRIPTS_DIR.parent
BLOG_DIR = DD / "blog"
SCRATCH_DIR = DD / "tune_scratch"
RAW_GH_DIR = DD / "raw" / "github"

DERIV_DISP_MODEL_FILENAME = "v7_deriv_dispersion_model.json"
DERIV_DISP_MODEL_PATH = BLOG_DIR / DERIV_DISP_MODEL_FILENAME
DERIV_DISP_MODEL_R2_URL = "https://data.inthegame.blog/tennis/v7_deriv_dispersion_model.json"

GROUP_KEYS: tuple[str, str, str] = ("atp_bo3", "atp_bo5", "wta_bo3")

B1_B2_DISP_COLS: list[str] = [
    "b1_first_back_ret_sum",
    "b1_ret_decay_21d_sum",
    "b1_log_days_off_sum",
    "b1_layoff_60d_sum",
    "b1_layoff_120d_sum",
    "b1_entry_wc_sum",
    "b1_entry_pr_sum",
    "b2_fatigue_min_3d_sum",
    "b2_fatigue_sets_3d_sum",
    "b2_fatigue_games_7d_sum",
    "b2_prior_5set_tb_sum",
    "b2_prior_heavy_min_sum",
    "b2_prev_wk_deep_sum",
    "b2_st_sets_sum",
    "b3_kal_unc_sum",
    "b3_kal_w_unc_sum",
]

BASE_SPW_BY_TOUR_SURFACE: dict[tuple[str, str], float] = {
    ("atp", "clay"): 0.618,
    ("atp", "hard"): 0.642,
    ("atp", "grass"): 0.669,
    ("wta", "clay"): 0.541,
    ("wta", "hard"): 0.568,
    ("wta", "grass"): 0.594,
}

# Production legacy 2D-GH dispersion defaults (sigma_form=0.22, rho_form=0.85, epistemic_var=0.04)
LEGACY_SIGMA_FORM = 0.22
LEGACY_RHO_FORM = 0.85
LEGACY_EPISTEMIC_VAR = 0.04

DELTA_LOG_SIGMA_MIN = -0.35
DELTA_LOG_SIGMA_MAX = 0.35
SIGMA_MIN = 0.02
SIGMA_MAX = 0.65

LAM_GRID_DEFAULT: tuple[float, ...] = (100.0, 500.0, 2500.0, 10000.0, 1e9)

_SET_RE = re.compile(r"^\[?(\d+)-(\d+)\]?(?:\((\d+)\))?$")

_DERIV_MODEL_CACHE: dict[str, Any] | None = None
_DERIV_MODEL_CHECKED = False


def _f(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _clip_p(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def sigma_form_to_sum_diff(
    sigma_form: float = LEGACY_SIGMA_FORM,
    rho_form: float = LEGACY_RHO_FORM,
    epistemic_var: float = LEGACY_EPISTEMIC_VAR,
) -> tuple[float, float]:
    """Convert `(sigma_form, rho_form, epistemic_var)` to eigen-rotated `(sigma_sum, sigma_diff)`."""
    sf = float(sigma_form)
    rf = float(rho_form)
    ev = float(epistemic_var)
    s2 = max(ev + sf * sf, 1e-9)
    s = math.sqrt(s2)
    rho_eff = max(-0.99, min(0.99, rf * (sf * sf) / s2))
    sig_sum = s * math.sqrt(0.5 * (1.0 + rho_eff))
    sig_diff = s * math.sqrt(0.5 * (1.0 - rho_eff))
    return float(sig_sum), float(sig_diff)


BASELINE_SIGMA_SUM, BASELINE_SIGMA_DIFF = sigma_form_to_sum_diff(
    LEGACY_SIGMA_FORM, LEGACY_RHO_FORM, LEGACY_EPISTEMIC_VAR
)


def group_key_for_match(tour: str = "atp", best_of: int = 3) -> str:
    """Return canonical dispersion group key: 'atp_bo3', 'atp_bo5', or 'wta_bo3'."""
    t = str(tour or "atp").strip().lower()
    if t == "wta":
        return "wta_bo3"
    try:
        bo = int(best_of)
    except Exception:
        bo = 3
    return "atp_bo5" if bo == 5 else "atp_bo3"


def _group_ids_from_df(df: pd.DataFrame) -> np.ndarray:
    """0 = atp_bo3, 1 = atp_bo5, 2 = wta_bo3."""
    if "is_wta" in df.columns:
        is_wta = df["is_wta"].to_numpy(dtype=np.float64) >= 0.5
    else:
        is_wta = df["tour"].astype(str).str.lower().to_numpy() == "wta"
    is_bo5 = df["best_of"].to_numpy(dtype=np.int32) == 5
    return np.where(is_wta, 2, np.where(is_bo5, 1, 0)).astype(np.int32)


def default_base_spw(tour: pd.Series, surface: pd.Series) -> np.ndarray:
    """Return production tour x surface base_spw vector."""
    t_arr = tour.astype(str).str.lower().to_numpy()
    s_arr = surface.astype(str).str.lower().to_numpy()
    out = np.empty(len(t_arr), dtype=np.float64)
    for i, (t, s) in enumerate(zip(t_arr, s_arr)):
        s_clean = s if s in ("hard", "clay", "grass") else "hard"
        out[i] = BASE_SPW_BY_TOUR_SURFACE.get((t, s_clean), 0.635 if t == "atp" else 0.560)
    return out


# ---------------------------------------------------------------------------
# Fast Vectorized 2D Gauss-Hermite Joint Pricer (matches gh_joint.py bit-for-bit)
# ---------------------------------------------------------------------------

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


def price_joint_derivatives(
    p_match_target: np.ndarray,
    base_spw: np.ndarray | float = 0.635,
    best_of: np.ndarray | int = 3,
    sigma_sum_override: np.ndarray | None = None,
    sigma_diff_override: np.ndarray | None = None,
    n_quad: int = 5,
    n_iter: int = 24,
) -> pd.DataFrame:
    """Single-pass vectorized 2D-GH Set Betting + Total Games PMF pricer."""
    pt = np.clip(np.atleast_1d(np.asarray(p_match_target, dtype=np.float64)), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=np.float64), (n,)), 0.42, 0.78)
    bo = np.broadcast_to(np.asarray(best_of, dtype=np.int32), (n,))
    mu0 = np.log(bs / (1.0 - bs))

    if sigma_sum_override is not None and sigma_diff_override is not None:
        sig_sum = np.clip(np.broadcast_to(np.asarray(sigma_sum_override, dtype=np.float64), (n,)), 0.01, 0.85)
        sig_diff = np.clip(np.broadcast_to(np.asarray(sigma_diff_override, dtype=np.float64), (n,)), 0.01, 0.85)
    else:
        sig_sum = np.full(n, BASELINE_SIGMA_SUM, dtype=np.float64)
        sig_diff = np.full(n, BASELINE_SIGMA_DIFF, dtype=np.float64)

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

    is5 = bo == 5
    has_bo5 = bool(np.any(is5))

    p_2_0 = np.zeros(n, dtype=np.float64)
    p_2_1 = np.zeros(n, dtype=np.float64)
    p_1_2 = np.zeros(n, dtype=np.float64)
    p_0_2 = np.zeros(n, dtype=np.float64)
    p_3_0 = np.zeros(n, dtype=np.float64)
    p_3_1 = np.zeros(n, dtype=np.float64)
    p_3_2 = np.zeros(n, dtype=np.float64)
    p_2_3 = np.zeros(n, dtype=np.float64)
    p_1_3 = np.zeros(n, dtype=np.float64)
    p_0_3 = np.zeros(n, dtype=np.float64)
    p_tb_match = np.zeros(n, dtype=np.float64)
    pmf_tot = np.zeros((n, 66), dtype=np.float64)

    for i in range(n_quad):
        zi = sig_sum * z[i]
        wi = w[i]
        for j in range(n_quad):
            wij = wi * w[j]
            zj = sig_diff * z[j]
            p1 = gh.sigmoid_vec(m1 + zi + zj)
            p2 = gh.sigmoid_vec(m2 + zi - zj)
            h1 = gh.p_game_vec(p1)
            h2 = gh.p_game_vec(p2)
            ptb = gh.p_tiebreak_vec(p1, p2)

            wt, lt, _, _ = dmg._set_score_pmf_vec(h1, h2, ptb)
            ps = np.clip(wt.sum(axis=1), 0.0, 1.0)
            qs = np.clip(lt.sum(axis=1), 0.0, 1.0)
            p_tb_set = np.clip(wt[:, 13] + lt[:, 13], 0.0, 1.0)
            qtb = 1.0 - p_tb_set

            p20 = ps * ps
            p21 = 2.0 * ps * ps * qs
            p12 = 2.0 * ps * qs * qs
            p02 = qs * qs

            wt2 = dmg._conv_batch(wt, wt)
            lt2 = dmg._conv_batch(lt, lt)
            wt2_lt = dmg._conv_batch(wt2, lt)
            lt2_wt = dmg._conv_batch(lt2, wt)

            bo3_tot = np.zeros((n, 66), dtype=np.float64)
            bo3_tot[:, :27] += wt2 + lt2
            bo3_tot[:, :40] += 2.0 * (wt2_lt + lt2_wt)

            if has_bo5:
                p30 = ps ** 3
                p31 = 3.0 * (ps ** 3) * qs
                p32 = 6.0 * (ps ** 3) * (qs ** 2)
                p23 = 6.0 * (ps ** 2) * (qs ** 3)
                p13 = 3.0 * ps * (qs ** 3)
                p03 = qs ** 3

                wt3 = dmg._conv_batch(wt2, wt)
                lt3 = dmg._conv_batch(lt2, lt)
                wt3_lt = dmg._conv_batch(wt3, lt)
                lt3_wt = dmg._conv_batch(lt3, wt)
                wt3_lt2 = dmg._conv_batch(wt3, lt2)
                lt3_wt2 = dmg._conv_batch(lt3, wt2)

                bo5_tot = np.zeros((n, 66), dtype=np.float64)
                bo5_tot[:, :40] += wt3 + lt3
                bo5_tot[:, :53] += 3.0 * (wt3_lt + lt3_wt)
                bo5_tot[:, :66] += 6.0 * (wt3_lt2 + lt3_wt2)

                p_3_0 += wij * np.where(is5, p30, 0.0)
                p_3_1 += wij * np.where(is5, p31, 0.0)
                p_3_2 += wij * np.where(is5, p32, 0.0)
                p_2_3 += wij * np.where(is5, p23, 0.0)
                p_1_3 += wij * np.where(is5, p13, 0.0)
                p_0_3 += wij * np.where(is5, p03, 0.0)
                p_2_0 += wij * np.where(is5, 0.0, p20)
                p_2_1 += wij * np.where(is5, 0.0, p21)
                p_1_2 += wij * np.where(is5, 0.0, p12)
                p_0_2 += wij * np.where(is5, 0.0, p02)

                ptb_m = np.where(
                    is5,
                    (p30 + p03) * (1.0 - qtb ** 3) + (p31 + p13) * (1.0 - qtb ** 4) + (p32 + p23) * (1.0 - qtb ** 5),
                    (p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3),
                )
                p_tb_match += wij * ptb_m
                pmf_tot += wij * np.where(is5[:, None], bo5_tot, bo3_tot)
            else:
                p_2_0 += wij * p20
                p_2_1 += wij * p21
                p_1_2 += wij * p12
                p_0_2 += wij * p02
                p_tb_match += wij * ((p20 + p02) * (1.0 - qtb ** 2) + (p21 + p12) * (1.0 - qtb ** 3))
                pmf_tot += wij * bo3_tot

    bo3_sum = np.maximum(p_2_0 + p_2_1 + p_1_2 + p_0_2, 1e-12)
    p_2_0 = np.where(is5, 0.0, p_2_0 / bo3_sum)
    p_2_1 = np.where(is5, 0.0, p_2_1 / bo3_sum)
    p_1_2 = np.where(is5, 0.0, p_1_2 / bo3_sum)
    p_0_2 = np.where(is5, 0.0, p_0_2 / bo3_sum)

    if has_bo5:
        bo5_sum = np.maximum(p_3_0 + p_3_1 + p_3_2 + p_2_3 + p_1_3 + p_0_3, 1e-12)
        p_3_0 = np.where(is5, p_3_0 / bo5_sum, 0.0)
        p_3_1 = np.where(is5, p_3_1 / bo5_sum, 0.0)
        p_3_2 = np.where(is5, p_3_2 / bo5_sum, 0.0)
        p_2_3 = np.where(is5, p_2_3 / bo5_sum, 0.0)
        p_1_3 = np.where(is5, p_1_3 / bo5_sum, 0.0)
        p_0_3 = np.where(is5, p_0_3 / bo5_sum, 0.0)

    pmf_tot = pmf_tot / np.maximum(pmf_tot.sum(axis=1, keepdims=True), 1e-12)
    g_vals = np.arange(66, dtype=np.float64)[None, :]
    exp_tot = (pmf_tot * g_vals).sum(axis=1)
    sd_tot = np.sqrt(np.maximum(0.25, (pmf_tot * (g_vals - exp_tot[:, None]) ** 2).sum(axis=1)))
    p_over_22_5 = np.clip((pmf_tot * (g_vals > 22.5)).sum(axis=1), 1e-5, 1.0 - 1e-5)

    p_match_out = np.where(is5, p_3_0 + p_3_1 + p_3_2, p_2_0 + p_2_1)
    return pd.DataFrame({
        "p_match": np.clip(p_match_out, 1e-6, 1.0 - 1e-6),
        "p_2_0": p_2_0,
        "p_2_1": p_2_1,
        "p_1_2": p_1_2,
        "p_0_2": p_0_2,
        "p_3_0": p_3_0,
        "p_3_1": p_3_1,
        "p_3_2": p_3_2,
        "p_2_3": p_2_3,
        "p_1_3": p_1_3,
        "p_0_3": p_0_3,
        "exp_total_games": exp_tot,
        "sd_total_games": sd_tot,
        "p_over_22_5": p_over_22_5,
        "p_tiebreak_match": np.clip(p_tb_match, 1e-6, 1.0 - 1e-6),
    })


# ---------------------------------------------------------------------------
# Completed Match Dataset Loader & Strictly Proper Joint Scoring
# ---------------------------------------------------------------------------

def _parse_completed_score(score: object, best_of: int) -> tuple[int, int, int, int, int, bool]:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return 0, 0, 0, 0, 0, False
    s = str(score).strip().upper()
    if not s:
        return 0, 0, 0, 0, 0, False
    for bad_tok in ("RET", "W/O", "WO", "DEF", "WALKOVER", "ABN", "UNP", "ABD"):
        if bad_tok in s:
            return 0, 0, 0, 0, 0, False

    ws = ls = wg = lg = ntb = 0
    for tok in s.split():
        m = _SET_RE.match(tok)
        if not m:
            return 0, 0, 0, 0, 0, False
        a = int(m.group(1))
        b = int(m.group(2))
        if max(a, b) >= 10 and abs(a - b) <= 4 and (ws + ls) >= 2:
            return 0, 0, 0, 0, 0, False
        wg += a
        lg += b
        if a > b:
            ws += 1
        elif b > a:
            ls += 1
        else:
            return 0, 0, 0, 0, 0, False
        if m.group(3) is not None or (max(a, b) == 7 and min(a, b) == 6):
            ntb += 1

    tot_g = wg + lg
    if best_of == 5:
        valid = (ws == 3) and (ls in (0, 1, 2)) and (tot_g >= 18)
    else:
        valid = (ws == 2) and (ls in (0, 1)) and (tot_g >= 12)
    return ws, ls, wg, lg, ntb, valid


def _load_raw_scores_2019_2026(raw_gh_dir: Path = RAW_GH_DIR) -> pd.DataFrame:
    parts = []
    for tour in ("atp", "wta"):
        tdir = raw_gh_dir / tour
        for yr in range(2019, 2027):
            fp = tdir / f"{tour}_matches_{yr}.csv"
            if not fp.exists():
                continue
            d = pd.read_csv(
                fp,
                usecols=["tourney_date", "winner_id", "loser_id", "score", "best_of"],
                low_memory=False,
            )
            dt = pd.to_datetime(d["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
            wu = tour + ":" + d["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
            lu = tour + ":" + d["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
            u_lo = np.minimum(wu, lu)
            u_hi = np.maximum(wu, lu)
            d["pair_key"] = dt.dt.strftime("%Y-%m-%d") + "|" + tour + "|" + u_lo + "|" + u_hi
            d["raw_best_of"] = pd.to_numeric(d["best_of"], errors="coerce")
            parts.append(d[["pair_key", "score", "raw_best_of"]])
    return pd.concat(parts, ignore_index=True).drop_duplicates("pair_key", keep="first")


def load_completed_derivatives_dataset(
    wf_path: Path | None = None,
    elo_path: Path | None = None,
    bl_feat_path: Path | None = None,
    deriv_feat_path: Path | None = None,
    raw_gh_dir: Path = RAW_GH_DIR,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load completed 2019-2026 ATP+WTA derivatives dataset aligned bit-for-bit with eval_oos.py.

    Returns `(df, X_base, X_ext_64, y, X_disp_16)`.
    """
    wf_p = wf_path or (SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    elo_p = elo_path or (SCRATCH_DIR / "elo_raw_ratings_full.parquet")
    bl_p = bl_feat_path or (SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet")
    dv_p = deriv_feat_path or (SCRATCH_DIR / "base_layer_deriv_features_2019_2026.parquet")

    raw = pd.read_parquet(wf_p)
    raw = raw[raw["year"].between(2019, 2026)].copy()
    raw["date"] = pd.to_datetime(raw["date"])

    elo_cols = ["date", "tour", "winner_uid", "loser_uid", "surface", "best_of"]
    elo = pd.read_parquet(elo_p, columns=elo_cols)
    elo["date"] = pd.to_datetime(elo["date"])
    keys = ["date", "tour", "winner_uid", "loser_uid"]
    elo = elo.drop_duplicates(keys)
    raw = raw.merge(elo, on=keys, how="left")
    raw = raw.sort_values(["date", "tour", "winner_uid", "loser_uid"]).reset_index(drop=True)

    u_lo = np.minimum(raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    u_hi = np.maximum(raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    raw["pair_key"] = raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["tour"].astype(str) + "|" + u_lo + "|" + u_hi

    scores_df = _load_raw_scores_2019_2026(raw_gh_dir=raw_gh_dir)
    raw = raw.merge(scores_df, on="pair_key", how="left")

    bo_arr = pd.to_numeric(raw["best_of"], errors="coerce").fillna(raw["raw_best_of"]).fillna(3).astype(int).to_numpy()
    parsed = [_parse_completed_score(sc, int(b)) for sc, b in zip(raw["score"].values, bo_arr)]
    ws = np.array([p[0] for p in parsed], dtype=np.int32)
    ls = np.array([p[1] for p in parsed], dtype=np.int32)
    wg = np.array([p[2] for p in parsed], dtype=np.int32)
    lg = np.array([p[3] for p in parsed], dtype=np.int32)
    valid_mask = np.array([p[5] for p in parsed], dtype=bool)

    raw = raw.loc[valid_mask].reset_index(drop=True)
    bo_arr = bo_arr[valid_mask]
    ws, ls, wg, lg = ws[valid_mask], ls[valid_mask], wg[valid_mask], lg[valid_mask]

    y = raw["y"].to_numpy(dtype=np.float64)
    u1 = np.where(y == 1.0, raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    u2 = np.where(y == 1.0, raw["loser_uid"].astype(str), raw["winner_uid"].astype(str))
    u_lo2 = np.minimum(u1, u2)
    u_hi2 = np.maximum(u1, u2)
    orient = np.where(u1 < u2, 1.0, -1.0)[:, None]
    d_str = raw["date"].dt.strftime("%Y-%m-%d").to_numpy()
    t_str = raw["tour"].astype(str).to_numpy()
    pair_keys = pd.Index(d_str + "|" + t_str + "|" + u_lo2 + "|" + u_hi2)

    sets_a = np.where(y == 1.0, ws, ls)
    sets_b = np.where(y == 1.0, ls, ws)
    y_set_code = np.array([f"{int(a)}-{int(b)}" for a, b in zip(sets_a, sets_b)], dtype=object)
    total_games = (wg + lg).astype(np.float64)
    over_22_5 = (total_games > 22.5).astype(np.float64)

    df = pd.DataFrame({
        "match_key": d_str + "|" + t_str + "|" + u1 + "|" + u2,
        "pair_key": pair_keys.to_numpy(),
        "date": raw["date"],
        "year": raw["year"].astype(int),
        "tour": raw["tour"].astype(str),
        "is_wta": (raw["tour"].astype(str).str.lower() == "wta").astype(np.float64),
        "surface": raw["surface"].fillna("Hard").astype(str),
        "best_of": bo_arr.astype(np.int32),
        "y": y,
        "y_set_code": y_set_code,
        "total_games": total_games,
        "over_22_5": over_22_5,
    })

    X_base = np.column_stack([
        raw["L_v6"].to_numpy(dtype=np.float64),
        raw["L_m3"].to_numpy(dtype=np.float64),
        raw[blm.AUX_LEAN].fillna(0.0).to_numpy(dtype=np.float64),
    ])

    bl_tbl = pd.read_parquet(bl_p).set_index("pair_key")
    sub_bl = bl_tbl.reindex(pair_keys)[blm.ALL_RAW_DIFF_COLS].fillna(0.0).to_numpy(dtype=np.float64) * orient
    is_wta_col = df["is_wta"].to_numpy(dtype=np.float64)[:, None]
    idx_brk = blm.ALL_RAW_DIFF_COLS.index("b3_break_prob_skill_diff")
    idx_gkal = blm.ALL_RAW_DIFF_COLS.index("b3_alltier_game_kalman_diff")
    X_ext = np.hstack([sub_bl, is_wta_col * sub_bl[:, idx_brk : idx_brk + 1], is_wta_col * sub_bl[:, idx_gkal : idx_gkal + 1]])

    dv_tbl = pd.read_parquet(dv_p).set_index("pair_key")
    X_disp = dv_tbl.reindex(pair_keys)[B1_B2_DISP_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    return df, X_base, X_ext, y, X_disp


def compute_derivative_losses(df: pd.DataFrame, pred: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute exact per-match strictly proper scoring vectors matching eval_oos.py."""
    is5 = df["best_of"].to_numpy(dtype=np.int32) == 5
    yc = df["y_set_code"].astype(str).to_numpy()
    b3_map = {"2-0": 0, "2-1": 1, "1-2": 2, "0-2": 3}
    b5_map = {"3-0": 0, "3-1": 1, "3-2": 2, "2-3": 3, "1-3": 4, "0-3": 5}
    b3 = np.column_stack([pred[c].to_numpy(dtype=np.float64) for c in ("p_2_0", "p_2_1", "p_1_2", "p_0_2")])
    b5 = np.column_stack([pred[c].to_numpy(dtype=np.float64) for c in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")])
    pt = np.array([b5[i, b5_map[yc[i]]] if is5[i] else b3[i, b3_map[yc[i]]] for i in range(len(df))], dtype=np.float64)
    sb_mll = -np.log(_clip_p(pt))

    y_tg = df["total_games"].to_numpy(dtype=np.float64)
    mu = pred["exp_total_games"].to_numpy(dtype=np.float64)
    sd = np.maximum(pred["sd_total_games"].to_numpy(dtype=np.float64), 0.25)
    z = (y_tg - mu) / sd
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    tg_crps = sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    tg_ae = np.abs(y_tg - mu)

    y_o = df["over_22_5"].to_numpy(dtype=np.float64)
    po = _clip_p(pred["p_over_22_5"].to_numpy(dtype=np.float64))
    ou_ll = -(y_o * np.log(po) + (1.0 - y_o) * np.log(1.0 - po))
    joint = 0.5 * sb_mll + 0.25 * (tg_crps / 5.0) + 0.25 * ou_ll
    return {
        "joint_loss": joint,
        "sb_mll": sb_mll,
        "tg_crps": tg_crps,
        "tg_ae": tg_ae,
        "ou225_ll": ou_ll,
    }


def _fit_group_sigmas(
    df: pd.DataFrame,
    p_win: np.ndarray,
    base_spw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize baseline `(log_sigma_sum, log_sigma_diff)` separately for ATP Bo3, ATP Bo5, WTA Bo3."""
    init_u = float(math.log(BASELINE_SIGMA_SUM))
    init_v = float(math.log(BASELINE_SIGMA_DIFF))
    gids = _group_ids_from_df(df)
    log_ss_grp = np.full(3, init_u, dtype=np.float64)
    log_sd_grp = np.full(3, init_v, dtype=np.float64)

    for g in (0, 1, 2):
        m = gids == g
        if not np.any(m):
            continue
        sub_df = df.loc[m].reset_index(drop=True)
        pw_g = p_win[m]
        spw_g = base_spw[m]
        bo_g = sub_df["best_of"].to_numpy(dtype=np.int32)

        def obj(theta: np.ndarray) -> float:
            u = float(np.clip(theta[0], math.log(0.02), math.log(0.60)))
            v = float(np.clip(theta[1], math.log(0.02), math.log(0.60)))
            pr = price_joint_derivatives(
                pw_g,
                base_spw=spw_g,
                best_of=bo_g,
                sigma_sum_override=np.full(len(pw_g), math.exp(u)),
                sigma_diff_override=np.full(len(pw_g), math.exp(v)),
                n_quad=3,
                n_iter=14,
            )
            prior_pen = 0.0005 * ((u - init_u) ** 2 + (v - init_v) ** 2)
            return float(compute_derivative_losses(sub_df, pr)["joint_loss"].mean() + prior_pen)

        res = minimize(
            obj,
            np.array([init_u, init_v], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 28, "xatol": 0.03, "fatol": 2e-5},
        )
        log_ss_grp[g] = float(np.clip(res.x[0], math.log(0.02), math.log(0.60)))
        log_sd_grp[g] = float(np.clip(res.x[1], math.log(0.02), math.log(0.60)))

    return log_ss_grp, log_sd_grp


def _newton_ridge_step(X: np.ndarray, grad: np.ndarray, hess: np.ndarray, lam: float) -> np.ndarray:
    h_pos = np.maximum(hess, 1e-4)
    A = X.T @ (h_pos[:, None] * X) + float(lam) * np.eye(X.shape[1])
    b = -(X.T @ grad)
    return np.linalg.solve(A, b).astype(np.float64)


def _fit_dispersion_core(
    df: pd.DataFrame,
    p_win: np.ndarray,
    X_disp: np.ndarray,
    lam_grid: tuple[float, ...] = LAM_GRID_DEFAULT,
    fixed_lam: float | None = None,
) -> dict[str, Any]:
    """Fit H4 group sigmas + B1/B2 Newton-Ridge dispersion modulation on a training dataframe."""
    base_spw = default_base_spw(df["tour"], df["surface"])
    bo = df["best_of"].to_numpy(dtype=np.int32)
    gids = _group_ids_from_df(df)

    log_ss_grp, log_sd_grp = _fit_group_sigmas(df, p_win, base_spw)
    u0 = log_ss_grp[gids]
    v0 = log_sd_grp[gids]

    eps = 0.08

    def _loss_at(u_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
        pr = price_joint_derivatives(
            p_win,
            base_spw=base_spw,
            best_of=bo,
            sigma_sum_override=np.exp(np.clip(u_vec, math.log(SIGMA_MIN), math.log(SIGMA_MAX))),
            sigma_diff_override=np.exp(np.clip(v_vec, math.log(SIGMA_MIN), math.log(SIGMA_MAX))),
            n_quad=3,
            n_iter=14,
        )
        return compute_derivative_losses(df, pr)["joint_loss"]

    L0 = _loss_at(u0, v0)
    Lu_p = _loss_at(u0 + eps, v0)
    Lu_m = _loss_at(u0 - eps, v0)
    Lv_p = _loss_at(u0, v0 + eps)
    Lv_m = _loss_at(u0, v0 - eps)

    g_u = (Lu_p - Lu_m) / (2.0 * eps)
    h_u = np.clip((Lu_p - 2.0 * L0 + Lu_m) / (eps * eps), 1e-4, 2.0)
    g_v = (Lv_p - Lv_m) / (2.0 * eps)
    h_v = np.clip((Lv_p - 2.0 * L0 + Lv_m) / (eps * eps), 1e-4, 2.0)

    X_raw = np.asarray(X_disp, dtype=np.float64)
    mu_x = X_raw.mean(axis=0)
    sd_x = np.maximum(X_raw.std(axis=0), 1e-6)
    Xs = (X_raw - mu_x) / sd_x

    if fixed_lam is not None:
        best_lam = float(fixed_lam)
    else:
        years = df["year"].to_numpy(dtype=np.int32)
        uniq_yrs = sorted(np.unique(years))
        best_lam = 1e9
        best_cv = float(L0.mean())
        if len(uniq_yrs) >= 2:
            for lam in lam_grid:
                if lam >= 1e8:
                    cv_l = float(L0.mean())
                else:
                    du_oof = np.zeros(len(df), dtype=np.float64)
                    dv_oof = np.zeros(len(df), dtype=np.float64)
                    for yr in uniq_yrs:
                        tr_m = years != yr
                        te_m = ~tr_m
                        mx_f = X_raw[tr_m].mean(axis=0)
                        sx_f = np.maximum(X_raw[tr_m].std(axis=0), 1e-6)
                        Xtr_f = (X_raw[tr_m] - mx_f) / sx_f
                        Xte_f = (X_raw[te_m] - mx_f) / sx_f
                        wu_f = _newton_ridge_step(Xtr_f, g_u[tr_m], h_u[tr_m], lam)
                        wv_f = _newton_ridge_step(Xtr_f, g_v[tr_m], h_v[tr_m], lam)
                        du_oof[te_m] = np.clip(Xte_f @ wu_f, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
                        dv_oof[te_m] = np.clip(Xte_f @ wv_f, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
                    cv_l = float(_loss_at(u0 + du_oof, v0 + dv_oof).mean())
                if cv_l < best_cv - 1e-6:
                    best_cv = cv_l
                    best_lam = float(lam)
        else:
            best_lam = float(lam_grid[0])

    if best_lam >= 1e8:
        w_u = np.zeros(Xs.shape[1], dtype=np.float64)
        w_v = np.zeros(Xs.shape[1], dtype=np.float64)
    else:
        w_u = _newton_ridge_step(Xs, g_u, h_u, best_lam)
        w_v = _newton_ridge_step(Xs, g_v, h_v, best_lam)

    groups_dict = {
        gk: {
            "log_sigma_sum": float(log_ss_grp[idx]),
            "log_sigma_diff": float(log_sd_grp[idx]),
            "sigma_sum": float(math.exp(log_ss_grp[idx])),
            "sigma_diff": float(math.exp(log_sd_grp[idx])),
        }
        for idx, gk in enumerate(GROUP_KEYS)
    }
    return {
        "groups": groups_dict,
        "log_ss_grp": log_ss_grp,
        "log_sd_grp": log_sd_grp,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "w_u": w_u,
        "w_v": w_v,
        "lam_disp": float(best_lam),
    }


def _apply_dispersion_batch(
    fit_params: dict[str, Any],
    df: pd.DataFrame,
    X_disp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gids = _group_ids_from_df(df)
    log_ss_grp = np.asarray(fit_params["log_ss_grp"], dtype=np.float64)
    log_sd_grp = np.asarray(fit_params["log_sd_grp"], dtype=np.float64)
    mu_x = np.asarray(fit_params["mu_x"], dtype=np.float64)
    sd_x = np.maximum(np.asarray(fit_params["sd_x"], dtype=np.float64), 1e-6)
    w_u = np.asarray(fit_params["w_u"], dtype=np.float64)
    w_v = np.asarray(fit_params["w_v"], dtype=np.float64)

    Xs = (np.asarray(X_disp, dtype=np.float64) - mu_x) / sd_x
    log_ss = log_ss_grp[gids] + np.clip(Xs @ w_u, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
    log_sd = log_sd_grp[gids] + np.clip(Xs @ w_v, DELTA_LOG_SIGMA_MIN, DELTA_LOG_SIGMA_MAX)
    sig_sum = np.exp(np.clip(log_ss, math.log(SIGMA_MIN), math.log(SIGMA_MAX)))
    sig_diff = np.exp(np.clip(log_sd, math.log(SIGMA_MIN), math.log(SIGMA_MAX)))
    return sig_sum, sig_diff


def fit_deriv_dispersion_model(
    wf_path: Path | None = None,
    elo_path: Path | None = None,
    bl_feat_path: Path | None = None,
    deriv_feat_path: Path | None = None,
    raw_gh_dir: Path = RAW_GH_DIR,
    lam_ext_b5: float = 2000.0,
    lam_grid: tuple[float, ...] = LAM_GRID_DEFAULT,
    fixed_lam_disp: float | None = None,
    verify_oos: bool = True,
    df: pd.DataFrame | None = None,
    X_disp: np.ndarray | None = None,
    p_win: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit H4 Bo3/Bo5/tour dispersion + B1/B2 Newton-Ridge weights and verify 2025-2026 OOS parity.

    When `df`, `X_disp`, and `p_win` are all supplied (e.g. in unit tests), fits directly on
    the provided synthetic dataset without reading local scratch parquets.
    Otherwise loads the canonical 2019-2026 completed derivatives dataset, verifies exact locked
    2025-2026 OOS parity (`Joint = 0.955548`, `TG CRPS = 3.48327`, `Set Betting mLL = 1.258524`)
    when `verify_oos=True`, and then fits the full 2019-2026 production JSON artifact.
    """
    if df is not None and X_disp is not None and p_win is not None:
        years = df["year"].to_numpy(dtype=np.int32)
        fit_full = _fit_dispersion_core(
            df.reset_index(drop=True),
            np.asarray(p_win, dtype=np.float64),
            np.asarray(X_disp, dtype=np.float64),
            lam_grid=lam_grid,
            fixed_lam=fixed_lam_disp,
        )
        return _assemble_model_json(
            fit_full=fit_full,
            years=years,
            n_train=len(df),
            oos_report={},
        )

    full_df, X_base, X_ext, y, full_X_disp = load_completed_derivatives_dataset(
        wf_path=wf_path,
        elo_path=elo_path,
        bl_feat_path=bl_feat_path,
        deriv_feat_path=deriv_feat_path,
        raw_gh_dir=raw_gh_dir,
    )
    years = full_df["year"].to_numpy(dtype=np.int32)

    oos_report: dict[str, Any] = {}
    if verify_oos:
        tr_m = years <= 2024
        ho_m = (years == 2025) | (years == 2026)
        tr_df = full_df.loc[tr_m].reset_index(drop=True)
        ho_df = full_df.loc[ho_m].reset_index(drop=True)

        # Baseline legacy R1_v7_Lean + default (sigma_form=0.22, rho_form=0.85, ev=0.04)
        w_b0, sd_b0 = blm.fit_baseline_r1_lean(X_base[tr_m], y[tr_m])
        L_ho_base = np.column_stack([X_base[ho_m, :2], X_base[ho_m, 2:] / sd_b0]) @ w_b0
        p_ho_base = _clip_p(blm._sig_vec(L_ho_base))
        ho_base_spw = default_base_spw(ho_df["tour"], ho_df["surface"])
        pr_base = price_joint_derivatives(
            p_match_target=p_ho_base,
            base_spw=ho_base_spw,
            best_of=ho_df["best_of"].to_numpy(dtype=np.int32),
            n_quad=5,
            n_iter=24,
        )
        base_losses = compute_derivative_losses(ho_df, pr_base)

        # B5 win-probability anchor fit strictly on <= 2024
        w_j, sd_bj, sd_ej = blm.fit_mirrored_ridge_joint(
            X_base[tr_m], X_ext[tr_m], y[tr_m], lam_ext=lam_ext_b5
        )
        L_tr_b5 = np.column_stack([X_base[tr_m, :2], X_base[tr_m, 2:] / sd_bj, X_ext[tr_m] / sd_ej]) @ w_j
        L_ho_b5 = np.column_stack([X_base[ho_m, :2], X_base[ho_m, 2:] / sd_bj, X_ext[ho_m] / sd_ej]) @ w_j
        p_tr_b5 = _clip_p(blm._sig_vec(L_tr_b5))
        p_ho_b5 = _clip_p(blm._sig_vec(L_ho_b5))

        fit_oos = _fit_dispersion_core(
            tr_df,
            p_tr_b5,
            full_X_disp[tr_m],
            lam_grid=lam_grid,
            fixed_lam=fixed_lam_disp,
        )
        sig_sum_ho, sig_diff_ho = _apply_dispersion_batch(fit_oos, ho_df, full_X_disp[ho_m])
        pr_ho = price_joint_derivatives(
            p_match_target=p_ho_b5,
            base_spw=ho_base_spw,
            best_of=ho_df["best_of"].to_numpy(dtype=np.int32),
            sigma_sum_override=sig_sum_ho,
            sigma_diff_override=sig_diff_ho,
            n_quad=5,
            n_iter=24,
        )
        ho_losses = compute_derivative_losses(ho_df, pr_ho)

        joint_oos = float(ho_losses["joint_loss"].mean())
        sb_oos = float(ho_losses["sb_mll"].mean())
        crps_oos = float(ho_losses["tg_crps"].mean())
        mae_oos = float(ho_losses["tg_ae"].mean())
        ou_oos = float(ho_losses["ou225_ll"].mean())

        base_joint = float(base_losses["joint_loss"].mean())
        base_sb = float(base_losses["sb_mll"].mean())
        base_crps = float(base_losses["tg_crps"].mean())
        base_mae = float(base_losses["tg_ae"].mean())
        base_ou = float(base_losses["ou225_ll"].mean())

        if abs(joint_oos - 0.955548) > 3e-6:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED on Joint: got {joint_oos:.6f}, expected 0.955548"
            )
        if abs(crps_oos - 3.48327) > 3e-5:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED on TG CRPS: got {crps_oos:.5f}, expected 3.48327"
            )
        if abs(sb_oos - 1.258524) > 3e-6:
            raise RuntimeError(
                f"Locked 2025-2026 OOS parity check FAILED on Set Betting mLL: got {sb_oos:.6f}, expected 1.258524"
            )

        oos_report = {
            "n_oos": int(ho_m.sum()),
            "n_bo3": int((ho_df["best_of"] == 3).sum()),
            "n_bo5": int((ho_df["best_of"] == 5).sum()),
            "baseline_joint_loss": round(base_joint, 6),
            "joint_loss": round(joint_oos, 6),
            "delta_joint_vs_baseline": round(joint_oos - base_joint, 6),
            "baseline_set_betting_mll": round(base_sb, 6),
            "set_betting_mll": round(sb_oos, 6),
            "baseline_total_games_crps": round(base_crps, 5),
            "total_games_crps": round(crps_oos, 5),
            "baseline_total_games_mae": round(base_mae, 4),
            "total_games_mae": round(mae_oos, 4),
            "baseline_ou_22_5_ll": round(base_ou, 6),
            "ou_22_5_ll": round(ou_oos, 6),
            "lam_disp_oos": float(fit_oos["lam_disp"]),
            "oos_fit_params": {
                "groups": fit_oos["groups"],
                "mu_x": [float(v) for v in fit_oos["mu_x"]],
                "sd_x": [float(v) for v in fit_oos["sd_x"]],
                "w_log_sigma_sum": [float(v) for v in fit_oos["w_u"]],
                "w_log_sigma_diff": [float(v) for v in fit_oos["w_v"]],
            },
        }

    # Full production fit on 2019-2026 completed matches
    w_full, sd_bf, sd_ef = blm.fit_mirrored_ridge_joint(X_base, X_ext, y, lam_ext=lam_ext_b5)
    L_all_b5 = np.column_stack([X_base[:, :2], X_base[:, 2:] / sd_bf, X_ext / sd_ef]) @ w_full
    p_all_b5 = _clip_p(blm._sig_vec(L_all_b5))

    fit_full = _fit_dispersion_core(
        full_df,
        p_all_b5,
        full_X_disp,
        lam_grid=lam_grid,
        fixed_lam=fixed_lam_disp,
    )
    return _assemble_model_json(
        fit_full=fit_full,
        years=years,
        n_train=len(full_df),
        oos_report=oos_report,
    )


def _assemble_model_json(
    fit_full: dict[str, Any],
    years: np.ndarray,
    n_train: int,
    oos_report: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model_version": "v7.2_deriv_dispersion_h4_b1b2",
        "source_pr": "dropshotverse#93",
        "champion_tag": "h4_b1_b2_fatigue_layoff_dispersion",
        "trained_years": f"{int(years.min())}-{int(years.max())}",
        "n_train_matches": int(n_train),
        "lam_disp": float(fit_full["lam_disp"]),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_legacy_defaults": {
            "sigma_form": LEGACY_SIGMA_FORM,
            "rho_form": LEGACY_RHO_FORM,
            "epistemic_var": LEGACY_EPISTEMIC_VAR,
            "sigma_sum": BASELINE_SIGMA_SUM,
            "sigma_diff": BASELINE_SIGMA_DIFF,
        },
        "bounds": {
            "delta_log_sigma_min": DELTA_LOG_SIGMA_MIN,
            "delta_log_sigma_max": DELTA_LOG_SIGMA_MAX,
            "sigma_min": SIGMA_MIN,
            "sigma_max": SIGMA_MAX,
        },
        "group_order": list(GROUP_KEYS),
        "groups": fit_full["groups"],
        "feature_names": list(B1_B2_DISP_COLS),
        "mu_x": [float(v) for v in fit_full["mu_x"]],
        "sd_x": [float(v) for v in fit_full["sd_x"]],
        "w_log_sigma_sum": [float(v) for v in fit_full["w_u"]],
        "w_log_sigma_diff": [float(v) for v in fit_full["w_v"]],
        "locked_oos_2025_2026_verification": oos_report,
    }


def validate_deriv_dispersion_model_json(model_json: Any) -> dict[str, Any]:
    """Validate schema, group keys, bounds, and finiteness of `v7_deriv_dispersion_model.json`."""
    if not isinstance(model_json, dict):
        raise ValueError("v7_deriv_dispersion_model.json must be a JSON object")

    n_feat = len(B1_B2_DISP_COLS)
    if list(model_json.get("feature_names") or []) != list(B1_B2_DISP_COLS):
        raise ValueError(f"v7_deriv_dispersion_model.json feature_names mismatch (expected {n_feat} features)")

    groups = model_json.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("v7_deriv_dispersion_model.json missing groups dict")
    for gk in GROUP_KEYS:
        g = groups.get(gk)
        if not isinstance(g, dict):
            raise ValueError(f"v7_deriv_dispersion_model.json missing group '{gk}'")
        for fld in ("log_sigma_sum", "log_sigma_diff", "sigma_sum", "sigma_diff"):
            val = _f(g.get(fld), float("nan"))
            if not math.isfinite(val):
                raise ValueError(f"v7_deriv_dispersion_model.json non-finite {gk}.{fld}")
        if not (SIGMA_MIN <= float(g["sigma_sum"]) <= SIGMA_MAX):
            raise ValueError(f"v7_deriv_dispersion_model.json out-of-bounds {gk}.sigma_sum={g['sigma_sum']}")
        if not (SIGMA_MIN <= float(g["sigma_diff"]) <= SIGMA_MAX):
            raise ValueError(f"v7_deriv_dispersion_model.json out-of-bounds {gk}.sigma_diff={g['sigma_diff']}")

    for vec_key in ("mu_x", "sd_x", "w_log_sigma_sum", "w_log_sigma_diff"):
        arr = np.asarray(model_json.get(vec_key) or [], dtype=np.float64)
        if len(arr) != n_feat or not np.all(np.isfinite(arr)):
            raise ValueError(f"v7_deriv_dispersion_model.json invalid or non-finite {vec_key}")
    sd_arr = np.asarray(model_json["sd_x"], dtype=np.float64)
    if np.any(sd_arr <= 0.0):
        raise ValueError("v7_deriv_dispersion_model.json sd_x must be strictly positive")

    return model_json


def write_deriv_dispersion_model_json(
    model_json: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """Validate and atomically write `v7_deriv_dispersion_model.json`."""
    validate_deriv_dispersion_model_json(model_json)
    target = Path(out_path) if out_path is not None else DERIV_DISP_MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def load_deriv_dispersion_model(
    model_path: Path | None = None,
    allow_remote: bool = True,
) -> dict[str, Any] | None:
    """Lazy-load `v7_deriv_dispersion_model.json` (auto-fetching from R2 if absent locally)."""
    global _DERIV_MODEL_CACHE, _DERIV_MODEL_CHECKED
    if model_path is None and _DERIV_MODEL_CHECKED:
        return _DERIV_MODEL_CACHE

    p = Path(model_path) if model_path is not None else DERIV_DISP_MODEL_PATH
    if not p.exists() and allow_remote:
        try:
            req = urllib.request.Request(
                DERIV_DISP_MODEL_R2_URL, headers={"User-Agent": "dropshotverse-v72-deriv/1.0"}
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_txt = resp.read().decode("utf-8")
            obj = json.loads(raw_txt)
            validate_deriv_dispersion_model_json(obj)
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(raw_txt, encoding="utf-8")
            except Exception:
                pass
            if model_path is None:
                _DERIV_MODEL_CACHE = obj
                _DERIV_MODEL_CHECKED = True
            return obj
        except Exception:
            if model_path is None:
                _DERIV_MODEL_CHECKED = True
            return None

    if not p.exists():
        if model_path is None:
            _DERIV_MODEL_CHECKED = True
        return None

    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        validate_deriv_dispersion_model_json(obj)
    except Exception:
        obj = None

    if model_path is None:
        _DERIV_MODEL_CACHE = obj
        _DERIV_MODEL_CHECKED = True
    return obj


# ---------------------------------------------------------------------------
# Exact Symmetric Live Dispersion Inference Helper
# ---------------------------------------------------------------------------

_DERIV_BL_SENTINEL_KEYS: tuple[str, ...] = (
    "bl_days_since_last_comp",
    "bl_first_back_ret",
    "bl_ret_decay_21d",
    "bl_mins_3d",
    "bl_sets_3d",
    "bl_games_7d",
    "bl_kal_s",
    "bl_kal_g",
)


def has_deriv_dispersion_state(state: dict[str, Any] | None) -> bool:
    """Return True if a player state dict carries valid causal `bl_*` dispersion signals."""
    if not isinstance(state, dict) or not state:
        return False
    if "bl_has_state" in state:
        return _f(state.get("bl_has_state"), 0.0) >= 0.5
    for k in _DERIV_BL_SENTINEL_KEYS:
        if k in state and math.isfinite(_f(state.get(k), float("nan"))):
            return True
    return False


def _extract_single_player_disp_state(
    state: dict[str, Any],
    match_ts: pd.Timestamp | None,
    entry_str: str,
    mu_x_map: dict[str, float],
) -> dict[str, float]:
    asof = pd.to_datetime(state.get("ratings_as_of"), errors="coerce")
    if pd.notna(asof) and getattr(asof, "tzinfo", None) is not None:
        asof = asof.tz_localize(None)
    dt_d = (
        max(0.0, float((match_ts - asof).days))
        if (match_ts is not None and pd.notna(match_ts) and pd.notna(asof))
        else 0.0
    )

    # B1: layoff, retirement decay, entry
    raw_dsl = _f(state.get("bl_days_since_last_comp"), float("nan"))
    if not math.isfinite(raw_dsl):
        raw_dsl = _f(state.get("days_since_last"), 14.0)
    days_off = min(365.0, max(1.0, raw_dsl + dt_d))
    log_days_off = math.log1p(days_off)
    lay60 = 1.0 if days_off > 60.0 else 0.0
    lay120 = 1.0 if days_off > 120.0 else 0.0

    first_back_ret = 1.0 if _f(state.get("bl_first_back_ret"), 0.0) >= 0.5 else 0.0
    ds_ret = _f(state.get("bl_days_since_self_ret"), 999.0)
    if dt_d == 0.0 and ("bl_ret_decay_21d" in state) and math.isfinite(_f(state.get("bl_ret_decay_21d"), float("nan"))):
        ret_d21 = max(0.0, min(1.0, _f(state.get("bl_ret_decay_21d"), 0.0)))
    else:
        gap_r = ds_ret + dt_d
        ret_d21 = math.exp(-max(1.0, gap_r) / 21.0) if gap_r <= 365.0 else 0.0

    ent_up = str(entry_str or "").strip().upper()
    entry_wc = 1.0 if ent_up == "WC" else 0.0
    entry_pr = 1.0 if ent_up in ("PR", "SR") else 0.0

    # B2: short-window fatigue (decays smoothly to 0 beyond window)
    w3 = math.exp(-dt_d / 3.0) if dt_d <= 3.0 else 0.0
    w3_lin = max(0.0, 1.0 - dt_d / 3.0) if dt_d <= 3.0 else 0.0
    w7_lin = max(0.0, 1.0 - dt_d / 7.0) if dt_d <= 7.0 else 0.0
    min_3d = max(0.0, _f(state.get("bl_mins_3d"), 0.0)) * w3
    sets_3d = max(0.0, _f(state.get("bl_sets_3d"), 0.0)) * w3_lin
    games_7d = max(0.0, _f(state.get("bl_games_7d"), 0.0)) * w7_lin
    prior_5set_tb = max(0.0, _f(state.get("bl_prior_5set_tb"), 0.0)) if dt_d <= 3.0 else 0.0
    prior_heavy_min = max(0.0, _f(state.get("bl_prior_heavy_min"), 0.0)) if dt_d <= 3.0 else 0.0
    prev_wk_deep = max(0.0, _f(state.get("bl_prev_wk_deep"), 0.0)) if dt_d <= 10.0 else 0.0

    if "bl_st_sets" in state and math.isfinite(_f(state.get("bl_st_sets"), float("nan"))):
        st_sets = max(0.0, _f(state.get("bl_st_sets"), 0.0)) if dt_d <= 5.0 else 0.0
    else:
        st_sets = 0.5 * mu_x_map.get("b2_st_sets_sum", 5.675)

    # B3 uncertainty: neutral mean-imputation when live snapshot omits Kalman variance cols
    if "bl_kal_unc" in state and math.isfinite(_f(state.get("bl_kal_unc"), float("nan"))):
        kal_unc = max(0.0, _f(state.get("bl_kal_unc")))
    elif (
        "bl_kal_s_var" in state
        and "bl_kal_r_var" in state
        and math.isfinite(_f(state.get("bl_kal_s_var"), float("nan")))
        and math.isfinite(_f(state.get("bl_kal_r_var"), float("nan")))
    ):
        kal_unc = math.sqrt(max(0.0, _f(state.get("bl_kal_s_var")) + _f(state.get("bl_kal_r_var"))))
    else:
        kal_unc = 0.5 * mu_x_map.get("b3_kal_unc_sum", 0.0666)

    if "bl_kal_w_unc" in state and math.isfinite(_f(state.get("bl_kal_w_unc"), float("nan"))):
        kal_w_unc = max(0.0, _f(state.get("bl_kal_w_unc")))
    elif "bl_kal_w_var" in state and math.isfinite(_f(state.get("bl_kal_w_var"), float("nan"))):
        kal_w_unc = math.sqrt(max(0.0, _f(state.get("bl_kal_w_var"))))
    else:
        kal_w_unc = 0.5 * mu_x_map.get("b3_kal_w_unc_sum", 0.7969)

    return {
        "first_back_ret": first_back_ret,
        "ret_d21": ret_d21,
        "log_days_off": log_days_off,
        "lay60": lay60,
        "lay120": lay120,
        "entry_wc": entry_wc,
        "entry_pr": entry_pr,
        "min_3d": min_3d,
        "sets_3d": sets_3d,
        "games_7d": games_7d,
        "prior_5set_tb": prior_5set_tb,
        "prior_heavy_min": prior_heavy_min,
        "prev_wk_deep": prev_wk_deep,
        "st_sets": st_sets,
        "kal_unc": kal_unc,
        "kal_w_unc": kal_w_unc,
    }


def build_deriv_dispersion_features(
    p1_state: dict[str, Any],
    p2_state: dict[str, Any],
    *,
    mu_x: np.ndarray | list[float] | None = None,
    match_date: str | pd.Timestamp | None = None,
    p1_entry: str = "",
    p2_entry: str = "",
) -> np.ndarray:
    """Build exact 16-element player-swap-symmetric feature vector aligned to `B1_B2_DISP_COLS`."""
    m_ts = pd.to_datetime(match_date, errors="coerce") if match_date is not None else None
    if m_ts is not None and pd.notna(m_ts) and getattr(m_ts, "tzinfo", None) is not None:
        m_ts = m_ts.tz_localize(None)

    mu_map: dict[str, float] = {}
    if mu_x is not None and len(mu_x) == len(B1_B2_DISP_COLS):
        mu_map = {col: _f(v, 0.0) for col, v in zip(B1_B2_DISP_COLS, mu_x)}

    s1 = _extract_single_player_disp_state(p1_state, m_ts, p1_entry, mu_map)
    s2 = _extract_single_player_disp_state(p2_state, m_ts, p2_entry, mu_map)

    vals = [
        s1["first_back_ret"] + s2["first_back_ret"],
        s1["ret_d21"] + s2["ret_d21"],
        s1["log_days_off"] + s2["log_days_off"],
        s1["lay60"] + s2["lay60"],
        s1["lay120"] + s2["lay120"],
        s1["entry_wc"] + s2["entry_wc"],
        s1["entry_pr"] + s2["entry_pr"],
        s1["min_3d"] + s2["min_3d"],
        s1["sets_3d"] + s2["sets_3d"],
        s1["games_7d"] + s2["games_7d"],
        s1["prior_5set_tb"] + s2["prior_5set_tb"],
        s1["prior_heavy_min"] + s2["prior_heavy_min"],
        s1["prev_wk_deep"] + s2["prev_wk_deep"],
        s1["st_sets"] + s2["st_sets"],
        s1["kal_unc"] + s2["kal_unc"],
        s1["kal_w_unc"] + s2["kal_w_unc"],
    ]
    arr = np.asarray(vals, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, 0.0)


def predict_deriv_sigmas(
    p1_state: dict[str, Any] | None,
    p2_state: dict[str, Any] | None,
    tour: str = "atp",
    best_of: int = 3,
    model_json: dict[str, Any] | None = None,
    *,
    match_date: str | pd.Timestamp | None = None,
    p1_entry: str = "",
    p2_entry: str = "",
) -> tuple[float, float]:
    """Predict calibrated 2D-GH `(sigma_sum, sigma_diff)` with exact player-swap symmetry.

    Guarantees:
      - Exact symmetry: `predict_deriv_sigmas(A, B, ...) == predict_deriv_sigmas(B, A, ...)`
        bit-for-bit (when `p1_entry` and `p2_entry` are swapped correspondingly).
      - Strictly positive finite outputs bounded within `[sigma_min, sigma_max]` (`[0.02, 0.65]`).
      - Graceful fallback:
          * When `model_json` is None or malformed: returns legacy production baseline
            `(BASELINE_SIGMA_SUM, BASELINE_SIGMA_DIFF)` (`0.254500`, `0.153720`).
          * When `model_json` is valid but either player lacks `bl_*` state: returns the
            calibrated `(tour, best_of)` group baseline `(sigma_sum_group, sigma_diff_group)`.
    """
    if not isinstance(model_json, dict):
        return float(BASELINE_SIGMA_SUM), float(BASELINE_SIGMA_DIFF)

    groups = model_json.get("groups")
    if not isinstance(groups, dict):
        return float(BASELINE_SIGMA_SUM), float(BASELINE_SIGMA_DIFF)

    g_key = group_key_for_match(tour=tour, best_of=best_of)
    grp = groups.get(g_key)
    if not isinstance(grp, dict):
        return float(BASELINE_SIGMA_SUM), float(BASELINE_SIGMA_DIFF)

    bounds = model_json.get("bounds") or {}
    d_min = _f(bounds.get("delta_log_sigma_min"), DELTA_LOG_SIGMA_MIN)
    d_max = _f(bounds.get("delta_log_sigma_max"), DELTA_LOG_SIGMA_MAX)
    s_min = max(1e-4, _f(bounds.get("sigma_min"), SIGMA_MIN))
    s_max = max(s_min, _f(bounds.get("sigma_max"), SIGMA_MAX))

    base_u = _f(grp.get("log_sigma_sum"), float("nan"))
    base_v = _f(grp.get("log_sigma_diff"), float("nan"))
    if not (math.isfinite(base_u) and math.isfinite(base_v)):
        return float(BASELINE_SIGMA_SUM), float(BASELINE_SIGMA_DIFF)

    grp_sig_sum = float(max(s_min, min(s_max, math.exp(base_u))))
    grp_sig_diff = float(max(s_min, min(s_max, math.exp(base_v))))

    if not (has_deriv_dispersion_state(p1_state) and has_deriv_dispersion_state(p2_state)):
        return grp_sig_sum, grp_sig_diff
    assert p1_state is not None and p2_state is not None

    n_feat = len(B1_B2_DISP_COLS)
    mu_x = np.asarray(model_json.get("mu_x") or [], dtype=np.float64)
    sd_x = np.asarray(model_json.get("sd_x") or [], dtype=np.float64)
    w_u = np.asarray(model_json.get("w_log_sigma_sum") or [], dtype=np.float64)
    w_v = np.asarray(model_json.get("w_log_sigma_diff") or [], dtype=np.float64)
    if (
        len(mu_x) != n_feat
        or len(sd_x) != n_feat
        or len(w_u) != n_feat
        or len(w_v) != n_feat
        or not (
            np.all(np.isfinite(mu_x))
            and np.all(np.isfinite(sd_x))
            and np.all(np.isfinite(w_u))
            and np.all(np.isfinite(w_v))
        )
    ):
        return grp_sig_sum, grp_sig_diff

    x_raw = build_deriv_dispersion_features(
        p1_state,
        p2_state,
        mu_x=mu_x,
        match_date=match_date,
        p1_entry=p1_entry,
        p2_entry=p2_entry,
    )
    xs = (x_raw - mu_x) / np.maximum(sd_x, 1e-6)
    du = float(np.clip(np.dot(xs, w_u), d_min, d_max))
    dv = float(np.clip(np.dot(xs, w_v), d_min, d_max))

    sig_sum = math.exp(base_u + du)
    sig_diff = math.exp(base_v + dv)
    if not (math.isfinite(sig_sum) and math.isfinite(sig_diff)):
        return grp_sig_sum, grp_sig_diff

    return (
        float(max(s_min, min(s_max, sig_sum))),
        float(max(s_min, min(s_max, sig_diff))),
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fit, verify locked 2025-2026 OOS parity, and export v7_deriv_dispersion_model.json."
    )
    ap.add_argument("--no-verify-oos", action="store_true", help="Skip locked 2025-2026 OOS parity verification.")
    ap.add_argument("--out", type=Path, default=DERIV_DISP_MODEL_PATH)
    args = ap.parse_args()

    t0 = time.time()
    print("=== Fitting & Verifying Dropshotverse Derivatives Dispersion Model (H4 + B1/B2) ===", flush=True)
    model_json = fit_deriv_dispersion_model(verify_oos=not args.no_verify_oos)
    out_p = write_deriv_dispersion_model_json(model_json, out_path=args.out)
    ver = model_json.get("locked_oos_2025_2026_verification") or {}
    if ver:
        print(
            f"  Verified locked 2025-2026 OOS (n={ver['n_oos']}): "
            f"Joint={ver['joint_loss']:.6f} (dBase={ver['delta_joint_vs_baseline']:+.6f}), "
            f"SB mLL={ver['set_betting_mll']:.6f}, TG CRPS={ver['total_games_crps']:.5f}, "
            f"TG MAE={ver['total_games_mae']:.4f}, OU22.5 LL={ver['ou_22_5_ll']:.6f}",
            flush=True,
        )
    print("  Production group sigmas (2019-2026):", flush=True)
    for gk in GROUP_KEYS:
        g = model_json["groups"][gk]
        print(f"    {gk:8s}: sigma_sum={g['sigma_sum']:.6f}, sigma_diff={g['sigma_diff']:.6f}", flush=True)
    print(
        f"  Wrote {out_p} ({out_p.stat().st_size:,} bytes, {len(model_json['feature_names'])} features, "
        f"lam_disp={model_json['lam_disp']}, n_train={model_json['n_train_matches']:,}) in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
