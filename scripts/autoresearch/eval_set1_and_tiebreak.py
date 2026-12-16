#!/usr/bin/env python3
"""LOCKED OOS EVALUATION HARNESS - TENNIS FIRST-SET WINNER & TIEBREAK PROPS.

Strictly leak-free chronological locked-OOS autoresearch harness targeting TWO
high-value tennis derivative markets built on Dropshotverse Wave 4 (`mu0_hold_model`
+ H4 dispersion + B5 64-feature causal base layer):

  - Target A (`set1`): First-Set Winner (ATP & WTA, binary Side-A wins Set 1)
  - Target B (`tb_joint`, `tb_match`, `tb_set1`):
      * Tiebreak in Match (Yes / No)
      * First-Set Tiebreak (Yes / No)
      * Joint TB metric: 0.50 * LL(tb_match) + 0.50 * LL(tb_set1)

Strict Anti-Leakage Protocol:
  - Train / Tune Split : 2019-2024 ATP+WTA completed matches (year <= 2024, n=23,537)
  - Locked Holdout     : 2025-2026 ATP+WTA completed matches (year in {2025, 2026}, n=6,495)
  - Strictly Frozen    : 2027+ ATP/WTA season (never loaded)
  - Orientation Safety : All player features strictly re-oriented to randomized Side A vs
                         Side B; ZERO winner/loser/odds columns exposed to candidate.
  - Locked Baseline    : Exact 2D Gauss-Hermite analytic Markov pricer using Wave 4
                         (`mu0_hold_model` + H4 dispersion + B5 win prob) fitted strictly
                         on `year <= 2024` (LOYO OOF inside `train_df`).
  - Cluster Bootstrap  : 4,000 deterministic resamples clustered by `tour_week` (99 clusters,
                         seed 20261216) paired against locked baseline AND running champion.
  - 6-Point Contract   : `temporal`, `no_targets`, `no_odds_wl`, `slice_inv`, `swap_sym`,
                         `valid_out` (including `p_tb_match >= p_tb_set1 - 1e-6`).
  - Acceptance Gate    : `gate_pass == TRUE` ONLY IF all 6 checks pass AND strictly beats
                         both locked baseline (`delta < -1e-6`, `p < 0.05`) and running
                         champion for the evaluated target (`delta_champ < -1e-6`, `p_champ < 0.05`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
SCRIPTS_DIR = REPO_ROOT / "dropshotdata" / "scripts"
SCRATCH = REPO_ROOT / "dropshotdata" / "tune_scratch"
BLOG_DIR = REPO_ROOT / "dropshotdata" / "blog"
RAW_GH = REPO_ROOT / "dropshotdata" / "raw" / "github"

TSV_MAIN_PATH = THIS_DIR / "experiments.tsv"
TSV_DETAIL_PATH = THIS_DIR / "experiments_set1_tb.tsv"
CHAMP_PREFIX = SCRATCH / "set1_tb_champion"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import base_layer_model as blm  # noqa: E402
import deriv_dispersion_model as ddm  # noqa: E402
import derivative_markets_gh as dmg  # noqa: E402
import tennis_physics_gh as gh  # noqa: E402

_SET_RE = re.compile(r"^\[?(\d+)-(\d+)\]?(?:\((\d+)\))?$")

TARGET_COLS: tuple[str, ...] = (
    "y",
    "y_set1_win",
    "y_tb_match",
    "y_tb_set1",
    "y_set_code",
    "total_games",
    "over_22_5",
    "game_margin",
    "has_tiebreak",
)

REQ_PRED_COLS: tuple[str, ...] = (
    "match_key",
    "p_set1",
    "p_tb_match",
    "p_tb_set1",
)

# Columns that flip sign under Side A <-> Side B swap
ANTISYM_PROB_COLS: tuple[str, ...] = (
    "p_match_b5",
    "p_set1_w4_markov",
    "p_set1_asym_markov",
    "p_set1_point_markov",
)

SWAP_PAIR_COLS: tuple[tuple[str, str], ...] = (
    ("b3_spw_a_vs_b", "b3_spw_b_vs_a"),
    ("b3_hold_a_vs_b", "b3_hold_b_vs_a"),
)


def clip_p(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def logit(p: np.ndarray) -> np.ndarray:
    pc = clip_p(p)
    return np.log(pc / (1.0 - pc))


def sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def ll_bin(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = clip_p(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def cluster_bootstrap_p(
    diff_vec: np.ndarray, cluster_id: np.ndarray, B: int = 4000, seed: int = 20261216
) -> tuple[float, int]:
    ok = np.isfinite(diff_vec) & pd.notna(cluster_id)
    d = diff_vec[ok]
    cl = np.asarray(cluster_id[ok], dtype=str)
    uniq, inv = np.unique(cl, return_inverse=True)
    G = len(uniq)
    if len(d) < 5 or G < 3 or np.max(np.abs(d)) < 1e-12:
        return 1.0, int(G)
    cl_sum = np.bincount(inv, weights=d, minlength=G)
    cl_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    boot_means = cl_sum[idx].sum(axis=1) / cl_cnt[idx].sum(axis=1)
    p_val = float(min(1.0, 2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0))))
    return p_val, int(G)


def _parse_score_set1_tb(score: object, best_of: int) -> tuple[int, int, int, int, int, int, int, bool]:
    """Parse completed score into `(ws, ls, wg, lg, ntb, w_won_s1, s1_tb, valid)`."""
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return 0, 0, 0, 0, 0, 0, 0, False
    s = str(score).strip().upper()
    if not s:
        return 0, 0, 0, 0, 0, 0, 0, False
    for bad in ("RET", "W/O", "WO", "DEF", "WALKOVER", "ABN", "UNP", "ABD"):
        if bad in s:
            return 0, 0, 0, 0, 0, 0, 0, False

    ws = ls = wg = lg = ntb = 0
    w_won_s1 = 0
    s1_tb = 0
    for idx_s, tok in enumerate(s.split()):
        m = _SET_RE.match(tok)
        if not m:
            return 0, 0, 0, 0, 0, 0, 0, False
        a = int(m.group(1))
        b = int(m.group(2))
        if max(a, b) >= 10 and abs(a - b) <= 4 and (ws + ls) >= 2:
            return 0, 0, 0, 0, 0, 0, 0, False
        if a == b:
            return 0, 0, 0, 0, 0, 0, 0, False
        is_tb = 1 if (m.group(3) is not None or (max(a, b) == 7 and min(a, b) == 6)) else 0
        if idx_s == 0:
            w_won_s1 = 1 if a > b else 0
            s1_tb = is_tb
        wg += a
        lg += b
        if a > b:
            ws += 1
        else:
            ls += 1
        ntb += is_tb

    tot_g = wg + lg
    if best_of == 5:
        valid = (ws == 3) and (ls in (0, 1, 2)) and (tot_g >= 18)
    else:
        valid = (ws == 2) and (ls in (0, 1)) and (tot_g >= 12)
    return ws, ls, wg, lg, ntb, w_won_s1, s1_tb, valid


def _load_raw_scores_2019_2026() -> pd.DataFrame:
    parts = []
    for tour in ("atp", "wta"):
        tdir = RAW_GH / tour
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


def price_markov_set1_tb(
    p_match_target: np.ndarray,
    base_spw: np.ndarray,
    best_of: np.ndarray,
    sigma_sum: np.ndarray,
    sigma_diff: np.ndarray,
    n_quad: int = 5,
    n_iter: int = 24,
) -> dict[str, np.ndarray]:
    """Exact 2D Gauss-Hermite analytic Markov pricer for First-Set Winner & Tiebreak props.

    Anchored via exact symmetric bisection to `p_match_target`, returning:
      - `p_set1`: E[P(Side A wins Set 1 | z_sum, z_diff)]
      - `p_tb_match`: E[P(>=1 Tiebreak in Match | z_sum, z_diff)]
      - `p_tb_set1`: E[P(Tiebreak in Set 1 | z_sum, z_diff)]
      - `p_set1_point`: non-dispersed point-estimate Markov P(Side A wins Set 1)
    """
    pt = np.clip(np.asarray(p_match_target, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.asarray(base_spw, dtype=np.float64), 0.42, 0.78)
    bo = np.asarray(best_of, dtype=np.int32)
    mu0 = np.log(bs / (1.0 - bs))
    sig_sum = np.clip(np.asarray(sigma_sum, dtype=np.float64), 0.01, 0.85)
    sig_diff = np.clip(np.asarray(sigma_diff, dtype=np.float64), 0.01, 0.85)

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)

    lo = np.zeros(n, dtype=np.float64)
    hi = np.full(n, 2.5, dtype=np.float64)
    p_hi = np.maximum(pt, 1.0 - pt)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        pm = ddm._p_match_only_vec(mu0 + mid, mu0 - mid, sig_sum, sig_diff, bo, z, w)
        go_up = pm < p_hi
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)

    delta_pos = np.where(np.abs(pt - 0.5) < 1e-12, 0.0, 0.5 * (lo + hi))
    delta = np.where(pt >= 0.5, delta_pos, -delta_pos)
    m1 = mu0 + delta
    m2 = mu0 - delta

    is5 = bo == 5
    p_set1 = np.zeros(n, dtype=np.float64)
    p_tb_s1 = np.zeros(n, dtype=np.float64)
    p_tb_m = np.zeros(n, dtype=np.float64)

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
            p_tb_win = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
            ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0)
            qs = 1.0 - ps
            qtb = 1.0 - np.clip(p_tb_set, 0.0, 1.0)

            p_set1 += wij * ps
            p_tb_s1 += wij * p_tb_set

            p_tb_bo3 = (ps * ps + qs * qs) * (1.0 - qtb ** 2) + (2.0 * ps * qs) * (1.0 - qtb ** 3)
            p_tb_bo5 = (
                (ps ** 3 + qs ** 3) * (1.0 - qtb ** 3)
                + (3.0 * ps * qs * (ps * ps + qs * qs)) * (1.0 - qtb ** 4)
                + (6.0 * (ps ** 2) * (qs ** 2)) * (1.0 - qtb ** 5)
            )
            p_tb_m += wij * np.where(is5, p_tb_bo5, p_tb_bo3)

    # Point-estimate (zero dispersion) Markov set-1 probability at anchored (m1, m2)
    p1_0 = gh.sigmoid_vec(m1)
    p2_0 = gh.sigmoid_vec(m2)
    h1_0 = gh.p_game_vec(p1_0)
    h2_0 = gh.p_game_vec(p2_0)
    p_s1_notb0, p_tb_set0, _ = dmg._set_dist_vec(h1_0, h2_0)
    p_set1_pt = np.clip(p_s1_notb0 + p_tb_set0 * gh.p_tiebreak_vec(p1_0, p2_0), 1e-6, 1.0 - 1e-6)

    p_tb_s1_c = np.clip(p_tb_s1, 1e-6, 1.0 - 1e-6)
    p_tb_m_c = np.clip(np.maximum(p_tb_m, p_tb_s1_c), 1e-6, 1.0 - 1e-6)
    return {
        "p_set1": np.clip(p_set1, 1e-6, 1.0 - 1e-6),
        "p_tb_match": p_tb_m_c,
        "p_tb_set1": p_tb_s1_c,
        "p_set1_point": p_set1_pt,
    }


def price_asymmetric_markov_set1_tb(
    spw_a_vs_b: np.ndarray,
    spw_b_vs_a: np.ndarray,
    best_of: np.ndarray,
    sigma_sum: np.ndarray,
    sigma_diff: np.ndarray,
    n_quad: int = 5,
) -> dict[str, np.ndarray]:
    """Direct asymmetric 2D-GH Markov pricer using per-player causal `(spw_A_vs_B, spw_B_vs_A)`.

    Preserves true serve-bot vs returner asymmetry (`h_A != h_B` even when `p_match == 0.50`).
    """
    pa = np.clip(np.asarray(spw_a_vs_b, dtype=np.float64), 0.35, 0.85)
    pb = np.clip(np.asarray(spw_b_vs_a, dtype=np.float64), 0.35, 0.85)
    m1 = np.log(pa / (1.0 - pa))
    m2 = np.log(pb / (1.0 - pb))
    bo = np.asarray(best_of, dtype=np.int32)
    is5 = bo == 5
    sig_sum = np.clip(np.asarray(sigma_sum, dtype=np.float64), 0.01, 0.85)
    sig_diff = np.clip(np.asarray(sigma_diff, dtype=np.float64), 0.01, 0.85)

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)

    n = len(pa)
    p_set1 = np.zeros(n, dtype=np.float64)
    p_tb_s1 = np.zeros(n, dtype=np.float64)
    p_tb_m = np.zeros(n, dtype=np.float64)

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
            p_tb_win = gh.p_tiebreak_vec(p1, p2)
            p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
            ps = np.clip(p_s1_notb + p_tb_set * p_tb_win, 0.0, 1.0)
            qs = 1.0 - ps
            qtb = 1.0 - np.clip(p_tb_set, 0.0, 1.0)

            p_set1 += wij * ps
            p_tb_s1 += wij * p_tb_set
            p_tb_bo3 = (ps * ps + qs * qs) * (1.0 - qtb ** 2) + (2.0 * ps * qs) * (1.0 - qtb ** 3)
            p_tb_bo5 = (
                (ps ** 3 + qs ** 3) * (1.0 - qtb ** 3)
                + (3.0 * ps * qs * (ps * ps + qs * qs)) * (1.0 - qtb ** 4)
                + (6.0 * (ps ** 2) * (qs ** 2)) * (1.0 - qtb ** 5)
            )
            p_tb_m += wij * np.where(is5, p_tb_bo5, p_tb_bo3)

    p_tb_s1_c = np.clip(p_tb_s1, 1e-6, 1.0 - 1e-6)
    p_tb_m_c = np.clip(np.maximum(p_tb_m, p_tb_s1_c), 1e-6, 1.0 - 1e-6)
    return {
        "p_set1_asym": np.clip(p_set1, 1e-6, 1.0 - 1e-6),
        "p_tb_match_asym": p_tb_m_c,
        "p_tb_set1_asym": p_tb_s1_c,
    }


def _apply_wave4_oos_params(
    df: pd.DataFrame,
    X_disp: np.ndarray,
    X_mu0: np.ndarray,
    oos_params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Wave 4 `(base_spw, sigma_sum, sigma_diff)` using strictly `<= 2024` fitted params."""
    gids = ddm._group_ids_from_df(df)
    grp_keys = ddm.GROUP_KEYS
    log_ss = np.array([oos_params["groups"][k]["log_sigma_sum"] for k in grp_keys], dtype=np.float64)[gids]
    log_sd = np.array([oos_params["groups"][k]["log_sigma_diff"] for k in grp_keys], dtype=np.float64)[gids]

    mu_x = np.asarray(oos_params["mu_x"], dtype=np.float64)
    sd_x = np.maximum(np.asarray(oos_params["sd_x"], dtype=np.float64), 1e-6)
    w_u = np.asarray(oos_params["w_log_sigma_sum"], dtype=np.float64)
    w_v = np.asarray(oos_params["w_log_sigma_diff"], dtype=np.float64)
    xs = (X_disp - mu_x) / sd_x
    du = np.clip(xs @ w_u, ddm.DELTA_LOG_SIGMA_MIN, ddm.DELTA_LOG_SIGMA_MAX)
    dv = np.clip(xs @ w_v, ddm.DELTA_LOG_SIGMA_MIN, ddm.DELTA_LOG_SIGMA_MAX)
    sig_sum = np.clip(np.exp(log_ss + du), ddm.SIGMA_MIN, ddm.SIGMA_MAX)
    sig_diff = np.clip(np.exp(log_sd + dv), ddm.SIGMA_MIN, ddm.SIGMA_MAX)

    mu0_blk = oos_params["mu0_hold_model"]
    mu_xm = np.asarray(mu0_blk["mu_xm"], dtype=np.float64)
    sd_xm = np.maximum(np.asarray(mu0_blk["sd_xm"], dtype=np.float64), 1e-6)
    w_m = np.asarray(mu0_blk["w_mu0"], dtype=np.float64)
    b_m = float(mu0_blk["intercept"])
    d_mu0 = np.clip(b_m + ((X_mu0 - mu_xm) / sd_xm) @ w_m, ddm.DELTA_MU0_MIN, ddm.DELTA_MU0_MAX)

    spw_def = ddm.default_base_spw(df["tour"], df["surface"])
    mu0_def = np.log(spw_def / (1.0 - spw_def))
    base_spw = np.clip(sig(mu0_def + d_mu0), ddm.BASE_SPW_MIN, ddm.BASE_SPW_MAX)
    return base_spw, sig_sum, sig_diff


def load_oriented_set1_tb_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Load strictly <= 2026 completed matches, oriented Side A vs Side B, with Wave 4 Markov features.

    Returns `(df, antisym_cols)` where `antisym_cols` lists every feature column that
    flips sign under Side A <-> Side B swap (for exact swap-symmetry verification).
    """
    raw = pd.read_parquet(SCRATCH / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    raw = raw[raw["year"].between(2019, 2026)].copy()
    raw["date"] = pd.to_datetime(raw["date"])

    elo_cols = [
        "date", "tour", "winner_uid", "loser_uid",
        "surface", "round", "best_of", "level_file",
        "n_all_winner", "n_all_loser", "n_surf_winner", "n_surf_loser",
    ]
    elo = pd.read_parquet(SCRATCH / "elo_raw_ratings_full.parquet", columns=elo_cols)
    elo["date"] = pd.to_datetime(elo["date"])
    keys = ["date", "tour", "winner_uid", "loser_uid"]
    elo = elo.drop_duplicates(keys)
    raw = raw.merge(elo, on=keys, how="left")
    raw = raw.sort_values(["date", "tour", "winner_uid", "loser_uid"]).reset_index(drop=True)

    u_lo = np.minimum(raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    u_hi = np.maximum(raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    raw["pair_key"] = raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["tour"].astype(str) + "|" + u_lo + "|" + u_hi

    scores_df = _load_raw_scores_2019_2026()
    raw = raw.merge(scores_df, on="pair_key", how="left")

    bo_arr = pd.to_numeric(raw["best_of"], errors="coerce").fillna(raw["raw_best_of"]).fillna(3).astype(int).to_numpy()
    parsed = [_parse_score_set1_tb(sc, int(b)) for sc, b in zip(raw["score"].values, bo_arr)]
    ws = np.array([p[0] for p in parsed], dtype=np.int32)
    ls = np.array([p[1] for p in parsed], dtype=np.int32)
    wg = np.array([p[2] for p in parsed], dtype=np.int32)
    lg = np.array([p[3] for p in parsed], dtype=np.int32)
    ntb = np.array([p[4] for p in parsed], dtype=np.int32)
    w_won_s1 = np.array([p[5] for p in parsed], dtype=np.float64)
    s1_tb = np.array([p[6] for p in parsed], dtype=np.float64)
    valid_mask = np.array([p[7] for p in parsed], dtype=bool)

    raw = raw.loc[valid_mask].reset_index(drop=True)
    bo_arr = bo_arr[valid_mask]
    ws, ls, wg, lg, ntb = ws[valid_mask], ls[valid_mask], wg[valid_mask], lg[valid_mask], ntb[valid_mask]
    w_won_s1, s1_tb = w_won_s1[valid_mask], s1_tb[valid_mask]

    y = raw["y"].to_numpy(dtype=np.float64)
    sgn = np.where(y == 1.0, 1.0, -1.0)
    u1 = np.where(y == 1.0, raw["winner_uid"].astype(str), raw["loser_uid"].astype(str))
    u2 = np.where(y == 1.0, raw["loser_uid"].astype(str), raw["winner_uid"].astype(str))
    u_lo2 = np.minimum(u1, u2)
    u_hi2 = np.maximum(u1, u2)
    orient = np.where(u1 < u2, 1.0, -1.0)
    d_str = raw["date"].dt.strftime("%Y-%m-%d").to_numpy()
    t_str = raw["tour"].astype(str).to_numpy()
    pair_keys = pd.Index(d_str + "|" + t_str + "|" + u_lo2 + "|" + u_hi2)
    iso = raw["date"].dt.isocalendar()

    # Exact targets strictly re-oriented to Side A
    y_set1_win = np.where(y == 1.0, w_won_s1, 1.0 - w_won_s1)
    y_tb_match = (ntb >= 1).astype(np.float64)
    y_tb_set1 = s1_tb.astype(np.float64)

    sets_a = np.where(y == 1.0, ws, ls)
    sets_b = np.where(y == 1.0, ls, ws)
    y_set_code = np.array([f"{int(a)}-{int(b)}" for a, b in zip(sets_a, sets_b)], dtype=object)
    total_games = (wg + lg).astype(np.float64)
    over_22_5 = (total_games > 22.5).astype(np.float64)
    game_margin = sgn * (wg - lg).astype(np.float64)

    surf_series = raw["surface"].fillna("Hard").astype(str)
    surf_low = surf_series.str.lower()

    data: dict[str, Any] = {
        "match_key": d_str + "|" + t_str + "|" + u1 + "|" + u2,
        "pair_key": pair_keys.to_numpy(),
        "date": raw["date"],
        "year": raw["year"].astype(int).to_numpy(),
        "tour": t_str,
        "is_wta": (raw["tour"].astype(str).str.lower() == "wta").astype(np.float64).to_numpy(),
        "surface": surf_series.to_numpy(),
        "is_clay": (surf_low == "clay").astype(np.float64).to_numpy(),
        "is_grass": (surf_low == "grass").astype(np.float64).to_numpy(),
        "is_hard": (surf_low == "hard").astype(np.float64).to_numpy(),
        "best_of": bo_arr.astype(np.int32),
        "is_bo5": (bo_arr == 5).astype(np.float64),
        "round": raw["round"].fillna("").astype(str).to_numpy(),
        "level_file": raw["level_file"].fillna("").astype(str).to_numpy(),
        "tour_week": (
            raw["tour"].astype(str) + "_" + iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
        ).to_numpy(),
        # Targets (strictly stripped from test_x!)
        "y": y,
        "y_set1_win": y_set1_win,
        "y_tb_match": y_tb_match,
        "y_tb_set1": y_tb_set1,
        "y_set_code": y_set_code,
        "total_games": total_games,
        "over_22_5": over_22_5,
        "game_margin": game_margin,
        "has_tiebreak": y_tb_match,
        # Base logits & antisymmetric match features
        "L_base": raw["L_base"].to_numpy(dtype=np.float64),
        "L_v6": raw["L_v6"].to_numpy(dtype=np.float64),
        "L_m3": raw["L_m3"].to_numpy(dtype=np.float64),
        "ridge_bt_tot_diff": raw["ridge_bt_tot_diff"].to_numpy(dtype=np.float64),
        "ridge_btf_diff": raw["ridge_btf_diff"].to_numpy(dtype=np.float64),
        "ridge_sr_gh_logit": raw["ridge_sr_gh_logit"].to_numpy(dtype=np.float64),
        "log_rank_pts_diff": raw["log_rank_pts_diff"].to_numpy(dtype=np.float64),
        "min_3d_diff": raw["min_3d_diff"].to_numpy(dtype=np.float64),
        "tmin_diff": raw["tmin_diff"].to_numpy(dtype=np.float64),
        "surf30_diff": raw["surf30_diff"].to_numpy(dtype=np.float64),
        "first_surf_diff": raw["first_surf_diff"].to_numpy(dtype=np.float64),
        "s2_diff": raw["s2_diff"].to_numpy(dtype=np.float64),
        "court_ace_idx": pd.to_numeric(raw["court_ace_idx"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        "court_spw_idx": pd.to_numeric(raw["court_spw_idx"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        "court_speed_z": pd.to_numeric(raw["court_speed_z"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
    }

    antisym_cols: list[str] = [
        "L_base", "L_v6", "L_m3",
        "ridge_bt_tot_diff", "ridge_btf_diff", "ridge_sr_gh_logit",
        "log_rank_pts_diff", "min_3d_diff", "tmin_diff",
        "surf30_diff", "first_surf_diff", "s2_diff",
    ]

    # Join 1: 64-feature causal base-layer table (orient ONLY antisymmetric cols!)
    bl_tbl = pd.read_parquet(SCRATCH / "base_layer_causal_features_2019_2026.parquet").set_index("pair_key")
    bl_sub = bl_tbl.reindex(pair_keys)
    bl_sym_cols = {
        "b4_is_indoor", "b4_elevation_km", "b4_high_altitude",
        "b4_carry_index", "b4_tourney_cpi", "b4_kal_unc_sum",
    }
    for col in bl_tbl.columns:
        raw_v = bl_sub[col].fillna(0.0).to_numpy(dtype=np.float64)
        if col in bl_sym_cols:
            data[col] = raw_v
        else:
            data[col] = raw_v * orient
            antisym_cols.append(col)

    # Join 2: Symmetric B1-B4 derivative feature table + oriented per-player hold/spw
    dv_tbl = pd.read_parquet(SCRATCH / "base_layer_deriv_features_2019_2026.parquet").set_index("pair_key")
    dv_sub = dv_tbl.reindex(pair_keys)

    spw_lo = dv_sub["b3_spw_lo_vs_hi"].fillna(0.60).to_numpy(dtype=np.float64)
    spw_hi = dv_sub["b3_spw_hi_vs_lo"].fillna(0.60).to_numpy(dtype=np.float64)
    hold_lo = dv_sub["b3_hold_lo_vs_hi"].fillna(0.75).to_numpy(dtype=np.float64)
    hold_hi = dv_sub["b3_hold_hi_vs_lo"].fillna(0.75).to_numpy(dtype=np.float64)

    spw_a = np.where(orient > 0, spw_lo, spw_hi)
    spw_b = np.where(orient > 0, spw_hi, spw_lo)
    hold_a = np.where(orient > 0, hold_lo, hold_hi)
    hold_b = np.where(orient > 0, hold_hi, hold_lo)

    data["b3_spw_a_vs_b"] = spw_a
    data["b3_spw_b_vs_a"] = spw_b
    data["b3_hold_a_vs_b"] = hold_a
    data["b3_hold_b_vs_a"] = hold_b
    data["b3_hold_min"] = np.minimum(hold_a, hold_b)
    data["b3_hold_max"] = np.maximum(hold_a, hold_b)
    data["b3_hold_prod"] = hold_a * hold_b
    data["b3_spw_min"] = np.minimum(spw_a, spw_b)
    data["b3_spw_prod"] = spw_a * spw_b

    skip_dv = {"b3_spw_lo_vs_hi", "b3_spw_hi_vs_lo", "b3_hold_lo_vs_hi", "b3_hold_hi_vs_lo"}
    for col in dv_tbl.columns:
        if col in skip_dv or col in data:
            continue
        data[col] = dv_sub[col].fillna(0.0).to_numpy(dtype=np.float64)

    # Surface split: indoor hard vs outdoor hard vs grass vs clay
    is_ind = data["b4_is_indoor"]
    data["is_indoor_hard"] = data["is_hard"] * (is_ind >= 0.5).astype(np.float64)
    data["is_outdoor_hard"] = data["is_hard"] * (is_ind < 0.5).astype(np.float64)

    # Join 3: Set-1 & Tiebreak strictly causal player history table
    s1tb_tbl = pd.read_parquet(SCRATCH / "set1_tb_causal_features_2019_2026.parquet").set_index("pair_key")
    s1tb_sub = s1tb_tbl.reindex(pair_keys)
    for col in s1tb_tbl.columns:
        arr = s1tb_sub[col].fillna(0.0).to_numpy(dtype=np.float64)
        if col.endswith("_diff") and not col.endswith("_abs_diff"):
            data[col] = arr * orient
            antisym_cols.append(col)
        else:
            data[col] = arr

    df = pd.DataFrame(data)

    # Fit strictly <= 2024 B5 64-feature match win prob (LOYO OOF inside <=2024, full <=2024 for 2025-2026)
    tr_mask = df["year"].to_numpy() <= 2024
    X_base = np.column_stack([
        df["L_v6"].to_numpy(dtype=np.float64),
        df["L_m3"].to_numpy(dtype=np.float64),
        df[blm.AUX_LEAN].fillna(0.0).to_numpy(dtype=np.float64),
    ])
    sub_bl = df[blm.ALL_RAW_DIFF_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    is_wta_c = df["is_wta"].to_numpy(dtype=np.float64)[:, None]
    idx_brk = blm.ALL_RAW_DIFF_COLS.index("b3_break_prob_skill_diff")
    idx_gkal = blm.ALL_RAW_DIFF_COLS.index("b3_alltier_game_kalman_diff")
    X_ext = np.hstack([sub_bl, is_wta_c * sub_bl[:, idx_brk : idx_brk + 1], is_wta_c * sub_bl[:, idx_gkal : idx_gkal + 1]])

    p_match_b5 = np.empty(len(df), dtype=np.float64)
    # Full <= 2024 model predicts 2025-2026 holdout (exact Wave 4 B5 win prob anchor)
    w_j_full, sd_bj_full, sd_ej_full = blm.fit_mirrored_ridge_joint(
        X_base[tr_mask], X_ext[tr_mask], y[tr_mask], lam_ext=2000.0
    )
    L_ho_b5 = np.column_stack([X_base[~tr_mask, :2], X_base[~tr_mask, 2:] / sd_bj_full, X_ext[~tr_mask] / sd_ej_full]) @ w_j_full
    p_match_b5[~tr_mask] = clip_p(blm._sig_vec(L_ho_b5))
    # Strictly LOYO out-of-fold inside 2019-2024 train split (zero in-sample optimism!)
    tr_years = df.loc[tr_mask, "year"].to_numpy()
    tr_idx = np.where(tr_mask)[0]
    for yr in sorted(np.unique(tr_years)):
        val_m = tr_years == yr
        fit_m = ~val_m
        wj, sdbj, sdej = blm.fit_mirrored_ridge_joint(
            X_base[tr_idx[fit_m]], X_ext[tr_idx[fit_m]], y[tr_idx[fit_m]], lam_ext=2000.0
        )
        L_va = np.column_stack([X_base[tr_idx[val_m], :2], X_base[tr_idx[val_m], 2:] / sdbj, X_ext[tr_idx[val_m]] / sdej]) @ wj
        p_match_b5[tr_idx[val_m]] = clip_p(blm._sig_vec(L_va))
    df["p_match_b5"] = clip_p(p_match_b5)

    # Wave 4 strictly <= 2024 fitted dispersion & mu0_hold_model parameters
    with (BLOG_DIR / "v7_deriv_dispersion_model.json").open("r", encoding="utf-8") as fh:
        w4_json = json.load(fh)
    oos_params = w4_json["locked_oos_2025_2026_verification"]["oos_fit_params"]
    X_disp = df[ddm.B1_B2_DISP_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    X_mu0 = ddm.load_mu0_features_for_df(df)
    base_spw_w4, sig_sum_w4, sig_diff_w4 = _apply_wave4_oos_params(df, X_disp, X_mu0, oos_params)

    df["w4_base_spw"] = base_spw_w4
    df["w4_sigma_sum"] = sig_sum_w4
    df["w4_sigma_diff"] = sig_diff_w4

    # Exact Wave 4 2D-GH Analytic Markov predictions
    w4_mk = price_markov_set1_tb(
        p_match_target=df["p_match_b5"].to_numpy(dtype=np.float64),
        base_spw=base_spw_w4,
        best_of=df["best_of"].to_numpy(dtype=np.int32),
        sigma_sum=sig_sum_w4,
        sigma_diff=sig_diff_w4,
        n_quad=5,
        n_iter=24,
    )
    df["p_set1_w4_markov"] = w4_mk["p_set1"]
    df["p_tb_match_w4_markov"] = w4_mk["p_tb_match"]
    df["p_tb_set1_w4_markov"] = w4_mk["p_tb_set1"]
    df["p_set1_point_markov"] = w4_mk["p_set1_point"]

    # Direct asymmetric per-player 2D-GH Markov (preserving serve-bot vs returner asymmetry)
    asym_mk = price_asymmetric_markov_set1_tb(
        spw_a_vs_b=df["b3_spw_a_vs_b"].to_numpy(dtype=np.float64),
        spw_b_vs_a=df["b3_spw_b_vs_a"].to_numpy(dtype=np.float64),
        best_of=df["best_of"].to_numpy(dtype=np.int32),
        sigma_sum=sig_sum_w4,
        sigma_diff=sig_diff_w4,
        n_quad=5,
    )
    df["p_set1_asym_markov"] = asym_mk["p_set1_asym"]
    df["p_tb_match_asym_markov"] = asym_mk["p_tb_match_asym"]
    df["p_tb_set1_asym_markov"] = asym_mk["p_tb_set1_asym"]

    # Drop pair_key? Keep pair_key for debugging/joins; verify no winner/loser leakage
    return df, antisym_cols


def make_swapped_df(df: pd.DataFrame, antisym_cols: list[str]) -> pd.DataFrame:
    """Create exact Side A <-> Side B swapped copy of `df` for symmetry verification."""
    sw = df.copy()
    for c in antisym_cols:
        if c in sw.columns:
            sw[c] = -sw[c].to_numpy(dtype=np.float64)
    for c in ANTISYM_PROB_COLS:
        if c in sw.columns:
            sw[c] = 1.0 - sw[c].to_numpy(dtype=np.float64)
    for ca, cb in SWAP_PAIR_COLS:
        if ca in sw.columns and cb in sw.columns:
            va = sw[ca].to_numpy(dtype=np.float64).copy()
            vb = sw[cb].to_numpy(dtype=np.float64).copy()
            sw[ca] = vb
            sw[cb] = va
    # Flip match_key player order so match_key stays unique
    parts = sw["match_key"].astype(str).str.split("|", expand=True)
    sw["match_key"] = parts[0] + "|" + parts[1] + "|" + parts[3] + "|" + parts[2]
    return sw


def compute_losses(holdout_df: pd.DataFrame, preds: pd.DataFrame) -> dict[str, np.ndarray]:
    al = preds.set_index("match_key").loc[holdout_df["match_key"]]
    y_s1 = holdout_df["y_set1_win"].to_numpy(dtype=np.float64)
    y_tbm = holdout_df["y_tb_match"].to_numpy(dtype=np.float64)
    y_tbs1 = holdout_df["y_tb_set1"].to_numpy(dtype=np.float64)

    p_s1 = clip_p(al["p_set1"].to_numpy(dtype=np.float64))
    p_tbm = clip_p(al["p_tb_match"].to_numpy(dtype=np.float64))
    p_tbs1 = clip_p(al["p_tb_set1"].to_numpy(dtype=np.float64))

    s1_ll = ll_bin(y_s1, p_s1)
    tbm_ll = ll_bin(y_tbm, p_tbm)
    tbs1_ll = ll_bin(y_tbs1, p_tbs1)
    tb_joint_ll = 0.5 * tbm_ll + 0.5 * tbs1_ll

    return {
        "set1_ll": s1_ll,
        "set1_brier": (p_s1 - y_s1) ** 2,
        "set1_ae": np.abs(y_s1 - p_s1),
        "tb_match_ll": tbm_ll,
        "tb_match_brier": (p_tbm - y_tbm) ** 2,
        "tb_match_ae": np.abs(y_tbm - p_tbm),
        "tb_set1_ll": tbs1_ll,
        "tb_set1_brier": (p_tbs1 - y_tbs1) ** 2,
        "tb_set1_ae": np.abs(y_tbs1 - p_tbs1),
        "tb_joint_ll": tb_joint_ll,
        "tb_joint_brier": 0.5 * ((p_tbm - y_tbm) ** 2) + 0.5 * ((p_tbs1 - y_tbs1) ** 2),
        "tb_joint_ae": 0.5 * np.abs(y_tbm - p_tbm) + 0.5 * np.abs(y_tbs1 - p_tbs1),
    }


def validate_predictions(holdout_df: pd.DataFrame, preds: pd.DataFrame) -> bool:
    for col in REQ_PRED_COLS:
        if col not in preds.columns:
            return False
    try:
        al = preds.set_index("match_key").loc[holdout_df["match_key"]]
    except KeyError:
        return False
    if len(al) != len(holdout_df):
        return False
    for c in ("p_set1", "p_tb_match", "p_tb_set1"):
        arr = al[c].to_numpy(dtype=np.float64)
        if not (np.all(np.isfinite(arr)) and np.all((arr > 0.0) & (arr < 1.0))):
            return False
    # Physical coherence: P(any TB in match) >= P(TB in Set 1)
    if np.any(al["p_tb_match"].to_numpy(dtype=np.float64) + 1e-6 < al["p_tb_set1"].to_numpy(dtype=np.float64)):
        return False
    return True


def _has_forbidden_cols(cols: list[str]) -> bool:
    for c in cols:
        cl = c.lower()
        if cl in ("level_file",):
            continue
        for pat in ("winner", "loser", "odds", "mkt", "market", "p_bf", "o_bf"):
            if pat in cl:
                return True
        if cl.endswith("_w") or cl.endswith("_l"):
            return True
    return False


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Locked OOS evaluation harness for Tennis Set-1 & Tiebreak props.")
    ap.add_argument("--target", choices=("set1", "tb_joint", "tb_match", "tb_set1"), required=True)
    ap.add_argument("--candidate", default=str(THIS_DIR / "candidate_set1_tb.py"))
    ap.add_argument("--hypothesis-id", default="baseline", help="Hypothesis ID passed to candidate.fit_candidate")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--status", default=None)
    ap.add_argument("--reset-champion", action="store_true")
    ap.add_argument("--log", dest="log_hypothesis", default=None)
    args = ap.parse_args()

    df, antisym_cols = load_oriented_set1_tb_dataset()
    train_df = df[df["year"] <= 2024].copy().reset_index(drop=True)
    holdout_df = df[df["year"].isin([2025, 2026])].copy().reset_index(drop=True)
    test_x = holdout_df.drop(columns=list(TARGET_COLS)).copy()

    leak_temporal = bool((train_df["date"].max() < test_x["date"].min()) and (test_x["year"].max() <= 2026))
    leak_no_targets = all(c not in test_x.columns for c in TARGET_COLS)
    leak_no_odds_wl = (not _has_forbidden_cols(list(train_df.columns))) and (not _has_forbidden_cols(list(test_x.columns)))

    # Locked tamper-proof Wave 4 Analytic Markov baseline
    base_preds = pd.DataFrame({
        "match_key": test_x["match_key"].to_numpy(),
        "p_set1": test_x["p_set1_w4_markov"].to_numpy(dtype=np.float64),
        "p_tb_match": test_x["p_tb_match_w4_markov"].to_numpy(dtype=np.float64),
        "p_tb_set1": test_x["p_tb_set1_w4_markov"].to_numpy(dtype=np.float64),
    })
    base_losses = compute_losses(holdout_df, base_preds)

    # Load and run candidate module
    spec = importlib.util.spec_from_file_location("set1_tb_candidate", args.candidate)
    assert spec is not None and spec.loader is not None
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)

    cand_model = cand_mod.fit_candidate(train_df.copy(), hypothesis_id=args.hypothesis_id)
    cand_preds = cand_mod.predict_candidate(cand_model, test_x.copy())

    # Sentinel 1: Slice invariance (reverse first 50 rows)
    n_sl = min(50, len(test_x))
    sl_df = test_x.iloc[:n_sl].iloc[::-1].copy().reset_index(drop=True)
    sl_preds = cand_mod.predict_candidate(cand_model, sl_df)
    pcols = ["p_set1", "p_tb_match", "p_tb_set1"]
    a1 = cand_preds.set_index("match_key").loc[test_x["match_key"].iloc[:n_sl], pcols].to_numpy(dtype=np.float64)
    a2 = sl_preds.set_index("match_key").loc[test_x["match_key"].iloc[:n_sl], pcols].to_numpy(dtype=np.float64)
    max_slice_diff = float(np.max(np.abs(a1 - a2)))
    leak_slice_inv = bool(np.isfinite(max_slice_diff) and max_slice_diff < 1e-8)

    # Sentinel 2: Exact Side A <-> Side B swap symmetry / antisymmetry
    n_sw = min(100, len(test_x))
    sub_sw_orig = test_x.iloc[:n_sw].copy().reset_index(drop=True)
    sub_sw_flip = make_swapped_df(sub_sw_orig, antisym_cols)
    orig_p = cand_preds.set_index("match_key").loc[sub_sw_orig["match_key"], pcols].to_numpy(dtype=np.float64)
    flip_p = cand_mod.predict_candidate(cand_model, sub_sw_flip).set_index("match_key").loc[sub_sw_flip["match_key"], pcols].to_numpy(dtype=np.float64)
    err_s1_swap = float(np.max(np.abs(orig_p[:, 0] + flip_p[:, 0] - 1.0)))
    err_tbm_swap = float(np.max(np.abs(orig_p[:, 1] - flip_p[:, 1])))
    err_tbs1_swap = float(np.max(np.abs(orig_p[:, 2] - flip_p[:, 2])))
    leak_swap_sym = bool(max(err_s1_swap, err_tbm_swap, err_tbs1_swap) < 1e-7)

    leak_valid_out = validate_predictions(holdout_df, cand_preds)
    leakage_ok = bool(
        leak_temporal and leak_no_targets and leak_no_odds_wl and leak_slice_inv and leak_swap_sym and leak_valid_out
    )

    cand_losses = compute_losses(holdout_df, cand_preds)
    clusters = holdout_df["tour_week"].to_numpy()

    # Select primary loss key for target
    loss_key = f"{args.target}_ll"
    brier_key = f"{args.target}_brier"
    ae_key = f"{args.target}_ae"

    champ_path = Path(f"{CHAMP_PREFIX}_{args.target}.parquet")
    if args.reset_champion or (not champ_path.exists()):
        champ_tag = f"baseline_w4_{args.target}"
        champ_vec = base_losses[loss_key]
    else:
        cdf = pd.read_parquet(champ_path).set_index("match_key").loc[holdout_df["match_key"]]
        champ_tag = str(cdf["champ_tag"].iloc[0])
        champ_vec = cdf["loss_vec"].to_numpy(dtype=np.float64)

    diff_base = cand_losses[loss_key] - base_losses[loss_key]
    diff_champ = cand_losses[loss_key] - champ_vec
    p_base, n_clusters = cluster_bootstrap_p(diff_base, clusters, B=4000, seed=20261216)
    p_champ, _ = cluster_bootstrap_p(diff_champ, clusters, B=4000, seed=20261216)

    # Sub-component p-values for full transparency
    p_s1_base, _ = cluster_bootstrap_p(cand_losses["set1_ll"] - base_losses["set1_ll"], clusters, B=4000, seed=20261216)
    p_tbm_base, _ = cluster_bootstrap_p(cand_losses["tb_match_ll"] - base_losses["tb_match_ll"], clusters, B=4000, seed=20261216)
    p_tbs1_base, _ = cluster_bootstrap_p(cand_losses["tb_set1_ll"] - base_losses["tb_set1_ll"], clusters, B=4000, seed=20261216)

    metric_val = float(cand_losses[loss_key].mean())
    base_val = float(base_losses[loss_key].mean())
    champ_val = float(champ_vec.mean())
    delta_base = float(diff_base.mean())
    delta_champ = float(diff_champ.mean())
    brier_val = float(cand_losses[brier_key].mean())
    ae_val = float(cand_losses[ae_key].mean())
    rmse_val = float(np.sqrt(brier_val))

    gate_pass = bool(
        leakage_ok
        and (delta_base < -1e-6)
        and (p_base < 0.05)
        and (delta_champ < -1e-6)
        and (p_champ < 0.05)
    )
    runtime_sec = round(time.time() - t0, 2)

    # Slice diagnostics (ATP Bo3 / ATP Bo5 / WTA Bo3)
    is_wta = holdout_df["is_wta"].to_numpy() >= 0.5
    is_bo5 = holdout_df["best_of"].to_numpy() == 5
    slices = {}
    for sname, smask in (
        ("atp_bo3", (~is_wta) & (~is_bo5)),
        ("atp_bo5", (~is_wta) & is_bo5),
        ("wta_bo3", is_wta),
    ):
        slices[sname] = {
            "n": int(smask.sum()),
            "ll": round(float(cand_losses[loss_key][smask].mean()), 6),
            "dBase": round(float(diff_base[smask].mean()), 6),
        }

    res_obj = {
        "sport": "tennis_set1_tb",
        "target": args.target,
        "tag": args.tag,
        "hypothesis_id": args.hypothesis_id,
        "holdout": "2025-2026",
        "oos_n": int(len(holdout_df)),
        "oos_metric": round(metric_val, 6),
        "baseline_metric": round(base_val, 6),
        "delta_vs_baseline": round(delta_base, 6),
        "p_vs_baseline": round(p_base, 6),
        "champion_tag": champ_tag,
        "champion_metric": round(champ_val, 6),
        "delta_vs_champion": round(delta_champ, 6),
        "p_vs_champion": round(p_champ, 6),
        "brier": round(brier_val, 6),
        "set1_ll": round(float(cand_losses["set1_ll"].mean()), 6),
        "set1_dBase": round(float((cand_losses["set1_ll"] - base_losses["set1_ll"]).mean()), 6),
        "set1_pBase": round(p_s1_base, 6),
        "tb_match_ll": round(float(cand_losses["tb_match_ll"].mean()), 6),
        "tb_match_dBase": round(float((cand_losses["tb_match_ll"] - base_losses["tb_match_ll"]).mean()), 6),
        "tb_match_pBase": round(p_tbm_base, 6),
        "tb_set1_ll": round(float(cand_losses["tb_set1_ll"].mean()), 6),
        "tb_set1_dBase": round(float((cand_losses["tb_set1_ll"] - base_losses["tb_set1_ll"]).mean()), 6),
        "tb_set1_pBase": round(p_tbs1_base, 6),
        "tb_joint_ll": round(float(cand_losses["tb_joint_ll"].mean()), 6),
        "slices": slices,
        "n_clusters": int(n_clusters),
        "leakage_checks": {
            "temporal": leak_temporal,
            "no_targets": leak_no_targets,
            "no_odds_wl": leak_no_odds_wl,
            "slice_inv": leak_slice_inv,
            "swap_sym": leak_swap_sym,
            "valid_out": leak_valid_out,
        },
        "leakage_checks_passed": leakage_ok,
        "gate_pass": gate_pass,
        "runtime_sec": runtime_sec,
    }

    print(
        f"DROPSHOTVERSE Set1/TB Locked OOS (2025-2026) | target={args.target} | tag={args.tag} | n={len(holdout_df)} (clusters={n_clusters})"
    )
    print(
        f"  METRIC={metric_val:.6f} | vs Base({base_val:.6f}): {delta_base:+.6f} (p={p_base:.4f}) "
        f"| vs Champ[{champ_tag}]({champ_val:.6f}): {delta_champ:+.6f} (p={p_champ:.4f})"
    )
    print(
        f"  Set1 LL={res_obj['set1_ll']:.6f} (dB={res_obj['set1_dBase']:+.6f}, p={p_s1_base:.4f}) | "
        f"TB_Match LL={res_obj['tb_match_ll']:.6f} (dB={res_obj['tb_match_dBase']:+.6f}, p={p_tbm_base:.4f}) | "
        f"TB_Set1 LL={res_obj['tb_set1_ll']:.6f} (dB={res_obj['tb_set1_dBase']:+.6f}, p={p_tbs1_base:.4f})"
    )
    print(
        f"  Slices: ATP_Bo3={slices['atp_bo3']['ll']:.5f}({slices['atp_bo3']['dBase']:+.5f}) | "
        f"ATP_Bo5={slices['atp_bo5']['ll']:.5f}({slices['atp_bo5']['dBase']:+.5f}) | "
        f"WTA_Bo3={slices['wta_bo3']['ll']:.5f}({slices['wta_bo3']['dBase']:+.5f})"
    )
    print(
        f"  Leakage: temp={leak_temporal} no_tgt={leak_no_targets} no_wl={leak_no_odds_wl} "
        f"slice={leak_slice_inv} swap={leak_swap_sym} valid={leak_valid_out} -> {'PASS' if leakage_ok else 'FAIL'} "
        f"| gate_pass={'TRUE' if gate_pass else 'FALSE'} | {runtime_sec:.2f}s"
    )
    print("AUTORESEARCH_RESULT: " + json.dumps(res_obj, separators=(",", ":")))

    if args.log_hypothesis is not None:
        if args.status:
            status_val = args.status.upper()
        elif args.hypothesis_id == "baseline" or args.tag.startswith("baseline"):
            status_val = "BASELINE"
        elif gate_pass:
            status_val = "KEEP"
        else:
            status_val = "DISCARD"

        ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        hyp_clean = " ".join(args.log_hypothesis.strip().split())
        hyp_tagged = f"[{args.target}] {hyp_clean}"

        # 1. Append to canonical scripts/autoresearch/experiments.tsv (exact 17-col schema)
        main_row = "\t".join([
            ts_now,
            args.tag,
            status_val,
            str(len(holdout_df)),
            f"{metric_val:.6f}",
            f"{base_val:.6f}",
            f"{delta_base:.6f}",
            f"{brier_val:.6f}",
            f"{ae_val:.6f}",
            f"{rmse_val:.6f}",
            "0",
            "NA",
            "NA",
            f"{p_base:.6f}",
            "TRUE" if gate_pass else "FALSE",
            f"{runtime_sec:.2f}",
            hyp_tagged,
        ])
        with TSV_MAIN_PATH.open("a", encoding="utf-8") as fh:
            fh.write(main_row + "\n")

        # 2. Append to detailed Set-1 & TB experiments log
        det_hdr = "\t".join([
            "timestamp_utc", "target", "tag", "status", "oos_n",
            "oos_metric", "baseline_metric", "delta_vs_base", "p_vs_base",
            "champ_tag", "delta_vs_champ", "p_vs_champ",
            "set1_ll", "tb_match_ll", "tb_set1_ll", "tb_joint_ll",
            "brier", "gate_pass", "runtime_sec", "hypothesis",
        ])
        if not TSV_DETAIL_PATH.exists():
            TSV_DETAIL_PATH.write_text(det_hdr + "\n", encoding="utf-8")
        det_row = "\t".join([
            ts_now,
            args.target,
            args.tag,
            status_val,
            str(len(holdout_df)),
            f"{metric_val:.6f}",
            f"{base_val:.6f}",
            f"{delta_base:.6f}",
            f"{p_base:.6f}",
            champ_tag,
            f"{delta_champ:.6f}",
            f"{p_champ:.6f}",
            f"{res_obj['set1_ll']:.6f}",
            f"{res_obj['tb_match_ll']:.6f}",
            f"{res_obj['tb_set1_ll']:.6f}",
            f"{res_obj['tb_joint_ll']:.6f}",
            f"{brier_val:.6f}",
            "TRUE" if gate_pass else "FALSE",
            f"{runtime_sec:.2f}",
            hyp_clean,
        ])
        with TSV_DETAIL_PATH.open("a", encoding="utf-8") as fh:
            fh.write(det_row + "\n")

        print(f"Logged [{args.tag} / {status_val}] to {TSV_MAIN_PATH} and {TSV_DETAIL_PATH}")

        if status_val in ("BASELINE", "KEEP"):
            champ_out = pd.DataFrame({
                "match_key": holdout_df["match_key"].to_numpy(),
                "champ_tag": args.tag,
                "loss_vec": cand_losses[loss_key],
            })
            champ_out.to_parquet(champ_path, index=False)
            print(f"Updated running champion for [{args.target}] to [{args.tag}]")


if __name__ == "__main__":
    main()
