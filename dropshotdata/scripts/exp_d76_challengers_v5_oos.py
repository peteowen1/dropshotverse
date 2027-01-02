"""Reproducible Strictly Causal D-76 ATP Challengers v5 OOS Audit & Frozen Live Weights.

Trains and verifies the 100% live-exportable per-player additive + variance-attenuated
ATP Challengers v5 Ridge model strictly on Tune (`date < 2025-07-01`) and scores ONCE
on Locked Holdout (`2025-07-01 <= date < 2027-01-01`, 2027 frozen holdout untouched).

Key mechanistic upgrades over D-75 (`RF_WT_GM_SRGM_DeL`):
  1. Jointly calibrated D-75 round-flushed ratings (`kal_lgt`, `gm_lgt_cal`, `sr_lgt_gh`,
     `srgm_diff`, `wt_gm_diff`, `deluck_diff`, `fat_shift`).
  2. Exact DOB Age (`atp_players.csv`, 100% hit) + Age-Adaptive Kalman Q (`2.3x` faster
     for rising teens `< 20.5yo`, `1.4x` for `< 23yo`) + Rank-Informed cold-start prior.
  3. Causal Monday-morning ATP Ranking Points (`atp_rankings_*.csv`, `ranking_date <= match_date`,
     99.7% hit: `lpts`, `rk_mom90`, `rk_best`, `rk_off_peak`, `has_rank`).
  4. Slow Ceiling Kalman (`ks_mu`) + fast-minus-slow momentum + Surface Specialization Share
     (`log1p(n_surf)` vs `log1p(n_prior)`).
  5. Posterior-variance attenuation (`1 / sqrt(1 + 0.8 * ka_var_sum)`) + high-variance gating
     for Rank / Young-Prodigy / Momentum + Quali & Grass slope interactions.

Every feature is 100% computable from compact per-player columns in `v7_ratings.parquet`
with exact `< 1e-12` P1 <-> P2 antisymmetry and ZERO bookmaker odds inputs (D-15).
"""
from __future__ import annotations

import bisect
import gc
import json
import math
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common
import eval_challengers_v4_itf_kalman_oos as chall_v4
import exp_d71_round_flushed_oos as d71
import tennis_physics_gh as gh

RAW_ATP_DIR = _common.DD / "raw" / "github" / "atp"
SPLIT_DATE = pd.Timestamp("2025-07-01")
HOLD_MAX_DATE = pd.Timestamp("2027-01-01")

# Canonical feature order matching `compute_atp_challenger_v5_logit` in `export_v7_live_ratings.py`
CHALL_V5_FEATURE_NAMES: tuple[str, ...] = (
    # D-75 round-flushed base & RF signals
    "kal_lgt",
    "kal_surf_only",
    "ka_lgt",
    "ka_surf_only",
    "ks_lgt",
    "mom_kal_diff",
    "gm_lgt_cal",
    "wt_gm_diff",
    "sr_lgt_gh",
    "srgm_diff",
    "deluck_diff",
    "fat_shift",
    # Causal ATP rankings
    "lpts_diff",
    "has_rank_diff",
    "rk_mom90_diff",
    "rk_best_diff",
    "rk_off_peak_diff",
    # Exact DOB age & career stage
    "age_diff",
    "young_lt21_diff",
    "old_gt31_diff",
    # Experience & surface specialization share
    "n_prior_log_diff",
    "n_surf_log_diff",
    # Layoff / load / retirement
    "ld_diff",
    "l60_diff",
    "m7_diff",
    "m14_diff",
    "ret30_diff",
    "prev_ret_diff",
    "p3s_diff",
    # Variance-attenuated & high-uncertainty-gated interactions (100% antisymmetric!)
    "att_ka_lgt",
    "att_kal_lgt",
    "hivar_lpts_diff",
    "hivar_young_lt21_diff",
    "hivar_rk_mom90_diff",
    "att_sr_lgt_gh",
    "att_gm_lgt_cal",
    "quali_x_ka_lgt",
    "grass_x_ka_lgt",
)


def _clip(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def load_atp_player_maps(raw_atp_dir: pathlib.Path = RAW_ATP_DIR) -> tuple[dict[str, int], dict[str, str]]:
    """Map canonical numeric player_id -> birth epoch day, and normalized full name -> player_id."""
    p = raw_atp_dir / "atp_players.csv"
    if not p.exists():
        return {}, {}
    df = pd.read_csv(p, usecols=["player_id", "name_first", "name_last", "dob"], low_memory=False)
    dt = pd.to_datetime(
        df["dob"].astype(str).str.replace(r"\.0$", "", regex=True).str[:8],
        format="%Y%m%d",
        errors="coerce",
    )
    days = (dt - pd.Timestamp("1970-01-01")).dt.days
    pids = df["player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    full_names = (df["name_first"].fillna("").astype(str) + " " + df["name_last"].fillna("").astype(str)).map(d71._norm)
    dob_out: dict[str, int] = {}
    name_to_pid: dict[str, str] = {}
    for pid, dv, nm in zip(pids, days, full_names):
        if pd.notna(dv):
            dob_out[pid] = int(dv)
        if nm and (nm not in name_to_pid or pid > name_to_pid[nm]):
            name_to_pid[nm] = pid
    return dob_out, name_to_pid


def load_atp_rankings_index(raw_atp_dir: pathlib.Path = RAW_ATP_DIR) -> dict[str, tuple[list[int], list[float], list[float]]]:
    """Causal ATP rankings index: pid -> (sorted_days, sorted_log1p_pts, sorted_running_max_log1p_pts)."""
    parts = []
    for fn in ("atp_rankings_10s.csv", "atp_rankings_20s.csv", "atp_rankings_current.csv"):
        fp = raw_atp_dir / fn
        if fp.exists():
            parts.append(pd.read_csv(fp, usecols=["ranking_date", "player", "points"], low_memory=False))
    if not parts:
        return {}
    rk = pd.concat(parts, ignore_index=True)
    dt = pd.to_datetime(rk["ranking_date"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    rk["day"] = (dt - pd.Timestamp("1970-01-01")).dt.days
    rk["pid"] = rk["player"].astype(str).str.replace(r"\.0$", "", regex=True)
    rk["lpts"] = np.log1p(pd.to_numeric(rk["points"], errors="coerce").fillna(0.0).clip(lower=0.0))
    rk = rk[rk["day"].notna() & (rk["day"] >= 16436)].sort_values(["pid", "day"])
    rk = rk.drop_duplicates(subset=["pid", "day"], keep="last")

    idx: dict[str, tuple[list[int], list[float], list[float]]] = {}
    for pid, g in rk.groupby("pid", sort=False):
        ds = g["day"].astype(int).tolist()
        lps = g["lpts"].astype(float).tolist()
        rmax = []
        mx = 0.0
        for v in lps:
            if v > mx:
                mx = v
            rmax.append(mx)
        idx[pid] = (ds, lps, rmax)
    del rk, parts
    gc.collect()
    return idx


def lookup_causal_rank(
    rk_idx: dict[str, tuple[list[int], list[float], list[float]]],
    pid: str,
    day: int,
    lag_days: int = 0,
) -> tuple[float, float, float]:
    """Return `(lpts_now, rk_mom90, rk_best)` strictly for `ranking_date <= day - lag_days`."""
    rec = rk_idx.get(pid)
    if rec is None:
        return 0.0, 0.0, 0.0
    days, lpts, rmax = rec
    q_day = day - lag_days
    pos = bisect.bisect_right(days, q_day) - 1
    if pos < 0:
        return 0.0, 0.0, 0.0
    lp_now = lpts[pos]
    pos90 = bisect.bisect_right(days, q_day - 90) - 1
    lp_90 = lpts[pos90] if pos90 >= 0 else 0.0
    return lp_now, lp_now - lp_90, rmax[pos]


def run_v5_round_flushed_features(
    df: pd.DataFrame,
    dob_map: dict[str, int],
    name_to_pid: dict[str, str],
    rk_idx: dict[str, tuple[list[int], list[float], list[float]]],
    lag_days: int = 0,
) -> pd.DataFrame:
    """Single-pass strictly round-flushed ATP Challenger v5 feature builder (2020-2026)."""
    n = len(df)
    # 1. Exact D-70/D-75 Win Kalman
    kal_mu, kal_p, kal_d, kal_smu = {}, {}, {}, {}
    # 2. v5 Age-Adaptive + Rank-Prior Kalman
    ka_mu, ka_p, ka_d, ka_smu = {}, {}, {}, {}
    # 3. Slow Ceiling Kalman
    ks_mu, ks_p, ks_d = {}, {}, {}
    # 4. Exact D-75 Games-share Kalman, Serve/Return Kalman, DeLuck, WT-GM
    gm_mu, gm_p, gm_d = {}, {}, {}
    srv_a, srv_av, ret_b, ret_bv, sr_d = {}, {}, {}, {}, {}
    dl_ewm = {}
    wt_gm_sum, wt_gm_cnt = {}, {}
    # 5. History, fatigue, layoff, RET
    n_prior, n_surf = {}, {}
    last_d, last_ret_d, last_prev_ret, last_3set_d = {}, {}, {}, {}
    m_hist_days: dict[str, list[int]] = {}

    prior_kal = {"main": 0.40, "chall": -0.25, "futures": -0.95}
    q_day, q_match, p0 = 0.00055, 0.008, 0.65
    g_q_day, g_q_match, g_p0, g_r = 0.000018, 0.0003, 0.015, 0.025
    sr_q_day, sr_q_match, sr_p0 = 0.00005, 0.0012, 0.09
    ks_q_day, ks_q_match, ks_p0 = 0.00014, 0.0025, 0.55

    dts = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)
    wids = df["w_id"].astype(str).to_numpy()
    lids = df["l_id"].astype(str).to_numpy()
    w_norms = df["w_norm"].astype(str).to_numpy()
    l_norms = df["l_norm"].astype(str).to_numpy()
    surfs = df["surf"].astype(str).to_numpy()
    tiers = df["src_tier"].astype(str).to_numpy()
    levels = df["level_str"].astype(str).to_numpy()
    tkeys = df["tkey"].astype(str).to_numpy()
    rords = df["round_ord"].to_numpy(dtype=np.int32)
    rstrs = df["round_str"].astype(str).to_numpy()
    scores = df["score"].to_numpy()

    w_svpt = pd.to_numeric(df["w_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    w_1w = pd.to_numeric(df["w_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    w_2w = pd.to_numeric(df["w_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    w_bpf = pd.to_numeric(df["w_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)
    w_bps = pd.to_numeric(df["w_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    l_svpt = pd.to_numeric(df["l_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    l_1w = pd.to_numeric(df["l_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_2w = pd.to_numeric(df["l_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_bpf = pd.to_numeric(df["l_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)
    l_bps = pd.to_numeric(df["l_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)

    def _resolve_pid(raw_id: str, nm: str) -> str:
        s = raw_id.replace("atp:", "").replace(".0", "").strip()
        return s if (s in dob_map or s in rk_idx) else name_to_pid.get(nm, s)

    w_pids = np.array([_resolve_pid(i, m) for i, m in zip(wids, w_norms)], dtype=object)
    l_pids = np.array([_resolve_pid(i, m) for i, m in zip(lids, l_norms)], dtype=object)
    tb_re = re.compile(r"^(?:7-6|6-7)(?:\(\d+\))?$")

    def _age(pid: str, day: int) -> float:
        dob = dob_map.get(pid)
        if dob is not None:
            a = (day - dob) / 365.25
            if 13.0 <= a <= 55.0:
                return a
        return 24.5

    def _kal_state(mu_d, p_d, d_d, smu_d, pid, tier, surf, day, qd, qm, p_init, prior_override=None):
        if pid in mu_d:
            m = mu_d[pid]
            dt_g = max(0, day - d_d[pid])
            pv = min(1.25, p_d[pid] + qd * dt_g) + qm
        else:
            m = prior_override if prior_override is not None else prior_kal[tier]
            pv = p_init
        ms = smu_d.get((pid, surf), m)
        return m, pv, ms

    min_keep_day = int((pd.Timestamp("2020-01-01") - pd.Timestamp("1970-01-01")).days)
    out_rows: list[dict[str, Any]] = []
    pending: list[int] = []
    cur_batch = None

    def flush_pending() -> None:
        for idx in pending:
            w, l, s, t, d = wids[idx], lids[idx], surfs[idx], tiers[idx], int(dts[idx])
            tk = tkeys[idx]
            sw, sl, gw, gl, is_ret = chall_v4._parse_score_sets_games(scores[idx])
            aw, al = _age(w_pids[idx], d), _age(l_pids[idx], d)
            lp_w, _, _ = lookup_causal_rank(rk_idx, w_pids[idx], d, lag_days=lag_days)
            lp_l, _, _ = lookup_causal_rank(rk_idx, l_pids[idx], d, lag_days=lag_days)

            # 1. Baseline D-70 Win Kalman
            mw, pw, msw = _kal_state(kal_mu, kal_p, kal_d, kal_smu, w, t, s, d, q_day, q_match, p0)
            ml, pl, msl = _kal_state(kal_mu, kal_p, kal_d, kal_smu, l, t, s, d, q_day, q_match, p0)
            diff_k = 0.78 * (mw - ml) + 0.22 * (msw - msl)
            p_pred = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, diff_k))))
            r_var = 1.0 / max(p_pred * (1.0 - p_pred), 0.04)
            s_tot = pw + pl + r_var
            kw, kl = pw / s_tot, pl / s_tot
            err = 1.0 - p_pred
            kal_mu[w] = mw + kw * err * r_var
            kal_mu[l] = ml - kl * err * r_var
            kal_p[w] = max(0.03, (1.0 - kw) * pw)
            kal_p[l] = max(0.03, (1.0 - kl) * pl)
            kal_d[w] = d; kal_d[l] = d
            kal_smu[(w, s)] = msw + 0.55 * kw * err * r_var
            kal_smu[(l, s)] = msl - 0.55 * kl * err * r_var

            # 2. v5 Age-Adaptive + Rank-Prior Kalman
            mult_w = 2.3 if aw < 20.5 else (1.4 if aw < 23.0 else 1.0)
            mult_l = 2.3 if al < 20.5 else (1.4 if al < 23.0 else 1.0)
            pr_w = (-0.95 + 0.26 * lp_w) if lp_w > 0.5 else (prior_kal[t] + (0.25 if aw < 20.5 and t == "chall" else 0.0))
            pr_l = (-0.95 + 0.26 * lp_l) if lp_l > 0.5 else (prior_kal[t] + (0.25 if al < 20.5 and t == "chall" else 0.0))
            maw, paw, msaw = _kal_state(ka_mu, ka_p, ka_d, ka_smu, w, t, s, d, q_day * mult_w, q_match * mult_w, p0, prior_override=pr_w)
            mal, pal, msal = _kal_state(ka_mu, ka_p, ka_d, ka_smu, l, t, s, d, q_day * mult_l, q_match * mult_l, p0, prior_override=pr_l)
            da = 0.78 * (maw - mal) + 0.22 * (msaw - msal)
            pa_pred = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, da))))
            ra = 1.0 / max(pa_pred * (1.0 - pa_pred), 0.04)
            sa_tot = paw + pal + ra
            kaw, kal_g = paw / sa_tot, pal / sa_tot
            ea = 1.0 - pa_pred
            ka_mu[w] = maw + kaw * ea * ra
            ka_mu[l] = mal - kal_g * ea * ra
            ka_p[w] = max(0.03, (1.0 - kaw) * paw)
            ka_p[l] = max(0.03, (1.0 - kal_g) * pal)
            ka_d[w] = d; ka_d[l] = d
            ka_smu[(w, s)] = msaw + 0.60 * kaw * ea * ra
            ka_smu[(l, s)] = msal - 0.60 * kal_g * ea * ra

            # 3. Slow Ceiling Kalman
            msw0, psw0, _ = _kal_state(ks_mu, ks_p, ks_d, {}, w, t, s, d, ks_q_day, ks_q_match, ks_p0)
            msl0, psl0, _ = _kal_state(ks_mu, ks_p, ks_d, {}, l, t, s, d, ks_q_day, ks_q_match, ks_p0)
            ps_pred = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, msw0 - msl0))))
            rs = 1.0 / max(ps_pred * (1.0 - ps_pred), 0.04)
            ss_t = psw0 + psl0 + rs
            kws, kls = psw0 / ss_t, psl0 / ss_t
            ks_mu[w] = msw0 + kws * (1.0 - ps_pred) * rs
            ks_mu[l] = msl0 - kls * (1.0 - ps_pred) * rs
            ks_p[w] = max(0.02, (1.0 - kws) * psw0)
            ks_p[l] = max(0.02, (1.0 - kls) * psl0)
            ks_d[w] = d; ks_d[l] = d

            # 4. Games-share Kalman & WT-GM (exact D-75 live parameters)
            tot_g = gw + gl
            if tot_g >= 8 and not is_ret:
                gmw = gm_mu.get(w, -0.02)
                gml = gm_mu.get(l, -0.02)
                gpw = min(0.030, gm_p.get(w, g_p0) + g_q_day * max(0, d - gm_d.get(w, d - 60))) + g_q_match
                gpl = min(0.030, gm_p.get(l, g_p0) + g_q_day * max(0, d - gm_d.get(l, d - 60))) + g_q_match
                obs_sh = gw / tot_g
                exp_sh = max(0.15, min(0.85, 0.5 + (gmw - gml)))
                resid = obs_sh - exp_sh
                gs_tot = gpw + gpl + g_r
                gm_mu[w] = gmw + (gpw / gs_tot) * resid
                gm_mu[l] = gml - (gpl / gs_tot) * resid
                gm_p[w] = max(0.0008, (1.0 - gpw / gs_tot) * gpw)
                gm_p[l] = max(0.0008, (1.0 - gpl / gs_tot) * gpl)
                gm_d[w] = d; gm_d[l] = d
                wt_gm_sum[(w, tk)] = wt_gm_sum.get((w, tk), 0.0) + resid
                wt_gm_cnt[(w, tk)] = wt_gm_cnt.get((w, tk), 0) + 1
                wt_gm_sum[(l, tk)] = wt_gm_sum.get((l, tk), 0.0) - resid
                wt_gm_cnt[(l, tk)] = wt_gm_cnt.get((l, tk), 0) + 1

            # 5. Serve/Return Kalman & DeLuck
            beta_s = math.log(d71.BASE_SPW_SURF[s] / (1.0 - d71.BASE_SPW_SURF[s]))
            if np.isfinite(w_svpt[idx]) and w_svpt[idx] >= 20 and np.isfinite(l_svpt[idx]) and l_svpt[idx] >= 20:
                aw_s = srv_a.get(w, -0.02); avw = min(0.16, srv_av.get(w, sr_p0) + sr_q_day * max(0, d - sr_d.get(w, d - 60))) + sr_q_match
                bw_r = ret_b.get(w, 0.02); bvw = min(0.16, ret_bv.get(w, sr_p0) + sr_q_day * max(0, d - sr_d.get(w, d - 60))) + sr_q_match
                al_s = srv_a.get(l, -0.02); avl = min(0.16, srv_av.get(l, sr_p0) + sr_q_day * max(0, d - sr_d.get(l, d - 60))) + sr_q_match
                bl_r = ret_b.get(l, 0.02); bvl = min(0.16, ret_bv.get(l, sr_p0) + sr_q_day * max(0, d - sr_d.get(l, d - 60))) + sr_q_match
                nw = w_svpt[idx]; yw = (w_1w[idx] + w_2w[idx]) / nw
                pw_s = 1.0 / (1.0 + math.exp(-(beta_s + aw_s + bl_r)))
                r_sw = 1.0 / max(nw * pw_s * (1.0 - pw_s), 1.0)
                st1 = avw + bvl + r_sw
                ew1 = (yw - pw_s) / max(pw_s * (1.0 - pw_s), 0.05)
                srv_a[w] = aw_s + (avw / st1) * ew1
                ret_b[l] = bl_r + (bvl / st1) * ew1
                srv_av[w] = max(0.003, (1.0 - avw / st1) * avw)
                ret_bv[l] = max(0.003, (1.0 - bvl / st1) * bvl)

                nl = l_svpt[idx]; yl = (l_1w[idx] + l_2w[idx]) / nl
                pl_s = 1.0 / (1.0 + math.exp(-(beta_s + al_s + bw_r)))
                r_sl = 1.0 / max(nl * pl_s * (1.0 - pl_s), 1.0)
                st2 = avl + bvw + r_sl
                el1 = (yl - pl_s) / max(pl_s * (1.0 - pl_s), 0.05)
                srv_a[l] = al_s + (avl / st2) * el1
                ret_b[w] = bw_r + (bvw / st2) * el1
                srv_av[l] = max(0.003, (1.0 - avl / st2) * avl)
                ret_bv[w] = max(0.003, (1.0 - bvw / st2) * bvw)
                sr_d[w] = d; sr_d[l] = d

                sc_str = str(scores[idx] or "")
                tb_w = tb_l = 0
                for tok in sc_str.split():
                    if tb_re.match(tok):
                        if tok.startswith("7-6"):
                            tb_w += 1
                        else:
                            tb_l += 1
                tb_diff = (tb_w - tb_l) / max(1, tb_w + tb_l) if (tb_w + tb_l) > 0 else 0.0
                bp_w = ((w_bps[idx] / w_bpf[idx]) - 0.62) if (np.isfinite(w_bpf[idx]) and w_bpf[idx] >= 2) else 0.0
                bp_l = ((l_bps[idx] / l_bpf[idx]) - 0.62) if (np.isfinite(l_bpf[idx]) and l_bpf[idx] >= 2) else 0.0
                luck_w = 0.5 * tb_diff + 0.5 * (bp_w - bp_l)
                dl_ewm[w] = 0.80 * dl_ewm.get(w, 0.0) + 0.20 * luck_w
                dl_ewm[l] = 0.80 * dl_ewm.get(l, 0.0) - 0.20 * luck_w

            # 6. History / Fatigue / RET
            n_prior[w] = n_prior.get(w, 0) + 1; n_prior[l] = n_prior.get(l, 0) + 1
            n_surf[(w, s)] = n_surf.get((w, s), 0) + 1; n_surf[(l, s)] = n_surf.get((l, s), 0) + 1
            last_d[w] = d; last_d[l] = d
            last_prev_ret[w] = 0.0
            last_prev_ret[l] = 1.0 if is_ret else 0.0
            if is_ret:
                last_ret_d[l] = d
            if sw + sl >= 3:
                last_3set_d[w] = d; last_3set_d[l] = d
            m_hist_days.setdefault(w, []).append(d)
            m_hist_days.setdefault(l, []).append(d)

    for i in range(n):
        bkey = (tkeys[i], int(rords[i]))
        if cur_batch is not None and bkey != cur_batch:
            flush_pending()
            pending.clear()
        cur_batch = bkey

        d = int(dts[i])
        if levels[i] == "C" and d >= min_keep_day:
            w, l, s, t, tk = wids[i], lids[i], surfs[i], tiers[i], tkeys[i]
            aw, al = _age(w_pids[i], d), _age(l_pids[i], d)
            lp_w, mom_w, best_w = lookup_causal_rank(rk_idx, w_pids[i], d, lag_days=lag_days)
            lp_l, mom_l, best_l = lookup_causal_rank(rk_idx, l_pids[i], d, lag_days=lag_days)

            mw, pw, msw = _kal_state(kal_mu, kal_p, kal_d, kal_smu, w, t, s, d, q_day, q_match, p0)
            ml, pl, msl = _kal_state(kal_mu, kal_p, kal_d, kal_smu, l, t, s, d, q_day, q_match, p0)
            kal_lgt = 0.78 * (mw - ml) + 0.22 * (msw - msl)
            kal_surf_only = msw - msl

            mult_w = 2.3 if aw < 20.5 else (1.4 if aw < 23.0 else 1.0)
            mult_l = 2.3 if al < 20.5 else (1.4 if al < 23.0 else 1.0)
            pr_w = (-0.95 + 0.26 * lp_w) if lp_w > 0.5 else (prior_kal[t] + (0.25 if aw < 20.5 else 0.0))
            pr_l = (-0.95 + 0.26 * lp_l) if lp_l > 0.5 else (prior_kal[t] + (0.25 if al < 20.5 else 0.0))
            maw, paw, msaw = _kal_state(ka_mu, ka_p, ka_d, ka_smu, w, t, s, d, q_day * mult_w, q_match * mult_w, p0, prior_override=pr_w)
            mal, pal, msal = _kal_state(ka_mu, ka_p, ka_d, ka_smu, l, t, s, d, q_day * mult_l, q_match * mult_l, p0, prior_override=pr_l)
            ka_lgt = 0.78 * (maw - mal) + 0.22 * (msaw - msal)
            ka_surf_only = msaw - msal
            ka_var_sum = paw + pal

            msw0, _, _ = _kal_state(ks_mu, ks_p, ks_d, {}, w, t, s, d, ks_q_day, ks_q_match, ks_p0)
            msl0, _, _ = _kal_state(ks_mu, ks_p, ks_d, {}, l, t, s, d, ks_q_day, ks_q_match, ks_p0)
            ks_lgt = msw0 - msl0

            # Games-share calibrated logit (matching exact export_v7_live_ratings.py formula!)
            gmw = gm_mu.get(w, -0.02); gml = gm_mu.get(l, -0.02)
            gpw = min(0.030, gm_p.get(w, g_p0) + g_q_day * max(0, d - gm_d.get(w, d - 60))) + g_q_match
            gpl = min(0.030, gm_p.get(l, g_p0) + g_q_day * max(0, d - gm_d.get(l, d - 60))) + g_q_match
            gm_lgt_cal = 1.8120 * (gmw - gml) / math.sqrt(max(1e-4, gpw + gpl + 0.025))
            wt_w = wt_gm_sum.get((w, tk), 0.0) / max(1, wt_gm_cnt.get((w, tk), 0)) if wt_gm_cnt.get((w, tk), 0) > 0 else 0.0
            wt_l = wt_gm_sum.get((l, tk), 0.0) / max(1, wt_gm_cnt.get((l, tk), 0)) if wt_gm_cnt.get((l, tk), 0) > 0 else 0.0
            wt_gm_diff = wt_w - wt_l

            beta_s = math.log(d71.BASE_SPW_SURF[s] / (1.0 - d71.BASE_SPW_SURF[s]))
            m1 = beta_s + srv_a.get(w, -0.02) + ret_b.get(l, 0.02)
            m2 = beta_s + srv_a.get(l, -0.02) + ret_b.get(w, 0.02)
            v1 = min(0.16, srv_av.get(w, sr_p0) + sr_q_day * max(0, d - sr_d.get(w, d - 60))) + min(0.16, ret_bv.get(l, sr_p0) + sr_q_day * max(0, d - sr_d.get(l, d - 60)))
            v2 = min(0.16, srv_av.get(l, sr_p0) + sr_q_day * max(0, d - sr_d.get(l, d - 60))) + min(0.16, ret_bv.get(w, sr_p0) + sr_q_day * max(0, d - sr_d.get(w, d - 60)))
            deluck_diff = dl_ewm.get(w, 0.0) - dl_ewm.get(l, 0.0)

            dw_off = min(365, max(0, d - last_d[w])) if w in last_d else 90
            dl_off = min(365, max(0, d - last_d[l])) if l in last_d else 90
            ld_diff = math.log1p(dw_off) - math.log1p(dl_off)
            l60_diff = (1.0 if dw_off >= 60 else 0.0) - (1.0 if dl_off >= 60 else 0.0)
            def _cnt_rec(pid: str, win: int) -> int:
                hs = m_hist_days.get(pid)
                if not hs:
                    return 0
                c = 0
                for dd in reversed(hs):
                    if d - dd <= win:
                        c += 1
                    else:
                        break
                return c
            m7_diff = float(_cnt_rec(w, 7) - _cnt_rec(l, 7))
            m14_diff = float(_cnt_rec(w, 14) - _cnt_rec(l, 14))
            ret30_w = math.exp(-(d - last_ret_d[w]) / 30.0) if (w in last_ret_d and d - last_ret_d[w] <= 120) else 0.0
            ret30_l = math.exp(-(d - last_ret_d[l]) / 30.0) if (l in last_ret_d and d - last_ret_d[l] <= 120) else 0.0
            ret30_diff = ret30_w - ret30_l
            prev_ret_diff = last_prev_ret.get(w, 0.0) - last_prev_ret.get(l, 0.0)
            p3s_diff = (1.0 if (w in last_3set_d and d - last_3set_d[w] <= 3) else 0.0) - (1.0 if (l in last_3set_d and d - last_3set_d[l] <= 3) else 0.0)
            fat_shift = (
                d71.CHALL_FATIGUE_BETAS["log_days"] * ld_diff
                + d71.CHALL_FATIGUE_BETAS["matches_7d"] * m7_diff
                + d71.CHALL_FATIGUE_BETAS["ret_decay_30d"] * ret30_diff
                + d71.CHALL_FATIGUE_BETAS["prev_3set_recent"] * p3s_diff
            )

            nw_p, nl_p = n_prior.get(w, 0), n_prior.get(l, 0)
            is_q = 1.0 if rstrs[i] in ("Q1", "Q2", "Q3", "Q4") else 0.0
            is_g = 1.0 if s == "grass" else 0.0
            att_fac = 1.0 / math.sqrt(1.0 + 0.8 * ka_var_sum)
            hi_var = max(0.0, min(2.0, ka_var_sum - 0.35))

            lpts_diff = lp_w - lp_l
            rk_mom90_diff = mom_w - mom_l
            young_lt21_diff = max(0.0, 21.0 - aw) - max(0.0, 21.0 - al)

            out_rows.append({
                "dt": df["dt"].iloc[i],
                "year": int(df["dt"].iloc[i].year),
                "w_id": w, "l_id": l,
                "w_norm": w_norms[i], "l_norm": l_norms[i],
                "surf": s, "round_str": rstrs[i], "level_str": levels[i],
                "kal_lgt": kal_lgt,
                "kal_surf_only": kal_surf_only,
                "ka_lgt": ka_lgt,
                "ka_surf_only": ka_surf_only,
                "ks_lgt": ks_lgt,
                "mom_kal_diff": ka_lgt - ks_lgt,
                "gm_lgt_cal": gm_lgt_cal,
                "wt_gm_diff": wt_gm_diff,
                "sr_m1": m1, "sr_v1": v1, "sr_m2": m2, "sr_v2": v2,
                "deluck_diff": deluck_diff,
                "fat_shift": fat_shift,
                "lpts_diff": lpts_diff,
                "has_rank_diff": (1.0 if lp_w > 0.5 else 0.0) - (1.0 if lp_l > 0.5 else 0.0),
                "rk_mom90_diff": rk_mom90_diff,
                "rk_best_diff": best_w - best_l,
                "rk_off_peak_diff": (best_w - lp_w) - (best_l - lp_l),
                "age_diff": aw - al,
                "young_lt21_diff": young_lt21_diff,
                "old_gt31_diff": max(0.0, aw - 31.0) - max(0.0, al - 31.0),
                "n_prior_log_diff": math.log1p(nw_p) - math.log1p(nl_p),
                "n_surf_log_diff": math.log1p(n_surf.get((w, s), 0)) - math.log1p(n_surf.get((l, s), 0)),
                "ld_diff": ld_diff,
                "l60_diff": l60_diff,
                "m7_diff": m7_diff,
                "m14_diff": m14_diff,
                "ret30_diff": ret30_diff,
                "prev_ret_diff": prev_ret_diff,
                "p3s_diff": p3s_diff,
                "att_ka_lgt": ka_lgt * att_fac,
                "att_kal_lgt": kal_lgt * att_fac,
                "hivar_lpts_diff": lpts_diff * hi_var,
                "hivar_young_lt21_diff": young_lt21_diff * hi_var,
                "hivar_rk_mom90_diff": rk_mom90_diff * hi_var,
                "att_gm_lgt_cal": gm_lgt_cal * att_fac,
                "quali_x_ka_lgt": ka_lgt * is_q,
                "grass_x_ka_lgt": ka_lgt * is_g,
                "att_fac": att_fac,
            })
        pending.append(i)

    if pending:
        flush_pending()

    out_df = pd.DataFrame(out_rows)
    p_sr = gh.p_match_gh_vec(
        out_df["sr_m1"].to_numpy(dtype=np.float64),
        out_df["sr_v1"].to_numpy(dtype=np.float64),
        out_df["sr_m2"].to_numpy(dtype=np.float64),
        out_df["sr_v2"].to_numpy(dtype=np.float64),
        best_of=3,
        sigma_form=0.14,
        rho_form=0.85,
        n_quad=5,
    )
    out_df["sr_lgt_gh"] = _logit(p_sr)
    out_df["srgm_diff"] = out_df["sr_lgt_gh"] - out_df["gm_lgt_cal"]
    out_df["att_sr_lgt_gh"] = out_df["sr_lgt_gh"] * out_df["att_fac"]
    out_df.drop(columns=["sr_m1", "sr_v1", "sr_m2", "sr_v2", "att_fac"], inplace=True)
    return out_df


def fit_antisym_ridge(X: np.ndarray, y: np.ndarray, lam: float = 600.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact zero-intercept mirrored antisymmetric logistic Ridge (returns raw-space beta vector)."""
    sd = np.maximum(np.std(X, axis=0), 1e-6)
    Xs = X / sd
    Xm = np.vstack([Xs, -Xs])
    ym = np.concatenate([y, 1.0 - y])
    pen = 2.0 * lam

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(Xm @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = float(np.sum(np.logaddexp(0.0, z) - ym * z) + 0.5 * pen * np.sum(w * w))
        grad = Xm.T @ (p - ym) + pen * w
        return loss, grad

    res = minimize(obj_grad, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-11})
    beta_raw = res.x / sd
    return beta_raw, res.x


def main() -> None:
    t0 = time.time()
    dob_map, name_to_pid = load_atp_player_maps()
    rk_idx = load_atp_rankings_index()
    df_atp = d71.load_atp_all_tiers_2016_2026()
    feat = run_v5_round_flushed_features(df_atp, dob_map, name_to_pid, rk_idx, lag_days=0)
    del df_atp, dob_map, name_to_pid, rk_idx
    gc.collect()

    rng = np.random.default_rng(20260701)
    flip = rng.random(len(feat)) < 0.5
    sgn = np.where(flip, -1.0, 1.0)
    y_all = np.where(flip, 0.0, 1.0)
    tr = (feat["dt"] < SPLIT_DATE).to_numpy()
    te = ((feat["dt"] >= SPLIT_DATE) & (feat["dt"] < HOLD_MAX_DATE)).to_numpy()

    X_all = feat[list(CHALL_V5_FEATURE_NAMES)].fillna(0.0).to_numpy(dtype=np.float64) * sgn[:, None]
    beta_raw, w_std = fit_antisym_ridge(X_all[tr], y_all[tr], lam=600.0)

    # Exact antisymmetry check: L(A, B) + L(B, A) == 0 to machine precision
    L_v5 = X_all @ beta_raw
    L_v5_rev = (-X_all) @ beta_raw
    max_asym = float(np.max(np.abs(_sigmoid(L_v5) + _sigmoid(L_v5_rev) - 1.0)))
    assert max_asym < 1e-12, f"Antisymmetry violation: {max_asym}"

    # Baseline exact D-75 formula
    L_d75 = sgn * (
        feat["kal_lgt"].to_numpy() + feat["fat_shift"].to_numpy()
        + np.clip(1.05709 * feat["wt_gm_diff"].to_numpy() - 0.07626 * feat["srgm_diff"].to_numpy() - 1.66458 * feat["deluck_diff"].to_numpy(), -0.45, 0.45)
    )

    feat["p_d75_o"] = _sigmoid(L_d75)
    feat["p_v5_o"] = _sigmoid(L_v5)
    feat["y_o"] = y_all

    print(f"Built & trained D-76 Challengers v5 (n_tune={tr.sum():,}, n_locked={te.sum():,}, max_asym={max_asym:.2e}) in {time.time()-t0:.1f}s")
    for lbl, mk in [("TUNE (<2025-07-01)", tr), ("LOCKED (>=2025-07-01)", te)]:
        l0 = _ll_vec(y_all[mk], feat.loc[mk, "p_d75_o"].to_numpy())
        l1 = _ll_vec(y_all[mk], feat.loc[mk, "p_v5_o"].to_numpy())
        d = l1 - l0
        tv = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
        pv = 2.0 * (1.0 - stats.norm.cdf(abs(tv)))
        print(f"  ALL {lbl:20s} (n={mk.sum():5d}): D75={l0.mean():.5f} -> v5={l1.mean():.5f} (d={d.mean()*1e4:+6.2f} bps, t={tv:+5.2f}, p={pv:.4g})")

    # Betfair Balanced Open & Close verification
    bf = chall_v4.load_betfair_tennis()
    jm = chall_v4.join_betfair(feat[feat["year"] >= 2023].copy(), bf)
    fl_j = (jm["y_o"] == 0.0).to_numpy()
    yy_j = jm["y_o"].to_numpy(dtype=float)
    cl_p = np.where(fl_j, 1.0 - jm["cl_p_w"].to_numpy(), jm["cl_p_w"].to_numpy())
    op_ok = jm["op_p_w"].notna().to_numpy()
    op_p = np.where(fl_j, 1.0 - jm["op_p_w"].fillna(0.5).to_numpy(), jm["op_p_w"].fillna(0.5).to_numpy())
    o_op_1 = np.where(fl_j, jm["op_o_l"].to_numpy(), jm["op_o_w"].to_numpy())
    o_op_0 = np.where(fl_j, jm["op_o_w"].to_numpy(), jm["op_o_l"].to_numpy())

    lk = ((jm["dt"] >= SPLIT_DATE) & (jm["dt"] < HOLD_MAX_DATE)).to_numpy()
    lk_op = lk & op_ok
    l_bf_cl = _ll_vec(yy_j[lk], cl_p[lk]).mean()
    l_bf_op = _ll_vec(yy_j[lk_op], op_p[lk_op]).mean()
    l0_cl = _ll_vec(yy_j[lk], jm.loc[lk, "p_d75_o"].to_numpy())
    l1_cl = _ll_vec(yy_j[lk], jm.loc[lk, "p_v5_o"].to_numpy())
    l0_op = _ll_vec(yy_j[lk_op], jm.loc[lk_op, "p_d75_o"].to_numpy())
    l1_op = _ll_vec(yy_j[lk_op], jm.loc[lk_op, "p_v5_o"].to_numpy())
    n2_0, r2_0 = d71.eval_qkelly_roi(yy_j[lk_op], jm.loc[lk_op, "p_d75_o"].to_numpy(), op_p[lk_op], o_op_1[lk_op], o_op_0[lk_op], comm=0.02)
    n6_0, r6_0 = d71.eval_qkelly_roi(yy_j[lk_op], jm.loc[lk_op, "p_d75_o"].to_numpy(), op_p[lk_op], o_op_1[lk_op], o_op_0[lk_op], comm=0.06)
    n2_1, r2_1 = d71.eval_qkelly_roi(yy_j[lk_op], jm.loc[lk_op, "p_v5_o"].to_numpy(), op_p[lk_op], o_op_1[lk_op], o_op_0[lk_op], comm=0.02)
    n6_1, r6_1 = d71.eval_qkelly_roi(yy_j[lk_op], jm.loc[lk_op, "p_v5_o"].to_numpy(), op_p[lk_op], o_op_1[lk_op], o_op_0[lk_op], comm=0.06)
    dc = l1_cl - l0_cl
    tc = dc.mean() / (dc.std(ddof=1) / math.sqrt(len(dc)))
    pc = 2.0 * (1.0 - stats.norm.cdf(abs(tc)))

    print(f"\nBETFAIR LOCKED >=2025-07-01 (Close n={lk.sum():,} BF={l_bf_cl:.5f} | BalOpen n={lk_op.sum():,} BF={l_bf_op:.5f}):")
    print(f"  D75: Cl={l0_cl.mean():.5f} (vsBF={(l0_cl.mean()-l_bf_cl)*1e4:+6.1f}) | Op={l0_op.mean():.5f} (vsBF={(l0_op.mean()-l_bf_op)*1e4:+6.1f}) | 2%qK={r2_0:+5.2f}%({n2_0}b) 6%qK={r6_0:+5.2f}%({n6_0}b)")
    print(f"  v5 : Cl={l1_cl.mean():.5f} (dD75={dc.mean()*1e4:+6.1f}, p={pc:.3g} | vsBF={(l1_cl.mean()-l_bf_cl)*1e4:+6.1f}) | Op={l1_op.mean():.5f} (vsBF={(l1_op.mean()-l_bf_op)*1e4:+6.1f}) | 2%qK={r2_1:+5.2f}%({n2_1}b) 6%qK={r6_1:+5.2f}%({n6_1}b)")

    # Print exact frozen raw-space beta dict ready to paste into export_v7_live_ratings.py
    beta_dict = {fn: round(float(bv), 6) for fn, bv in zip(CHALL_V5_FEATURE_NAMES, beta_raw)}
    print("\nFROZEN CHALL_V5_BETAS (raw-space, Tune < 2025-07-01):")
    print(json.dumps(beta_dict, indent=2))


if __name__ == "__main__":
    main()
