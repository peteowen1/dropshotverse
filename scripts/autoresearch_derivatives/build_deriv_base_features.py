#!/usr/bin/env python3
"""Strictly Causal Derivative Base-Layer Feature Builder (2015-2026 -> 2019-2026).

Produces symmetric (match-level mean/sum/asymmetry) and per-player outcome-blind
(`u_lo < u_hi`) B1-B4 causal features for Tennis Set Betting and Total Games
autoresearch (`dropshotdata/tune_scratch/base_layer_deriv_features_2019_2026.parquet`).

Reuses the exact strictly causal loaders, flush boundaries, and serve/return
physics from `scripts/autoresearch/build_base_layer_features.py`:
  1. Cross-tournament state flushes ONLY when `date` strictly advances (`d > prev_d`).
  2. Intra-tournament state flushes ONLY when `round_ord` strictly advances within
     `(date, tourney)`.
  3. Tournament CPI uses strictly prior calendar years (`prev_year < cur_year`).
  4. Output is keyed by unordered `pair_key = f"{date_str}|{tour}|{u_lo}|{u_hi}"`
     with ZERO winner/loser/odds columns.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
AR_MATCH_DIR = REPO_ROOT / "scripts" / "autoresearch"
if str(AR_MATCH_DIR) not in sys.path:
    sys.path.insert(0, str(AR_MATCH_DIR))

import build_base_layer_features as bbl  # noqa: E402

SCRATCH_DIR = REPO_ROOT / "dropshotdata" / "tune_scratch"
OUT_PATH = SCRATCH_DIR / "base_layer_deriv_features_2019_2026.parquet"


def build_tour_deriv_features(tour: str, wf_keys: set[str]) -> pd.DataFrame:
    """Single-pass strictly causal B1-B4 symmetric/per-player feature generator."""
    t0 = time.time()
    df = bbl.load_all_tiers_tour(tour, min_year=2015, max_year=2026)
    cpi_arr, sf_spw_arr = bbl.compute_prior_year_cpi(df)
    n = len(df)
    print(f"[{tour.upper()}] Loaded {n:,} matches across all tiers ({(df['src_prio']==0).sum():,} main).", flush=True)

    ht_med = 186.0 if tour == "atp" else 173.0
    base_s1_in_def = 0.62 if tour == "atp" else 0.615
    base_s1_won_def = 0.725 if tour == "atp" else 0.655
    base_s2_won_def = 0.515 if tour == "atp" else 0.465
    base_ace_def = 0.080 if tour == "atp" else 0.042
    base_df_def = 0.040 if tour == "atp" else 0.052
    base_spw_def = 0.640 if tour == "atp" else 0.575

    days = df["days"].to_numpy(dtype=np.int32)
    years = df["year"].to_numpy(dtype=np.int32)
    date_strs = df["date_str"].to_numpy()
    tkeys = df["tkey_norm"].to_numpy()
    tnames = df["tourney_name"].to_numpy()
    surfs = df["surface_clean"].to_numpy()
    rords = df["round_ord"].to_numpy(dtype=np.int32)
    bos = df["best_of_i"].to_numpy(dtype=np.int32)
    sprios = df["src_prio"].to_numpy(dtype=np.int32)
    mins = df["minutes_f"].to_numpy(dtype=np.float64)
    wu = df["winner_uid"].to_numpy()
    lu = df["loser_uid"].to_numpy()
    went = df["w_entry"].to_numpy()
    lent = df["l_entry"].to_numpy()
    wage = df["w_age"].to_numpy(dtype=np.float64)
    lage = df["l_age"].to_numpy(dtype=np.float64)
    wht = df["w_ht"].to_numpy(dtype=np.float64)
    lht = df["l_ht"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy()

    w_svpt = pd.to_numeric(df["w_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    l_svpt = pd.to_numeric(df["l_svpt"], errors="coerce").to_numpy(dtype=np.float64)
    w_ace = pd.to_numeric(df["w_ace"], errors="coerce").to_numpy(dtype=np.float64)
    l_ace = pd.to_numeric(df["l_ace"], errors="coerce").to_numpy(dtype=np.float64)
    w_df = pd.to_numeric(df["w_df"], errors="coerce").to_numpy(dtype=np.float64)
    l_df = pd.to_numeric(df["l_df"], errors="coerce").to_numpy(dtype=np.float64)
    w_1in = pd.to_numeric(df["w_1stIn"], errors="coerce").to_numpy(dtype=np.float64)
    l_1in = pd.to_numeric(df["l_1stIn"], errors="coerce").to_numpy(dtype=np.float64)
    w_1w = pd.to_numeric(df["w_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_1w = pd.to_numeric(df["l_1stWon"], errors="coerce").to_numpy(dtype=np.float64)
    w_2w = pd.to_numeric(df["w_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)
    l_2w = pd.to_numeric(df["l_2ndWon"], errors="coerce").to_numpy(dtype=np.float64)

    elev_arr = np.zeros(n, dtype=np.float64)
    indoor_arr = np.zeros(n, dtype=np.float64)
    carry_arr = np.zeros(n, dtype=np.float64)
    env_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
    for i in range(n):
        key_e = (str(tnames[i]), str(surfs[i]))
        ev = env_cache.get(key_e)
        if ev is None:
            ev = bbl.lookup_venue_env(tour, key_e[0], key_e[1])
            env_cache[key_e] = ev
        elev_arr[i], indoor_arr[i], carry_arr[i] = ev

    sf_stats: dict[str, list[float]] = {}

    def _get_sf_base(sf: str) -> tuple[float, float, float, float, float, float]:
        st = sf_stats.get(sf)
        if st is None or st[0] < 30.0:
            return base_s1_in_def, base_s1_won_def, base_s2_won_def, base_ace_def, base_df_def, base_spw_def
        cnt = st[0]
        return st[1] / cnt, st[2] / cnt, st[3] / cnt, st[4] / cnt, st[5] / cnt, st[6] / cnt

    prior_hist: dict[str, list[tuple[int, int, int, float, bool, bool, bool, bool, int, bool, str]]] = {}
    last_comp_d: dict[str, int] = {}
    last_self_ret_d: dict[str, int] = {}
    last_was_self_ret: dict[str, bool] = {}
    last_was_self_wo: dict[str, bool] = {}

    ewm_s1in: dict[str, float] = {}
    ewm_s1w: dict[str, float] = {}
    ewm_s2w: dict[str, float] = {}
    ewm_ace: dict[str, float] = {}
    ewm_df: dict[str, float] = {}
    ewm_rpw: dict[str, float] = {}
    ewm_r1w: dict[str, float] = {}
    ewm_r2w: dict[str, float] = {}
    ewm_cnt: dict[str, int] = {}

    kal_S: dict[str, list[float]] = {}
    kal_R: dict[str, list[float]] = {}
    kal_S_sf: dict[tuple[str, str], float] = {}
    kal_R_sf: dict[tuple[str, str], float] = {}
    kal_S1: dict[str, float] = {}
    kal_R1: dict[str, float] = {}
    kal_S2: dict[str, float] = {}
    kal_R2: dict[str, float] = {}
    kal_G: dict[str, list[float]] = {}
    kal_W: dict[str, list[float]] = {}
    kal_W_sf: dict[tuple[str, str], float] = {}

    env_ind_perf: dict[str, list[float]] = {}
    env_out_perf: dict[str, list[float]] = {}
    env_alt_perf: dict[str, list[float]] = {}
    env_sea_perf: dict[str, list[float]] = {}

    st_state: dict[tuple[str, str], list[float]] = {}
    pending_round: list[tuple[str, str, int, int, float, bool, bool, int]] = []
    pending_date_matches: list[dict[str, Any]] = []

    def _flush_round() -> None:
        nonlocal pending_round
        for uid, tk, ns, gm, mv, idec, is_q, ro in pending_round:
            st = st_state.get((uid, tk))
            if st is None:
                st_state[(uid, tk)] = [1.0, float(ns), float(gm), mv, 1.0 if is_q else 0.0, 1.0 if idec else 0.0, mv, float(ro)]
            else:
                st[0] += 1.0
                st[1] += float(ns)
                st[2] += float(gm)
                st[3] += mv
                if is_q:
                    st[4] += 1.0
                st[5] = 1.0 if idec else 0.0
                st[6] = mv
                st[7] = float(ro)
        pending_round = []

    def _get_kal(
        store: dict[str, list[float]], uid: str, cur_d: int, init_var: float, q_per_yr: float, init_mu: float = 0.0
    ) -> tuple[float, float]:
        rec = store.get(uid)
        if rec is None:
            return init_mu, init_var
        dt_yr = max(0.0, (cur_d - rec[2]) / 365.25)
        return rec[0], min(init_var * 2.0, rec[1] + q_per_yr * dt_yr)

    def _flush_date() -> None:
        nonlocal pending_date_matches
        for rec in pending_date_matches:
            d_p = rec["d"]
            sf = rec["sf"]
            w = rec["w"]
            l = rec["l"]
            ns = rec["ns"]
            gm = rec["gm"]
            mv = rec["mv"]
            idec = rec["idec"]
            iret = rec["iret"]
            iwo = rec["iwo"]
            ro = rec["ro"]
            tk = rec["tk"]
            prio = rec["prio"]
            is_ind = rec["is_ind"]
            is_alt = rec["is_alt"]

            for uid, is_w in ((w, True), (l, False)):
                self_ret = (not is_w) and iret
                self_wo = (not is_w) and iwo
                opp_ret = is_w and (iret or iwo)
                lst = prior_hist.get(uid)
                item = (d_p, ns, gm, mv, idec, self_ret, self_wo, opp_ret, ro, is_w, tk)
                if lst is None:
                    prior_hist[uid] = [item]
                else:
                    lst.append(item)
                    if len(lst) > 45 and lst[0][0] < d_p - 210:
                        prior_hist[uid] = [x for x in lst if x[0] >= d_p - 210]
                if not iwo:
                    last_comp_d[uid] = d_p
                last_was_self_ret[uid] = self_ret
                last_was_self_wo[uid] = self_wo
                if self_ret or self_wo:
                    last_self_ret_d[uid] = d_p

            if not iwo and gm >= 4:
                tier_init_g = 0.0 if prio == 0 else (-0.045 if prio == 1 else -0.095)
                gw_share = rec["wg"] / max(float(gm), 1.0)
                mu_w, var_w = _get_kal(kal_G, w, d_p, init_var=0.015, q_per_yr=0.004, init_mu=tier_init_g)
                mu_l, var_l = _get_kal(kal_G, l, d_p, init_var=0.015, q_per_yr=0.004, init_mu=tier_init_g)
                pred_g = max(0.15, min(0.85, 0.50 + mu_w - mu_l))
                err_g = gw_share - pred_g
                tier_obs_var = 0.022 if prio == 0 else (0.030 if prio == 1 else 0.045)
                if iret:
                    tier_obs_var *= 2.5
                tot_v = var_w + var_l + tier_obs_var
                kw = var_w / tot_v
                kl = var_l / tot_v
                kal_G[w] = [mu_w + kw * err_g, max(0.0008, var_w * (1.0 - kw)), float(d_p)]
                kal_G[l] = [mu_l - kl * err_g, max(0.0008, var_l * (1.0 - kl)), float(d_p)]

                if not iret:
                    tier_init_w = 0.0 if prio == 0 else (-1.20 if prio == 1 else -2.30)
                    mw_0, vw_0 = _get_kal(kal_W, w, d_p, init_var=0.80, q_per_yr=0.22, init_mu=tier_init_w)
                    ml_0, vl_0 = _get_kal(kal_W, l, d_p, init_var=0.80, q_per_yr=0.22, init_mu=tier_init_w)
                    wsf_0 = kal_W_sf.get((w, sf), 0.0)
                    lsf_0 = kal_W_sf.get((l, sf), 0.0)
                    eta_w = max(-10.0, min(10.0, (mw_0 + 0.35 * wsf_0) - (ml_0 + 0.35 * lsf_0)))
                    p_hat = 1.0 / (1.0 + math.exp(-eta_w))
                    info = max(0.05, p_hat * (1.0 - p_hat))
                    w_scale = 1.0 if prio == 0 else (0.80 if prio == 1 else 0.55)
                    eff_info = info * w_scale
                    denom_w = 1.0 + eff_info * (vw_0 + vl_0)
                    grad_w = (1.0 - p_hat) * w_scale
                    kal_W[w] = [mw_0 + (vw_0 / denom_w) * grad_w, max(0.04, vw_0 * (1.0 - (eff_info * vw_0) / denom_w)), float(d_p)]
                    kal_W[l] = [ml_0 - (vl_0 / denom_w) * grad_w, max(0.04, vl_0 * (1.0 - (eff_info * vl_0) / denom_w)), float(d_p)]
                    kal_W_sf[(w, sf)] = max(-2.5, min(2.5, 0.96 * wsf_0 + 0.14 * grad_w))
                    kal_W_sf[(l, sf)] = max(-2.5, min(2.5, 0.96 * lsf_0 - 0.14 * grad_w))

                if prio <= 1 and not iret:
                    for uid, ex_val in ((w, err_g), (l, -err_g)):
                        store_e = env_ind_perf if is_ind >= 0.5 else env_out_perf
                        ev_p = store_e.get(uid)
                        if ev_p is None:
                            store_e[uid] = [ex_val, 1.0]
                        else:
                            ev_p[0] = 0.96 * ev_p[0] + ex_val
                            ev_p[1] = 0.96 * ev_p[1] + 1.0
                        store_a = env_alt_perf if is_alt >= 0.5 else env_sea_perf
                        av_p = store_a.get(uid)
                        if av_p is None:
                            store_a[uid] = [ex_val, 1.0]
                        else:
                            av_p[0] = 0.96 * av_p[0] + ex_val
                            av_p[1] = 0.96 * av_p[1] + 1.0

            sv_pairs = rec["sv_pairs"]
            if sv_pairs is not None:
                b_s1in, b_s1w, b_s2w, b_ace, b_df, b_spw = _get_sf_base(sf)
                s_w_mu, s_w_var = _get_kal(kal_S, w, d_p, init_var=0.0036, q_per_yr=0.0012)
                r_w_mu, r_w_var = _get_kal(kal_R, w, d_p, init_var=0.0036, q_per_yr=0.0012)
                s_l_mu, s_l_var = _get_kal(kal_S, l, d_p, init_var=0.0036, q_per_yr=0.0012)
                r_l_mu, r_l_var = _get_kal(kal_R, l, d_p, init_var=0.0036, q_per_yr=0.0012)

                new_s = {w: [s_w_mu, s_w_var, float(d_p)], l: [s_l_mu, s_l_var, float(d_p)]}
                new_r = {w: [r_w_mu, r_w_var, float(d_p)], l: [r_l_mu, r_l_var, float(d_p)]}

                for srv_u, ret_u, sv, ac, dfv, i1, w1, w2 in sv_pairs:
                    spw = (w1 + w2) / sv
                    s1in = i1 / sv if (np.isfinite(i1) and 0.0 <= i1 <= sv) else np.nan
                    s1w = w1 / i1 if (np.isfinite(i1) and i1 >= 5.0) else np.nan
                    sv2 = sv - i1 if np.isfinite(i1) else np.nan
                    s2w = w2 / sv2 if (np.isfinite(sv2) and sv2 >= 5.0) else np.nan
                    ar = ac / sv if np.isfinite(ac) else np.nan
                    dr = dfv / sv if np.isfinite(dfv) else np.nan

                    if prio == 0 and np.isfinite(s1in) and np.isfinite(s1w) and np.isfinite(s2w) and np.isfinite(ar) and np.isfinite(dr):
                        st_sf = sf_stats.get(sf)
                        if st_sf is None:
                            sf_stats[sf] = [1.0, s1in, s1w, s2w, ar, dr, spw]
                        else:
                            st_sf[0] += 1.0
                            st_sf[1] += s1in
                            st_sf[2] += s1w
                            st_sf[3] += s2w
                            st_sf[4] += ar
                            st_sf[5] += dr
                            st_sf[6] += spw

                    n_srv = ewm_cnt.get(srv_u, 0)
                    a_s = 1.0 / (n_srv + 2.0) if n_srv < 10 else 0.08
                    if prio > 0:
                        a_s *= 0.65
                    if np.isfinite(s1in):
                        ewm_s1in[srv_u] = (1.0 - a_s) * ewm_s1in.get(srv_u, 0.0) + a_s * (s1in - b_s1in)
                    if np.isfinite(s1w):
                        ewm_s1w[srv_u] = (1.0 - a_s) * ewm_s1w.get(srv_u, 0.0) + a_s * (s1w - b_s1w)
                    if np.isfinite(s2w):
                        ewm_s2w[srv_u] = (1.0 - a_s) * ewm_s2w.get(srv_u, 0.0) + a_s * (s2w - b_s2w)
                    if np.isfinite(ar):
                        ewm_ace[srv_u] = (1.0 - a_s) * ewm_ace.get(srv_u, 0.0) + a_s * (ar - b_ace)
                    if np.isfinite(dr):
                        ewm_df[srv_u] = (1.0 - a_s) * ewm_df.get(srv_u, 0.0) + a_s * (dr - b_df)
                    ewm_cnt[srv_u] = n_srv + 1

                    n_ret = ewm_cnt.get(ret_u, 0)
                    a_r = 1.0 / (n_ret + 2.0) if n_ret < 10 else 0.08
                    if prio > 0:
                        a_r *= 0.65
                    ewm_rpw[ret_u] = (1.0 - a_r) * ewm_rpw.get(ret_u, 0.0) + a_r * ((1.0 - spw) - (1.0 - b_spw))
                    if np.isfinite(s1w):
                        ewm_r1w[ret_u] = (1.0 - a_r) * ewm_r1w.get(ret_u, 0.0) + a_r * ((1.0 - s1w) - (1.0 - b_s1w))
                    if np.isfinite(s2w):
                        ewm_r2w[ret_u] = (1.0 - a_r) * ewm_r2w.get(ret_u, 0.0) + a_r * ((1.0 - s2w) - (1.0 - b_s2w))

                    s_mu_0, s_var_0 = new_s[srv_u][0], new_s[srv_u][1]
                    r_mu_0, r_var_0 = new_r[ret_u][0], new_r[ret_u][1]
                    s_sf_0 = kal_S_sf.get((srv_u, sf), 0.0)
                    r_sf_0 = kal_R_sf.get((ret_u, sf), 0.0)
                    pred_spw = max(0.25, min(0.90, b_spw + s_mu_0 + 0.5 * s_sf_0 - r_mu_0 - 0.5 * r_sf_0))
                    err_spw = spw - pred_spw
                    obs_v = (pred_spw * (1.0 - pred_spw)) / max(sv, 15.0) + 0.0045
                    if prio > 0:
                        obs_v *= 1.8
                    denom_v = s_var_0 + r_var_0 + obs_v
                    k_s = s_var_0 / denom_v
                    k_r = r_var_0 / denom_v
                    new_s[srv_u][0] = max(-0.22, min(0.22, s_mu_0 + k_s * err_spw))
                    new_s[srv_u][1] = max(0.00025, s_var_0 * (1.0 - k_s))
                    new_r[ret_u][0] = max(-0.22, min(0.22, r_mu_0 - k_r * err_spw))
                    new_r[ret_u][1] = max(0.00025, r_var_0 * (1.0 - k_r))

                    kal_S_sf[(srv_u, sf)] = max(-0.12, min(0.12, 0.94 * s_sf_0 + 0.06 * err_spw))
                    kal_R_sf[(ret_u, sf)] = max(-0.12, min(0.12, 0.94 * r_sf_0 - 0.06 * err_spw))

                    if np.isfinite(s1w):
                        s1_0 = kal_S1.get(srv_u, 0.0)
                        r1_0 = kal_R1.get(ret_u, 0.0)
                        e1 = s1w - max(0.25, min(0.92, b_s1w + s1_0 - r1_0))
                        g1 = 0.09 if prio == 0 else 0.05
                        kal_S1[srv_u] = max(-0.22, min(0.22, 0.99 * s1_0 + g1 * e1))
                        kal_R1[ret_u] = max(-0.22, min(0.22, 0.99 * r1_0 - g1 * e1))
                    if np.isfinite(s2w):
                        s2_0 = kal_S2.get(srv_u, 0.0)
                        r2_0 = kal_R2.get(ret_u, 0.0)
                        e2 = s2w - max(0.20, min(0.85, b_s2w + s2_0 - r2_0))
                        g2 = 0.08 if prio == 0 else 0.045
                        kal_S2[srv_u] = max(-0.22, min(0.22, 0.99 * s2_0 + g2 * e2))
                        kal_R2[ret_u] = max(-0.22, min(0.22, 0.99 * r2_0 - g2 * e2))

                kal_S[w], kal_S[l] = new_s[w], new_s[l]
                kal_R[w], kal_R[l] = new_r[w], new_r[l]

        pending_date_matches = []

    def _read_player(uid: str, d: int, tk: str, sf: str, ro: int, entry_s: str, age_v: float, ht_v: float) -> dict[str, float]:
        st = st_state.get((uid, tk))
        if st is not None:
            assert st[7] < ro, f"Causality violation: st_rord={st[7]} >= cur_rord={ro}"
            st_m, st_s, st_g, st_min, st_q, st_prev_dec, st_prev_min = st[0], st[1], st[2], st[3], st[4], st[5], st[6]
        else:
            st_m = st_s = st_g = st_min = st_q = st_prev_dec = st_prev_min = 0.0

        hist = prior_hist.get(uid)
        m3d_min = st_min
        m7d_min = st_min
        m14d_min = st_min
        s3d = st_s
        s7d = st_s
        g7d = st_g
        prev_wk_deep = 0.0
        recent_dec = st_prev_dec
        recent_heavy_min = max(0.0, st_prev_min - 120.0) / 60.0 if st_m > 0 else 0.0

        if hist:
            prev_wk_m_cnt = 0
            prev_wk_sf_f = False
            for (dp, nsp, gmp, mvp, idecp, sretp, swop, oppretp, rop, iswp, tkp) in reversed(hist):
                gap = d - dp
                if gap <= 0:
                    continue
                if gap > 180:
                    break
                if gap <= 14:
                    m14d_min += mvp
                if gap <= 7:
                    m7d_min += mvp
                    s7d += float(nsp)
                    g7d += float(gmp)
                if gap <= 3:
                    m3d_min += mvp * math.exp(-gap / 3.0)
                    s3d += float(nsp)
                    if st_m == 0 and idecp:
                        recent_dec = 1.0
                    if st_m == 0 and mvp > 120.0:
                        recent_heavy_min = max(recent_heavy_min, (mvp - 120.0) / 60.0)
                if 4 <= gap <= 10 and tkp != tk:
                    prev_wk_m_cnt += 1
                    if rop >= 60:
                        prev_wk_sf_f = True
            if prev_wk_sf_f or prev_wk_m_cnt >= 4:
                prev_wk_deep = 1.0

        lc = last_comp_d.get(uid)
        days_off = float(min(365, max(1, d - lc))) if lc is not None else 14.0
        log_days_off = math.log1p(days_off)
        lay60 = 1.0 if days_off > 60.0 else 0.0
        lay120 = 1.0 if days_off > 120.0 else 0.0
        lay_ex = math.log1p(max(0.0, days_off - 35.0))

        first_back_ret = 1.0 if (st_m == 0.0 and (last_was_self_ret.get(uid, False) or last_was_self_wo.get(uid, False))) else 0.0
        lr_d = last_self_ret_d.get(uid)
        if lr_d is not None and (d - lr_d) <= 365:
            gap_r = max(1.0, float(d - lr_d))
            ret_d10 = math.exp(-gap_r / 10.0)
            ret_d21 = math.exp(-gap_r / 21.0)
            ret_d60 = math.exp(-gap_r / 60.0)
        else:
            ret_d10 = ret_d21 = ret_d60 = 0.0

        q_rounds = st_q if st_q > 0 else (2.0 if entry_s == "Q" else 0.0)
        age_clean = float(age_v) if np.isfinite(age_v) else 25.5
        ht_clean = float(ht_v) if (np.isfinite(ht_v) and 145.0 <= ht_v <= 220.0) else ht_med

        b_s1in, b_s1w, b_s2w, _, _, b_spw = _get_sf_base(sf)
        s_mu, s_var = _get_kal(kal_S, uid, d, init_var=0.0036, q_per_yr=0.0012)
        r_mu, r_var = _get_kal(kal_R, uid, d, init_var=0.0036, q_per_yr=0.0012)
        s_tot = s_mu + 0.5 * kal_S_sf.get((uid, sf), 0.0)
        r_tot = r_mu + 0.5 * kal_R_sf.get((uid, sf), 0.0)
        g_mu, _ = _get_kal(kal_G, uid, d, init_var=0.015, q_per_yr=0.004)
        _, w_var = _get_kal(kal_W, uid, d, init_var=0.80, q_per_yr=0.22)

        s1in_v = ewm_s1in.get(uid, 0.0)
        s1w_v = ewm_s1w.get(uid, 0.0)
        s2w_v = ewm_s2w.get(uid, 0.0)
        s1in_abs = max(0.40, min(0.82, b_s1in + s1in_v))
        s2w_abs = max(0.30, min(0.70, b_s2w + s2w_v))
        sec_vuln = (1.0 - s1in_abs) * (1.0 - s2w_abs)

        ind_p = env_ind_perf.get(uid)
        out_p = env_out_perf.get(uid)
        ind_mean = (ind_p[0] / (ind_p[1] + 10.0)) if ind_p else 0.0
        out_mean = (out_p[0] / (out_p[1] + 10.0)) if out_p else 0.0
        alt_p = env_alt_perf.get(uid)
        sea_p = env_sea_perf.get(uid)
        alt_mean = (alt_p[0] / (alt_p[1] + 8.0)) if alt_p else 0.0
        sea_mean = (sea_p[0] / (sea_p[1] + 8.0)) if sea_p else 0.0

        return {
            "first_back_ret": first_back_ret,
            "ret_d10": ret_d10,
            "ret_d21": ret_d21,
            "ret_d60": ret_d60,
            "log_days_off": log_days_off,
            "lay60": lay60,
            "lay120": lay120,
            "lay_ex": lay_ex,
            "age": age_clean,
            "entry_pr": 1.0 if entry_s in ("PR", "SR") else 0.0,
            "entry_wc": 1.0 if entry_s == "WC" else 0.0,
            "entry_ll": 1.0 if entry_s == "LL" else 0.0,
            "min_3d": m3d_min,
            "min_7d": m7d_min,
            "min_14d": m14d_min,
            "sets_3d": s3d,
            "sets_7d": s7d,
            "games_7d": g7d,
            "prior_5set_tb": recent_dec,
            "prior_heavy_min": recent_heavy_min,
            "q_rounds": q_rounds,
            "st_sets": st_s,
            "st_min": st_min,
            "prev_wk_deep": prev_wk_deep,
            "s1_in": s1in_v,
            "s1_won": s1w_v,
            "s2_won": s2w_v,
            "ace_rate": ewm_ace.get(uid, 0.0),
            "df_rate": ewm_df.get(uid, 0.0),
            "rpw": ewm_rpw.get(uid, 0.0),
            "r1_won": ewm_r1w.get(uid, 0.0),
            "r2_won": ewm_r2w.get(uid, 0.0),
            "kal_S": s_tot,
            "kal_R": r_tot,
            "kal_S1": kal_S1.get(uid, 0.0),
            "kal_R1": kal_R1.get(uid, 0.0),
            "kal_S2": kal_S2.get(uid, 0.0),
            "kal_R2": kal_R2.get(uid, 0.0),
            "hold_prob": bbl.p_hold_exact(b_spw + s_tot),
            "break_prob": 1.0 - bbl.p_hold_exact(b_spw - r_tot),
            "serve_dom": s_tot + r_tot,
            "sec_vuln": sec_vuln,
            "s1_in_abs": s1in_abs,
            "kal_unc": math.sqrt(s_var + r_var),
            "kal_G": g_mu,
            "kal_W_unc": math.sqrt(w_var),
            "ht": ht_clean,
            "indoor_perf": ind_mean - out_mean,
            "alt_perf": alt_mean - sea_mean,
        }

    out_rows: list[dict[str, Any]] = []
    seen_pair_keys: set[str] = set()
    prev_d = -1
    prev_tk = ""
    prev_ro = -1

    for i in range(n):
        d = int(days[i])
        tk = tkeys[i]
        ro = int(rords[i])
        if i > 0 and (d != prev_d or tk != prev_tk or ro != prev_ro):
            _flush_round()
        if i > 0 and d != prev_d:
            assert d > prev_d, "Non-monotonic date ordering!"
            _flush_date()
            st_state.clear()
        prev_d, prev_tk, prev_ro = d, tk, ro

        w = str(wu[i])
        l = str(lu[i])
        sf = str(surfs[i])
        bo = int(bos[i])
        prio = int(sprios[i])

        if years[i] >= 2019 and prio == 0:
            u_lo, u_hi = (w, l) if w < l else (l, w)
            pkey = f"{date_strs[i]}|{tour}|{u_lo}|{u_hi}"
            if pkey in wf_keys and pkey not in seen_pair_keys:
                seen_pair_keys.add(pkey)
                sw = _read_player(w, d, tk, sf, ro, str(went[i]), wage[i], wht[i])
                sl = _read_player(l, d, tk, sf, ro, str(lent[i]), lage[i], lht[i])
                s_lo, s_hi = (sw, sl) if w < l else (sl, sw)

                _, b_s1w, b_s2w, _, _, b_spw = _get_sf_base(sf)
                p_spw_lo_vs_hi = (
                    s_lo["s1_in_abs"] * max(0.25, min(0.92, b_s1w + s_lo["kal_S1"] - s_hi["kal_R1"]))
                    + (1.0 - s_lo["s1_in_abs"]) * max(0.20, min(0.85, b_s2w + s_lo["kal_S2"] - s_hi["kal_R2"]))
                )
                p_spw_hi_vs_lo = (
                    s_hi["s1_in_abs"] * max(0.25, min(0.92, b_s1w + s_hi["kal_S1"] - s_lo["kal_R1"]))
                    + (1.0 - s_hi["s1_in_abs"]) * max(0.20, min(0.85, b_s2w + s_hi["kal_S2"] - s_lo["kal_R2"]))
                )
                p_lo_blend = 0.5 * p_spw_lo_vs_hi + 0.5 * max(0.25, min(0.90, b_spw + s_lo["kal_S"] - s_hi["kal_R"]))
                p_hi_blend = 0.5 * p_spw_hi_vs_lo + 0.5 * max(0.25, min(0.90, b_spw + s_hi["kal_S"] - s_lo["kal_R"]))
                h_lo = bbl.p_hold_exact(p_lo_blend)
                h_hi = bbl.p_hold_exact(p_hi_blend)

                elev_m = float(elev_arr[i])
                elev_km = elev_m / 1000.0
                high_alt = 1.0 if elev_m >= 500.0 else 0.0
                is_ind = float(indoor_arr[i])
                carry_ex = float(carry_arr[i])
                t_cpi = float(cpi_arr[i])
                t_sf_spw = float(sf_spw_arr[i])

                kal_s_mean = 0.5 * (s_lo["kal_S"] + s_hi["kal_S"])
                kal_r_mean = 0.5 * (s_lo["kal_R"] + s_hi["kal_R"])
                ace_mean = 0.5 * (s_lo["ace_rate"] + s_hi["ace_rate"])
                hold_mean = 0.5 * (s_lo["hold_prob"] + s_hi["hold_prob"])
                sdom_mean = 0.5 * (s_lo["serve_dom"] + s_hi["serve_dom"])
                ht_mean_c = (0.5 * (s_lo["ht"] + s_hi["ht"]) - ht_med) / 10.0

                out_rows.append({
                    "pair_key": pkey,
                    # Per-player B3 serve/return matchup SPW & Hold (outcome-blind u_lo vs u_hi)
                    "b3_spw_lo_vs_hi": p_lo_blend,
                    "b3_spw_hi_vs_lo": p_hi_blend,
                    "b3_hold_lo_vs_hi": h_lo,
                    "b3_hold_hi_vs_lo": h_hi,
                    "b3_spw_mean": 0.5 * (p_lo_blend + p_hi_blend),
                    "b3_spw_base_sf": b_spw,
                    "b3_hold_mean_matchup": 0.5 * (h_lo + h_hi),
                    "b3_hold_abs_diff_matchup": abs(h_lo - h_hi),
                    # Symmetric B3 serve/return averages & asymmetries
                    "b3_kal_s_mean": kal_s_mean,
                    "b3_kal_r_mean": kal_r_mean,
                    "b3_kal_s1_mean": 0.5 * (s_lo["kal_S1"] + s_hi["kal_S1"]),
                    "b3_kal_r1_mean": 0.5 * (s_lo["kal_R1"] + s_hi["kal_R1"]),
                    "b3_kal_s2_mean": 0.5 * (s_lo["kal_S2"] + s_hi["kal_S2"]),
                    "b3_kal_r2_mean": 0.5 * (s_lo["kal_R2"] + s_hi["kal_R2"]),
                    "b3_ewm_s1_in_mean": 0.5 * (s_lo["s1_in"] + s_hi["s1_in"]),
                    "b3_ewm_s1_won_mean": 0.5 * (s_lo["s1_won"] + s_hi["s1_won"]),
                    "b3_ewm_s2_won_mean": 0.5 * (s_lo["s2_won"] + s_hi["s2_won"]),
                    "b3_ewm_ace_rate_mean": ace_mean,
                    "b3_ewm_df_rate_mean": 0.5 * (s_lo["df_rate"] + s_hi["df_rate"]),
                    "b3_ewm_rpw_mean": 0.5 * (s_lo["rpw"] + s_hi["rpw"]),
                    "b3_ewm_r1_won_mean": 0.5 * (s_lo["r1_won"] + s_hi["r1_won"]),
                    "b3_ewm_r2_won_mean": 0.5 * (s_lo["r2_won"] + s_hi["r2_won"]),
                    "b3_hold_prob_mean": hold_mean,
                    "b3_break_prob_mean": 0.5 * (s_lo["break_prob"] + s_hi["break_prob"]),
                    "b3_sdom_mean": sdom_mean,
                    "b3_sec_vuln_mean": 0.5 * (s_lo["sec_vuln"] + s_hi["sec_vuln"]),
                    "b3_kal_s_abs_diff": abs(s_lo["kal_S"] - s_hi["kal_S"]),
                    "b3_kal_r_abs_diff": abs(s_lo["kal_R"] - s_hi["kal_R"]),
                    "b3_ace_rate_abs_diff": abs(s_lo["ace_rate"] - s_hi["ace_rate"]),
                    "b3_hold_prob_abs_diff": abs(s_lo["hold_prob"] - s_hi["hold_prob"]),
                    "b3_kal_g_abs_diff": abs(s_lo["kal_G"] - s_hi["kal_G"]),
                    "b3_kal_unc_sum": s_lo["kal_unc"] + s_hi["kal_unc"],
                    "b3_kal_w_unc_sum": s_lo["kal_W_unc"] + s_hi["kal_W_unc"],
                    # Symmetric B1 layoff / retirement / age match-level dispersion
                    "b1_first_back_ret_sum": s_lo["first_back_ret"] + s_hi["first_back_ret"],
                    "b1_ret_decay_10d_sum": s_lo["ret_d10"] + s_hi["ret_d10"],
                    "b1_ret_decay_21d_sum": s_lo["ret_d21"] + s_hi["ret_d21"],
                    "b1_ret_decay_60d_sum": s_lo["ret_d60"] + s_hi["ret_d60"],
                    "b1_log_days_off_sum": s_lo["log_days_off"] + s_hi["log_days_off"],
                    "b1_layoff_60d_sum": s_lo["lay60"] + s_hi["lay60"],
                    "b1_layoff_120d_sum": s_lo["lay120"] + s_hi["lay120"],
                    "b1_layoff_excess_sum": s_lo["lay_ex"] + s_hi["lay_ex"],
                    "b1_age_mean": 0.5 * (s_lo["age"] + s_hi["age"]),
                    "b1_entry_pr_sum": s_lo["entry_pr"] + s_hi["entry_pr"],
                    "b1_entry_wc_sum": s_lo["entry_wc"] + s_hi["entry_wc"],
                    "b1_entry_ll_sum": s_lo["entry_ll"] + s_hi["entry_ll"],
                    # Symmetric B2 fatigue / hangover / qualifier load
                    "b2_fatigue_min_3d_sum": s_lo["min_3d"] + s_hi["min_3d"],
                    "b2_fatigue_min_7d_sum": s_lo["min_7d"] + s_hi["min_7d"],
                    "b2_fatigue_min_14d_sum": s_lo["min_14d"] + s_hi["min_14d"],
                    "b2_fatigue_sets_3d_sum": s_lo["sets_3d"] + s_hi["sets_3d"],
                    "b2_fatigue_sets_7d_sum": s_lo["sets_7d"] + s_hi["sets_7d"],
                    "b2_fatigue_games_7d_sum": s_lo["games_7d"] + s_hi["games_7d"],
                    "b2_prior_5set_tb_sum": s_lo["prior_5set_tb"] + s_hi["prior_5set_tb"],
                    "b2_prior_heavy_min_sum": s_lo["prior_heavy_min"] + s_hi["prior_heavy_min"],
                    "b2_st_sets_sum": s_lo["st_sets"] + s_hi["st_sets"],
                    "b2_st_min_sum": s_lo["st_min"] + s_hi["st_min"],
                    "b2_prev_wk_deep_sum": s_lo["prev_wk_deep"] + s_hi["prev_wk_deep"],
                    "b2_q_rounds_sum": s_lo["q_rounds"] + s_hi["q_rounds"],
                    # Symmetric B4 venue & height x serve-dominance
                    "b4_is_indoor": is_ind,
                    "b4_elevation_km": elev_km,
                    "b4_high_altitude": high_alt,
                    "b4_carry_index": carry_ex,
                    "b4_tourney_cpi": t_cpi,
                    "b4_prior_cpi_spw": t_sf_spw,
                    "b4_ht_mean_c": ht_mean_c,
                    "b4_sdom_mean_x_indoor": kal_s_mean * is_ind,
                    "b4_ace_mean_x_indoor": ace_mean * is_ind,
                    "b4_hold_mean_x_indoor": hold_mean * is_ind,
                    "b4_sdom_mean_x_alt": kal_s_mean * high_alt,
                    "b4_ace_mean_x_alt_km": ace_mean * elev_km,
                    "b4_sdom_mean_x_cpi": kal_s_mean * t_cpi,
                    "b4_ace_mean_x_cpi": ace_mean * t_cpi,
                    "b4_ht_mean_x_indoor": ht_mean_c * is_ind,
                    "b4_ht_mean_x_alt": ht_mean_c * high_alt,
                    "b4_ht_mean_x_cpi": ht_mean_c * t_cpi,
                    "b4_indoor_perf_sum": (s_lo["indoor_perf"] + s_hi["indoor_perf"]) * is_ind,
                    "b4_alt_perf_sum": (s_lo["alt_perf"] + s_hi["alt_perf"]) * high_alt,
                })

        ns, wg, lg, ntb, idec, iret, iwo = bbl.parse_score_full(scores[i], bo)
        tot_gm = wg + lg
        if iwo:
            mv = 0.0
        elif np.isfinite(mins[i]) and 10.0 <= mins[i] <= 480.0:
            mv = float(mins[i])
        else:
            mv = max(25.0, 4.3 * tot_gm) if tot_gm > 0 else (45.0 * max(ns, 1))

        is_q = ro <= 5
        pending_round.append((w, tk, ns, tot_gm, mv, idec, is_q, ro))
        pending_round.append((l, tk, ns, tot_gm, mv, idec, is_q, ro))

        sv_pairs = None
        if (
            not iwo
            and np.isfinite(w_svpt[i]) and w_svpt[i] >= 15.0
            and np.isfinite(l_svpt[i]) and l_svpt[i] >= 15.0
            and np.isfinite(w_1w[i]) and np.isfinite(w_2w[i])
            and np.isfinite(l_1w[i]) and np.isfinite(l_2w[i])
        ):
            sv_pairs = (
                (w, l, w_svpt[i], w_ace[i], w_df[i], w_1in[i], w_1w[i], w_2w[i]),
                (l, w, l_svpt[i], l_ace[i], l_df[i], l_1in[i], l_1w[i], l_2w[i]),
            )

        pending_date_matches.append({
            "d": d, "sf": sf, "w": w, "l": l, "ns": ns, "gm": tot_gm, "wg": wg,
            "mv": mv, "idec": idec, "iret": iret, "iwo": iwo, "ro": ro, "tk": tk,
            "prio": prio, "is_ind": indoor_arr[i], "is_alt": 1.0 if elev_arr[i] >= 500.0 else 0.0,
            "sv_pairs": sv_pairs,
        })

    _flush_round()
    _flush_date()
    out_df = pd.DataFrame(out_rows)
    print(f"[{tour.upper()}] Emitted {len(out_df):,} derivative base-layer rows in {time.time() - t0:.1f}s", flush=True)
    return out_df


def main() -> None:
    t0 = time.time()
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf = wf[wf["year"].between(2019, 2026)].copy()
    wf["date_str"] = pd.to_datetime(wf["date"]).dt.strftime("%Y-%m-%d")
    u_lo = np.minimum(wf["winner_uid"].astype(str), wf["loser_uid"].astype(str))
    u_hi = np.maximum(wf["winner_uid"].astype(str), wf["loser_uid"].astype(str))
    wf_keys = set(wf["date_str"] + "|" + wf["tour"].astype(str) + "|" + u_lo + "|" + u_hi)
    print(f"Target wf_v7 unique unordered keys (2019-2026): {len(wf_keys):,}", flush=True)

    frames = [build_tour_deriv_features(tour, wf_keys) for tour in ("atp", "wta")]
    full = pd.concat(frames, ignore_index=True).drop_duplicates("pair_key", keep="first").reset_index(drop=True)

    num_cols = [c for c in full.columns if c != "pair_key"]
    n_bad = int((~np.isfinite(full[num_cols].to_numpy(dtype=np.float64))).sum())
    print(
        f"Derivative base-layer table: {len(full):,} / {len(wf_keys):,} "
        f"({100.0 * len(full) / len(wf_keys):.2f}%) | {len(num_cols)} features | non-finite={n_bad}",
        flush=True,
    )
    assert len(full) == len(wf_keys), f"Missing {len(wf_keys) - len(full)} keys!"
    assert n_bad == 0, f"Found {n_bad} non-finite values!"

    for c in full.columns:
        cl = c.lower()
        for pat in ("winner", "loser", "odds", "mkt", "market", "p_bf", "o_bf"):
            assert pat not in cl, f"Forbidden column name: {c}"
        assert not cl.endswith("_w") and not cl.endswith("_l"), f"Forbidden suffix: {c}"

    full.to_parquet(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
