#!/usr/bin/env python3
"""Strictly Causal Set-1 & Tiebreak Player History Builder (2015-2026 -> 2019-2026).

Builds domain-specific, strictly causal player-level features targeting:
  Target A (First-Set Winner):
    - Fast-starter / slow-starter splits: Set-1 win residual vs match win,
      Set-1 game-share minus Set-2+ game-share, Set-1 game-margin minus Set-2+
      game-margin, overall Set-1 win rate, tiebreak win rate, and comeback/fade rates.
    - Previous-match carryover: prior match minutes, sets, tiebreak played, and
      lost-Set-1 flag (intra-tournament and cross-tournament decayed).
    - Break-point clutch: break points saved rate & break points converted rate.
  Target B (Tiebreak in Match & First-Set Tiebreak):
    - Player historical TB-per-set rate residual vs tour-surface baseline (mean, min,
      max, product), Set-1 TB rate residual (mean, min).
    - Break-point clutch under pressure (BP saved rate, BP faced per service game,
      BP conversion rate) capturing serve-conservation / clutch holds at 5-5 / 5-6.
    - Deciding-set propensity (3-set Bo3 / 4-5 set Bo5 rate -> more sets played).
    - Set-1 sharpness sum and fast-start asymmetry.

Strict Anti-Leakage Guarantees:
  1. Cross-tournament state flushes ONLY when `date` strictly advances (`d > prev_d`).
  2. Intra-tournament state flushes ONLY when `round_ord` strictly advances within
     `(date, tourney)`.
  3. Tour-surface running baselines use strictly prior matches (`< cur_date`).
  4. Output is keyed strictly by unordered `pair_key = f"{date_str}|{tour}|{u_lo}|{u_hi}"`
     with ZERO winner/loser/odds columns. Every `*_diff` equals `state(u_lo) - state(u_hi)`.
"""
from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import build_base_layer_features as bbl  # noqa: E402

SCRATCH_DIR = REPO_ROOT / "dropshotdata" / "tune_scratch"
OUT_PATH = SCRATCH_DIR / "set1_tb_causal_features_2019_2026.parquet"

_SET_RE = re.compile(r"^\[?(\d+)-(\d+)\]?(?:\((\d+)\))?$")


def _parse_set_breakdown(score: object, best_of: int) -> dict[str, Any]:
    """Parse raw Winner-Loser score string into Set-1 and Set-2+ statistics."""
    empty = {
        "valid": False,
        "w_won_s1": False,
        "s1_tb": False,
        "g1_w": 0,
        "g1_l": 0,
        "g2p_w": 0,
        "g2p_l": 0,
        "n_sets": 0,
        "n_tb": 0,
        "w_tb_won": 0,
        "l_tb_won": 0,
        "is_decider": False,
    }
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return empty
    s = str(score).strip().upper()
    if not s:
        return empty
    for bad in ("RET", "W/O", "WO", "DEF", "WALKOVER", "ABN", "UNP", "ABD"):
        if bad in s:
            return empty

    toks = s.split()
    sets: list[tuple[int, int, bool]] = []
    for tok in toks:
        m = _SET_RE.match(tok)
        if not m:
            return empty
        a = int(m.group(1))
        b = int(m.group(2))
        if max(a, b) >= 10 and abs(a - b) <= 4 and len(sets) >= 2:
            # Super-tiebreak deciding set; exclude from standard set counts
            return empty
        if a == b:
            return empty
        is_tb = (m.group(3) is not None) or (max(a, b) == 7 and min(a, b) == 6)
        sets.append((a, b, is_tb))

    if len(sets) < 2:
        return empty

    ws = sum(1 for a, b, _ in sets if a > b)
    ls = sum(1 for a, b, _ in sets if b > a)
    if best_of >= 5:
        if not (ws == 3 and ls in (0, 1, 2)):
            return empty
        is_decider = (ws + ls) >= 4
    else:
        if not (ws == 2 and ls in (0, 1)):
            return empty
        is_decider = (ws + ls) == 3

    g1_w, g1_l, s1_tb = sets[0]
    g2p_w = sum(a for a, _, _ in sets[1:])
    g2p_l = sum(b for _, b, _ in sets[1:])
    n_tb = sum(1 for _, _, tb in sets if tb)
    w_tb_won = sum(1 for a, b, tb in sets if tb and a > b)
    l_tb_won = sum(1 for a, b, tb in sets if tb and b > a)

    return {
        "valid": True,
        "w_won_s1": g1_w > g1_l,
        "s1_tb": s1_tb,
        "g1_w": g1_w,
        "g1_l": g1_l,
        "g2p_w": g2p_w,
        "g2p_l": g2p_l,
        "n_sets": len(sets),
        "n_tb": n_tb,
        "w_tb_won": w_tb_won,
        "l_tb_won": l_tb_won,
        "is_decider": is_decider,
    }


def build_tour_set1_tb_features(tour: str, wf_keys: set[str]) -> pd.DataFrame:
    """Single-pass strictly causal Set-1 & Tiebreak feature generator for one tour."""
    t0 = time.time()
    df = bbl.load_all_tiers_tour(tour, min_year=2015, max_year=2026)
    n = len(df)
    print(f"[{tour.upper()}] Loaded {n:,} matches for Set-1/TB causal history.", flush=True)

    # Prior defaults (updated causally from strictly prior main-tour matches)
    def_tb_set = 0.165 if tour == "atp" else 0.085
    def_tb_s1 = 0.175 if tour == "atp" else 0.095
    def_bp_saved = 0.615 if tour == "atp" else 0.545
    def_bp_faced_gm = 0.560 if tour == "atp" else 0.800
    def_decider = 0.340 if tour == "atp" else 0.330

    days = df["days"].to_numpy(dtype=np.int32)
    years = df["year"].to_numpy(dtype=np.int32)
    date_strs = df["date_str"].to_numpy()
    tkeys = df["tkey_norm"].to_numpy()
    surfs = df["surface_clean"].to_numpy()
    rords = df["round_ord"].to_numpy(dtype=np.int32)
    bos = df["best_of_i"].to_numpy(dtype=np.int32)
    sprios = df["src_prio"].to_numpy(dtype=np.int32)
    mins = df["minutes_f"].to_numpy(dtype=np.float64)
    wu = df["winner_uid"].to_numpy()
    lu = df["loser_uid"].to_numpy()
    scores = df["score"].to_numpy()

    w_svgms = pd.to_numeric(df["w_SvGms"], errors="coerce").to_numpy(dtype=np.float64)
    l_svgms = pd.to_numeric(df["l_SvGms"], errors="coerce").to_numpy(dtype=np.float64)
    w_bps = pd.to_numeric(df["w_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    l_bps = pd.to_numeric(df["l_bpSaved"], errors="coerce").to_numpy(dtype=np.float64)
    w_bpf = pd.to_numeric(df["w_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)
    l_bpf = pd.to_numeric(df["l_bpFaced"], errors="coerce").to_numpy(dtype=np.float64)

    # Strictly prior tour-surface running baselines: [n_m, sum_tb_sets, sum_sets, sum_s1_tb, sum_dec, sum_bps, sum_bpf, sum_svgm]
    sf_base: dict[str, list[float]] = {}

    def _get_sf_priors(sf: str) -> tuple[float, float, float, float, float]:
        st = sf_base.get(sf)
        if st is None or st[0] < 40.0:
            return def_tb_set, def_tb_s1, def_bp_saved, def_bp_faced_gm, def_decider
        tb_set = st[1] / max(st[2], 1.0)
        tb_s1 = st[3] / st[0]
        dec = st[4] / st[0]
        bps = (st[5] / st[6]) if st[6] >= 50.0 else def_bp_saved
        bpfg = (st[6] / st[7]) if st[7] >= 50.0 else def_bp_faced_gm
        return tb_set, tb_s1, bps, bpfg, dec

    # Per-player causal EWM / Empirical Bayes accumulators (decay gamma = 0.96 per match, ~25-match half-life)
    # Each entry stores [num, den] so shrunk estimate = num / (den + N0)
    GAMMA = 0.965
    p_fs_win: dict[str, list[float]] = {}       # (won_s1 - won_match)
    p_s1_gm_split: dict[str, list[float]] = {}  # (s1_gm_share - s2p_gm_share)
    p_s1_mrg_split: dict[str, list[float]] = {} # (s1_gm_margin - s2p_gm_margin_per_set)
    p_s1_win: dict[str, list[float]] = {}       # (won_s1 - 0.5)
    p_tb_win: dict[str, list[float]] = {}       # (tb_won - 0.5 * tb_played), den = tb_played
    p_tb_set_res: dict[str, list[float]] = {}   # (n_tb - base_tb_set * n_sets), den = n_sets
    p_tb_set_abs: dict[str, list[float]] = {}   # n_tb, den = n_sets
    p_tb_s1_res: dict[str, list[float]] = {}    # (s1_tb - base_tb_s1), den = 1
    p_dec_res: dict[str, list[float]] = {}      # (is_decider - base_dec), den = 1
    p_bp_saved: dict[str, list[float]] = {}     # (bps - base_bps * bpf), den = bpf
    p_bp_conv: dict[str, list[float]] = {}      # ((opp_bpf - opp_bps) - (1-base_bps)*opp_bpf), den = opp_bpf
    p_bp_faced: dict[str, list[float]] = {}     # (bpf - base_bpfg * svgm), den = svgm

    # Last match state: (day, minutes, n_sets, had_tb, lost_s1, tk, round_ord)
    last_match: dict[str, tuple[int, float, int, float, float, str, int]] = {}
    st_last: dict[tuple[str, str], tuple[float, int, float, float, int]] = {}

    pending_round: list[tuple[str, str, float, int, float, float, int]] = []
    pending_date: list[dict[str, Any]] = []

    def _upd(store: dict[str, list[float]], uid: str, num_add: float, den_add: float, w: float = 1.0) -> None:
        if den_add <= 0.0:
            return
        g = GAMMA ** w
        cur = store.get(uid)
        if cur is None:
            store[uid] = [w * num_add, w * den_add]
        else:
            cur[0] = g * cur[0] + w * num_add
            cur[1] = g * cur[1] + w * den_add

    def _get(store: dict[str, list[float]], uid: str, prior_n: float, prior_val: float = 0.0) -> float:
        cur = store.get(uid)
        if cur is None or cur[1] <= 0.0:
            return prior_val
        return (cur[0] + prior_n * prior_val) / (cur[1] + prior_n)

    def _flush_round() -> None:
        nonlocal pending_round
        for uid, tk, mv, ns, had_tb, lost_s1, ro in pending_round:
            st_last[(uid, tk)] = (mv, ns, had_tb, lost_s1, ro)
        pending_round = []

    def _flush_date() -> None:
        nonlocal pending_date
        for rec in pending_date:
            d_p = rec["d"]
            sf = rec["sf"]
            w = rec["w"]
            l = rec["l"]
            prio = rec["prio"]
            tk = rec["tk"]
            ro = rec["ro"]
            mv = rec["mv"]
            sb = rec["sb"]

            if not sb["valid"]:
                continue

            b_tb_set, b_tb_s1, b_bps, b_bpfg, b_dec = _get_sf_priors(sf)
            wt = 1.0 if prio == 0 else (0.70 if prio == 1 else 0.45)

            g1_w, g1_l = float(sb["g1_w"]), float(sb["g1_l"])
            g2p_w, g2p_l = float(sb["g2p_w"]), float(sb["g2p_l"])
            ns = int(sb["n_sets"])
            n_s2p = max(1, ns - 1)
            n_tb = float(sb["n_tb"])
            s1_tb = 1.0 if sb["s1_tb"] else 0.0
            is_dec = 1.0 if sb["is_decider"] else 0.0
            w_won_s1 = 1.0 if sb["w_won_s1"] else 0.0
            l_won_s1 = 1.0 - w_won_s1

            s1_sh_w = g1_w / max(g1_w + g1_l, 1.0)
            s2p_sh_w = g2p_w / max(g2p_w + g2p_l, 1.0)
            s1_sh_l = 1.0 - s1_sh_w
            s2p_sh_l = 1.0 - s2p_sh_w

            s1_mrg_w = g1_w - g1_l
            s2p_mrg_w = (g2p_w - g2p_l) / float(n_s2p)

            # Update both players
            for uid, won_m, won_s1, s1_sh, s2p_sh, s1_mrg, s2p_mrg, tb_w in (
                (w, 1.0, w_won_s1, s1_sh_w, s2p_sh_w, s1_mrg_w, s2p_mrg_w, float(sb["w_tb_won"])),
                (l, 0.0, l_won_s1, s1_sh_l, s2p_sh_l, -s1_mrg_w, -s2p_mrg_w, float(sb["l_tb_won"])),
            ):
                _upd(p_fs_win, uid, won_s1 - won_m, 1.0, wt)
                _upd(p_s1_gm_split, uid, s1_sh - s2p_sh, 1.0, wt)
                _upd(p_s1_mrg_split, uid, (s1_mrg - s2p_mrg) / 6.0, 1.0, wt)
                _upd(p_s1_win, uid, won_s1 - 0.5, 1.0, wt)
                if n_tb > 0.0:
                    _upd(p_tb_win, uid, tb_w - 0.5 * n_tb, n_tb, wt)
                _upd(p_tb_set_res, uid, n_tb - b_tb_set * float(ns), float(ns), wt)
                _upd(p_tb_set_abs, uid, n_tb, float(ns), wt)
                _upd(p_tb_s1_res, uid, s1_tb - b_tb_s1, 1.0, wt)
                _upd(p_dec_res, uid, is_dec - b_dec, 1.0, wt)
                last_match[uid] = (d_p, mv, ns, 1.0 if n_tb > 0.0 else 0.0, 1.0 - won_s1, tk, ro)

            # Break-point box-score updates
            w_bp_ok = rec["w_bp_ok"]
            l_bp_ok = rec["l_bp_ok"]
            if w_bp_ok and l_bp_ok:
                wbps, wbpf, wsvg = rec["w_bps"], rec["w_bpf"], rec["w_svg"]
                lbps, lbpf, lsvg = rec["l_bps"], rec["l_bpf"], rec["l_svg"]
                if wbpf > 0.0:
                    _upd(p_bp_saved, w, wbps - b_bps * wbpf, wbpf, wt)
                    _upd(p_bp_conv, l, (wbpf - wbps) - (1.0 - b_bps) * wbpf, wbpf, wt)
                if lbpf > 0.0:
                    _upd(p_bp_saved, l, lbps - b_bps * lbpf, lbpf, wt)
                    _upd(p_bp_conv, w, (lbpf - lbps) - (1.0 - b_bps) * lbpf, lbpf, wt)
                if wsvg >= 4.0:
                    _upd(p_bp_faced, w, wbpf - b_bpfg * wsvg, wsvg, wt)
                if lsvg >= 4.0:
                    _upd(p_bp_faced, l, lbpf - b_bpfg * lsvg, lsvg, wt)

            # Update tour-surface running priors (main tour only)
            if prio == 0:
                st = sf_base.get(sf)
                bps_add = (rec["w_bps"] + rec["l_bps"]) if (w_bp_ok and l_bp_ok) else 0.0
                bpf_add = (rec["w_bpf"] + rec["l_bpf"]) if (w_bp_ok and l_bp_ok) else 0.0
                svg_add = (rec["w_svg"] + rec["l_svg"]) if (w_bp_ok and l_bp_ok) else 0.0
                if st is None:
                    sf_base[sf] = [1.0, n_tb, float(ns), s1_tb, is_dec, bps_add, bpf_add, svg_add]
                else:
                    st[0] += 1.0
                    st[1] += n_tb
                    st[2] += float(ns)
                    st[3] += s1_tb
                    st[4] += is_dec
                    st[5] += bps_add
                    st[6] += bpf_add
                    st[7] += svg_add

        pending_date = []

    def _read_player(uid: str, d: int, tk: str, ro: int, b_tb_set: float) -> dict[str, float]:
        # Intra-tournament last match takes precedence if strictly earlier round
        stl = st_last.get((uid, tk))
        if stl is not None:
            assert stl[4] < ro, f"Causality violation: st_last rord {stl[4]} >= {ro}"
            prev_min = min(stl[0], 300.0) / 100.0
            prev_sets = float(stl[1])
            prev_tb = stl[2]
            prev_lost_s1 = stl[3]
        else:
            lm = last_match.get(uid)
            if lm is not None and lm[0] < d:
                gap = max(1.0, float(d - lm[0]))
                dec4 = math.exp(-gap / 4.0) if gap <= 14.0 else 0.0
                dec5 = math.exp(-gap / 5.0) if gap <= 14.0 else 0.0
                prev_min = (min(lm[1], 300.0) / 100.0) * dec4
                prev_sets = float(lm[2]) * dec4
                prev_tb = lm[3] * dec5
                prev_lost_s1 = lm[4] * dec4
            else:
                prev_min = 0.0
                prev_sets = 0.0
                prev_tb = 0.0
                prev_lost_s1 = 0.0

        return {
            "fs_win": _get(p_fs_win, uid, prior_n=18.0, prior_val=0.0),
            "s1_gm_split": _get(p_s1_gm_split, uid, prior_n=18.0, prior_val=0.0),
            "s1_mrg_split": _get(p_s1_mrg_split, uid, prior_n=18.0, prior_val=0.0),
            "s1_win": _get(p_s1_win, uid, prior_n=15.0, prior_val=0.0),
            "tb_win": _get(p_tb_win, uid, prior_n=14.0, prior_val=0.0),
            "tb_set_res": _get(p_tb_set_res, uid, prior_n=35.0, prior_val=0.0),
            "tb_set_abs": _get(p_tb_set_abs, uid, prior_n=35.0, prior_val=b_tb_set),
            "tb_s1_res": _get(p_tb_s1_res, uid, prior_n=25.0, prior_val=0.0),
            "dec_res": _get(p_dec_res, uid, prior_n=20.0, prior_val=0.0),
            "bp_saved": _get(p_bp_saved, uid, prior_n=45.0, prior_val=0.0),
            "bp_conv": _get(p_bp_conv, uid, prior_n=45.0, prior_val=0.0),
            "bp_faced": _get(p_bp_faced, uid, prior_n=60.0, prior_val=0.0),
            "prev_min": prev_min,
            "prev_sets": prev_sets,
            "prev_tb": prev_tb,
            "prev_lost_s1": prev_lost_s1,
        }

    rows: list[dict[str, Any]] = []
    prev_d = -10**9
    prev_tk = ""
    prev_ro = -10**9

    for i in range(n):
        d = int(days[i])
        tk = str(tkeys[i])
        ro = int(rords[i])

        if d != prev_d:
            _flush_round()
            _flush_date()
            prev_d = d
            prev_tk = tk
            prev_ro = ro
        elif tk != prev_tk:
            _flush_round()
            prev_tk = tk
            prev_ro = ro
        elif ro != prev_ro:
            _flush_round()
            prev_ro = ro

        w_u = str(wu[i])
        l_u = str(lu[i])
        sf = str(surfs[i])
        bo = int(bos[i])
        prio = int(sprios[i])
        mv = float(mins[i]) if np.isfinite(mins[i]) and mins[i] > 0 else 95.0

        if years[i] >= 2019 and prio == 0:
            u_lo, u_hi = (w_u, l_u) if w_u < l_u else (l_u, w_u)
            pkey = f"{date_strs[i]}|{tour}|{u_lo}|{u_hi}"
            if pkey in wf_keys:
                b_tb_set, _, _, _, _ = _get_sf_priors(sf)
                p_lo = _read_player(u_lo, d, tk, ro, b_tb_set)
                p_hi = _read_player(u_hi, d, tk, ro, b_tb_set)
                rows.append({
                    "pair_key": pkey,
                    # Antisymmetric (u_lo - u_hi) for Target A (First-Set Winner)
                    "s1_fast_start_win_resid_diff": p_lo["fs_win"] - p_hi["fs_win"],
                    "s1_gm_share_split_diff": p_lo["s1_gm_split"] - p_hi["s1_gm_split"],
                    "s1_gm_margin_split_diff": p_lo["s1_mrg_split"] - p_hi["s1_mrg_split"],
                    "s1_win_rate_ewm_diff": p_lo["s1_win"] - p_hi["s1_win"],
                    "s1_tb_win_rate_diff": p_lo["tb_win"] - p_hi["tb_win"],
                    "s1_prev_match_min_diff": p_lo["prev_min"] - p_hi["prev_min"],
                    "s1_prev_match_sets_diff": p_lo["prev_sets"] - p_hi["prev_sets"],
                    "s1_prev_match_lost_s1_diff": p_lo["prev_lost_s1"] - p_hi["prev_lost_s1"],
                    "s1_bp_saved_rate_diff": p_lo["bp_saved"] - p_hi["bp_saved"],
                    "s1_bp_conv_rate_diff": p_lo["bp_conv"] - p_hi["bp_conv"],
                    # Symmetric for Target B (Tiebreak in Match & Set-1 Tiebreak)
                    "tb_rate_per_set_mean": 0.5 * (p_lo["tb_set_res"] + p_hi["tb_set_res"]),
                    "tb_rate_per_set_min": min(p_lo["tb_set_res"], p_hi["tb_set_res"]),
                    "tb_rate_per_set_max": max(p_lo["tb_set_res"], p_hi["tb_set_res"]),
                    "tb_rate_per_set_prod": p_lo["tb_set_abs"] * p_hi["tb_set_abs"],
                    "tb_rate_per_set_abs_diff": abs(p_lo["tb_set_res"] - p_hi["tb_set_res"]),
                    "tb_set1_rate_mean": 0.5 * (p_lo["tb_s1_res"] + p_hi["tb_s1_res"]),
                    "tb_set1_rate_min": min(p_lo["tb_s1_res"], p_hi["tb_s1_res"]),
                    "tb_bp_saved_mean": 0.5 * (p_lo["bp_saved"] + p_hi["bp_saved"]),
                    "tb_bp_saved_min": min(p_lo["bp_saved"], p_hi["bp_saved"]),
                    "tb_bp_conv_mean": 0.5 * (p_lo["bp_conv"] + p_hi["bp_conv"]),
                    "tb_bp_faced_per_svgm_mean": 0.5 * (p_lo["bp_faced"] + p_hi["bp_faced"]),
                    "tb_decider_rate_mean": 0.5 * (p_lo["dec_res"] + p_hi["dec_res"]),
                    "tb_prev_match_tb_sum": p_lo["prev_tb"] + p_hi["prev_tb"],
                    "tb_s1_gm_share_split_sum": p_lo["s1_gm_split"] + p_hi["s1_gm_split"],
                    "tb_fast_start_abs_diff": abs(p_lo["fs_win"] - p_hi["fs_win"]),
                })

        # Queue post-match updates strictly AFTER reading pre-match state
        sb = _parse_set_breakdown(scores[i], bo)
        if sb["valid"]:
            had_tb = 1.0 if sb["n_tb"] > 0 else 0.0
            pending_round.append((w_u, tk, mv, sb["n_sets"], had_tb, 0.0 if sb["w_won_s1"] else 1.0, ro))
            pending_round.append((l_u, tk, mv, sb["n_sets"], had_tb, 1.0 if sb["w_won_s1"] else 0.0, ro))

            w_bp_ok = bool(np.isfinite(w_bps[i]) and np.isfinite(w_bpf[i]) and np.isfinite(w_svgms[i]) and w_bpf[i] >= w_bps[i] >= 0.0)
            l_bp_ok = bool(np.isfinite(l_bps[i]) and np.isfinite(l_bpf[i]) and np.isfinite(l_svgms[i]) and l_bpf[i] >= l_bps[i] >= 0.0)
            pending_date.append({
                "d": d,
                "sf": sf,
                "w": w_u,
                "l": l_u,
                "prio": prio,
                "tk": tk,
                "ro": ro,
                "mv": mv,
                "sb": sb,
                "w_bp_ok": w_bp_ok,
                "l_bp_ok": l_bp_ok,
                "w_bps": float(w_bps[i]) if w_bp_ok else 0.0,
                "w_bpf": float(w_bpf[i]) if w_bp_ok else 0.0,
                "w_svg": float(w_svgms[i]) if w_bp_ok else 0.0,
                "l_bps": float(l_bps[i]) if l_bp_ok else 0.0,
                "l_bpf": float(l_bpf[i]) if l_bp_ok else 0.0,
                "l_svg": float(l_svgms[i]) if l_bp_ok else 0.0,
            })

    _flush_round()
    _flush_date()
    out = pd.DataFrame(rows).drop_duplicates("pair_key", keep="first")
    print(f"[{tour.upper()}] Built {len(out):,} Set-1/TB causal feature rows in {time.time() - t0:.1f}s.", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf = wf[wf["year"].between(2019, 2026)].copy()
    wf["date"] = pd.to_datetime(wf["date"])
    u_lo = np.minimum(wf["winner_uid"].astype(str), wf["loser_uid"].astype(str))
    u_hi = np.maximum(wf["winner_uid"].astype(str), wf["loser_uid"].astype(str))
    wf_keys = set((wf["date"].dt.strftime("%Y-%m-%d") + "|" + wf["tour"].astype(str) + "|" + u_lo + "|" + u_hi).tolist())

    atp_df = build_tour_set1_tb_features("atp", wf_keys)
    wta_df = build_tour_set1_tb_features("wta", wf_keys)
    full = pd.concat([atp_df, wta_df], ignore_index=True).drop_duplicates("pair_key", keep="first")
    full.to_parquet(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(full):,} rows, {len(full.columns)} cols) in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
