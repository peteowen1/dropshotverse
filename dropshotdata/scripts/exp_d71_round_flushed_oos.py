"""Reproducible Strictly Causal D-71 Round-Flushed ATP Challenger & Main-Tour OOS Audit.

Verifies and calibrates strictly on Tune (`date < 2025-07-01`) and scores ONCE on
Locked Holdout (`2025-07-01 <= date < 2027-01-01`, 2027 frozen holdout untouched):
  1. Pure ATP Challengers (`tourney_level == 'C'`):
       - `RF_WT_GM_only`     (within-tournament opponent-adjusted games-share excess)
       - `RF_WT_GM_SRGM`     (+ Serve/Return 2D-GH logit minus Games-Kalman logit)
       - `RF_WT_GM_SRGM_DeL` (+ Tiebreak + Break-Point luck-excess regression)
  2. ATP Main Tour on TRUE `B5` (`R1_L2_Offset_Lean` + 64-feature `B5` base layer):
       - `RF_WT_Ace_RPW`     (within-tournament opponent- & surface-adjusted ace + RPW surprise)

Anti-leakage & round-flush invariant:
  - All per-player states (`kal_mu`, `gm_mu`, `sr_a/b`, `deluck`, `wt_*`) flush ONLY after
    all matches in `(tkey, round_ord)` complete (eliminating Monday-tourney-date flush bias).
  - Exact antisymmetry enforced (`offset(A, B) == -offset(B, A)`).
  - Memory-lean (`usecols` + `float32` + explicit `gc.collect()`).
"""
from __future__ import annotations

import gc
import json
import math
import pathlib
import re
import sys
import time
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common
import base_layer_model as blm
import bridge_tennismylife as bridge
import eval_challengers_v4_itf_kalman_oos as chall_v4
import tennis_physics_gh as gh

DD = _common.DD
RAW_ATP_DIR = DD / "raw" / "github" / "atp"
TML_DIR = DD / "raw" / "tml"
SCRATCH_DIR = _common.SCRATCH
SPLIT_DATE = pd.Timestamp("2025-07-01")
HOLD_MAX_DATE = pd.Timestamp("2027-01-01")

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

BASE_SPW_SURF = {"hard": 0.642, "clay": 0.618, "grass": 0.669}
BASE_ACE_SURF = {"hard": 0.085, "clay": 0.052, "grass": 0.110}

# Exported challenger fatigue betas from D-65 / export_v7_live_ratings.py
CHALL_FATIGUE_BETAS = {
    "log_days": -0.0178,
    "matches_7d": -0.0104,
    "ret_decay_30d": -0.1351,
    "prev_3set_recent": -0.0336,
}


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _norm_tkey(tname: Any, d_str: str) -> str:
    s = str(tname or "").strip().lower()
    s = re.sub(r"\s+(q|qual|qualifying)$", "", s).strip()
    return f"{s}|{d_str}"


def _clip(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def paired_boot_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 20261231) -> tuple[float, float, float, float]:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    t = m / (sd / math.sqrt(n)) if sd > 1e-12 else 0.0
    pv = float(2.0 * (1.0 - stats.norm.cdf(abs(t))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    return m, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975)), pv


def eval_qkelly_roi(
    y: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    o_a: np.ndarray,
    o_b: np.ndarray,
    *,
    comm: float = 0.02,
    shrink: float = 0.50,
    kelly_frac: float = 0.25,
    max_stake: float = 0.05,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    ok = np.isfinite(p_mod) & np.isfinite(p_mkt) & np.isfinite(o_a) & np.isfinite(o_b)
    stakes: list[float] = []
    pnls: list[float] = []
    for yi, pm, pk, oa, ob in zip(y[ok], p_mod[ok], p_mkt[ok], o_a[ok], o_b[ok]):
        p_shr = shrink * pm + (1.0 - shrink) * pk
        for side_p, side_o, won in ((p_shr, oa, yi == 1.0), (1.0 - p_shr, ob, yi == 0.0)):
            if side_o <= 1.02 or side_o > max_odds:
                continue
            net_b = (side_o - 1.0) * (1.0 - comm)
            ev = side_p * net_b - (1.0 - side_p)
            if ev <= 0.0:
                continue
            fk = min(max_stake, kelly_frac * (ev / net_b))
            if fk <= 1e-6:
                continue
            stakes.append(fk)
            pnls.append(fk * net_b if won else -fk)
    if not stakes:
        return 0, float("nan")
    return len(stakes), float(100.0 * sum(pnls) / sum(stakes))


def parse_score_full_tb(score: Any, best_of: int) -> tuple[int, int, int, int, int, int, bool, bool]:
    """Return (gw, gl, n_sets, tb_w, tb_l, is_dec, is_ret, is_wo)."""
    if not isinstance(score, str) or not score.strip():
        return 0, 0, 0, 0, 0, 0, False, False
    s_up = score.upper().strip()
    is_wo = ("W/O" in s_up) or ("DEF" in s_up) or ("UNP" in s_up) or ("WALKOVER" in s_up)
    is_ret = ("RET" in s_up) or ("ABD" in s_up)
    if is_wo:
        return 0, 0, 0, 0, 0, 0, is_ret, True
    gw = gl = n_sets = tb_w = tb_l = 0
    for tok in s_up.split():
        m = re.match(r"^(\d+)-(\d+)(?:\(\d+\))?$", tok)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a >= 10 or b >= 10:
            n_sets += 1
            if a > b:
                tb_w += 1
            elif b > a:
                tb_l += 1
            continue
        gw += a
        gl += b
        n_sets += 1
        if a == 7 and b == 6:
            tb_w += 1
        elif b == 7 and a == 6:
            tb_l += 1
    bo = 5 if int(best_of) == 5 else 3
    is_dec = 1 if (not is_ret and ((bo == 5 and n_sets >= 5) or (bo != 5 and n_sets >= 3))) else 0
    return gw, gl, n_sets, tb_w, tb_l, is_dec, is_ret, False


def load_atp_all_tiers_2016_2026() -> pd.DataFrame:
    """Memory-lean ATP Main + Chall/Quali + Futures (2016-2025 Sackmann + 2026 TML, strictly < 2027-01-01)."""
    use_cols = {
        "tourney_id", "tourney_date", "tourney_name", "tourney_level", "surface",
        "match_num", "round", "score", "best_of",
        "winner_id", "winner_name", "loser_id", "loser_name",
        "w_ace", "w_svpt", "w_1stWon", "w_2ndWon", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_svpt", "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
    }
    stat_cols = (
        "w_ace", "w_svpt", "w_1stWon", "w_2ndWon", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_svpt", "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
    )
    parts: list[pd.DataFrame] = []

    # 1. Frozen Sackmann <= 2025
    for yr in range(2016, 2026):
        for pat, tier in (
            (f"atp_matches_{yr}.csv", "main"),
            (f"atp_matches_qual_chall_{yr}.csv", "chall"),
            (f"atp_matches_futures_{yr}.csv", "futures"),
        ):
            fp = RAW_ATP_DIR / pat
            if not fp.exists():
                continue
            try:
                d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
            except Exception:
                continue
            if d.empty:
                continue
            for sc in stat_cols:
                d[sc] = pd.to_numeric(d[sc], errors="coerce").astype(np.float32) if sc in d.columns else np.float32(np.nan)
            d["src_tier"] = tier
            parts.append(d)

    # 2. Live 2026 TML (Main + Challenger + Quali) with exact bridge ID crosswalk
    if TML_DIR.exists():
        n2i = bridge.build_name_to_id("atp")
        loose = bridge.build_loose_name_to_id("atp")
        for fn, tier in (
            ("tml_atp_2026.csv", "main"),
            ("tml_atp_challenger_2026.csv", "chall"),
            ("tml_atp_quali_2026.csv", "chall"),
        ):
            fp = TML_DIR / fn
            if not fp.exists():
                continue
            try:
                d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
            except Exception:
                continue
            if d.empty:
                continue
            for side in ("winner", "loser"):
                ids = []
                for nm in d[f"{side}_name"]:
                    key = bridge.norm(nm)
                    pid = n2i.get(key)
                    if pid is None:
                        pid = next((loose[k] for k in bridge.loose_keys(nm) if k in loose), None)
                    if pid is None:
                        pid = bridge.synthetic_id(key)
                    ids.append(pid)
                d[f"{side}_id"] = ids
            for sc in stat_cols:
                d[sc] = pd.to_numeric(d[sc], errors="coerce").astype(np.float32) if sc in d.columns else np.float32(np.nan)
            d["src_tier"] = tier
            parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()

    df["dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["dt", "winner_id", "loser_id", "winner_name", "loser_name"])
    df = df[df["dt"] < HOLD_MAX_DATE].copy()

    df["days"] = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    df["d_str"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["surf"] = df["surface"].fillna("Hard").astype(str).str.lower().map(
        lambda s: "clay" if "clay" in s else ("grass" if "grass" in s else "hard")
    )
    df["level_str"] = df["tourney_level"].fillna("").astype(str).str.strip().str.upper()
    df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["w_uid"] = "atp:" + df["w_id"]
    df["l_uid"] = "atp:" + df["l_id"]
    df["w_norm"] = df["winner_name"].map(_norm)
    df["l_norm"] = df["loser_name"].map(_norm)
    df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper()
    df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(np.int32)
    df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(np.int32)
    df["best_of_i"] = pd.to_numeric(df.get("best_of"), errors="coerce").fillna(3).astype(np.int8)
    df["tkey"] = [_norm_tkey(tn, ds) for tn, ds in zip(df["tourney_name"].fillna(""), df["d_str"])]

    tier_prio = {"main": 0, "chall": 1, "futures": 2}
    df["_tp"] = df["src_tier"].map(tier_prio).fillna(3).astype(np.int8)
    df = df.sort_values(["days", "tkey", "round_ord", "mnum", "_tp"], kind="mergesort")
    df = df.drop_duplicates(subset=["days", "w_id", "l_id", "round_str"], keep="first")
    df = df.drop(columns=["_tp", "tourney_date", "tourney_id", "surface", "tourney_level", "round", "match_num", "best_of", "winner_id", "loser_id"], errors="ignore")
    df = df.reset_index(drop=True)
    return df


def run_round_flushed_state_machine(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal round-flushed single-pass ATP state machine.

    ALL states (kal_mu, gm_mu, sr_a/sr_b, deluck_tb_bp, fatigue, wt_gm, wt_ace_res, wt_rpw_res)
    are read BEFORE a `(tkey, round_ord)` batch and flushed ONLY AFTER the entire round completes.
    """
    n = len(df)
    prior_kal = {"main": 0.40, "chall": -0.25, "futures": -0.95}
    prior_gm = {"main": 0.05, "chall": -0.02, "futures": -0.09}
    prior_sr = {"main": 0.06, "chall": -0.02, "futures": -0.10}

    # Persistent player states
    kal_mu: dict[str, float] = {}
    kal_p: dict[str, float] = {}
    kal_d: dict[str, int] = {}
    kal_smu: dict[tuple[str, str], float] = {}

    gm_mu: dict[str, float] = {}
    gm_p: dict[str, float] = {}
    gm_d: dict[str, int] = {}

    sr_a: dict[str, float] = {}
    sr_av: dict[str, float] = {}
    sr_b: dict[str, float] = {}
    sr_bv: dict[str, float] = {}
    sr_d: dict[str, int] = {}

    # EWM ace & RPW baseline per player (for opponent-adjusted within-tourn ace/rpw surprise!)
    ace_ewm: dict[str, float] = {}
    rpw_ewm: dict[str, float] = {}
    # TB + BP luck excess EWM per player (positive = ran hot on TBs & BPs vs normal SPW/RPW)
    deluck_ewm: dict[str, float] = {}

    # Within-tournament accumulators: uid -> [tkey, n_gm, sum_gm_res, n_ace, sum_ace_res, n_rpw, sum_rpw_res]
    wt_state: dict[str, list[Any]] = {}

    # Fatigue state (exact D-65)
    last_d: dict[str, int] = {}
    recent_dates: dict[str, list[int]] = {}
    last_ret_d: dict[str, int] = {}
    last_was_3set_d: dict[str, int] = {}

    # Outputs for every match >= 2019-01-01 (Main + Challengers)
    out_rows: list[dict[str, Any]] = []

    days_arr = df["days"].to_numpy(dtype=np.int32)
    tkeys = df["tkey"].to_numpy()
    rords = df["round_ord"].to_numpy(dtype=np.int32)
    rstrs = df["round_str"].to_numpy()
    surfs = df["surf"].to_numpy()
    tiers = df["src_tier"].to_numpy()
    lvls = df["level_str"].to_numpy()
    bos = df["best_of_i"].to_numpy(dtype=np.int8)
    wids = df["w_id"].to_numpy()
    lids = df["l_id"].to_numpy()
    wuids = df["w_uid"].to_numpy()
    luids = df["l_uid"].to_numpy()
    wnorms = df["w_norm"].to_numpy()
    lnorms = df["l_norm"].to_numpy()
    dts = df["dt"].to_numpy()
    scores = df["score"].to_numpy()

    w_ace = df["w_ace"].to_numpy(dtype=np.float64)
    w_svpt = df["w_svpt"].to_numpy(dtype=np.float64)
    w_1w = df["w_1stWon"].to_numpy(dtype=np.float64)
    w_2w = df["w_2ndWon"].to_numpy(dtype=np.float64)
    w_bps = df["w_bpSaved"].to_numpy(dtype=np.float64)
    w_bpf = df["w_bpFaced"].to_numpy(dtype=np.float64)
    l_ace = df["l_ace"].to_numpy(dtype=np.float64)
    l_svpt = df["l_svpt"].to_numpy(dtype=np.float64)
    l_1w = df["l_1stWon"].to_numpy(dtype=np.float64)
    l_2w = df["l_2ndWon"].to_numpy(dtype=np.float64)
    l_bps = df["l_bpSaved"].to_numpy(dtype=np.float64)
    l_bpf = df["l_bpFaced"].to_numpy(dtype=np.float64)

    cutoff_emit_day = int((pd.Timestamp("2019-01-01") - pd.Timestamp("1970-01-01")).days)

    q_day = 0.00055
    q_match = 0.008
    p0_kal = 0.65
    pi_over_8 = math.pi / 8.0
    inv_tau_ou = 1.0 / (2.0 * 365.25)

    def _proj_kal(uid: str, d: int, tier: str, sf: str) -> tuple[float, float, float]:
        if uid in kal_mu:
            gap = max(0, d - kal_d[uid])
            eff = gap - 120.0
            dec = math.exp(-eff * inv_tau_ou) if eff > 0.0 else 1.0
            mu = -0.25 + (kal_mu[uid] + 0.25) * dec
            p_v = min(1.20, kal_p[uid] + q_day * gap) + q_match
            sm = kal_smu.get((uid, sf), 0.0) * dec
        else:
            mu = prior_kal[tier]
            p_v = p0_kal
            sm = 0.0
        return mu, p_v, sm

    def _proj_gm(uid: str, d: int, tier: str) -> tuple[float, float]:
        if uid in gm_mu:
            gap = max(0, d - gm_d[uid])
            mu = gm_mu[uid] * math.exp(-max(0.0, gap - 120.0) / (2.5 * 365.25))
            v = min(0.030, gm_p[uid] + 0.000018 * gap) + 0.0003
        else:
            mu = prior_gm[tier]
            v = 0.015
        return mu, v

    def _proj_sr(uid: str, d: int, tier: str) -> tuple[float, float, float, float]:
        if uid in sr_a:
            gap = max(0, d - sr_d[uid])
            dec = math.exp(-max(0.0, gap - 120.0) / (2.5 * 365.25))
            a = sr_a[uid] * dec
            b = sr_b[uid] * dec
            av = min(0.16, sr_av[uid] + 0.00005 * gap)
            bv = min(0.16, sr_bv[uid] + 0.00005 * gap)
        else:
            a = prior_sr[tier]
            b = -prior_sr[tier]
            av = 0.09
            bv = 0.09
        return a, av, b, bv

    def _get_wt(uid: str, tk: str) -> tuple[float, float, float, int]:
        st = wt_state.get(uid)
        if st is None or st[0] != tk:
            return 0.0, 0.0, 0.0, 0
        ng, sg, na, sa, nr, sr_v = st[1], st[2], st[3], st[4], st[5], st[6]
        wt_gm = sg / (ng + 1.5) if ng > 0 else 0.0
        wt_ace = sa / (na + 1.5) if na > 0 else 0.0
        wt_rpw = sr_v / (nr + 1.5) if nr > 0 else 0.0
        return wt_gm, wt_ace, wt_rpw, ng

    def _get_fatigue(uid: str, d: int) -> tuple[float, float, float, float]:
        dsl = min(365.0, float(max(0, d - last_d[uid]))) if uid in last_d else 21.0
        rd = recent_dates.get(uid)
        m7 = float(sum(1 for x in rd if d - 7 <= x < d)) if rd else 0.0
        lrd = last_ret_d.get(uid)
        ret_dec = math.exp(-max(0, d - lrd) / 30.0) if (lrd is not None and d - lrd <= 180) else 0.0
        l3d = last_was_3set_d.get(uid)
        p3 = 1.0 if (l3d is not None and d - l3d <= 3) else 0.0
        return math.log1p(dsl), m7, ret_dec, p3

    pending: list[tuple] = []

    def _flush_pending() -> None:
        nonlocal pending
        for rec in pending:
            (d, tk, sf, tier, w, l, gw, gl, tb_w, tb_l, is_dec, is_ret, is_wo,
             has_pts, wa, wsv, ww_p, wbs, wbf, la, lsv, lw_p, lbs, lbf) = rec

            # Fatigue & retirement tracking (includes RETs, skips WOs for match count)
            if not is_wo:
                last_d[w] = d
                last_d[l] = d
                for u in (w, l):
                    lst = recent_dates.get(u)
                    if lst is None:
                        recent_dates[u] = [d]
                    else:
                        lst.append(d)
                        if len(lst) > 12:
                            recent_dates[u] = [x for x in lst if x >= d - 14]
                if is_dec:
                    last_was_3set_d[w] = d
                    last_was_3set_d[l] = d
            if is_ret or is_wo:
                last_ret_d[l] = d
            if is_wo:
                continue

            # 1. Match Kalman update (exact D-70 params)
            mw, pw, sw = _proj_kal(w, d, tier, sf)
            ml, pl, sl = _proj_kal(l, d, tier, sf)
            eta = (mw - ml) + 0.35 * (sw - sl)
            v_tot = pw + pl
            z = max(-20.0, min(20.0, eta / math.sqrt(1.0 + pi_over_8 * v_tot)))
            pk = 1.0 / (1.0 + math.exp(-z))
            info = max(0.05, pk * (1.0 - pk))
            denom = 1.0 + v_tot * info
            err = 1.0 - pk
            kal_mu[w] = mw + (pw / denom) * err
            kal_mu[l] = ml - (pl / denom) * err
            kal_p[w] = max(0.015, pw * (1.0 - (pw * info) / denom))
            kal_p[l] = max(0.015, pl * (1.0 - (pl * info) / denom))
            kal_d[w] = d
            kal_d[l] = d
            kal_smu[(w, sf)] = 0.96 * sw + 0.12 * err
            kal_smu[(l, sf)] = 0.96 * sl - 0.12 * err

            # 2. Games-share Kalman + within-tournament games residual
            tot_g = gw + gl
            if tot_g >= 4:
                g_sh = gw / float(tot_g)
                gmw, vgw = _proj_gm(w, d, tier)
                gml, vgl = _proj_gm(l, d, tier)
                pred_g = max(0.15, min(0.85, 0.50 + gmw - gml))
                err_g = g_sh - pred_g
                obs_v = 0.022 if tier == "main" else (0.028 if tier == "chall" else 0.042)
                if is_ret:
                    obs_v *= 2.5
                tv_g = vgw + vgl + obs_v
                gm_mu[w] = gmw + (vgw / tv_g) * err_g
                gm_mu[l] = gml - (vgl / tv_g) * err_g
                gm_p[w] = max(0.0008, vgw * (1.0 - vgw / tv_g))
                gm_p[l] = max(0.0008, vgl * (1.0 - vgl / tv_g))
                gm_d[w] = d
                gm_d[l] = d

                if not is_ret:
                    for u, res_g in ((w, err_g), (l, -err_g)):
                        st = wt_state.get(u)
                        if st is None or st[0] != tk:
                            wt_state[u] = [tk, 1, res_g, 0, 0.0, 0, 0.0]
                        else:
                            st[1] += 1
                            st[2] += res_g

            # 3. Serve/Return Kalman + within-tournament Ace & RPW surprise + TB/BP DeLuck
            if has_pts and not is_ret:
                b0 = float(_logit(BASE_SPW_SURF[sf]))
                aw, avw, bw, bvw = _proj_sr(w, d, tier)
                al, avl, bl, bvl = _proj_sr(l, d, tier)
                # Server w vs Returner l
                d1 = b0 + aw + bl
                p1 = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, d1))))
                spw_w = ww_p / wsv
                n1_eff = min(wsv, 150.0) / 18.0
                v1 = avw + bvl
                info1 = n1_eff * max(0.05, p1 * (1.0 - p1))
                den1 = 1.0 + v1 * info1
                e1 = n1_eff * (spw_w - p1)
                sr_a[w] = aw + (avw / den1) * e1
                sr_b[l] = bl + (bvl / den1) * e1
                sr_av[w] = max(0.003, avw * (1.0 - (avw * info1) / den1))
                sr_bv[l] = max(0.003, bvl * (1.0 - (bvl * info1) / den1))

                # Server l vs Returner w
                d2 = b0 + al + bw
                p2 = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, d2))))
                spw_l = lw_p / lsv
                n2_eff = min(lsv, 150.0) / 18.0
                v2 = avl + bvw
                info2 = n2_eff * max(0.05, p2 * (1.0 - p2))
                den2 = 1.0 + v2 * info2
                e2 = n2_eff * (spw_l - p2)
                sr_a[l] = al + (avl / den2) * e2
                sr_b[w] = bw + (bvw / den2) * e2
                sr_av[l] = max(0.003, avl * (1.0 - (avl * info2) / den2))
                sr_bv[w] = max(0.003, bvw * (1.0 - (bvw * info2) / den2))
                sr_d[w] = d
                sr_d[l] = d

                # Within-tournament Ace surprise (darts#60 transfer) & RPW surprise
                base_ace = BASE_ACE_SURF[sf]
                base_rpw = 1.0 - BASE_SPW_SURF[sf]
                w_ace_rate = wa / wsv if np.isfinite(wa) else np.nan
                l_ace_rate = la / lsv if np.isfinite(la) else np.nan
                w_rpw_obs = 1.0 - spw_l
                l_rpw_obs = 1.0 - spw_w

                # Pre-match expected ace & RPW
                w_ace_exp = ace_ewm.get(w, base_ace)
                l_ace_exp = ace_ewm.get(l, base_ace)
                w_rpw_exp = 1.0 - p2
                l_rpw_exp = 1.0 - p1

                for u, ace_o, ace_e, rpw_o, rpw_e in (
                    (w, w_ace_rate, w_ace_exp, w_rpw_obs, w_rpw_exp),
                    (l, l_ace_rate, l_ace_exp, l_rpw_obs, l_rpw_exp),
                ):
                    st = wt_state.get(u)
                    if st is None or st[0] != tk:
                        st = [tk, 0, 0.0, 0, 0.0, 0, 0.0]
                        wt_state[u] = st
                    if np.isfinite(ace_o):
                        st[3] += 1
                        st[4] += (ace_o - ace_e)
                        ace_ewm[u] = 0.88 * ace_e + 0.12 * ace_o
                    st[5] += 1
                    st[6] += (rpw_o - rpw_e)
                    rpw_ewm[u] = 0.88 * rpw_ewm.get(u, base_rpw) + 0.12 * rpw_o

                # TB + BP luck excess (actual outcome/BP/TB efficiency minus point-level SPW expectation)
                # Positive deluck_ewm => player won more TBs / saved+converted more BPs than their overall point dominance justified
                tb_tot = tb_w + tb_l
                tb_ex_w = ((tb_w - tb_l) / float(tb_tot)) - (spw_w - spw_l) * 3.0 if tb_tot > 0 else 0.0
                bp_ex_w = 0.0
                bp_n = 0.0
                if np.isfinite(wbf) and wbf > 0 and np.isfinite(wbs):
                    bp_ex_w += (wbs / wbf) - spw_w
                    bp_n += 1.0
                if np.isfinite(lbf) and lbf > 0 and np.isfinite(lbs):
                    bp_ex_w += (1.0 - lbs / lbf) - (1.0 - spw_l)
                    bp_n += 1.0
                if bp_n > 0:
                    bp_ex_w /= bp_n
                luck_w = 0.65 * bp_ex_w + 0.35 * max(-0.5, min(0.5, tb_ex_w))
                deluck_ewm[w] = 0.88 * deluck_ewm.get(w, 0.0) + 0.12 * luck_w
                deluck_ewm[l] = 0.88 * deluck_ewm.get(l, 0.0) - 0.12 * luck_w

        pending = []

    prev_key: tuple[int, str, int] | None = None
    for i in range(n):
        d = int(days_arr[i])
        tk = str(tkeys[i])
        ro = int(rords[i])
        cur_key = (d, tk, ro)
        if prev_key is not None and cur_key != prev_key:
            _flush_pending()
        prev_key = cur_key

        sf = str(surfs[i])
        tier = str(tiers[i])
        lvl = str(lvls[i])
        w = str(wids[i])
        l = str(lids[i])
        gw, gl, n_sets, tb_w, tb_l, is_dec, is_ret, is_wo = parse_score_full_tb(scores[i], int(bos[i]))
        has_pts = (
            np.isfinite(w_svpt[i]) and w_svpt[i] >= 15.0
            and np.isfinite(l_svpt[i]) and l_svpt[i] >= 15.0
            and np.isfinite(w_1w[i]) and np.isfinite(w_2w[i])
            and np.isfinite(l_1w[i]) and np.isfinite(l_2w[i])
        )
        ww_p = float(w_1w[i] + w_2w[i]) if has_pts else 0.0
        lw_p = float(l_1w[i] + l_2w[i]) if has_pts else 0.0

        # Emit strictly pre-match features for Main Tour & Pure Challengers (2019-2026)
        if not is_wo and d >= cutoff_emit_day and (tier == "main" or lvl == "C"):
            mw, pw, sw = _proj_kal(w, d, tier, sf)
            ml, pl, sl = _proj_kal(l, d, tier, sf)
            kal_lgt = ((mw - ml) + 0.35 * (sw - sl)) / math.sqrt(1.0 + pi_over_8 * (pw + pl))

            gmw, vgw = _proj_gm(w, d, tier)
            gml, vgl = _proj_gm(l, d, tier)
            gm_kal_lgt = (gmw - gml) / math.sqrt(max(1e-4, vgw + vgl + 0.025))

            b0 = float(_logit(BASE_SPW_SURF[sf]))
            aw, avw, bw, bvw = _proj_sr(w, d, tier)
            al, avl, bl, bvl = _proj_sr(l, d, tier)
            d1m = b0 + aw + bl
            d2m = b0 + al + bw
            d1v = avw + bvl
            d2v = avl + bvw

            wt_gm_w, wt_ace_w, wt_rpw_w, wt_n_w = _get_wt(w, tk)
            wt_gm_l, wt_ace_l, wt_rpw_l, wt_n_l = _get_wt(l, tk)

            ld_w, m7_w, ret_w, p3_w = _get_fatigue(w, d)
            ld_l, m7_l, ret_l, p3_l = _get_fatigue(l, d)
            fat_shift = max(
                -0.35,
                min(
                    0.35,
                    CHALL_FATIGUE_BETAS["log_days"] * (ld_w - ld_l)
                    + CHALL_FATIGUE_BETAS["matches_7d"] * (m7_w - m7_l)
                    + CHALL_FATIGUE_BETAS["ret_decay_30d"] * (ret_w - ret_l)
                    + CHALL_FATIGUE_BETAS["prev_3set_recent"] * (p3_w - p3_l),
                ),
            )

            out_rows.append({
                "dt": pd.Timestamp(dts[i]),
                "days": d,
                "src_tier": tier,
                "level_str": lvl,
                "surf": sf,
                "best_of": int(bos[i]),
                "round_str": str(rstrs[i]),
                "w_id": w,
                "l_id": l,
                "w_uid": str(wuids[i]),
                "l_uid": str(luids[i]),
                "w_norm": str(wnorms[i]),
                "l_norm": str(lnorms[i]),
                "kal_lgt": kal_lgt,
                "fat_shift": fat_shift,
                "gm_kal_lgt": gm_kal_lgt,
                "d1m": d1m,
                "d1v": d1v,
                "d2m": d2m,
                "d2v": d2v,
                "wt_gm_diff": wt_gm_w - wt_gm_l,
                "wt_ace_diff": wt_ace_w - wt_ace_l,
                "wt_rpw_diff": wt_rpw_w - wt_rpw_l,
                "wt_any": int(wt_n_w > 0 or wt_n_l > 0),
                "deluck_diff": deluck_ewm.get(w, 0.0) - deluck_ewm.get(l, 0.0),
                "has_pts": int(has_pts),
                "w_ace_obs": (w_ace[i] / w_svpt[i] - ace_ewm.get(w, BASE_ACE_SURF[sf])) if (has_pts and np.isfinite(w_ace[i])) else np.nan,
                "l_ace_obs": (l_ace[i] / l_svpt[i] - ace_ewm.get(l, BASE_ACE_SURF[sf])) if (has_pts and np.isfinite(l_ace[i])) else np.nan,
                "wt_ace_w": wt_ace_w,
                "wt_ace_l": wt_ace_l,
            })

        pending.append((
            d, tk, sf, tier, w, l, gw, gl, tb_w, tb_l, is_dec, is_ret, is_wo,
            has_pts, w_ace[i], w_svpt[i], ww_p, w_bps[i], w_bpf[i],
            l_ace[i], l_svpt[i], lw_p, l_bps[i], l_bpf[i],
        ))

    _flush_pending()
    out = pd.DataFrame(out_rows)
    # Vectorized exact 2D-GH serve/return logit
    bo_arr = out["best_of"].to_numpy(dtype=np.int64)
    p_gh = gh.p_match_gh_vec(
        out["d1m"].to_numpy(), out["d1v"].to_numpy(),
        out["d2m"].to_numpy(), out["d2v"].to_numpy(),
        bo_arr, sigma_form=0.14, rho_form=0.85, n_quad=5,
    )
    p_gh_r = gh.p_match_gh_vec(
        out["d2m"].to_numpy(), out["d2v"].to_numpy(),
        out["d1m"].to_numpy(), out["d1v"].to_numpy(),
        bo_arr, sigma_form=0.14, rho_form=0.85, n_quad=5,
    )
    out["sr_lgt_gh"] = 0.5 * (_logit(p_gh) - _logit(p_gh_r))
    out["srgm_diff"] = out["sr_lgt_gh"] - out["gm_kal_lgt"]
    return out


def fit_antisym_offset(base_lgt: np.ndarray, X: np.ndarray, lam_std: float = 30.0) -> np.ndarray:
    """Fit exact 2x mirrored L2 logistic residual betas on winner-oriented rows (y=1).

    Standardizes columns by Tune std before applying dimensionless Ridge `lam_std`,
    then returns unstandardized weights `w_raw` ready for `X @ w_raw`.
    """
    sd = np.maximum(np.std(X, axis=0), 1e-6)
    Xs = X / sd
    Xm = np.vstack([Xs, -Xs])
    bm = np.concatenate([base_lgt, -base_lgt])
    ym = np.concatenate([np.ones(len(base_lgt)), np.zeros(len(base_lgt))])
    n_eff = float(len(base_lgt))
    n_m = float(len(ym))

    def obj(w: np.ndarray) -> float:
        p = _sigmoid(bm + Xm @ w)
        return float(_ll_vec(ym, p).mean() + 0.5 * (lam_std / n_eff) * np.sum(w * w))

    def grad(w: np.ndarray) -> np.ndarray:
        p = _sigmoid(bm + Xm @ w)
        return (Xm.T @ (p - ym)) / n_m + (lam_std / n_eff) * w

    res = minimize(obj, np.zeros(Xs.shape[1], dtype=np.float64), jac=grad, method="BFGS")
    return (res.x / sd).astype(np.float64)


def main() -> None:
    t0 = time.time()
    print("=== D-71 Reproducible Round-Flushed ATP OOS Calibration & Verification ===", flush=True)
    df_all = load_atp_all_tiers_2016_2026()
    print(f"Loaded {len(df_all):,} ATP matches ({df_all['dt'].min().date()} .. {df_all['dt'].max().date()}) in {time.time()-t0:.1f}s", flush=True)

    feat = run_round_flushed_state_machine(df_all)
    del df_all
    gc.collect()
    print(f"Round-flushed features emitted: {len(feat):,} rows in {time.time()-t0:.1f}s", flush=True)

    # Check within-tournament Ace surprise persistence (M1 -> M2+)
    for lbl, sub in [("ATP Main", feat[feat["src_tier"] == "main"]), ("ATP Chall C", feat[feat["level_str"] == "C"])]:
        s2 = sub[sub["wt_any"] == 1]
        x1 = np.concatenate([s2["wt_ace_w"].to_numpy(), s2["wt_ace_l"].to_numpy()])
        y1 = np.concatenate([s2["w_ace_obs"].to_numpy(), s2["l_ace_obs"].to_numpy()])
        ok = np.isfinite(x1) & np.isfinite(y1) & (x1 != 0.0)
        rc, pc = stats.pearsonr(x1[ok], y1[ok])
        print(f"  [M1->M2+ Ace persistence] {lbl:12s}: n={ok.sum():6,d} | r={rc:+.4f} (p={pc:.3g})", flush=True)

    bf = chall_v4.load_betfair_tennis()

    # Scale gm_kal_lgt onto true match-logit scale strictly on Tune (< 2025-07-01) so srgm_diff = sr_lgt_gh - gm_lgt_cal
    is_ch_tune = (feat["level_str"] == "C") & (feat["dt"] < SPLIT_DATE)
    gm_scale = float(fit_antisym_offset(np.zeros(int(is_ch_tune.sum())), feat.loc[is_ch_tune, ["gm_kal_lgt"]].to_numpy(dtype=np.float64), lam_std=5.0)[0])
    feat["gm_lgt_cal"] = feat["gm_kal_lgt"] * gm_scale
    feat["srgm_diff"] = feat["sr_lgt_gh"] - feat["gm_lgt_cal"]
    print(f"  Calibrated gm_kal_lgt scale (Tune < {SPLIT_DATE.date()}): {gm_scale:.4f}", flush=True)

    # =========================================================================
    # TRACK 1: PURE ATP CHALLENGERS (`level_str == 'C'`)
    # =========================================================================
    ch = feat[feat["level_str"] == "C"].copy().reset_index(drop=True)
    ch_tune = ch[ch["dt"] < SPLIT_DATE].reset_index(drop=True)
    ch_hold = ch[ch["dt"] >= SPLIT_DATE].reset_index(drop=True)
    print(f"\n=== TRACK 1: PURE ATP CHALLENGERS (`C`) — TUNE n={len(ch_tune):,} -> LOCKED HOLDOUT n={len(ch_hold):,} ===", flush=True)

    base_tr = ch_tune["kal_lgt"].to_numpy() + ch_tune["fat_shift"].to_numpy()
    base_ho = ch_hold["kal_lgt"].to_numpy() + ch_hold["fat_shift"].to_numpy()

    arms_ch = {
        "RF_WT_GM_only": ["wt_gm_diff"],
        "RF_WT_GM_SRGM": ["wt_gm_diff", "srgm_diff"],
        "RF_WT_GM_DeL": ["wt_gm_diff", "deluck_diff"],
        "RF_WT_GM_SRGM_DeL": ["wt_gm_diff", "srgm_diff", "deluck_diff"],
        "RF_GM_SR_WT_DeL": ["gm_lgt_cal", "sr_lgt_gh", "wt_gm_diff", "deluck_diff"],
    }
    ch_betas: dict[str, dict[str, float]] = {}
    ch_hold["lgt_base"] = base_ho
    for name, cols in arms_ch.items():
        w = fit_antisym_offset(base_tr, ch_tune[cols].to_numpy(dtype=np.float64), lam_std=30.0)
        ch_betas[name] = {c: round(float(v), 5) for c, v in zip(cols, w)}
        ch_hold[f"lgt_{name}"] = base_ho + ch_hold[cols].to_numpy(dtype=np.float64) @ w
        print(f"  Tune-fitted betas {name:20s}: {ch_betas[name]}", flush=True)

    # Evaluate on ALL Locked Challengers
    y_all = np.ones(len(ch_hold))
    ll_b_all = _ll_vec(y_all, _sigmoid(ch_hold["lgt_base"].to_numpy()))
    print(f"\n  [ALL Pure Challengers Locked n={len(ch_hold):,}] BASE LL={ll_b_all.mean():.5f}")
    ch_summary: dict[str, Any] = {"tune_n": len(ch_tune), "hold_all_n": len(ch_hold), "betas": ch_betas, "hold_results": {}}
    for name in arms_ch:
        ll_a = _ll_vec(y_all, _sigmoid(ch_hold[f"lgt_{name}"].to_numpy()))
        dm, lo, hi, pv = paired_boot_ci(ll_a - ll_b_all)
        print(f"    {name:20s} | LL={ll_a.mean():.5f} | dLL={dm*1e4:+6.2f} bps [{lo*1e4:+.1f},{hi*1e4:+.1f}] p={pv:.4f}")
        ch_summary["hold_results"][f"all_{name}"] = {"ll": float(ll_a.mean()), "dll_bps": round(dm * 1e4, 2), "p": pv}

    # Evaluate on Betfair Close & Balanced Open
    ch_bf = chall_v4.join_betfair(ch_hold, bf)
    y_bf = np.ones(len(ch_bf))
    ll_b_cl = _ll_vec(y_bf, _sigmoid(ch_bf["lgt_base"].to_numpy()))
    ll_mkt_cl = _ll_vec(y_bf, ch_bf["cl_p_w"].to_numpy())
    print(f"\n  [Betfair Close Pure Challengers Locked n={len(ch_bf):,}] BASE LL={ll_b_cl.mean():.5f} | BF Close={ll_mkt_cl.mean():.5f}")
    for name in arms_ch:
        p_a = _sigmoid(ch_bf[f"lgt_{name}"].to_numpy())
        ll_a = _ll_vec(y_bf, p_a)
        dm, lo, hi, pv = paired_boot_ci(ll_a - ll_b_cl)
        nb2, r2 = eval_qkelly_roi(y_bf, p_a, ch_bf["cl_p_w"].to_numpy(), ch_bf["cl_o_w"].to_numpy(), ch_bf["cl_o_l"].to_numpy(), comm=0.02)
        print(f"    {name:20s} | LL={ll_a.mean():.5f} | dLL={dm*1e4:+6.2f} bps [{lo*1e4:+.1f},{hi*1e4:+.1f}] p={pv:.4f} | 2%qK={r2:+6.2f}%({nb2}b)")
        ch_summary["hold_results"][f"bf_close_{name}"] = {"n": len(ch_bf), "ll": float(ll_a.mean()), "dll_bps": round(dm * 1e4, 2), "p": pv, "qk2_roi": r2}

    ch_op = ch_bf[ch_bf["op_p_w"].notna()].reset_index(drop=True)
    y_op = np.ones(len(ch_op))
    ll_b_op = _ll_vec(y_op, _sigmoid(ch_op["lgt_base"].to_numpy()))
    ll_mkt_op = _ll_vec(y_op, ch_op["op_p_w"].to_numpy())
    print(f"\n  [Betfair Balanced Open Pure Challengers Locked n={len(ch_op):,}] BASE LL={ll_b_op.mean():.5f} | BF Open={ll_mkt_op.mean():.5f}")
    for name in arms_ch:
        p_a = _sigmoid(ch_op[f"lgt_{name}"].to_numpy())
        ll_a = _ll_vec(y_op, p_a)
        dm, lo, hi, pv = paired_boot_ci(ll_a - ll_b_op)
        nb2, r2 = eval_qkelly_roi(y_op, p_a, ch_op["op_p_w"].to_numpy(), ch_op["op_o_w"].to_numpy(), ch_op["op_o_l"].to_numpy(), comm=0.02)
        nb6, r6 = eval_qkelly_roi(y_op, p_a, ch_op["op_p_w"].to_numpy(), ch_op["op_o_w"].to_numpy(), ch_op["op_o_l"].to_numpy(), comm=0.06)
        print(f"    {name:20s} | LL={ll_a.mean():.5f} | dLL={dm*1e4:+6.2f} bps [{lo*1e4:+.1f},{hi*1e4:+.1f}] p={pv:.4f} | 2%qK={r2:+6.2f}% | 6%qK={r6:+6.2f}%")
        ch_summary["hold_results"][f"bf_open_{name}"] = {"n": len(ch_op), "ll": float(ll_a.mean()), "dll_bps": round(dm * 1e4, 2), "p": pv, "qk2_roi": r2, "qk6_roi": r6}

    # =========================================================================
    # TRACK 2: ATP MAIN TOUR ON TRUE `B5` (`wf_v7` + `base_layer_model`)
    # =========================================================================
    print("\n=== TRACK 2: ATP MAIN TOUR ON TRUE `B5` ===", flush=True)
    wf_p = SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet"
    bl_p = SCRATCH_DIR / "base_layer_causal_features_2019_2026.parquet"
    raw_wf, X_base, X_ext, y_wf = blm._load_training_matrices(wf_p, bl_p)
    # Fit strictly pre-holdout B5 (`< 2025-07-01`) so evaluation on `>= 2025-07-01` has ZERO leakage!
    is_tr_b5 = raw_wf["date"] < SPLIT_DATE
    w_j, sd_b, sd_e = blm.fit_mirrored_ridge_joint(X_base[is_tr_b5], X_ext[is_tr_b5], y_wf[is_tr_b5], lam_ext=2000.0)
    X_all_s = np.column_stack([X_base[:, :2], X_base[:, 2:] / sd_b, X_ext / sd_e])
    lgt_b5_sideA = X_all_s @ w_j
    # Orient to winner minus loser so positive favors winner
    lgt_b5_w = np.where(y_wf == 1.0, lgt_b5_sideA, -lgt_b5_sideA)
    raw_wf["lgt_b5_w"] = lgt_b5_w
    raw_wf["p_ps_w_clean"] = np.where(y_wf == 1.0, raw_wf["p_mkt_ps"], 1.0 - raw_wf["p_mkt_ps"]) if "p_mkt_ps" in raw_wf.columns else np.nan

    atp_wf = raw_wf[raw_wf["tour"].astype(str).str.lower() == "atp"].copy()
    atp_wf["u_lo"] = np.minimum(atp_wf["winner_uid"].astype(str), atp_wf["loser_uid"].astype(str))
    atp_wf["u_hi"] = np.maximum(atp_wf["winner_uid"].astype(str), atp_wf["loser_uid"].astype(str))
    atp_wf["pair_key"] = atp_wf["date"].dt.strftime("%Y-%m-%d") + "|atp|" + atp_wf["u_lo"] + "|" + atp_wf["u_hi"]

    mn = feat[feat["src_tier"] == "main"].copy()
    mn["u_lo"] = np.minimum(mn["w_uid"].astype(str), mn["l_uid"].astype(str))
    mn["u_hi"] = np.maximum(mn["w_uid"].astype(str), mn["l_uid"].astype(str))
    mn["pair_key"] = mn["dt"].dt.strftime("%Y-%m-%d") + "|atp|" + mn["u_lo"] + "|" + mn["u_hi"]
    mn = mn.drop_duplicates("pair_key", keep="first")

    m_join = atp_wf.merge(
        mn[["pair_key", "dt", "w_id", "l_id", "w_norm", "l_norm", "round_str", "wt_ace_diff", "wt_rpw_diff", "wt_gm_diff", "srgm_diff", "deluck_diff"]],
        on="pair_key",
        how="inner",
    )
    m_tr = m_join[m_join["date"] < SPLIT_DATE].reset_index(drop=True)
    m_ho = m_join[m_join["date"] >= SPLIT_DATE].reset_index(drop=True)
    print(f"  Matched ATP Main B5 rows: TUNE n={len(m_tr):,} -> LOCKED HOLDOUT n={len(m_ho):,}", flush=True)

    main_cols = ["wt_ace_diff", "wt_rpw_diff"]
    w_main = fit_antisym_offset(m_tr["lgt_b5_w"].to_numpy(), m_tr[main_cols].to_numpy(dtype=np.float64), lam_std=40.0)
    main_betas = {c: round(float(v), 5) for c, v in zip(main_cols, w_main)}
    print(f"  Tune-fitted betas RF_WT_Ace_RPW: {main_betas}", flush=True)

    m_ho["lgt_rf_ace_rpw"] = m_ho["lgt_b5_w"].to_numpy() + m_ho[main_cols].to_numpy(dtype=np.float64) @ w_main
    y_m = np.ones(len(m_ho))
    ll_mb = _ll_vec(y_m, _sigmoid(m_ho["lgt_b5_w"].to_numpy()))
    ll_ma = _ll_vec(y_m, _sigmoid(m_ho["lgt_rf_ace_rpw"].to_numpy()))
    dm_m, lo_m, hi_m, pv_m = paired_boot_ci(ll_ma - ll_mb)
    print(f"  [ALL ATP Main Locked n={len(m_ho):,}] B5={ll_mb.mean():.5f} -> +RF_WT_Ace_RPW={ll_ma.mean():.5f} | dLL={dm_m*1e4:+6.2f} bps [{lo_m*1e4:+.1f},{hi_m*1e4:+.1f}] p={pv_m:.4f}")

    # Pinnacle slice
    m_ps = m_ho[m_ho["p_ps_w_clean"].notna()].reset_index(drop=True)
    ps_res: dict[str, Any] = {}
    if len(m_ps) >= 20:
        ll_ps_b = _ll_vec(np.ones(len(m_ps)), _sigmoid(m_ps["lgt_b5_w"].to_numpy()))
        ll_ps_a = _ll_vec(np.ones(len(m_ps)), _sigmoid(m_ps["lgt_rf_ace_rpw"].to_numpy()))
        dm_p, lo_p, hi_p, pv_p = paired_boot_ci(ll_ps_a - ll_ps_b)
        print(f"  [Pinnacle ATP Main Locked n={len(m_ps):,}] B5={ll_ps_b.mean():.5f} -> +RF_WT_Ace_RPW={ll_ps_a.mean():.5f} | dLL={dm_p*1e4:+6.2f} bps [{lo_p*1e4:+.1f},{hi_p*1e4:+.1f}] p={pv_p:.4f}")
        ps_res = {"n": len(m_ps), "dll_bps": round(dm_p * 1e4, 2), "p": pv_p}

    # Betfair slice
    m_bf = chall_v4.join_betfair(m_ho, bf)
    bf_res: dict[str, Any] = {}
    if len(m_bf) >= 20:
        ll_bf_b = _ll_vec(np.ones(len(m_bf)), _sigmoid(m_bf["lgt_b5_w"].to_numpy()))
        ll_bf_a = _ll_vec(np.ones(len(m_bf)), _sigmoid(m_bf["lgt_rf_ace_rpw"].to_numpy()))
        dm_f, lo_f, hi_f, pv_f = paired_boot_ci(ll_bf_a - ll_bf_b)
        print(f"  [Betfair Close ATP Main Locked n={len(m_bf):,}] B5={ll_bf_b.mean():.5f} -> +RF_WT_Ace_RPW={ll_bf_a.mean():.5f} | dLL={dm_f*1e4:+6.2f} bps [{lo_f*1e4:+.1f},{hi_f*1e4:+.1f}] p={pv_f:.4f}")
        bf_res = {"n": len(m_bf), "dll_bps": round(dm_f * 1e4, 2), "p": pv_f}

    summary = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "split_date": str(SPLIT_DATE.date()),
        "gm_kal_lgt_scale": round(gm_scale, 5),
        "challengers": ch_summary,
        "atp_main_b5": {
            "tune_n": len(m_tr),
            "hold_all_n": len(m_ho),
            "betas": main_betas,
            "hold_all_dll_bps": round(dm_m * 1e4, 2),
            "hold_all_p": pv_m,
            "hold_ps": ps_res,
            "hold_bf": bf_res,
        },
    }
    out_p = SCRATCH_DIR / "exp_d71_round_flushed_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
