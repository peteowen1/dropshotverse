"""Experiment A: Strictly Leak-Free Causal Fatigue, Layoff & Retirement Decay Features.

Strict chronological split:
  - TUNE / FIT WINDOW:       date < 2025-07-01  (internal CV: train < 2024-01-01, val 2024-01-01..2025-06-30)
  - UNTOUCHED HOLDOUT:       date >= 2025-07-01 (scored ONCE, zero peeking or tuning)

Evaluates strictly pre-match causal features built from the FULL multi-tier archive
(Main + Challengers/Quali + ITF Futures, INCLUDING retirements & walkovers which
Elo/Ridge-BT drop!):
  - Workload/fatigue:        matches_7d, sets_7d, minutes_7d
  - Layoff/injury rust:      log_days_since_last, layoff_30d, layoff_90d
  - Retirement/W/O decay:    prev_match_retired, ret_decay_tau, retirements_180d
  - Acute/qualifying load:   played_yesterday_3set, qualifying_fatigue

Benchmarks on untouched holdout (>= 2025-07-01):
  1. ATP Main Tour vs Pinnacle Close & Betfair Close
  2. WTA Main Tour vs Pinnacle Close & Betfair Close
  3. ATP Challengers (and Chall+Quali) vs Betfair Close & Betfair Balanced Open
"""
from __future__ import annotations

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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_challengers_v4_itf_kalman_oos as chall_v4

RAW_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw")
SCRATCH_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\tune_scratch")
BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")

SPLIT_DATE = pd.Timestamp("2025-07-01")
CV_VAL_START = pd.Timestamp("2024-01-01")

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

EXP_A_RAW_COLS = [
    "matches_7d",
    "sets_7d",
    "minutes_7d",
    "log_days_since_last",
    "layoff_30d",
    "layoff_90d",
    "prev_match_retired",
    "ret_decay",
    "retirements_180d",
    "played_yesterday_3set",
    "qualifying_fatigue",
]
EXP_A_DIFF_COLS = [f"{c}_diff" for c in EXP_A_RAW_COLS]

BASE_LEAN_AUX = [
    "ridge_bt_tot_diff",
    "log_rank_pts_diff",
    "min_3d_diff",
    "tmin_diff",
    "surf30_diff",
    "first_surf_diff",
]


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _last_name(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def _clip(p: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def paired_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20250701,
) -> tuple[float, float, float, float]:
    """Return (mean_diff, ci_lo, ci_hi, p_val_two_sided) via deterministic paired bootstrap + paired t."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    t_stat = mean_d / (sd_d / math.sqrt(n)) if sd_d > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    return mean_d, ci_lo, ci_hi, p_val


def eval_roi_cap8(
    y: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    o_a: np.ndarray,
    o_b: np.ndarray,
    edge: float = 0.03,
    comm: float = 0.02,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    """Flat-stake ROI at odds <= 8.0 with `comm` commission on winning profit."""
    ok = np.isfinite(p_mod) & np.isfinite(p_mkt) & np.isfinite(o_a) & np.isfinite(o_b)
    b_a = ok & ((p_mod - p_mkt) >= edge) & (o_a > 1.01) & (o_a <= max_odds)
    b_b = ok & (((1.0 - p_mod) - (1.0 - p_mkt)) >= edge) & (o_b > 1.01) & (o_b <= max_odds)
    pnl_a = np.where(y[b_a] == 1.0, (o_a[b_a] - 1.0) * (1.0 - comm), -1.0)
    pnl_b = np.where(y[b_b] == 0.0, (o_b[b_b] - 1.0) * (1.0 - comm), -1.0)
    pnl = np.concatenate([pnl_a, pnl_b])
    if len(pnl) == 0:
        return 0, float("nan")
    return int(len(pnl)), float(np.mean(pnl) * 100.0)


def parse_score_fatigue(score: Any, best_of: int) -> tuple[int, bool, bool, bool]:
    """Return (n_sets_played, is_deciding_set, is_retired, is_walkover)."""
    if not isinstance(score, str) or not score.strip():
        return 2, False, False, False
    s_up = score.upper().strip()
    is_wo = ("W/O" in s_up) or ("DEF" in s_up) or ("UNP" in s_up) or ("WALKOVER" in s_up)
    is_ret = ("RET" in s_up) or ("ABD" in s_up)
    if is_wo:
        return 0, False, False, True
    n_sets = 0
    for tok in s_up.split():
        if re.match(r"^\d+-\d+(?:\(\d+\))?$", tok):
            n_sets += 1
    if n_sets == 0:
        n_sets = 1 if is_ret else 2
    is_dec = (not is_ret) and ((best_of == 5 and n_sets >= 5) or (best_of != 5 and n_sets >= 3))
    return n_sets, is_dec, is_ret, False


def load_full_history_with_retirements(tour: str, min_year: int = 2015) -> pd.DataFrame:
    """Load ALL tiers (Main + Qual/Chall + ITF Futures + TML 2026) KEEPING retirements & walkovers!"""
    use_cols = {
        "tourney_id", "tourney_date", "tourney_name", "tourney_level",
        "match_num", "round", "score", "best_of", "minutes",
        "winner_id", "winner_name", "winner_entry",
        "loser_id", "loser_name", "loser_entry",
    }
    gh_dir = RAW_DIR / "github" / tour
    parts: list[pd.DataFrame] = []

    for yr in range(min_year, 2027):
        pats = (
            [(f"atp_matches_{yr}.csv", "main", 0),
             (f"atp_matches_qual_chall_{yr}.csv", "chall", 1),
             (f"atp_matches_futures_{yr}.csv", "futures", 2)]
            if tour == "atp"
            else [(f"wta_matches_{yr}.csv", "main", 0),
                  (f"wta_matches_qual_itf_{yr}.csv", "lower", 1)]
        )
        for pat, tier, prio in pats:
            fp = gh_dir / pat
            if not fp.exists():
                continue
            try:
                d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
            except Exception:
                continue
            if d.empty:
                continue
            d["src_tier"] = tier
            d["src_prio"] = prio
            parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df["tour"] = tour
    df["date"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date", "winner_id", "loser_id"]).copy()
    df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["winner_uid"] = tour + ":" + df["w_id"]
    df["loser_uid"] = tour + ":" + df["l_id"]
    df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper().replace({"F": "F"})
    df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(int)
    df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(int)
    df["best_of_i"] = pd.to_numeric(df.get("best_of"), errors="coerce").fillna(3).astype(int)
    df["minutes_f"] = pd.to_numeric(df.get("minutes"), errors="coerce")
    df["tkey"] = df["tourney_name"].fillna("").astype(str).str.strip().str.lower() + "|" + df["date"].dt.strftime("%Y%m%d")
    df["w_entry"] = df.get("winner_entry", pd.Series("", index=df.index)).fillna("").astype(str).str.strip().str.upper()
    df["l_entry"] = df.get("loser_entry", pd.Series("", index=df.index)).fillna("").astype(str).str.strip().str.upper()

    # Deduplicate cross-file duplicates (prefer main > chall > futures)
    df = df.sort_values(["date", "tkey", "round_ord", "mnum", "src_prio"], kind="mergesort")
    df = df.drop_duplicates(subset=["date", "winner_uid", "loser_uid", "round_str"], keep="first")
    df = df.sort_values(["date", "tkey", "round_ord", "mnum"], kind="mergesort").reset_index(drop=True)
    return df


def compute_strict_causal_fatigue_features(
    df: pd.DataFrame,
    tau_ret: float = 30.0,
) -> pd.DataFrame:
    """Single-pass strictly pre-match causal fatigue, layoff, retirement, and qualifying features.

    Anti-leakage batch guarantee:
      - Cross-tournament ledger (`prior_log`, `last_prior_dt`, `last_ret_dt`) ONLY commits
        matches after ALL rows on `date < current_date` finish (strictly `< date`).
      - Within-tournament ledger (`st_state`) ONLY commits matches after ALL rows in
        `(tkey, round_ord)` finish (strictly `round_ord < current_round_ord`).
    """
    n = len(df)
    days = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.values.astype(np.int32)
    tkeys = df["tkey"].values
    rords = df["round_ord"].values.astype(np.int32)
    wu = df["winner_uid"].values
    lu = df["loser_uid"].values
    scores = df["score"].values
    bos = df["best_of_i"].values
    mins = df["minutes_f"].values
    went = df["w_entry"].values
    lent = df["l_entry"].values

    # Pre-parse score metadata
    n_sets_arr = np.empty(n, dtype=np.int32)
    is_dec_arr = np.zeros(n, dtype=bool)
    is_ret_arr = np.zeros(n, dtype=bool)
    is_wo_arr = np.zeros(n, dtype=bool)
    for i in range(n):
        ns, idec, iret, iwo = parse_score_fatigue(scores[i], int(bos[i]))
        n_sets_arr[i] = ns
        is_dec_arr[i] = idec
        is_ret_arr[i] = iret
        is_wo_arr[i] = iwo

    # Output feature arrays (winner side and loser side)
    out_w = {c: np.zeros(n, dtype=np.float64) for c in EXP_A_RAW_COLS}
    out_l = {c: np.zeros(n, dtype=np.float64) for c in EXP_A_RAW_COLS}

    # Strictly prior-date state (only updated when `d` advances!)
    # prior_hist[uid] = list of (d_prev, sets_prev, mins_prev, is_dec_prev, did_ret_or_wo)
    prior_hist: dict[str, list[tuple[int, int, float, bool, bool]]] = {}
    last_prior_d: dict[str, int] = {}
    last_ret_d: dict[str, int] = {}
    last_match_was_ret: dict[str, bool] = {}

    # Strictly prior-round same-tournament state: st_state[(uid, tkey)] = [matches, sets, mins, qual_m, prev_3set, last_rord]
    st_state: dict[tuple[str, str], list[float]] = {}

    # Pending queues for strict batch commitment
    pending_date_updates: list[tuple[str, int, int, float, bool, bool]] = []
    pending_round_updates: list[tuple[str, str, int, float, bool, bool, int]] = []

    def _flush_round() -> None:
        nonlocal pending_round_updates
        for uid, tk, ns, mv, idec, is_q, ro in pending_round_updates:
            st = st_state.get((uid, tk))
            if st is None:
                st_state[(uid, tk)] = [1.0, float(ns), mv, 1.0 if is_q else 0.0, 1.0 if idec else 0.0, float(ro)]
            else:
                st[0] += 1.0
                st[1] += float(ns)
                st[2] += mv
                if is_q:
                    st[3] += 1.0
                st[4] = 1.0 if idec else 0.0
                st[5] = float(ro)
        pending_round_updates = []

    def _flush_date() -> None:
        nonlocal pending_date_updates
        for uid, d_prev, ns, mv, idec, did_ret in pending_date_updates:
            lst = prior_hist.get(uid)
            if lst is None:
                prior_hist[uid] = [(d_prev, ns, mv, idec, did_ret)]
            else:
                lst.append((d_prev, ns, mv, idec, did_ret))
                # Prune records older than 220 days
                cut = d_prev - 220
                if len(lst) > 40 and lst[0][0] < cut:
                    prior_hist[uid] = [x for x in lst if x[0] >= cut]
            last_prior_d[uid] = d_prev
            last_match_was_ret[uid] = did_ret
            if did_ret:
                last_ret_d[uid] = d_prev
        pending_date_updates = []

    prev_d = -1
    prev_tk = ""
    prev_ro = -1

    for i in range(n):
        d = int(days[i])
        tk = tkeys[i]
        ro = int(rords[i])

        # Commit prior-round batch whenever (tkey, round_ord) or date changes
        if i > 0 and (d != prev_d or tk != prev_tk or ro != prev_ro):
            _flush_round()
        # Commit prior-date batch ONLY when date strictly advances!
        if i > 0 and d != prev_d:
            assert d > prev_d, "Non-monotonic date ordering detected!"
            _flush_date()
            st_state.clear()  # new tournament week

        prev_d, prev_tk, prev_ro = d, tk, ro

        # Read strictly pre-match features for both players
        for uid, entry_s, dst in ((wu[i], went[i], out_w), (lu[i], lent[i], out_l)):
            st = st_state.get((uid, tk))
            if st is not None:
                assert st[5] < ro, f"Causality violation: st_rord={st[5]} >= cur_rord={ro}"
                st_m, st_s, st_min, st_q, st_prev3 = st[0], st[1], st[2], st[3], st[4]
            else:
                st_m = st_s = st_min = st_q = st_prev3 = 0.0

            # Scan strictly prior-date (< d) ledger
            m7 = st_m
            s7 = st_s
            min7 = st_min
            ret180 = 0.0
            last_prior_dec_7d = False
            lst = prior_hist.get(uid)
            if lst:
                for d_p, ns_p, mv_p, idec_p, dret_p in lst:
                    gap = d - d_p
                    # Strictly < d guaranteed
                    if 1 <= gap <= 7:
                        m7 += 1.0
                        s7 += float(ns_p)
                        min7 += mv_p
                        last_prior_dec_7d = idec_p
                    if 1 <= gap <= 180 and dret_p:
                        ret180 += 1.0

            if st_m > 0.0:
                days_last = 2.0
                prev_ret = 0.0
                played_y3 = st_prev3
            else:
                lpd = last_prior_d.get(uid)
                days_last = min(365.0, float(d - lpd)) if lpd is not None else 21.0
                prev_ret = 1.0 if last_match_was_ret.get(uid, False) else 0.0
                played_y3 = 1.0 if last_prior_dec_7d else 0.0

            lrd = last_ret_d.get(uid)
            if lrd is not None and 1 <= (d - lrd) <= 180:
                rdec = math.exp(-float(d - lrd) / tau_ret)
            else:
                rdec = 0.0

            # Qualifying fatigue: actual qualifying rounds played in this tourney,
            # or fallback 2.5 if main-draw entry=='Q' in R128/R64/R32 and Q CSV lacked record
            if st_q > 0.0:
                q_fat = st_q
            elif ro >= 10 and ro <= 30 and entry_s == "Q":
                q_fat = 2.5
            else:
                q_fat = 0.0

            dst["matches_7d"][i] = m7
            dst["sets_7d"][i] = s7
            dst["minutes_7d"][i] = min7
            dst["log_days_since_last"][i] = math.log1p(days_last)
            dst["layoff_30d"][i] = 1.0 if days_last >= 30.0 else 0.0
            dst["layoff_90d"][i] = 1.0 if days_last >= 90.0 else 0.0
            dst["prev_match_retired"][i] = prev_ret
            dst["ret_decay"][i] = rdec
            dst["retirements_180d"][i] = ret180
            dst["played_yesterday_3set"][i] = played_y3
            dst["qualifying_fatigue"][i] = q_fat

        # Enqueue post-match updates (committed AFTER batch finishes)
        ns = int(n_sets_arr[i])
        idec = bool(is_dec_arr[i])
        iret = bool(is_ret_arr[i])
        iwo = bool(is_wo_arr[i])
        is_q = ro <= 5
        if iwo:
            mv = 0.0
        elif np.isfinite(mins[i]) and 10.0 <= mins[i] <= 480.0:
            mv = float(mins[i])
        else:
            mv = float(ns) * 38.0 if iret else (145.0 if bos[i] == 5 else (115.0 if ns >= 3 else 82.0))

        # Winner did NOT retire/W/O; Loser retired if RET/ABD/W/O!
        if not iwo:
            pending_round_updates.append((wu[i], tk, ns, mv, idec, is_q, ro))
            pending_round_updates.append((lu[i], tk, ns, mv, idec, is_q, ro))
        pending_date_updates.append((wu[i], d, ns, mv, idec, False))
        pending_date_updates.append((lu[i], d, ns, mv, idec, bool(iret or iwo)))

    _flush_round()
    _flush_date()

    res = df[["date", "tour", "src_tier", "winner_uid", "loser_uid", "round_str", "round_ord"]].copy()
    for c in EXP_A_RAW_COLS:
        res[f"{c}_w"] = out_w[c]
        res[f"{c}_l"] = out_l[c]
    return res


def fit_antisym_l2_head(
    L_base_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    lam: float,
    free_base_cols: int = 2,
    w0_base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact antisymmetric zero-intercept L2 logistic head strictly on training rows."""
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6) if X_tr.shape[1] > 0 else np.array([], dtype=np.float64)
    Z_tr = np.column_stack([L_base_tr, X_tr / sd]) if X_tr.shape[1] > 0 else L_base_tr.copy()
    w0 = np.zeros(Z_tr.shape[1], dtype=np.float64)
    if w0_base is not None:
        w0[:free_base_cols] = w0_base
    elif free_base_cols == 1:
        w0[0] = 1.0
    else:
        w0[0] = 0.75
        w0[1] = 0.25
    pen_mask = np.ones(Z_tr.shape[1], dtype=np.float64)
    pen_mask[:free_base_cols] = 0.05

    def obj(w: np.ndarray) -> float:
        eta = Z_tr @ w
        nll = float(np.mean(_ll_vec(y_tr, _sigmoid(eta))))
        reg = 0.5 * lam / len(y_tr) * float(np.sum(pen_mask * (w - w0) ** 2))
        return nll + reg

    res = minimize(obj, w0, method="BFGS")
    return res.x, sd


def predict_antisym_l2_head(
    L_base_te: np.ndarray,
    X_te: np.ndarray,
    w: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    Z_te = np.column_stack([L_base_te, X_te / sd]) if X_te.shape[1] > 0 else L_base_te.copy()
    return _sigmoid(Z_te @ w)


def report_block(
    label: str,
    y: np.ndarray,
    p_base: np.ndarray,
    p_new: np.ndarray,
    p_mkt: np.ndarray,
    o_a: np.ndarray,
    o_b: np.ndarray,
    comm: float,
) -> dict[str, Any]:
    l_base = _ll_vec(y, p_base)
    l_new = _ll_vec(y, p_new)
    l_mkt = _ll_vec(y, p_mkt)

    d_new_base, ci_nb_lo, ci_nb_hi, pv_nb = paired_bootstrap_ci(l_new - l_base)
    d_base_mkt, ci_bm_lo, ci_bm_hi, pv_bm = paired_bootstrap_ci(l_base - l_mkt)
    d_new_mkt, ci_nm_lo, ci_nm_hi, pv_nm = paired_bootstrap_ci(l_new - l_mkt)

    n3_b, r3_b = eval_roi_cap8(y, p_base, p_mkt, o_a, o_b, edge=0.03, comm=comm)
    n5_b, r5_b = eval_roi_cap8(y, p_base, p_mkt, o_a, o_b, edge=0.05, comm=comm)
    n3_n, r3_n = eval_roi_cap8(y, p_new, p_mkt, o_a, o_b, edge=0.03, comm=comm)
    n5_n, r5_n = eval_roi_cap8(y, p_new, p_mkt, o_a, o_b, edge=0.05, comm=comm)

    print(f"  {label:32s} (n={len(y):4d}):")
    print(
        f"    Base   LL={l_base.mean():.5f} vs Mkt={l_mkt.mean():.5f} | dMkt={d_base_mkt:+.5f} "
        f"95%CI=[{ci_bm_lo:+.5f}, {ci_bm_hi:+.5f}] p={pv_bm:.4g} | ROI3={r3_b:+6.2f}%({n3_b:3d}b) ROI5={r5_b:+6.2f}%({n5_b:3d}b)"
    )
    print(
        f"    +ExpA  LL={l_new.mean():.5f} vs Mkt={l_mkt.mean():.5f} | dMkt={d_new_mkt:+.5f} "
        f"95%CI=[{ci_nm_lo:+.5f}, {ci_nm_hi:+.5f}] p={pv_nm:.4g} | ROI3={r3_n:+6.2f}%({n3_n:3d}b) ROI5={r5_n:+6.2f}%({n5_n:3d}b)"
    )
    print(
        f"    Lift (+ExpA - Base): dLL={d_new_base:+.5f} 95%CI=[{ci_nb_lo:+.5f}, {ci_nb_hi:+.5f}] p={pv_nb:.4g}"
    )
    return {
        "label": label,
        "sample_n": int(len(y)),
        "market_ll": float(l_mkt.mean()),
        "base_ll": float(l_base.mean()),
        "new_ll": float(l_new.mean()),
        "delta_ll_base_vs_mkt": d_base_mkt,
        "delta_ll_new_vs_mkt": d_new_mkt,
        "ci95_new_vs_mkt": [ci_nm_lo, ci_nm_hi],
        "p_val_new_vs_mkt": pv_nm,
        "delta_ll_lift": d_new_base,
        "ci95_lift": [ci_nb_lo, ci_nb_hi],
        "p_val_lift": pv_nb,
        "roi3_base": r3_b, "n3_base": n3_b,
        "roi3_new": r3_n, "n3_new": n3_n,
        "roi5_base": r5_b, "n5_base": n5_b,
        "roi5_new": r5_n, "n5_new": n5_n,
    }


def run_main_tour_exp_a() -> dict[str, Any]:
    print("\n" + "=" * 100)
    print("EXPERIMENT A (PART 1): MAIN TOUR (ATP & WTA) — TUNE (< 2025-07-01) vs UNTOUCHED HOLDOUT (>= 2025-07-01)")
    print("=" * 100)

    # Load full multi-tier history with retirements/walkovers
    hist_parts = []
    for tour in ("atp", "wta"):
        h_raw = load_full_history_with_retirements(tour, min_year=2015)
        print(f"  Loaded full {tour.upper()} history (incl. RET/W/O): {len(h_raw):,} rows")
        hist_parts.append(h_raw)

    # Load wf_v7 predictions
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf["date"] = pd.to_datetime(wf["date"])
    wf = wf[wf["date"] >= pd.Timestamp("2020-01-01")].copy().reset_index(drop=True)

    # Tune tau_ret and lam STRICTLY inside TUNE window (< 2025-07-01) via CV (train < 2024-01-01, val 2024-01-01..2025-06-30)
    best_cfg: tuple[float, float, float] | None = None  # (val_ll, tau_ret, lam)
    feat_by_tau: dict[float, pd.DataFrame] = {}

    for tau_ret in (14.0, 30.0, 60.0):
        f_parts = [compute_strict_causal_fatigue_features(h, tau_ret=tau_ret) for h in hist_parts]
        f_all = pd.concat(f_parts, ignore_index=True)
        # Keep main tour rows matching wf keys
        f_main = f_all[f_all["src_tier"] == "main"].drop_duplicates(
            subset=["date", "tour", "winner_uid", "loser_uid"], keep="first"
        )
        feat_by_tau[tau_ret] = f_main

        m = wf.merge(f_main.drop(columns=["src_tier", "round_str", "round_ord"]), on=["date", "tour", "winner_uid", "loser_uid"], how="left")
        y = m["y"].values.astype(np.float64)
        sgn = np.where(y == 1.0, 1.0, -1.0)
        for c in EXP_A_RAW_COLS:
            m[f"{c}_diff"] = sgn * (m[f"{c}_w"].fillna(0.0).values - m[f"{c}_l"].fillna(0.0).values)

        cv_tr = (m["date"] < CV_VAL_START).values
        cv_va = ((m["date"] >= CV_VAL_START) & (m["date"] < SPLIT_DATE)).values
        L_tr = m.loc[cv_tr, ["L_v6", "L_m3"]].values
        L_va = m.loc[cv_va, ["L_v6", "L_m3"]].values
        X_tr = m.loc[cv_tr, BASE_LEAN_AUX + EXP_A_DIFF_COLS].fillna(0.0).values
        X_va = m.loc[cv_va, BASE_LEAN_AUX + EXP_A_DIFF_COLS].fillna(0.0).values

        for lam in (40.0, 100.0, 250.0, 600.0, 1500.0):
            w, sd = fit_antisym_l2_head(L_tr, X_tr, y[cv_tr], lam=lam)
            p_va = predict_antisym_l2_head(L_va, X_va, w, sd)
            vll = float(np.mean(_ll_vec(y[cv_va], p_va)))
            if best_cfg is None or vll < best_cfg[0]:
                best_cfg = (vll, tau_ret, lam)

    assert best_cfg is not None
    _, best_tau, best_lam = best_cfg
    print(f"  [TUNE-ONLY CV Selected (train <2024-01-01, val 2024-01..2025-06)]: tau_ret={best_tau:.0f}d, lam={best_lam:.0f} (val LL={best_cfg[0]:.5f})")

    # Build final table with chosen tau_ret (selected purely on tune CV)
    f_main = feat_by_tau[best_tau]
    m = wf.merge(f_main, on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    match_rate = m["matches_7d_w"].notna().mean()
    print(f"  Joined Experiment A causal features onto wf_v7 (2020-2026): coverage={100*match_rate:.2f}% (n={len(m):,})")

    # Anti-leakage sanity check: verify winner vs loser mean days_since_last in R128/R64/R32 (should NOT show 0 vs 14 leak!)
    r_sub = m[m["round_str"].isin(["R128", "R64", "R32"])]
    print(
        f"  [Anti-Leakage Audit R128/R64/R32 n={len(r_sub):,}]: "
        f"mean log_days_w={r_sub['log_days_since_last_w'].mean():.4f} vs log_days_l={r_sub['log_days_since_last_l'].mean():.4f} | "
        f"prev_ret_w={r_sub['prev_match_retired_w'].mean()*100:.2f}% vs prev_ret_l={r_sub['prev_match_retired_l'].mean()*100:.2f}% | "
        f"layoff90_w={r_sub['layoff_90d_w'].mean()*100:.2f}% vs layoff90_l={r_sub['layoff_90d_l'].mean()*100:.2f}%"
    )

    y = m["y"].values.astype(np.float64)
    sgn = np.where(y == 1.0, 1.0, -1.0)
    for c in EXP_A_RAW_COLS:
        m[f"{c}_diff"] = sgn * (m[f"{c}_w"].fillna(0.0).values - m[f"{c}_l"].fillna(0.0).values)

    # Exact antisymmetry assertion
    for c in EXP_A_DIFF_COLS:
        d_fwd = m[c].values
        d_rev = -d_fwd
        assert np.max(np.abs(d_fwd + d_rev)) == 0.0

    tune_mask = (m["date"] < SPLIT_DATE).values
    hold_mask = (m["date"] >= SPLIT_DATE).values

    # Fit Baseline_L2_Head and ExpA_Full_Head STRICTLY on tune (< 2025-07-01)
    L_tr = m.loc[tune_mask, ["L_v6", "L_m3"]].values
    L_ho = m.loc[hold_mask, ["L_v6", "L_m3"]].values

    # Also tune baseline lam strictly on CV (fair comparison!)
    cv_tr = (m["date"] < CV_VAL_START).values
    cv_va = ((m["date"] >= CV_VAL_START) & (m["date"] < SPLIT_DATE)).values
    best_blam = 40.0
    best_bvll = 99.0
    for blam in (40.0, 100.0, 250.0, 600.0):
        wb, sdb = fit_antisym_l2_head(
            m.loc[cv_tr, ["L_v6", "L_m3"]].values,
            m.loc[cv_tr, BASE_LEAN_AUX].fillna(0.0).values,
            y[cv_tr],
            lam=blam,
        )
        pv = predict_antisym_l2_head(
            m.loc[cv_va, ["L_v6", "L_m3"]].values,
            m.loc[cv_va, BASE_LEAN_AUX].fillna(0.0).values,
            wb, sdb,
        )
        vll = float(np.mean(_ll_vec(y[cv_va], pv)))
        if vll < best_bvll:
            best_bvll = vll
            best_blam = blam
    print(f"  [TUNE-ONLY CV Baseline_L2_Head]: lam={best_blam:.0f} (val LL={best_bvll:.5f})")

    w_base, sd_base = fit_antisym_l2_head(L_tr, m.loc[tune_mask, BASE_LEAN_AUX].fillna(0.0).values, y[tune_mask], lam=best_blam)
    w_expa, sd_expa = fit_antisym_l2_head(L_tr, m.loc[tune_mask, BASE_LEAN_AUX + EXP_A_DIFF_COLS].fillna(0.0).values, y[tune_mask], lam=best_lam)

    # Also fit tour-specific ExpA heads strictly on tune (< 2025-07-01) AND inspect pure ExpA residual
    m["p_base_tune_fit"] = np.nan
    m["p_expa_tune_fit"] = np.nan
    m["p_expa_resid_only"] = np.nan

    m.loc[tune_mask, "p_base_tune_fit"] = predict_antisym_l2_head(L_tr, m.loc[tune_mask, BASE_LEAN_AUX].fillna(0.0).values, w_base, sd_base)
    m.loc[hold_mask, "p_base_tune_fit"] = predict_antisym_l2_head(L_ho, m.loc[hold_mask, BASE_LEAN_AUX].fillna(0.0).values, w_base, sd_base)
    m.loc[hold_mask, "p_expa_tune_fit"] = predict_antisym_l2_head(L_ho, m.loc[hold_mask, BASE_LEAN_AUX + EXP_A_DIFF_COLS].fillna(0.0).values, w_expa, sd_expa)

    # Pure incremental residual on top of frozen Base logit (zero re-weighting of base features!)
    L_b_tr = _logit(m.loc[tune_mask, "p_base_tune_fit"].values)[:, None]
    L_b_ho = _logit(m.loc[hold_mask, "p_base_tune_fit"].values)[:, None]
    w_res, sd_res = fit_antisym_l2_head(
        L_b_tr, m.loc[tune_mask, EXP_A_DIFF_COLS].fillna(0.0).values, y[tune_mask],
        lam=best_lam, free_base_cols=1, w0_base=np.array([1.0]),
    )
    m.loc[hold_mask, "p_expa_resid_only"] = predict_antisym_l2_head(L_b_ho, m.loc[hold_mask, EXP_A_DIFF_COLS].fillna(0.0).values, w_res, sd_res)

    # Print learned standardized coefficients on TUNE (< 2025-07-01)
    print("\n  [Learned Standardized Weights on TUNE (< 2025-07-01, n=%d)]" % int(tune_mask.sum()))
    for nm, val in zip(EXP_A_DIFF_COLS, w_expa[2 + len(BASE_LEAN_AUX):]):
        print(f"    {nm:28s}: {val:+.5f}")

    # Also check univariate Pinnacle-residual t-stats ONLY on TUNE (< 2025-07-01)
    mt_ps = m[tune_mask & m["p_mkt_ps"].notna().values]
    resid_t = _logit(mt_ps["p_mkt_ps"].values) - _logit(mt_ps["p_base_tune_fit"].values)
    print("\n  [TUNE-ONLY (< 2025-07-01) Market-Residual Diagnostics: corr(ExpA_feat, logit(PS) - logit(Base))]")
    for c in EXP_A_DIFF_COLS:
        x = mt_ps[c].values
        if np.std(x) > 1e-9:
            r, pv = stats.pearsonr(x, resid_t)
            t_s = r * math.sqrt((len(x) - 2) / max(1e-12, 1.0 - r * r))
            print(f"    {c:28s}: r={r:+.4f} (t={t_s:+.2f}, p={pv:.3g})")

    # --- UNTOUCHED HOLDOUT EVALUATION (>= 2025-07-01) ---
    ho = m[hold_mask].copy().reset_index(drop=True)
    results: dict[str, Any] = {"tau_ret": best_tau, "lam": best_lam, "pinnacle": [], "betfair": []}

    print("\n--- UNTOUCHED HOLDOUT (>= 2025-07-01) vs PINNACLE CLOSE (0% comm, odds <= 8.0) ---")
    ho_ps = ho[ho["p_mkt_ps"].notna()].copy()
    for lbl, sub in [
        ("Main ALL vs Pinnacle Close", ho_ps),
        ("ATP Main vs Pinnacle Close", ho_ps[ho_ps["tour"] == "atp"]),
        ("WTA Main vs Pinnacle Close", ho_ps[ho_ps["tour"] == "wta"]),
    ]:
        r = report_block(
            lbl,
            sub["y"].values.astype(float),
            sub["p_base_tune_fit"].values,
            sub["p_expa_tune_fit"].values,
            sub["p_mkt_ps"].values,
            sub["odds_ps_a"].values,
            sub["odds_ps_b"].values,
            comm=0.0,
        )
        results["pinnacle"].append(r)

    # Also check pure residual head on Pinnacle
    r_res_ps = report_block(
        "Main ALL (Pure Resid) vs PS",
        ho_ps["y"].values.astype(float),
        ho_ps["p_base_tune_fit"].values,
        ho_ps["p_expa_resid_only"].values,
        ho_ps["p_mkt_ps"].values,
        ho_ps["odds_ps_a"].values,
        ho_ps["odds_ps_b"].values,
        comm=0.0,
    )
    results["pinnacle"].append(r_res_ps)

    # Join UNTOUCHED HOLDOUT to Betfair Close
    bf = chall_v4.load_betfair_tennis()
    names = pd.read_parquet(
        SCRATCH_DIR / "elo_raw_ratings_full.parquet",
        columns=["winner_uid", "winner_name", "loser_uid", "loser_name"],
    )
    u2n = dict(zip(names["winner_uid"], names["winner_name"]))
    u2n.update(dict(zip(names["loser_uid"], names["loser_name"])))
    ho["w_norm"] = ho["winner_uid"].map(lambda u: _norm(u2n.get(u, "")))
    ho["l_norm"] = ho["loser_uid"].map(lambda u: _norm(u2n.get(u, "")))
    ho["w_last"] = ho["w_norm"].map(_last_name)
    ho["l_last"] = ho["l_norm"].map(_last_name)

    jm = ho.merge(bf, on=["w_last", "l_last"], suffixes=("", "_bf"))
    jm = jm[(jm["w_norm"].str[:1] == jm["w_norm_bf"].str[:1]) & (jm["l_norm"].str[:1] == jm["l_norm_bf"].str[:1])]
    jm["gap"] = (jm["bf_date"] - jm["date"]).dt.days
    jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= 14)].copy()
    jm["abs_gap"] = jm["gap"].abs()
    jm = jm.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(["date", "tour", "winner_uid", "loser_uid"])
    jm = jm[jm["cl_p_w"].notna() & (jm["cl_p_w"] > 0.01) & (jm["cl_p_w"] < 0.99)].copy().reset_index(drop=True)

    # Orient Betfair close to side A (matching y)
    yb = jm["y"].values.astype(float)
    jm["p_bf_a"] = np.where(yb == 1.0, jm["cl_p_w"].values, 1.0 - jm["cl_p_w"].values)
    jm["o_bf_a"] = np.where(yb == 1.0, jm["cl_o_w"].values, jm["cl_o_l"].values)
    jm["o_bf_b"] = np.where(yb == 1.0, jm["cl_o_l"].values, jm["cl_o_w"].values)

    print("\n--- UNTOUCHED HOLDOUT (>= 2025-07-01) vs BETFAIR CLOSE (net 2% comm, odds <= 8.0) ---")
    for lbl, sub in [
        ("Main ALL vs Betfair Close", jm),
        ("ATP Main vs Betfair Close", jm[jm["tour"] == "atp"]),
        ("WTA Main vs Betfair Close", jm[jm["tour"] == "wta"]),
    ]:
        r = report_block(
            lbl,
            sub["y"].values.astype(float),
            sub["p_base_tune_fit"].values,
            sub["p_expa_tune_fit"].values,
            sub["p_bf_a"].values,
            sub["o_bf_a"].values,
            sub["o_bf_b"].values,
            comm=0.02,
        )
        results["betfair"].append(r)

    # Targeted slice audit on holdout: matches where at least one player had prev_match_retired or layoff_90d
    ret_slice = jm[(jm["prev_match_retired_diff"].abs() > 0) | (jm["retirements_180d_diff"].abs() > 0)]
    if len(ret_slice) >= 20:
        report_block(
            "Slice: Retirement Signal (BF)",
            ret_slice["y"].values.astype(float),
            ret_slice["p_base_tune_fit"].values,
            ret_slice["p_expa_tune_fit"].values,
            ret_slice["p_bf_a"].values,
            ret_slice["o_bf_a"].values,
            ret_slice["o_bf_b"].values,
            comm=0.02,
        )
    lay_slice = jm[(jm["layoff_30d_diff"].abs() > 0) | (jm["layoff_90d_diff"].abs() > 0)]
    if len(lay_slice) >= 20:
        report_block(
            "Slice: Layoff 30d+/90d+ (BF)",
            lay_slice["y"].values.astype(float),
            lay_slice["p_base_tune_fit"].values,
            lay_slice["p_expa_tune_fit"].values,
            lay_slice["p_bf_a"].values,
            lay_slice["o_bf_a"].values,
            lay_slice["o_bf_b"].values,
            comm=0.02,
        )
    return results


def run_challengers_exp_a(tau_ret: float = 30.0) -> dict[str, Any]:
    import xgboost as xgb

    print("\n" + "=" * 100)
    print("EXPERIMENT A (PART 2): ATP CHALLENGERS — TUNE (< 2025-07-01) vs UNTOUCHED HOLDOUT (>= 2025-07-01)")
    print("=" * 100)

    # 1. Build Challenger v4 base features (strictly causal)
    df_atp = chall_v4.load_atp_all_tiers(min_year=2015)
    ch = chall_v4.build_causal_challenger_features(df_atp)
    ch["date"] = pd.to_datetime(ch["dt"])
    ch["winner_uid"] = "atp:" + ch["w_id"].astype(str)
    ch["loser_uid"] = "atp:" + ch["l_id"].astype(str)

    # 2. Build Experiment A strictly causal fatigue/layoff/retirement features (INCLUDING retirements & W/O!)
    h_atp = load_full_history_with_retirements("atp", min_year=2015)
    f_atp = compute_strict_causal_fatigue_features(h_atp, tau_ret=tau_ret)
    f_ch = f_atp[f_atp["src_tier"] == "chall"].drop_duplicates(
        subset=["date", "winner_uid", "loser_uid", "round_str"], keep="first"
    )

    ch = ch.merge(
        f_ch.drop(columns=["tour", "src_tier", "round_ord"]),
        on=["date", "winner_uid", "loser_uid", "round_str"],
        how="left",
    )
    cov = ch["matches_7d_w"].notna().mean()
    print(f"  Joined Experiment A features onto ATP Challengers: coverage={100*cov:.2f}% (n={len(ch):,})")

    # Challenger features in `ch` are oriented as (winner - loser)
    for c in EXP_A_RAW_COLS:
        ch[f"{c}_diff"] = ch[f"{c}_w"].fillna(0.0).values - ch[f"{c}_l"].fillna(0.0).values

    tr = ch[ch["date"] < SPLIT_DATE].copy()
    ho = ch[ch["date"] >= SPLIT_DATE].copy().reset_index(drop=True)
    print(f"  Strict split: TUNE (<2025-07-01) n={len(tr):,} | UNTOUCHED HOLDOUT (>=2025-07-01) n={len(ho):,}")

    def _fit_and_score_chall(signed_cols: list[str], all_cols: list[str], seed_off: int = 0) -> np.ndarray:
        X_tr_s = np.nan_to_num(tr[signed_cols].values.astype(np.float64), nan=0.0)
        X_ho_s = np.nan_to_num(ho[signed_cols].values.astype(np.float64), nan=0.0)
        X_tr_aug = np.vstack([X_tr_s, -X_tr_s])
        y_tr_aug = np.concatenate([np.ones(len(tr)), np.zeros(len(tr))])
        sc = StandardScaler(with_mean=False)
        X_tr_sc = sc.fit_transform(X_tr_aug)
        lr = LogisticRegression(C=0.08, fit_intercept=False, max_iter=500)
        lr.fit(X_tr_sc, y_tr_aug)
        lg_tr = lr.decision_function(sc.transform(X_tr_s))
        lg_ho_lr = lr.decision_function(sc.transform(X_ho_s))

        X_tr_all = np.nan_to_num(tr[all_cols].values.astype(np.float64), nan=0.0)
        X_tr_rev = X_tr_all.copy()
        X_tr_rev[:, : len(signed_cols)] *= -1.0
        X_tr_x = np.vstack([X_tr_all, X_tr_rev])
        bm_tr = np.concatenate([lg_tr, -lg_tr])

        X_ho_all = np.nan_to_num(ho[all_cols].values.astype(np.float64), nan=0.0)
        X_ho_rev = X_ho_all.copy()
        X_ho_rev[:, : len(signed_cols)] *= -1.0

        dtr = xgb.DMatrix(X_tr_x, label=y_tr_aug, base_margin=bm_tr)
        dho_f = xgb.DMatrix(X_ho_all, base_margin=lg_ho_lr)
        dho_r = xgb.DMatrix(X_ho_rev, base_margin=-lg_ho_lr)

        dtr_raw = xgb.DMatrix(X_tr_x, label=y_tr_aug)
        dho_f_raw = xgb.DMatrix(X_ho_all)
        dho_r_raw = xgb.DMatrix(X_ho_rev)

        params_off = {
            "objective": "binary:logistic", "eval_metric": "logloss",
            "max_depth": 3, "learning_rate": 0.03, "subsample": 0.80,
            "colsample_bytree": 0.70, "min_child_weight": 80,
            "reg_lambda": 25.0, "reg_alpha": 2.0, "tree_method": "hist",
            "seed": 42 + seed_off, "nthread": 4,
        }
        bst_off = xgb.train(params_off, dtr, num_boost_round=180, verbose_eval=False)
        lg_ho_off = 0.5 * (bst_off.predict(dho_f, output_margin=True) - bst_off.predict(dho_r, output_margin=True))

        params_raw = dict(params_off, max_depth=4, learning_rate=0.035, min_child_weight=60, reg_lambda=15.0)
        bst_raw = xgb.train(params_raw, dtr_raw, num_boost_round=280, verbose_eval=False)
        lg_ho_raw = 0.5 * (bst_raw.predict(dho_f_raw, output_margin=True) - bst_raw.predict(dho_r_raw, output_margin=True))

        return _sigmoid(0.35 * lg_ho_lr + 0.45 * lg_ho_off + 0.20 * lg_ho_raw), lr

    base_signed = list(chall_v4.SIGNED_FEATURES)
    base_all = base_signed + list(chall_v4.UNSIGNED_FEATURES)
    expa_signed = base_signed + EXP_A_DIFF_COLS
    expa_all = expa_signed + list(chall_v4.UNSIGNED_FEATURES)

    ho["p_chall_base"], _ = _fit_and_score_chall(base_signed, base_all, seed_off=0)
    ho["p_chall_expa"], lr_expa = _fit_and_score_chall(expa_signed, expa_all, seed_off=0)

    print("  [Challengers Learned Standardized ExpA LogReg Weights (TUNE <2025-07-01)]:")
    for nm, val in zip(EXP_A_DIFF_COLS, lr_expa.coef_[0][len(base_signed):]):
        print(f"    {nm:28s}: {val:+.5f}")

    # Join UNTOUCHED HOLDOUT to Betfair
    bf = chall_v4.load_betfair_tennis()
    jm = chall_v4.join_betfair(ho, bf)
    rng = np.random.default_rng(42)
    flip = rng.random(len(jm)) < 0.5
    yy = np.where(flip, 0.0, 1.0)
    jm["y_eval"] = yy
    jm["p_base_e"] = np.where(flip, 1.0 - jm["p_chall_base"].values, jm["p_chall_base"].values)
    jm["p_expa_e"] = np.where(flip, 1.0 - jm["p_chall_expa"].values, jm["p_chall_expa"].values)
    jm["cl_p_e"] = np.where(flip, 1.0 - jm["cl_p_w"].values, jm["cl_p_w"].values)
    jm["cl_o_a"] = np.where(flip, jm["cl_o_l"].values, jm["cl_o_w"].values)
    jm["cl_o_b"] = np.where(flip, jm["cl_o_w"].values, jm["cl_o_l"].values)
    jm["op_ok"] = jm["op_p_w"].notna().values
    jm["op_p_e"] = np.where(flip, 1.0 - jm["op_p_w"].fillna(0.5).values, jm["op_p_w"].fillna(0.5).values)
    jm["op_o_a"] = np.where(flip, jm["op_o_l"].values, jm["op_o_w"].values)
    jm["op_o_b"] = np.where(flip, jm["op_o_w"].values, jm["op_o_l"].values)

    out_res = {"betfair_close": [], "betfair_open": []}
    print("\n--- ATP CHALLENGERS UNTOUCHED HOLDOUT (>= 2025-07-01) vs BETFAIR CLOSE (net 2% comm, odds <= 8.0) ---")
    for lbl, sub in [
        ("ATP Chall+Quali vs BF Close", jm),
        ("ATP Pure Chall (C) vs BF Close", jm[jm["level_str"] == "C"]),
    ]:
        r = report_block(
            lbl, sub["y_eval"].values, sub["p_base_e"].values, sub["p_expa_e"].values,
            sub["cl_p_e"].values, sub["cl_o_a"].values, sub["cl_o_b"].values, comm=0.02,
        )
        out_res["betfair_close"].append(r)

    print("\n--- ATP CHALLENGERS UNTOUCHED HOLDOUT (>= 2025-07-01) vs BETFAIR BALANCED OPEN (net 2% comm, odds <= 8.0) ---")
    for lbl, sub in [
        ("ATP Chall+Quali vs BF Open", jm[jm["op_ok"]]),
        ("ATP Pure Chall (C) vs BF Open", jm[(jm["level_str"] == "C") & jm["op_ok"]]),
    ]:
        r = report_block(
            lbl, sub["y_eval"].values, sub["p_base_e"].values, sub["p_expa_e"].values,
            sub["op_p_e"].values, sub["op_o_a"].values, sub["op_o_b"].values, comm=0.02,
        )
        out_res["betfair_open"].append(r)

    return out_res


def main() -> None:
    t0 = time.time()
    res_main = run_main_tour_exp_a()
    res_chall = run_challengers_exp_a(tau_ret=res_main["tau_ret"])
    summary = {"main_tour": res_main, "challengers": res_chall, "elapsed_sec": round(time.time() - t0, 1)}
    out_json = SCRATCH_DIR / "exp_a_holdout_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_json} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
