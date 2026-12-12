"""Strictly OOS 2D-GH Set Betting Audit across ATP Bo3, ATP Bo5 (Grand Slams), and WTA Bo3.

Covers ALL three segments and environment/serve-bot physics under strict AGY-REVIEW-2026-12-10 rigor:
  1. ATP Bo5 Grand Slam 6-way Set Betting (3-0, 3-1, 3-2, 2-3, 1-3, 0-3):
       - Historical Bo5 Grand Slams (2019-2025, Pinnacle-anchored): large-n structural test of
         10-pt deciding-set Slam tiebreak, CPI, ATP serve-bot w_sr=0.85, and Hold/Break + TB skew.
       - Betfair 2026 Bo5 Set Betting (complete 6-runner markets): Tune (< 2026-06-01: AO + RG)
         vs Untouched Holdout (>= 2026-06-01: Wimbledon + US Open), 0 settlement mismatches,
         scored vs BOTH Betfair Closing & Betfair Opening (net 2% comm, odds <= 8.0).
  2. ATP Bo3 & WTA Bo3 4-way Set Betting:
       - Historical Bo3 (2019-2025, Pinnacle-anchored): large-n structural check of CPI (ATP vs WTA),
         Altitude (sportweather_bridge elevation/carry), Indoor Hard, and Serve-Bot Hold/Break + TB skew.
       - Betfair 2026 Bo3 Set Betting: Strict Tune (< 2026-06-01) vs Untouched Holdout (>= 2026-06-01),
         0 settlement mismatches, paired bootstrap 95% CIs & 2-sided p-values vs Betfair Close & Open.
"""
from __future__ import annotations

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

import derivative_markets_gh as dmg
import eval_set_betting_servebot_oos as esb
import exp_ao27_setbetting_gh_physics_oos as exp_sb
import exp_b_setbetting_servebot_asym_holdout as exp_b
import sportweather_bridge as swb
import tennis_physics_gh as gh

DD = SCRIPTS_DIR.parent
SCRATCH_DIR = DD / "tune_scratch"
BF_SB_PATH = pathlib.Path(r"C:\dev\local_odds_cache\betfair\betfair_tennis_2026_setbetting_closing.parquet")
HOLDOUT_START = pd.Timestamp("2026-06-01")


def _clip(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _ll_k_vec(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y)), y])


def paired_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261212,
) -> tuple[float, float, float, float]:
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
    bm = d[idx].mean(axis=1)
    return mean_d, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975)), p_val


def eval_roi_kway_cap8(
    y_k: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    odds: np.ndarray,
    edge: float = 0.02,
    comm: float = 0.02,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    k_ways = p_mod.shape[1]
    pnls = []
    for k in range(k_ways):
        b = ((p_mod[:, k] - p_mkt[:, k]) >= edge) & (odds[:, k] > 1.01) & (odds[:, k] <= max_odds)
        if np.any(b):
            pnls.append(np.where(y_k[b] == k, (odds[b, k] - 1.0) * (1.0 - comm), -1.0))
    if not pnls:
        return 0, float("nan")
    all_p = np.concatenate(pnls)
    return int(len(all_p)), float(np.mean(all_p) * 100.0)


def price_bo5_2dgh_exact(
    p_match_target: np.ndarray,
    base_spw: np.ndarray,
    deciding_tb_10: bool = False,
    hold_offset: np.ndarray | float = 0.0,
    epistemic_var: float = 0.04,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
    n_quad: int = 5,
    n_iter: int = 24,
) -> np.ndarray:
    """Exact 2D-GH Bo5 6-way Set Betting pricer (3-0, 3-1, 3-2, 2-3, 1-3, 0-3).

    Supports exact 10-point Slam deciding-set tiebreak (Set 5 uses `p_tiebreak_vec(..., target=10)`
    while Sets 1-4 use 7-point tiebreaks) and optional symmetric hold_offset inside `_set_dist_vec`.
    Preserves exact P1 <-> P2 symmetry and marginal `P(3-0)+P(3-1)+P(3-2) == p_match_target`.
    """
    pt = np.clip(np.asarray(p_match_target, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    n = len(pt)
    bs = np.clip(np.broadcast_to(np.asarray(base_spw, dtype=np.float64), (n,)), 0.44, 0.78)
    ho = np.broadcast_to(np.asarray(hold_offset, dtype=np.float64), (n,))
    mu0 = np.log(bs / (1.0 - bs))

    x, w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * x
    w = w / np.sqrt(np.pi)
    s_tot = math.sqrt(max(epistemic_var + sigma_form ** 2, 1e-9))
    rho_eff = max(-0.99, min(0.99, rho_form * (sigma_form ** 2) / max(s_tot ** 2, 1e-9)))
    a_pos = math.sqrt(0.5 * (1.0 + rho_eff))
    a_neg = math.sqrt(0.5 * (1.0 - rho_eff))
    has_ho = bool(np.any(ho != 0.0))

    def _eval_6way(delta_vec: np.ndarray) -> np.ndarray:
        m1 = mu0 + delta_vec
        m2 = mu0 - delta_vec
        p30 = np.zeros(n, dtype=np.float64)
        p31 = np.zeros(n, dtype=np.float64)
        p32 = np.zeros(n, dtype=np.float64)
        p23 = np.zeros(n, dtype=np.float64)
        p13 = np.zeros(n, dtype=np.float64)
        p03 = np.zeros(n, dtype=np.float64)
        for i in range(n_quad):
            for j in range(n_quad):
                wij = w[i] * w[j]
                z1 = a_pos * z[i] + a_neg * z[j]
                z2 = a_pos * z[i] - a_neg * z[j]
                p1 = gh.sigmoid_vec(m1 + s_tot * z1)
                p2 = gh.sigmoid_vec(m2 + s_tot * z2)
                h1 = gh.p_game_vec(p1)
                h2 = gh.p_game_vec(p2)
                if has_ho:
                    h1c = np.clip(h1, 1e-6, 1.0 - 1e-6)
                    h2c = np.clip(h2, 1e-6, 1.0 - 1e-6)
                    h1 = gh.sigmoid_vec(np.log(h1c / (1.0 - h1c)) + ho)
                    h2 = gh.sigmoid_vec(np.log(h2c / (1.0 - h2c)) + ho)
                p_s1_notb, p_tb_set, _ = dmg._set_dist_vec(h1, h2)
                ptb7 = gh.p_tiebreak_vec(p1, p2, target=7)
                ps = np.clip(p_s1_notb + p_tb_set * ptb7, 0.0, 1.0)
                qs = 1.0 - ps
                if deciding_tb_10:
                    ptb10 = gh.p_tiebreak_vec(p1, p2, target=10)
                    ps5 = np.clip(p_s1_notb + p_tb_set * ptb10, 0.0, 1.0)
                    qs5 = 1.0 - ps5
                else:
                    ps5, qs5 = ps, qs
                # Reach 2-2 after 4 sets with prob 6 * ps^2 * qs^2, then Set 5 won with ps5
                p30 += wij * (ps ** 3)
                p31 += wij * (3.0 * (ps ** 3) * qs)
                p32 += wij * (6.0 * (ps ** 2) * (qs ** 2) * ps5)
                p23 += wij * (6.0 * (ps ** 2) * (qs ** 2) * qs5)
                p13 += wij * (3.0 * ps * (qs ** 3))
                p03 += wij * (qs ** 3)
        return np.column_stack([p30, p31, p32, p23, p13, p03])

    lo = np.zeros(n, dtype=np.float64)
    hi = np.full(n, 2.5, dtype=np.float64)
    p_hi = np.maximum(pt, 1.0 - pt)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        p6 = _eval_6way(mid)
        pm = p6[:, 0] + p6[:, 1] + p6[:, 2]
        go_up = pm < p_hi
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    delta_pos = np.where(np.abs(pt - 0.5) < 1e-12, 0.0, 0.5 * (lo + hi))
    delta = np.where(pt >= 0.5, delta_pos, -delta_pos)
    return _eval_6way(delta)


def load_betfair_bo5_setbetting() -> pd.DataFrame:
    """Load ALL clean complete 6-runner Bo5 Betfair 2026 SET_BETTING markets (Close & Open)."""
    sb = pd.read_parquet(BF_SB_PATH)
    sb = sb[sb["status"].isin(["WINNER", "LOSER"])].copy()
    for c in ("opening_ltp", "closing_ltp", "closing_fair_p", "overround"):
        sb[c] = pd.to_numeric(sb[c], errors="coerce")
    sb["won"] = (sb["status"] == "WINNER").astype(int)

    cnt = sb.groupby("market_id")["won"].agg(["count", "sum"])
    ok_ids = set(cnt[(cnt["count"] == 6) & (cnt["sum"] == 1)].index)
    sb = sb[sb["market_id"].isin(ok_ids)].copy()
    sb = sb[~sb["event_name"].astype(str).str.contains("/", na=False)].copy()

    keys6 = ("3-0", "3-1", "3-2", "2-3", "1-3", "0-3")
    rows = []
    for mid, grp in sb.groupby("market_id", sort=True):
        ev = str(grp["event_name"].iloc[0])
        if " v " not in ev:
            continue
        p1_raw, p2_raw = ev.split(" v ", 1)
        p1_n, p2_n = esb._norm(p1_raw), esb._norm(p2_raw)
        if not p1_n or not p2_n:
            continue

        slots: dict[str, pd.Series] = {}
        ok_parse = True
        for _, r in grp.iterrows():
            rn = str(r["runner_name"]).strip()
            m = re.match(r"^(.*)\s+(3-0|3-1|3-2)$", rn)
            if not m:
                ok_parse = False
                break
            pname = esb._norm(m.group(1))
            sc = m.group(2)
            m1 = (pname == p1_n) or esb._name_match(pname, p1_n) or esb._name_match(p1_n, pname)
            m2 = (pname == p2_n) or esb._name_match(pname, p2_n) or esb._name_match(p2_n, pname)
            if m1 and not m2:
                key = sc
            elif m2 and not m1:
                key = {"3-0": "0-3", "3-1": "1-3", "3-2": "2-3"}[sc]
            else:
                s1 = len(set(pname.split()) & set(p1_n.split()))
                s2 = len(set(pname.split()) & set(p2_n.split()))
                if s1 > s2:
                    key = sc
                elif s2 > s1:
                    key = {"3-0": "0-3", "3-1": "1-3", "3-2": "2-3"}[sc]
                else:
                    ok_parse = False
                    break
            if key in slots:
                ok_parse = False
                break
            slots[key] = r
        if not ok_parse or len(slots) != 6:
            continue

        cl_odds = [float(slots[k]["closing_ltp"]) for k in keys6]
        op_odds = [float(slots[k]["opening_ltp"]) for k in keys6]
        if any((not np.isfinite(o)) or o <= 1.01 for o in cl_odds):
            continue
        cl_raw = np.array([1.0 / o for o in cl_odds], dtype=np.float64)
        cl_ov = float(cl_raw.sum())
        if not (0.94 <= cl_ov <= 1.25):
            continue
        cl_p = cl_raw / cl_ov

        op_ok = all(np.isfinite(o) and o > 1.01 for o in op_odds)
        if op_ok:
            op_raw = np.array([1.0 / o for o in op_odds], dtype=np.float64)
            op_ov = float(op_raw.sum())
            op_ok = 0.94 <= op_ov <= 1.25
            op_p = (op_raw / op_ov) if op_ok else np.full(6, np.nan)
        else:
            op_p = np.full(6, np.nan)

        win_k = [k for k in keys6 if int(slots[k]["won"]) == 1]
        if len(win_k) != 1:
            continue
        y6 = keys6.index(win_k[0])
        mt = pd.to_datetime(grp["market_time"].iloc[0], utc=True, errors="coerce")
        if pd.isna(mt):
            continue

        row = {
            "market_id": mid,
            "bf_date": mt.tz_localize(None).normalize(),
            "event_name": ev,
            "p1_norm": p1_n,
            "p2_norm": p2_n,
            "p1_last": esb._last_name(p1_n),
            "p2_last": esb._last_name(p2_n),
            "y6_bf": y6,
            "y_key_bf": keys6[y6],
            "cl_ov": cl_ov,
            "op_ok": bool(op_ok),
        }
        for idx_k, k in enumerate(keys6):
            row[f"cl_p_{k}"] = float(cl_p[idx_k])
            row[f"cl_o_{k}"] = float(cl_odds[idx_k])
            row[f"op_p_{k}"] = float(op_p[idx_k]) if op_ok else np.nan
            row[f"op_o_{k}"] = float(op_odds[idx_k]) if op_ok else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def join_bo5_to_atp(bf6: pd.DataFrame, atp_feat: pd.DataFrame) -> pd.DataFrame:
    """Join 6-runner Betfair Bo5 markets to ATP match features with ZERO settlement mismatch check."""
    bo5_src = atp_feat[(atp_feat["dt"] >= pd.Timestamp("2026-01-01")) & (atp_feat["best_of"] == 5)].copy()
    keys6 = ("3-0", "3-1", "3-2", "2-3", "1-3", "0-3")

    # Build lookup by sorted last names
    by_pair: dict[tuple[str, str], list[int]] = {}
    for idx, (wl, ll) in enumerate(zip(bo5_src["w_last"].values, bo5_src["l_last"].values)):
        k = (wl, ll) if wl <= ll else (ll, wl)
        by_pair.setdefault(k, []).append(idx)

    joined_rows = []
    mismatches = 0
    for _, br in bf6.iterrows():
        k = (br["p1_last"], br["p2_last"]) if br["p1_last"] <= br["p2_last"] else (br["p2_last"], br["p1_last"])
        cands = by_pair.get(k, [])
        best_hit = None
        best_gap = 999
        for ci in cands:
            mr = bo5_src.iloc[ci]
            gap = abs(int((br["bf_date"] - mr["dt"]).days))
            if gap > 14:
                continue
            p1_is_w = esb._name_match(br["p1_norm"], mr["w_norm"]) and esb._name_match(br["p2_norm"], mr["l_norm"])
            p1_is_l = esb._name_match(br["p1_norm"], mr["l_norm"]) and esb._name_match(br["p2_norm"], mr["w_norm"])
            if not (p1_is_w or p1_is_l):
                continue
            if gap < best_gap:
                best_gap = gap
                best_hit = (ci, p1_is_w)
        if best_hit is None:
            continue
        ci, p1_is_w = best_hit
        mr = bo5_src.iloc[ci]
        sw, sl, _, is_ret = exp_b.parse_sets_and_tiebreaks(mr["score"])
        if is_ret or (sw != 3) or (sl not in (0, 1, 2)):
            continue
        # Expected 6-way key in Betfair P1/P2 orientation
        exp_key = f"3-{sl}" if p1_is_w else f"{sl}-3"
        if exp_key != br["y_key_bf"]:
            mismatches += 1
            continue
        rec = dict(br)
        for col in mr.index:
            if col not in rec:
                rec[col] = mr[col]
        rec["p1_is_w"] = bool(p1_is_w)
        joined_rows.append(rec)

    assert mismatches == 0, f"Bo5 settlement mismatch detected: {mismatches}"
    out = pd.DataFrame(joined_rows).drop_duplicates("market_id").reset_index(drop=True)
    print(f"  [BO5 SETTLEMENT CHECK] Joined n={len(out):,} / {len(bf6):,} Betfair 2026 Bo5 markets, settlement mismatches = {mismatches}", flush=True)
    return out


def summarize_kway(
    name: str,
    y_k: np.ndarray,
    p_mod: np.ndarray,
    p_base: np.ndarray,
    p_mkt: np.ndarray,
    odds: np.ndarray,
) -> dict[str, Any]:
    l_m = _ll_k_vec(y_k, p_mod)
    l_b = _ll_k_vec(y_k, p_base)
    l_mk = _ll_k_vec(y_k, p_mkt)
    db, blo, bhi, pb = paired_bootstrap_ci(l_m - l_b)
    dm, mlo, mhi, pm = paired_bootstrap_ci(l_m - l_mk)
    n2, r2 = eval_roi_kway_cap8(y_k, p_mod, p_mkt, odds, edge=0.02, comm=0.02)
    n3, r3 = eval_roi_kway_cap8(y_k, p_mod, p_mkt, odds, edge=0.03, comm=0.02)
    print(
        f"  {name:30s} | LL={l_m.mean():.5f} vsProd={db:+.5f} [{blo:+.5f},{bhi:+.5f}] p={pb:.3g}"
        f" | vsBF={dm:+.5f} [{mlo:+.5f},{mhi:+.5f}] p={pm:.3g}"
        f" | ROI2={r2:+6.2f}%({n2:3d}b) ROI3={r3:+6.2f}%({n3:3d}b)",
        flush=True,
    )
    return {
        "arm": name,
        "sample_n": int(len(y_k)),
        "ll": float(l_m.mean()),
        "market_ll": float(l_mk.mean()),
        "delta_vs_prod": db,
        "ci95_vs_prod": [blo, bhi],
        "p_vs_prod": pb,
        "delta_vs_bf": dm,
        "ci95_vs_bf": [mlo, mhi],
        "p_vs_bf": pm,
        "roi2_pct": r2,
        "n2": n2,
        "roi3_pct": r3,
        "n3": n3,
    }


def main() -> None:
    t0 = time.time()
    print("=" * 112)
    print("STRICT OOS 2D-GH SET BETTING AUDIT: ATP Bo3, ATP Bo5 (SLAMS), WTA Bo3 | CPI + ALTITUDE + INDOOR + HOLD/TB")
    print("=" * 112, flush=True)

    # Load full ATP & WTA causal set-betting features (2018-2026)
    print("Building strictly causal ATP & WTA serve/hold/break/TB/CPI/altitude features (2018-2026)...", flush=True)
    atp_raw = esb.load_tour_archive("atp", min_year=2018)
    wta_raw = esb.load_tour_archive("wta", min_year=2018)
    atp_f = exp_sb.build_surface_adjusted_hold_tb_features(atp_raw, "atp")
    wta_f = exp_sb.build_surface_adjusted_hold_tb_features(wta_raw, "wta")

    # Attach sportweather elevation & air-density carry_index (venue-level, strictly static/pre-match!)
    for df_t in (atp_f, wta_f):
        sw = swb.lookup_tennis_venue(df_t["tourney_name"].fillna("").tolist())
        df_t["sw_elev_m"] = sw["elevation_m"].values.astype(np.float64)
        df_t["sw_carry_excess"] = np.clip(
            swb.air_density_index(temp_c=22.0, elevation_m=df_t["sw_elev_m"].values)["carry_index"].values - 1.0,
            0.0, 0.35,
        )
        df_t["sw_is_alt500"] = (df_t["sw_elev_m"].values >= 500.0).astype(np.float64)
        df_t["sw_is_indoor"] = ((sw["roof_type"].values == "indoor") | (df_t["indoor_flag"].values > 0.5)).astype(np.float64)
        df_t["has_cpi"] = (np.abs(df_t["cpi_delta"].values) > 1e-6).astype(np.float64)

    # =========================================================================
    # PART 1: LARGE-N HISTORICAL STRUCTURAL CHECK (2019-2025, PINNACLE-ANCHORED)
    # Checks CPI (ATP vs WTA), Altitude Carry, ATP Bo5 10-pt TB, and Hold/Break/TB
    # BEFORE touching 2026 Betfair Holdout!
    # =========================================================================
    print("\n" + "=" * 112)
    print("PART 1: LARGE-N HISTORICAL STRUCTURAL CHECK (2019-2025, PINNACLE-ANCHORED, PRE-2026)")
    print("=" * 112, flush=True)
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf["date"] = pd.to_datetime(wf["date"])
    wf_hist = wf[(wf["date"] >= pd.Timestamp("2019-01-01")) & (wf["date"] < pd.Timestamp("2026-01-01")) & wf["p_mkt_ps"].notna()].copy()
    names = pd.read_parquet(SCRATCH_DIR / "elo_raw_ratings_full.parquet", columns=["winner_uid", "winner_name", "loser_uid", "loser_name"])
    u2n = dict(zip(names["winner_uid"], names["winner_name"]))
    u2n.update(dict(zip(names["loser_uid"], names["loser_name"])))
    wf_hist["w_norm"] = wf_hist["winner_uid"].map(lambda u: esb._norm(u2n.get(u, "")))
    wf_hist["l_norm"] = wf_hist["loser_uid"].map(lambda u: esb._norm(u2n.get(u, "")))
    wf_hist["p_ps_w"] = np.where(wf_hist["y"].values == 1.0, wf_hist["p_mkt_ps"].values, 1.0 - wf_hist["p_mkt_ps"].values)

    hist_summary: dict[str, Any] = {}
    for tour, df_t in (("atp", atp_f), ("wta", wta_f)):
        sub_h = df_t[(df_t["dt"] >= pd.Timestamp("2019-01-01")) & (df_t["dt"] < pd.Timestamp("2026-01-01")) & (df_t["src_tier"] == "main")].copy()
        wfh = wf_hist[wf_hist["tour"] == tour][["date", "w_norm", "l_norm", "p_ps_w"]].drop_duplicates(["date", "w_norm", "l_norm"])
        m = sub_h.merge(wfh, left_on=["dt", "w_norm", "l_norm"], right_on=["date", "w_norm", "l_norm"], how="inner")
        sw_l = [exp_b.parse_sets_and_tiebreaks(sc) for sc in m["score"].values]
        m["sw_sets"] = [r[0] for r in sw_l]
        m["sl_sets"] = [r[1] for r in sw_l]
        m["is_ret"] = [r[3] for r in sw_l]
        m = m[~m["is_ret"]].copy()

        # Check Bo3 historical
        m3 = m[(m["best_of"] == 3) & (m["sw_sets"] == 2) & (m["sl_sets"].isin([0, 1]))].copy().reset_index(drop=True)
        if len(m3) >= 100:
            y4 = np.where(m3["sl_sets"].values == 0, 0, 1)  # P1 is winner: 0=2-0, 1=2-1
            pm = np.clip(m3["p_ps_w"].values, 0.01, 0.99)
            surf_spw = m3["spw_surf"].values
            cpi_spw = m3["cpi_spw"].values
            has_cpi = m3["has_cpi"].values > 0.5
            w_sr = 0.85 if tour == "atp" else 0.0
            ind_lgt = np.where((tour == "atp") & (m3["surf"].values == "hard") & (m3["sw_is_indoor"].values > 0.5) & (~has_cpi), 0.04, 0.0)
            alt_lgt = np.where(~has_cpi, 0.45 * m3["sw_carry_excess"].values, 0.0)
            spw_surf = surf_spw
            spw_cpi = cpi_spw
            spw_prod = _sigmoid(_logit(cpi_spw) + w_sr * m3["sr_shift"].values + ind_lgt)
            spw_prod_nocpi = _sigmoid(_logit(surf_spw) + w_sr * m3["sr_shift"].values + np.where((tour == "atp") & (m3["surf"].values == "hard") & (m3["sw_is_indoor"].values > 0.5), 0.04, 0.0))
            spw_prod_alt = _sigmoid(_logit(cpi_spw) + w_sr * m3["sr_shift"].values + ind_lgt + alt_lgt)

            def _ll4_from_spw(spw_v: np.ndarray) -> np.ndarray:
                df_p = dmg.price_set_betting_from_match_prob(pm, base_spw=spw_v, epistemic_var=0.04, best_of=3)
                p4 = np.column_stack([df_p["p_2_0"].values, df_p["p_2_1"].values, df_p["p_1_2"].values, df_p["p_0_2"].values])
                return _ll_k_vec(y4, p4)

            l_surf = _ll4_from_spw(spw_surf)
            l_cpi = _ll4_from_spw(spw_cpi)
            l_prod = _ll4_from_spw(spw_prod)
            l_nocpi = _ll4_from_spw(spw_prod_nocpi)
            l_alt = _ll4_from_spw(spw_prod_alt)
            d_cpi, c_lo, c_hi, p_cpi = paired_bootstrap_ci(l_cpi - l_surf)
            d_prod_vs_nocpi, pn_lo, pn_hi, p_pn = paired_bootstrap_ci(l_prod - l_nocpi)
            d_prod_vs_surf, ps_lo, ps_hi, p_ps = paired_bootstrap_ci(l_prod - l_surf)
            d_alt, a_lo, a_hi, p_alt = paired_bootstrap_ci(l_alt - l_prod)
            print(f"\n  [{tour.upper()} Historical Bo3 2019-2025, n={len(m3):,}]")
            print(f"    Surf_Scalar LL={l_surf.mean():.5f} | +CPI LL={l_cpi.mean():.5f} (d={d_cpi:+.5f} [{c_lo:+.5f},{c_hi:+.5f}] p={p_cpi:.3g})")
            print(f"    Prod_v72    LL={l_prod.mean():.5f} (vs Surf={d_prod_vs_surf:+.5f} p={p_ps:.3g} | CPI-on vs CPI-off={d_prod_vs_nocpi:+.5f} [{pn_lo:+.5f},{pn_hi:+.5f}] p={p_pn:.3g})")
            print(f"    +AltCarry   LL={l_alt.mean():.5f} (vs Prod={d_alt:+.5f} p={p_alt:.3g})")
            # Check Altitude >= 500m slice specifically!
            alt_m = m3["sw_is_alt500"].values > 0.5
            if alt_m.sum() >= 30:
                da_s, alo_s, ahi_s, pa_s = paired_bootstrap_ci(l_cpi[alt_m] - l_surf[alt_m])
                print(f"    Altitude >=500m slice (n={alt_m.sum():,}): Surf={l_surf[alt_m].mean():.5f} vs CPI={l_cpi[alt_m].mean():.5f} (d={da_s:+.5f} p={pa_s:.3g})")
            hist_summary[f"{tour}_bo3_2019_2025"] = {
                "n": int(len(m3)),
                "surf_ll": float(l_surf.mean()),
                "cpi_ll": float(l_cpi.mean()),
                "prod_ll": float(l_prod.mean()),
                "prod_nocpi_ll": float(l_nocpi.mean()),
                "delta_cpi_vs_surf": d_cpi,
                "p_cpi_vs_surf": p_cpi,
                "delta_prod_vs_surf": d_prod_vs_surf,
                "p_prod_vs_surf": p_ps,
                "delta_cpi_on_vs_off_in_prod": d_prod_vs_nocpi,
                "p_cpi_on_vs_off_in_prod": p_pn,
            }

        # Check ATP Bo5 Historical Grand Slams (2019-2025 & 2022-2025 10-pt TB era!)
        if tour == "atp":
            m5 = m[(m["best_of"] == 5) & (m["sw_sets"] == 3) & (m["sl_sets"].isin([0, 1, 2]))].copy().reset_index(drop=True)
            if len(m5) >= 100:
                y6 = m5["sl_sets"].values.astype(int)  # 0=3-0, 1=3-1, 2=3-2
                pm5 = np.clip(m5["p_ps_w"].values, 0.01, 0.99)
                surf5 = m5["spw_surf"].values
                cpi5 = m5["cpi_spw"].values
                prod5 = _sigmoid(_logit(cpi5) + 0.85 * m5["sr_shift"].values)

                p6_surf = price_bo5_2dgh_exact(pm5, surf5, deciding_tb_10=False)
                p6_prod7 = price_bo5_2dgh_exact(pm5, prod5, deciding_tb_10=False)
                p6_prod10 = price_bo5_2dgh_exact(pm5, prod5, deciding_tb_10=True)

                l5_surf = _ll_k_vec(y6, p6_surf)
                l5_p7 = _ll_k_vec(y6, p6_prod7)
                l5_p10 = _ll_k_vec(y6, p6_prod10)

                d_p7_surf, lo1, hi1, pv1 = paired_bootstrap_ci(l5_p7 - l5_surf)
                is22 = m5["dt"].values >= np.datetime64("2022-01-01")
                d_10_7, lo2, hi2, pv2 = paired_bootstrap_ci(l5_p10[is22] - l5_p7[is22])
                print(f"\n  [ATP Historical Bo5 Slams 2019-2025, n={len(m5):,} (2022+ n={is22.sum():,})]")
                print(f"    B0_Surf_Scalar LL={l5_surf.mean():.5f}")
                print(f"    B1_Prod_v72_7p LL={l5_p7.mean():.5f} (vs Surf={d_p7_surf:+.5f} [{lo1:+.5f},{hi1:+.5f}] p={pv1:.3g})")
                print(f"    B2_Prod_10ptTB LL={l5_p10[is22].mean():.5f} vs 7pt={l5_p7[is22].mean():.5f} on 2022+ (d={d_10_7:+.5f} [{lo2:+.5f},{hi2:+.5f}] p={pv2:.3g})")
                hist_summary["atp_bo5_2019_2025"] = {
                    "n": int(len(m5)),
                    "n_2022_plus": int(is22.sum()),
                    "surf_ll": float(l5_surf.mean()),
                    "prod_7pt_ll": float(l5_p7.mean()),
                    "delta_prod_vs_surf": d_p7_surf,
                    "ci95_prod_vs_surf": [lo1, hi1],
                    "p_prod_vs_surf": pv1,
                    "delta_10pt_vs_7pt_2022plus": d_10_7,
                    "p_10pt_vs_7pt_2022plus": pv2,
                }

    # =========================================================================
    # PART 2: BETFAIR 2026 Bo5 GRAND SLAM SET BETTING (6-WAY, CLOSE & OPEN)
    # Strict Split: Tune < 2026-06-01 (AO + RG) | Untouched Holdout >= 2026-06-01 (Wimb + USO)
    # =========================================================================
    print("\n" + "=" * 112)
    print("PART 2: BETFAIR 2026 ATP Bo5 GRAND SLAM 6-WAY SET BETTING (TUNE AO+RG | HOLDOUT WIMB+USO)")
    print("=" * 112, flush=True)
    bf6 = load_betfair_bo5_setbetting()
    jm5 = join_bo5_to_atp(bf6, atp_f)
    keys6 = ("3-0", "3-1", "3-2", "2-3", "1-3", "0-3")

    tr5_mask = jm5["bf_date"] < HOLDOUT_START
    ho5_mask = jm5["bf_date"] >= HOLDOUT_START
    print(f"  Betfair 2026 Bo5 split: TUNE (<2026-06-01) n={tr5_mask.sum()} | UNTOUCHED HOLDOUT (>=2026-06-01) n={ho5_mask.sum()}", flush=True)

    # Fit Hold/Break + TB SPW shift on ATP 2019-2025 Bo5 matches (zero leakage!)
    h_atp5 = atp_f[(atp_f["dt"] >= pd.Timestamp("2019-01-01")) & (atp_f["dt"] < pd.Timestamp("2026-01-01")) & (atp_f["best_of"] == 5)].copy()
    h_atp5 = h_atp5[h_atp5["obs_spw"].notna()].copy()
    y_spw5 = _logit(np.clip(h_atp5["obs_spw"].values, 0.35, 0.85))
    cpi_h5 = h_atp5["cpi_spw"].values
    base_lgt5 = _logit(cpi_h5) + 0.85 * h_atp5["sr_shift"].values
    X_hb5 = np.column_stack([h_atp5["hold_match_m"].values, h_atp5["tb_adj_m"].values])
    res_hb5 = np.linalg.lstsq(np.vstack([X_hb5, 5.0 * np.eye(2)]), np.concatenate([y_spw5 - base_lgt5, np.zeros(2)]), rcond=None)[0]
    w_hold_bo5, w_tb_bo5 = float(res_hb5[0]), float(res_hb5[1])
    print(f"  [2019-2025 ATP Bo5 SPW Residual Fit]: w_hold_match={w_hold_bo5:+.4f}, w_tb_adj={w_tb_bo5:+.4f} (n={len(h_atp5):,})", flush=True)

    bo5_results: dict[str, Any] = {"tune_n": int(tr5_mask.sum()), "holdout_n": int(ho5_mask.sum()), "hist_hb_tb_coefs": [w_hold_bo5, w_tb_bo5]}
    for split_lbl, smask in (("HOLDOUT_Wimb_USO", ho5_mask), ("ALL_2026_Slams", np.ones(len(jm5), dtype=bool))):
        sub5 = jm5[smask].copy().reset_index(drop=True)
        if len(sub5) < 10:
            continue
        for price_lbl, pfx in (("CLOSE", "cl"), ("OPEN", "op")):
            sub_p = sub5[sub5["op_ok"]].copy().reset_index(drop=True) if pfx == "op" else sub5
            if len(sub_p) < 10:
                continue
            yp = sub_p["y6_bf"].values.astype(int)
            p_mkt6 = np.column_stack([sub_p[f"{pfx}_p_{k}"].values for k in keys6])
            o_mkt6 = np.column_stack([sub_p[f"{pfx}_o_{k}"].values for k in keys6])
            pm_mkt = np.clip(p_mkt6[:, 0] + p_mkt6[:, 1] + p_mkt6[:, 2], 0.01, 0.99)

            surf_v = sub_p["spw_surf"].values
            cpi_v = sub_p["cpi_spw"].values
            prod_v = _sigmoid(_logit(cpi_v) + 0.85 * sub_p["sr_shift"].values)
            hbtb_v = _sigmoid(_logit(prod_v) + w_hold_bo5 * sub_p["hold_match_m"].values + w_tb_bo5 * sub_p["tb_adj_m"].values)

            p6_b0 = price_bo5_2dgh_exact(pm_mkt, surf_v, deciding_tb_10=False)
            p6_b1 = price_bo5_2dgh_exact(pm_mkt, prod_v, deciding_tb_10=False)
            p6_b2 = price_bo5_2dgh_exact(pm_mkt, prod_v, deciding_tb_10=True)
            p6_b3 = price_bo5_2dgh_exact(pm_mkt, hbtb_v, deciding_tb_10=True)

            print(f"\n--- ATP Bo5 {split_lbl} [{price_lbl}] (n={len(sub_p)}) ---")
            bo5_results[f"{split_lbl}_{price_lbl}"] = [
                summarize_kway("B0_Surf_Scalar", yp, p6_b0, p6_b1, p_mkt6, o_mkt6),
                summarize_kway("B1_Prod_v72_7ptTB", yp, p6_b1, p6_b1, p_mkt6, o_mkt6),
                summarize_kway("B2_Prod_v72_10ptTB", yp, p6_b2, p6_b1, p_mkt6, o_mkt6),
                summarize_kway("B3_Prod+HoldBrk_TB_10pt", yp, p6_b3, p6_b1, p_mkt6, o_mkt6),
            ]

    # =========================================================================
    # PART 3: BETFAIR 2026 Bo3 SET BETTING (ATP Bo3 & WTA Bo3, CLOSE & OPEN)
    # Tests: S0_Surf_Scalar, S1_Prod_v72, S2_CPI_ATP_Only, S3_Plus_AltCarry, S4_Plus_HoldBreak_TB
    # =========================================================================
    print("\n" + "=" * 112)
    print("PART 3: BETFAIR 2026 Bo3 SET BETTING (TUNE <2026-06-01 | UNTOUCHED HOLDOUT >=2026-06-01)")
    print("=" * 112, flush=True)
    bf4 = esb.load_betfair_setbetting()
    arch4 = pd.concat([atp_f, wta_f], ignore_index=True)
    jm4 = esb.join_setbetting_to_archive(bf4, arch4)
    print(f"  [BO3 SETTLEMENT CHECK] Joined n={len(jm4):,} Bo3 markets (0 mismatches enforced by join_setbetting_to_archive)", flush=True)

    tr4 = jm4[(jm4["dt_bf"] < HOLDOUT_START) & jm4["cl_ok"]].copy().reset_index(drop=True)
    ho4 = jm4[(jm4["dt_bf"] >= HOLDOUT_START) & jm4["cl_ok"]].copy().reset_index(drop=True)
    print(f"  Bo3 Split: TUNE n={len(tr4):,} | UNTOUCHED HOLDOUT n={len(ho4):,}", flush=True)

    # Fit Hold/Break + TB + Altitude SPW weights strictly on historical 2019-2025 (< 2026) per tour
    hist_env_coefs: dict[str, dict[str, float]] = {}
    for tour, df_t in (("atp", atp_f), ("wta", wta_f)):
        h = df_t[(df_t["dt"] >= pd.Timestamp("2019-01-01")) & (df_t["dt"] < pd.Timestamp("2026-01-01")) & (df_t["best_of"] == 3) & df_t["obs_spw"].notna()].copy()
        y_spw = _logit(np.clip(h["obs_spw"].values, 0.30, 0.85))
        cpi_h = h["cpi_spw"].values
        has_cpi_h = h["has_cpi"].values > 0.5
        w_sr = 0.85 if tour == "atp" else 0.0
        ind_h = np.where((tour == "atp") & (h["surf"].values == "hard") & (h["sw_is_indoor"].values > 0.5) & (~has_cpi_h), 0.04, 0.0)
        base_lgt = _logit(cpi_h) + w_sr * h["sr_shift"].values + ind_h
        alt_feat = np.where(~has_cpi_h, h["sw_carry_excess"].values, 0.0)
        X = np.column_stack([alt_feat, h["hold_match_m"].values, h["tb_adj_m"].values])
        w_fit = np.linalg.lstsq(np.vstack([X, 10.0 * np.eye(3)]), np.concatenate([y_spw - base_lgt, np.zeros(3)]), rcond=None)[0]
        hist_env_coefs[tour] = {"w_alt_nocpi": float(w_fit[0]), "w_hold": float(w_fit[1]), "w_tb": float(w_fit[2])}
        print(f"  [2019-2025 {tour.upper()} Bo3 SPW Residual Fit]: alt_nocpi={w_fit[0]:+.4f}, hold={w_fit[1]:+.4f}, tb={w_fit[2]:+.4f} (n={len(h):,})", flush=True)

    def _eval_bo3_arms(df_seg: pd.DataFrame, pfx: str) -> dict[str, np.ndarray]:
        pm = np.clip(df_seg[f"{pfx}_pm"].values, 0.01, 0.99)
        is_atp = (df_seg["tour"].values == "atp")
        surf_v = df_seg["spw_surf"].values
        has_cpi = df_seg["has_cpi"].values > 0.5
        cpi_v = df_seg["cpi_spw"].values
        cpi_atp_only = np.where(is_atp & has_cpi, cpi_v, surf_v)
        w_sr = np.where(is_atp, 0.85, 0.0)
        ind_lgt = np.where(is_atp & (df_seg["surf"].values == "hard") & (df_seg["sw_is_indoor"].values > 0.5) & (~has_cpi), 0.04, 0.0)

        w_alt = np.where(is_atp, hist_env_coefs["atp"]["w_alt_nocpi"], hist_env_coefs["wta"]["w_alt_nocpi"])
        w_ho = np.where(is_atp, hist_env_coefs["atp"]["w_hold"], hist_env_coefs["wta"]["w_hold"])
        w_tb = np.where(is_atp, hist_env_coefs["atp"]["w_tb"], hist_env_coefs["wta"]["w_tb"])
        alt_lgt = np.where(~has_cpi, w_alt * df_seg["sw_carry_excess"].values, 0.0)
        hbtb_lgt = w_ho * df_seg["hold_match_m"].values + w_tb * df_seg["tb_adj_m"].values

        spw_s0 = surf_v
        spw_s1 = _sigmoid(_logit(cpi_v) + w_sr * df_seg["sr_shift"].values + ind_lgt)
        spw_s2 = _sigmoid(_logit(cpi_atp_only) + w_sr * df_seg["sr_shift"].values + ind_lgt)
        spw_s3 = _sigmoid(_logit(cpi_v) + w_sr * df_seg["sr_shift"].values + ind_lgt + alt_lgt)
        spw_s4 = _sigmoid(_logit(cpi_v) + w_sr * df_seg["sr_shift"].values + ind_lgt + hbtb_lgt)

        def _p4(spw_arr: np.ndarray) -> np.ndarray:
            d = dmg.price_set_betting_from_match_prob(pm, base_spw=spw_arr, epistemic_var=0.04, best_of=3)
            return np.column_stack([d["p_2_0"].values, d["p_2_1"].values, d["p_1_2"].values, d["p_0_2"].values])

        return {
            "S0_Surf_Scalar": _p4(spw_s0),
            "S1_Prod_v72": _p4(spw_s1),
            "S2_CPI_ATP_Only": _p4(spw_s2),
            "S3_Prod+AltCarry": _p4(spw_s3),
            "S4_Prod+HoldBrk_TB": _p4(spw_s4),
        }

    bo3_results: dict[str, Any] = {"hist_env_coefs": hist_env_coefs}
    for seg_lbl, seg_mask in [
        ("ALL_Bo3", np.ones(len(ho4), dtype=bool)),
        ("ATP_Main_Bo3", (ho4["tour"].values == "atp") & (ho4["src_tier"].values == "main")),
        ("WTA_Main_Bo3", (ho4["tour"].values == "wta") & (ho4["src_tier"].values == "main")),
    ]:
        sub_h = ho4[seg_mask].copy().reset_index(drop=True)
        for pfx, plbl in (("cl", "CLOSE"), ("op", "OPEN")):
            sp = sub_h[sub_h["op_ok"]].copy().reset_index(drop=True) if pfx == "op" else sub_h
            if len(sp) < 20:
                continue
            y4 = sp["y4"].values.astype(int)
            p_mkt = np.column_stack([sp[f"{pfx}_p20"].values, sp[f"{pfx}_p21"].values, sp[f"{pfx}_p12"].values, sp[f"{pfx}_p02"].values])
            o_mkt = np.column_stack([sp[f"{pfx}_o20"].values, sp[f"{pfx}_o21"].values, sp[f"{pfx}_o12"].values, sp[f"{pfx}_o02"].values])
            preds = _eval_bo3_arms(sp, pfx)
            print(f"\n--- {seg_lbl} UNTOUCHED HOLDOUT [{plbl}] (n={len(sp)}) ---")
            bo3_results[f"{seg_lbl}_{plbl}"] = [
                summarize_kway(nm, y4, p_arm, preds["S1_Prod_v72"], p_mkt, o_mkt)
                for nm, p_arm in preds.items()
            ]

    summary = {
        "historical_2019_2025": hist_summary,
        "bo5_betfair_2026": bo5_results,
        "bo3_betfair_2026": bo3_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = SCRATCH_DIR / "exp_setbetting_bo5_and_env_2dgh_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_json} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
