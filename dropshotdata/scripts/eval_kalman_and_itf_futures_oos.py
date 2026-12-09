"""Online Adaptive State-Space Kalman Filter Transfer to Tennis + On-Disk ITF Futures (ATP & WTA).

Tests two high-leverage cross-domain hypotheses strictly out-of-sample against Betfair Exchange
Balanced Opening (`0.98 <= ov <= 1.10`) and Closing (`2023-2026`) odds:
  1. Cross-Domain Transfer from Darts: Does a layoff-adaptive Kalman skill filter
     (where uncertainty `P_t = P_{t-1} + q_day * dt_days` inflates during injury/off-season
     layoffs, using logistic Elo-Kalman + surface state updates) improve ATP Tour, WTA Tour,
     ATP Challengers, and WTA 125/Quali/ITF vs standard fixed-K Elo?
  2. ITF Futures Archive (`atp_matches_futures_2018..2026.csv` & `wta_matches_qual_itf_2018..2026.csv`):
     Does feeding 126k+ ATP ITF Futures and 217k+ WTA 125/Quali/ITF matches close the lower-tier
     blind spot strictly OOS vs Betfair Balanced Open & Close?
"""
from __future__ import annotations

import math
import pathlib
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

RAW_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw\github")
BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4,
    "ER": 5, "RR": 6,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}
WTA_CHALL_QUALI_LEVELS = {"C", "I", "G", "P", "PM", "W"}


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _last_name(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def _ll(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(_ll_vec(y, p)))


def _paired_pval(d: np.ndarray) -> float:
    if len(d) < 5:
        return float("nan")
    sd = float(np.std(d, ddof=1))
    if sd <= 1e-12:
        return 1.0
    t = float(np.mean(d)) / (sd / math.sqrt(len(d)))
    return float(2.0 * (1.0 - stats.norm.cdf(abs(t))))


def load_sackmann_matches(
    tour: str,
    include_chall: bool = False,
    include_futures: bool = False,
    min_year: int = 2018,
) -> pd.DataFrame:
    t_dir = RAW_DIR / tour
    use_cols = {
        "tourney_date", "tourney_name", "tourney_level", "surface",
        "winner_id", "winner_name", "loser_id", "loser_name",
        "score", "round", "match_num",
    }
    parts: list[pd.DataFrame] = []

    for yr in range(min_year, 2027):
        p_main = t_dir / f"{tour}_matches_{yr}.csv"
        if p_main.exists():
            try:
                d = pd.read_csv(p_main, usecols=lambda c: c in use_cols, low_memory=False)
                if not d.empty:
                    d["src_tier"] = "main"
                    d["sub_tier"] = "main"
                    parts.append(d)
            except Exception:
                pass

        if tour == "wta":
            # WTA stores WTA 125 ('C'), Tour Qualifiers ('I','G','P','PM','W'), AND ITF ('15'..'100')
            # inside `wta_matches_qual_itf_{yr}.csv`.
            if include_chall or include_futures:
                p_qi = t_dir / f"wta_matches_qual_itf_{yr}.csv"
                if p_qi.exists():
                    try:
                        d = pd.read_csv(p_qi, usecols=lambda c: c in use_cols, low_memory=False)
                        if not d.empty:
                            lv = d["tourney_level"].astype(str).str.strip().str.upper()
                            is_cq = lv.isin(WTA_CHALL_QUALI_LEVELS)
                            d["src_tier"] = np.where(is_cq, "chall", "futures")
                            d["sub_tier"] = np.where(lv == "C", "wta125", np.where(is_cq, "quali", "itf"))
                            keep_tiers = set()
                            if include_chall:
                                keep_tiers.add("chall")
                            if include_futures:
                                keep_tiers.add("futures")
                            d = d[d["src_tier"].isin(keep_tiers)].copy()
                            if not d.empty:
                                parts.append(d)
                    except Exception:
                        pass
        else:
            if include_chall:
                p_ch = t_dir / f"{tour}_matches_qual_chall_{yr}.csv"
                if p_ch.exists():
                    try:
                        d = pd.read_csv(p_ch, usecols=lambda c: c in use_cols, low_memory=False)
                        if not d.empty:
                            lv = d["tourney_level"].astype(str).str.strip().str.upper()
                            d["src_tier"] = "chall"
                            d["sub_tier"] = np.where(lv == "C", "chall", "quali")
                            parts.append(d)
                    except Exception:
                        pass
            if include_futures:
                p_fu = t_dir / f"{tour}_matches_futures_{yr}.csv"
                if p_fu.exists():
                    try:
                        d = pd.read_csv(p_fu, usecols=lambda c: c in use_cols, low_memory=False)
                        if not d.empty:
                            d["src_tier"] = "futures"
                            d["sub_tier"] = "itf"
                            parts.append(d)
                    except Exception:
                        pass

    df = pd.concat(parts, ignore_index=True)
    df["dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["dt", "winner_name", "loser_name"]).copy()
    # Skip walkovers / defaults
    df = df[~df["score"].astype(str).str.upper().str.contains("W/O|DEF", na=False)].copy()
    df["surf"] = df["surface"].fillna("Hard").astype(str).str.lower().map(
        lambda s: "clay" if "clay" in s else ("grass" if "grass" in s else "hard")
    )
    df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["w_norm"] = df["winner_name"].map(_norm)
    df["l_norm"] = df["loser_name"].map(_norm)
    df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper()
    df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(int)
    df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(int)
    # Deduplicate any cross-file duplicates (prefer main > chall > futures)
    tier_prio = {"main": 0, "chall": 1, "futures": 2}
    df["_tp"] = df["src_tier"].map(tier_prio).fillna(3)
    df = df.sort_values(["dt", "tourney_name", "round_ord", "mnum", "_tp"])
    df = df.drop_duplicates(subset=["dt", "w_id", "l_id", "round_str"], keep="first")
    df = df.drop(columns=["_tp"]).reset_index(drop=True)
    return df


def run_elo_and_kalman(
    df: pd.DataFrame,
    q_day: float = 0.00055,
    q_match: float = 0.008,
    p0: float = 0.65,
    k_elo: float = 24.0,
) -> pd.DataFrame:
    """Strictly causal single-pass Fixed-K Elo AND Online Layoff-Adaptive Kalman Filter (overall + surface)."""
    # Tier initial priors (on log-odds scale for Kalman, Elo points for Elo)
    prior_kal = {"main": 0.40, "chall": -0.25, "futures": -0.95}
    prior_elo = {"main": 1560.0, "chall": 1460.0, "futures": 1350.0}

    elo_o: dict[str, float] = {}
    elo_s: dict[tuple[str, str], float] = {}

    kal_mu: dict[str, float] = {}
    kal_p: dict[str, float] = {}
    kal_d: dict[str, int] = {}
    kal_smu: dict[tuple[str, str], float] = {}

    n = len(df)
    p_elo_arr = np.empty(n, dtype=np.float64)
    p_kal_arr = np.empty(n, dtype=np.float64)
    sd_sum_arr = np.empty(n, dtype=np.float64)
    seen_both = np.zeros(n, dtype=bool)

    dts = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days.values
    wids = df["w_id"].values
    lids = df["l_id"].values
    surfs = df["surf"].values
    tiers = df["src_tier"].values

    for i in range(n):
        w, l, s, t, d = wids[i], lids[i], surfs[i], tiers[i], int(dts[i])
        seen_both[i] = (w in kal_mu) and (l in kal_mu)

        # --- Fixed-K Elo (overall + 35% surface) ---
        ew0 = elo_o.get(w, prior_elo[t])
        el0 = elo_o.get(l, prior_elo[t])
        ews = elo_s.get((w, s), ew0)
        els = elo_s.get((l, s), el0)
        e_diff = 0.65 * (ew0 - el0) + 0.35 * (ews - els)
        pe = 1.0 / (1.0 + 10.0 ** (-e_diff / 400.0))
        p_elo_arr[i] = pe
        elo_o[w] = ew0 + k_elo * (1.0 - pe)
        elo_o[l] = el0 - k_elo * (1.0 - pe)
        elo_s[(w, s)] = ews + 0.7 * k_elo * (1.0 - pe)
        elo_s[(l, s)] = els - 0.7 * k_elo * (1.0 - pe)

        # --- Online Adaptive Kalman-Glicko (logistic EKF with layoff-proportional Q * dt!) ---
        if w in kal_mu:
            mw = kal_mu[w]
            pw = min(1.20, kal_p[w] + q_day * max(0, d - kal_d[w])) + q_match
        else:
            mw = prior_kal[t]
            pw = p0
        if l in kal_mu:
            ml = kal_mu[l]
            pl = min(1.20, kal_p[l] + q_day * max(0, d - kal_d[l])) + q_match
        else:
            ml = prior_kal[t]
            pl = p0

        sw = kal_smu.get((w, s), 0.0)
        sl = kal_smu.get((l, s), 0.0)
        eta = (mw - ml) + 0.35 * (sw - sl)
        # Probit-logistic epistemic attenuation using total Kalman state variance!
        v_tot = pw + pl
        atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)
        pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta * atten))))
        p_kal_arr[i] = pk
        sd_sum_arr[i] = math.sqrt(v_tot)

        # Extended Kalman Filter (EKF) Bernoulli innovation update:
        # obs Fisher info = p*(1-p); Kalman gain K_i = P_i / (1 + v_tot * p*(1-p))
        info = max(0.05, pk * (1.0 - pk))
        denom = 1.0 + v_tot * info
        err = 1.0 - pk
        kal_mu[w] = mw + (pw / denom) * err
        kal_mu[l] = ml - (pl / denom) * err
        kal_p[w] = max(0.015, pw * (1.0 - (pw * info) / denom))
        kal_p[l] = max(0.015, pl * (1.0 - (pl * info) / denom))
        kal_d[w] = d
        kal_d[l] = d
        # Surface residual slow Kalman update
        kal_smu[(w, s)] = 0.96 * sw + 0.12 * err
        kal_smu[(l, s)] = 0.96 * sl - 0.12 * err

    out = df[["dt", "tourney_name", "src_tier", "sub_tier", "surf", "w_id", "l_id", "round_str", "w_norm", "l_norm"]].copy()
    out["p_elo"] = p_elo_arr
    out["p_kal"] = p_kal_arr
    out["p_hyb"] = 0.5 * p_elo_arr + 0.5 * p_kal_arr
    out["seen_both"] = seen_both
    return out


def load_betfair_tennis() -> pd.DataFrame:
    parts = []
    for fn in ("betfair_tennis_2023_2025_closing.parquet", "betfair_tennis_2026_closing.parquet"):
        fp = BF_DIR / fn
        if fp.exists():
            parts.append(pd.read_parquet(fp))
    bf = pd.concat(parts, ignore_index=True)
    bf = bf[(bf["market_type"] == "MATCH_ODDS") & bf["status"].isin(["WINNER", "LOSER"])].copy()
    for c in ("opening_ltp", "closing_ltp", "closing_fair_p", "overround"):
        bf[c] = pd.to_numeric(bf[c], errors="coerce")
    bf["bf_date"] = pd.to_datetime(bf["market_time"].astype(str).str.slice(0, 10), errors="coerce")
    bf["r_norm"] = bf["runner_name"].map(_norm)
    bf["r_last"] = bf["r_norm"].map(_last_name)
    bf["won"] = (bf["status"] == "WINNER").astype(int)

    # Keep clean 2-runner markets with exactly 1 winner
    cnt = bf.groupby("market_id")["won"].agg(["count", "sum"])
    ok_ids = set(cnt[(cnt["count"] == 2) & (cnt["sum"] == 1)].index)
    bf = bf[bf["market_id"].isin(ok_ids)].copy()

    w = bf[bf["won"] == 1].set_index("market_id")
    l = bf[bf["won"] == 0].set_index("market_id")
    common = w.index.intersection(l.index)
    w, l = w.loc[common], l.loc[common]
    op_ov = (1.0 / w["opening_ltp"]) + (1.0 / l["opening_ltp"])
    cl_ov = (1.0 / w["closing_ltp"]) + (1.0 / l["closing_ltp"])
    res = pd.DataFrame({
        "market_id": common,
        "bf_date": w["bf_date"].values,
        "w_norm": w["r_norm"].values,
        "l_norm": l["r_norm"].values,
        "w_last": w["r_last"].values,
        "l_last": l["r_last"].values,
        "cl_p_w": w["closing_fair_p"].values,
        "cl_o_w": w["closing_ltp"].values,
        "cl_o_l": l["closing_ltp"].values,
        "op_o_w": w["opening_ltp"].values,
        "op_o_l": l["opening_ltp"].values,
        "op_ov": op_ov.values,
        "cl_ov": cl_ov.values,
    })
    res["op_p_w"] = np.where((res["op_ov"] >= 0.98) & (res["op_ov"] <= 1.10) & (res["op_o_w"] > 1.01) & (res["op_o_l"] > 1.01),
                             (1.0 / res["op_o_w"]) / res["op_ov"], np.nan)
    return res


def join_betfair(
    scored: pd.DataFrame,
    bf: pd.DataFrame,
    tier_filter: str | list[str],
    filter_col: str = "src_tier",
    max_gap_days: int = 10,
) -> pd.DataFrame:
    tiers = [tier_filter] if isinstance(tier_filter, str) else list(tier_filter)
    sub = scored[scored[filter_col].isin(tiers) & (scored["dt"] >= pd.Timestamp("2023-01-01"))].copy()
    if sub.empty:
        return sub
    sub["w_last"] = sub["w_norm"].map(_last_name)
    sub["l_last"] = sub["l_norm"].map(_last_name)

    jm = sub.merge(bf, on=["w_last", "l_last"], suffixes=("", "_bf"))
    # Guard against same-surname collisions via first-char match
    jm = jm[(jm["w_norm"].str[:1] == jm["w_norm_bf"].str[:1]) & (jm["l_norm"].str[:1] == jm["l_norm_bf"].str[:1])]
    jm["gap"] = (jm["bf_date"] - jm["dt"]).dt.days
    jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= max_gap_days)].copy()
    jm["abs_gap"] = jm["gap"].abs()
    jm = jm.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(["dt", "w_id", "l_id", "round_str"]).copy()
    jm = jm[jm["cl_p_w"].notna() & (jm["cl_p_w"] > 0.01) & (jm["cl_p_w"] < 0.99)].copy()
    return jm


def _eval_roi(yy: np.ndarray, pm: np.ndarray, op_p: np.ndarray, op_ok: np.ndarray, o1: np.ndarray, o0: np.ndarray, edge: float) -> tuple[int, float]:
    b1 = op_ok & ((pm - op_p) >= edge) & (o1 > 1.01) & (o1 <= 8.0)
    b0 = op_ok & (((1.0 - pm) - (1.0 - op_p)) >= edge) & (o0 > 1.01) & (o0 <= 8.0)
    pnl = np.concatenate([
        np.where(yy[b1] == 1, (o1[b1] - 1.0) * 0.98, -1.0),
        np.where(yy[b0] == 0, (o0[b0] - 1.0) * 0.98, -1.0),
    ])
    return len(pnl), (float(np.mean(pnl)) * 100.0 if len(pnl) > 0 else float("nan"))


def join_and_eval(
    label: str,
    scored: pd.DataFrame,
    bf: pd.DataFrame,
    tier_filter: str | list[str],
    filter_col: str = "src_tier",
    max_gap_days: int = 10,
) -> pd.DataFrame:
    jm = join_betfair(scored, bf, tier_filter, filter_col=filter_col, max_gap_days=max_gap_days)
    if len(jm) < 20:
        print(f"\n=== {label} (n={len(jm)} — too few matches) ===")
        return jm

    # Randomize orientation 50/50 deterministically by market_id for unbiased binary metrics
    rng = np.random.default_rng(42)
    jm = jm.sort_values("market_id").reset_index(drop=True)
    flip = rng.random(len(jm)) < 0.5
    yy = np.where(flip, 0.0, 1.0)
    cl_p = np.where(flip, 1.0 - jm["cl_p_w"].values, jm["cl_p_w"].values)
    op_ok = jm["op_p_w"].notna().values
    op_p = np.where(flip, 1.0 - jm["op_p_w"].fillna(0.5).values, jm["op_p_w"].fillna(0.5).values)
    o_op_1 = np.where(flip, jm["op_o_l"].values, jm["op_o_w"].values)
    o_op_0 = np.where(flip, jm["op_o_w"].values, jm["op_o_l"].values)

    print(f"\n=== {label} (2023-2026 OOS n={len(jm):,} Close | n={int(op_ok.sum()):,} Balanced Open | seen_both={jm['seen_both'].mean()*100:.1f}%) ===")
    v_cl = _ll_vec(yy, cl_p)
    ll_cl = float(np.mean(v_cl))
    v_op = _ll_vec(yy[op_ok], op_p[op_ok]) if op_ok.sum() >= 30 else None
    ll_op = float(np.mean(v_op)) if v_op is not None else float("nan")
    v_elo_cl = _ll_vec(yy, np.where(flip, 1.0 - jm["p_elo"].values, jm["p_elo"].values))

    for col, nm in [("p_elo", "Fixed-K Elo"), ("p_kal", "Online Adaptive Kalman"), ("p_hyb", "50/50 Elo+Kalman")]:
        pm = np.where(flip, 1.0 - jm[col].values, jm[col].values)
        vm = _ll_vec(yy, pm)
        llm = float(np.mean(vm))
        p_vs_elo = _paired_pval(vm - v_elo_cl) if col != "p_elo" else float("nan")
        d_elo = llm - float(np.mean(v_elo_cl))
        if v_op is not None:
            vm_op = _ll_vec(yy[op_ok], pm[op_ok])
            llm_op = float(np.mean(vm_op))
            p_vs_op = _paired_pval(vm_op - v_op)
        else:
            llm_op, p_vs_op = float("nan"), float("nan")
        n3, roi3 = _eval_roi(yy, pm, op_p, op_ok, o_op_1, o_op_0, 0.03)
        n5, roi5 = _eval_roi(yy, pm, op_p, op_ok, o_op_1, o_op_0, 0.05)
        elo_str = f" | dElo={d_elo:+.5f} (p={p_vs_elo:.4g})" if col != "p_elo" else " | (baseline Elo)"
        print(
            f"  {nm:24s} | Close LL={llm:.5f} (vs BF {ll_cl:.5f}, d={llm-ll_cl:+.5f}){elo_str}"
            f" | BalOpen LL={llm_op:.5f} (vs BF {ll_op:.5f}, d={llm_op-ll_op:+.5f}, p={p_vs_op:.4g})"
            f" | Op>=3pp: {n3:4d}b {roi3:+5.2f}% | Op>=5pp: {n5:4d}b {roi5:+5.2f}%"
        )
    return jm


def _paired_compare_runs(label: str, jm_a: pd.DataFrame, jm_b: pd.DataFrame, col: str = "p_kal") -> None:
    """Paired OOS log-loss delta between two runs (B minus A; negative = B better) on common market_ids."""
    m = jm_a[["market_id", col]].merge(jm_b[["market_id", col]], on="market_id", suffixes=("_a", "_b"))
    if len(m) < 20:
        return
    y = np.ones(len(m), dtype=float)
    la = _ll_vec(y, m[f"{col}_a"].values)
    lb = _ll_vec(y, m[f"{col}_b"].values)
    diff = lb - la
    pv = _paired_pval(diff)
    print(f"  [Paired {label} ({col}) on common n={len(m):,}] LL_A={la.mean():.5f} -> LL_B={lb.mean():.5f} | dLL={diff.mean():+.5f} (p={pv:.4g})")


def main() -> None:
    bf = load_betfair_tennis()
    print(f"Loaded Betfair Tennis 2023-2026: {len(bf):,} clean 2-runner markets")

    # =========================================================================
    # 1. WTA: Main-only (before fix) vs +WTA 125/Quali vs +WTA 125/Quali + ITF
    # =========================================================================
    wta_main_only = load_sackmann_matches("wta", include_chall=False, include_futures=False, min_year=2018)
    print(f"\n[WTA Main-Only] {len(wta_main_only):,} matches")
    sc_wta_main = run_elo_and_kalman(wta_main_only)
    jm_wta_main_0 = join_and_eval("WTA Main Tour (Main-Only / Before Fix)", sc_wta_main, bf, "main")

    wta_cq = load_sackmann_matches("wta", include_chall=True, include_futures=False, min_year=2018)
    print(f"\n[WTA Main + 125/Quali] {len(wta_cq):,} matches (chall/quali={(wta_cq['src_tier']=='chall').sum():,})")
    sc_wta_cq = run_elo_and_kalman(wta_cq)
    jm_wta_main_cq = join_and_eval("WTA Main Tour (+ WTA 125/Quali, No ITF)", sc_wta_cq, bf, "main")
    jm_wta_cq_noitf = join_and_eval("WTA 125 + Quali (NO ITF Futures)", sc_wta_cq, bf, "chall")

    wta_all = load_sackmann_matches("wta", include_chall=True, include_futures=True, min_year=2018)
    print(
        f"\n[WTA Main + 125/Quali + ITF Futures] {len(wta_all):,} matches "
        f"(main={(wta_all['src_tier']=='main').sum():,}, "
        f"wta125={(wta_all['sub_tier']=='wta125').sum():,}, "
        f"quali={(wta_all['sub_tier']=='quali').sum():,}, "
        f"itf={(wta_all['src_tier']=='futures').sum():,})"
    )
    sc_wta_all = run_elo_and_kalman(wta_all)
    jm_wta_main_all = join_and_eval("WTA Main Tour (+ WTA 125/Quali + ITF Futures!)", sc_wta_all, bf, "main")
    jm_wta_cq_all = join_and_eval("WTA 125 + Quali (+ ITF Futures 2018-26!)", sc_wta_all, bf, "chall")
    join_and_eval("  -> WTA 125 ONLY (+ ITF Futures)", sc_wta_all, bf, "wta125", filter_col="sub_tier")
    join_and_eval("  -> WTA Tour Quali ONLY (+ ITF Futures)", sc_wta_all, bf, "quali", filter_col="sub_tier")
    join_and_eval("WTA ITF Futures (+ Main + 125/Quali + ITF)", sc_wta_all, bf, "futures")

    print("\n--- WTA Paired Before/After Comparisons ---")
    _paired_compare_runs("WTA Main: Main-Only -> +125/Quali", jm_wta_main_0, jm_wta_main_cq, "p_kal")
    _paired_compare_runs("WTA Main: Main-Only -> +125/Quali+ITF", jm_wta_main_0, jm_wta_main_all, "p_kal")
    _paired_compare_runs("WTA Main: +125/Quali -> +125/Quali+ITF", jm_wta_main_cq, jm_wta_main_all, "p_kal")
    _paired_compare_runs("WTA 125/Quali: No-ITF -> +ITF", jm_wta_cq_noitf, jm_wta_cq_all, "p_kal")
    _paired_compare_runs("WTA 125/Quali: No-ITF -> +ITF", jm_wta_cq_noitf, jm_wta_cq_all, "p_elo")

    # =========================================================================
    # 2. ATP: Main + Challengers (No ITF vs +ITF Futures)
    # =========================================================================
    atp_no_itf = load_sackmann_matches("atp", include_chall=True, include_futures=False, min_year=2018)
    sc_no_itf = run_elo_and_kalman(atp_no_itf)
    jm_atp_m0 = join_and_eval("ATP Main Tour (No ITF)", sc_no_itf, bf, "main")
    jm_atp_c0 = join_and_eval("ATP Challengers (NO ITF Futures)", sc_no_itf, bf, "chall")

    atp_with_itf = load_sackmann_matches("atp", include_chall=True, include_futures=True, min_year=2018)
    print(f"\n[ATP + Challengers + ITF Futures] {len(atp_with_itf):,} total matches (ITF={(atp_with_itf['src_tier']=='futures').sum():,})")
    sc_with_itf = run_elo_and_kalman(atp_with_itf)
    jm_atp_m1 = join_and_eval("ATP Main Tour (+ ITF Futures 2018-26!)", sc_with_itf, bf, "main")
    jm_atp_c1 = join_and_eval("ATP Challengers (+ ITF Futures 2018-26!)", sc_with_itf, bf, "chall")
    print("\n--- ATP Paired Before/After Comparisons ---")
    _paired_compare_runs("ATP Main: No-ITF -> +ITF", jm_atp_m0, jm_atp_m1, "p_kal")
    _paired_compare_runs("ATP Challengers: No-ITF -> +ITF", jm_atp_c0, jm_atp_c1, "p_kal")


if __name__ == "__main__":
    main()
