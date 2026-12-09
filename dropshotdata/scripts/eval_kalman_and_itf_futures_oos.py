"""Online Adaptive State-Space Kalman Filter Transfer to Tennis + On-Disk ITF Futures for ATP Challengers.

Tests two high-leverage cross-domain hypotheses strictly out-of-sample against Betfair Exchange
Balanced Opening (`0.98 <= ov <= 1.10`) and Closing (`2023-2026`) odds:
  1. Cross-Domain Transfer from Darts: Does a layoff-adaptive Kalman skill filter
     (where uncertainty `P_t = P_{t-1} + q_day * dt_days` inflates during injury/off-season
     layoffs, using logistic Elo-Kalman + surface state updates) improve ATP Tour, WTA Tour,
     and ATP Challengers vs standard fixed-K Elo?
  2. ITF Futures Archive (`atp_matches_futures_2018..2026.csv`, ALREADY on disk!):
     Does feeding 70k+ ITF Futures matches alongside Tour + Challengers close the rank 250-700
     blind spot on ATP Challengers & Qualifying (strictly balanced Betfair Open & Close)?
"""
from __future__ import annotations

import math
import pathlib
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

RAW_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw\github")
BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _last_name(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def _ll(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def load_sackmann_matches(tour: str, include_chall: bool = False, include_futures: bool = False, min_year: int = 2018) -> pd.DataFrame:
    t_dir = RAW_DIR / tour
    files: list[tuple[pathlib.Path, str]] = []
    for yr in range(min_year, 2027):
        p_main = t_dir / f"{tour}_matches_{yr}.csv"
        if p_main.exists():
            files.append((p_main, "main"))
        if include_chall:
            p_ch = t_dir / f"{tour}_matches_qual_chall_{yr}.csv"
            if p_ch.exists():
                files.append((p_ch, "chall"))
        if include_futures:
            p_fu = t_dir / f"{tour}_matches_futures_{yr}.csv"
            if p_fu.exists():
                files.append((p_fu, "futures"))

    parts = []
    use_cols = {"tourney_date", "tourney_name", "tourney_level", "surface", "winner_id", "winner_name", "loser_id", "loser_name", "score", "round"}
    for fp, src in files:
        try:
            d = pd.read_csv(fp, usecols=lambda c: c in use_cols, low_memory=False)
        except Exception:
            continue
        if d.empty:
            continue
        d["src_tier"] = src
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["dt", "winner_name", "loser_name"]).copy()
    # Skip walkovers / retirements with zero games if score == 'W/O'
    df = df[~df["score"].astype(str).str.upper().str.contains("W/O|DEF", na=False)].copy()
    df["surf"] = df["surface"].fillna("Hard").astype(str).str.lower().map(lambda s: "clay" if "clay" in s else ("grass" if "grass" in s else "hard"))
    df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["w_norm"] = df["winner_name"].map(_norm)
    df["l_norm"] = df["loser_name"].map(_norm)
    df = df.sort_values(["dt", "tourney_name"]).reset_index(drop=True)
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

    dts = (df["dt"].astype("int64") // 86_400_000_000_000).values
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

    out = df[["dt", "tourney_name", "src_tier", "surf", "w_norm", "l_norm"]].copy()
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


def join_and_eval(label: str, scored: pd.DataFrame, bf: pd.DataFrame, tier_filter: str) -> None:
    sub = scored[(scored["src_tier"] == tier_filter) & (scored["dt"] >= pd.Timestamp("2023-01-01"))].copy()
    sub["w_last"] = sub["w_norm"].map(_last_name)
    sub["l_last"] = sub["l_norm"].map(_last_name)

    # Exact +/- 2d date join on (w_last, l_last) with full-name overlap check
    m_parts = []
    for sh in (0, 1, -1, 2, -2):
        b2 = bf.copy()
        b2["dt"] = b2["bf_date"] + pd.Timedelta(days=sh)
        m = sub.merge(b2, on=["dt", "w_last", "l_last"], suffixes=("", "_bf"))
        m["abs_sh"] = abs(sh)
        m_parts.append(m)
    jm = pd.concat(m_parts, ignore_index=True)
    # Guard against same-surname collisions via first-char match
    jm = jm[(jm["w_norm"].str[:1] == jm["w_norm_bf"].str[:1]) & (jm["l_norm"].str[:1] == jm["l_norm_bf"].str[:1])]
    jm = jm.sort_values("abs_sh").drop_duplicates("market_id").copy()
    jm = jm[jm["cl_p_w"].notna() & (jm["cl_p_w"] > 0.01) & (jm["cl_p_w"] < 0.99)]

    y = np.ones(len(jm), dtype=float)  # winner is always row side 1 (symmetric check via p vs 1-p below)
    # Randomize orientation 50/50 for unbiased binary metrics
    rng = np.random.default_rng(42)
    flip = rng.random(len(jm)) < 0.5
    yy = np.where(flip, 0.0, 1.0)
    cl_p = np.where(flip, 1.0 - jm["cl_p_w"].values, jm["cl_p_w"].values)
    op_ok = jm["op_p_w"].notna().values
    op_p = np.where(flip, 1.0 - jm["op_p_w"].fillna(0.5).values, jm["op_p_w"].fillna(0.5).values)
    o_cl_1 = np.where(flip, jm["cl_o_l"].values, jm["cl_o_w"].values)
    o_cl_0 = np.where(flip, jm["cl_o_w"].values, jm["cl_o_l"].values)
    o_op_1 = np.where(flip, jm["op_o_l"].values, jm["op_o_w"].values)
    o_op_0 = np.where(flip, jm["op_o_w"].values, jm["op_o_l"].values)

    print(f"\n=== {label} (2023-2026 OOS n={len(jm):,} Close | n={int(op_ok.sum()):,} Balanced Open | seen_both={jm['seen_both'].mean()*100:.1f}%) ===")
    ll_cl = _ll(yy, cl_p)
    ll_op = _ll(yy[op_ok], op_p[op_ok]) if op_ok.sum() >= 50 else np.nan
    for col, nm in [("p_elo", "Fixed-K Elo"), ("p_kal", "Online Adaptive Kalman"), ("p_hyb", "50/50 Elo+Kalman")]:
        pm = np.where(flip, 1.0 - jm[col].values, jm[col].values)
        llm = _ll(yy, pm)
        llm_op = _ll(yy[op_ok], pm[op_ok]) if op_ok.sum() >= 50 else np.nan
        # >=3pp Balanced Open ROI (2% comm, cap <= 8)
        b1 = op_ok & ((pm - op_p) >= 0.03) & (o_op_1 > 1.01) & (o_op_1 <= 8.0)
        b0 = op_ok & (((1 - pm) - (1 - op_p)) >= 0.03) & (o_op_0 > 1.01) & (o_op_0 <= 8.0)
        pnl_op = np.concatenate([np.where(yy[b1] == 1, (o_op_1[b1] - 1) * 0.98, -1.0),
                                 np.where(yy[b0] == 0, (o_op_0[b0] - 1) * 0.98, -1.0)])
        roi_op = float(np.mean(pnl_op)) * 100.0 if len(pnl_op) > 0 else np.nan
        print(f"  {nm:24s} | Close LL={llm:.5f} (vs BF {ll_cl:.5f}, d={llm-ll_cl:+.5f}) | BalOpen LL={llm_op:.5f} (vs BF {ll_op:.5f}, d={llm_op-ll_op:+.5f}) | Open>=3pp: {len(pnl_op):4d}b {roi_op:+5.2f}%")


def main() -> None:
    bf = load_betfair_tennis()
    print(f"Loaded Betfair Tennis 2023-2026: {len(bf):,} clean 2-runner markets")

    # 1. WTA Main Tour: Fixed-K Elo vs Online Adaptive Kalman
    wta_df = load_sackmann_matches("wta", include_chall=True, include_futures=False, min_year=2018)
    wta_sc = run_elo_and_kalman(wta_df)
    join_and_eval("WTA Tour (Transfer Test)", wta_sc, bf, "main")

    # 2. ATP Tour + Challengers WITHOUT ITF Futures
    atp_no_itf = load_sackmann_matches("atp", include_chall=True, include_futures=False, min_year=2018)
    sc_no_itf = run_elo_and_kalman(atp_no_itf)
    join_and_eval("ATP Main Tour (No ITF)", sc_no_itf, bf, "main")
    join_and_eval("ATP Challengers (NO ITF Futures)", sc_no_itf, bf, "chall")

    # 3. ATP Tour + Challengers WITH On-Disk ITF Futures (2018-2026)!
    atp_with_itf = load_sackmann_matches("atp", include_chall=True, include_futures=True, min_year=2018)
    print(f"\nLoaded ATP + Challengers + ITF Futures: {len(atp_with_itf):,} total matches (ITF={(atp_with_itf['src_tier']=='futures').sum():,})")
    sc_with_itf = run_elo_and_kalman(atp_with_itf)
    join_and_eval("ATP Challengers (+ ITF Futures 2018-26!)", sc_with_itf, bf, "chall")


if __name__ == "__main__":
    main()
