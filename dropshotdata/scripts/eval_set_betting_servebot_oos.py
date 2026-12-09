"""ATP/WTA/Challenger Bo3 Set Betting Serve-Bot Tiebreak Skew — Strict 2026 OOS Benchmark.

Evaluates 2D Gauss-Hermite Bo3 Set Betting against ALL clean 4-runner Betfair 2026
`SET_BETTING` markets (`betfair_tennis_2026_setbetting_closing.parquet`), split by:
  - ATP Main Tour (Bo3)
  - WTA Main Tour (Bo3)
  - Challengers / Quali (ATP Challengers + WTA 125/Quali)

Compares (strictly out-of-sample on 2026, with all feature weights calibrated ONLY on 2018-2025):
  1. Scalar `base_spw` (`0.635` ATP / `0.560` WTA)
  2. Tour x Surface `base_spw` (current v7.2 default in `export_v7_live_ratings.py`)
  3. Causal Matchup SR Mean `base_spw` (`sigmoid(0.5 * (d1_mean + d2_mean))` from causal opp-adj SR)
  4. Causal Matchup Serve-Bot Full `base_spw` (opp-adj SR + ace rate + hold rate + height + indoor + CPI SPW,
     calibrated strictly on 2018-2025 match SPW)
  5. Exact Ridge v7 (`ridge_tennis_v7_0day`) + Creative Features verification on Jan-May 2026 overlap

Evaluates BOTH:
  - **Pure Set-Betting Structure** (anchoring `p_match` cleanly to Betfair market implied `p_match`,
    isolating pure 4-way & straight-sets conditional structure: 4W LL, SS LL, dLL, p-values, ROI)
  - **Full Model** (anchoring `p_match` to strictly-causal model `p_match`: 4W LL, SS LL, Open/Close ROI)
"""
from __future__ import annotations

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
from sklearn.linear_model import Ridge

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg

RAW_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw")
SCRATCH_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\tune_scratch")
BF_SB_PATH = pathlib.Path(r"C:\dev\local_odds_cache\betfair\betfair_tennis_2026_setbetting_closing.parquet")

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4,
    "ER": 5, "RR": 6,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

BASE_SPW_TOUR = {"atp": 0.635, "wta": 0.560}
BASE_SPW_TOUR_SURF = {
    ("atp", "clay"): 0.618, ("atp", "hard"): 0.642, ("atp", "grass"): 0.669,
    ("wta", "clay"): 0.541, ("wta", "hard"): 0.568, ("wta", "grass"): 0.594,
}
TOUR_MEAN_HT = {"atp": 186.0, "wta": 173.0}
TOUR_MEAN_ACE = {"atp": 0.082, "wta": 0.042}
TOUR_MEAN_HOLD = {"atp": 0.800, "wta": 0.660}


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _last_name(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def _name_match(bf_name: str, sm_name: str) -> bool:
    bt = bf_name.split()
    st = sm_name.split()
    if not bt or not st:
        return False
    if bt[-1] != st[-1]:
        return False
    if len(bt) == 1:
        return True
    if len(bt) >= 2 and len(st) >= 2 and bt[-2] == st[-2]:
        return True
    return st[0].startswith(bt[0][:1])


def _clip(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _ll4_vec(y4: np.ndarray, probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y4)), y4])


def _ll2_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def _paired_t_p(diff: np.ndarray) -> tuple[float, float]:
    if len(diff) < 5:
        return float("nan"), float("nan")
    sd = float(np.std(diff, ddof=1))
    if sd <= 1e-12:
        return 0.0, 1.0
    t = float(np.mean(diff)) / (sd / math.sqrt(len(diff)))
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(t))))
    return t, p


def load_betfair_setbetting() -> pd.DataFrame:
    """Load ALL clean 4-runner Bo3 Betfair 2026 SET_BETTING markets (Close & Open)."""
    sb = pd.read_parquet(BF_SB_PATH)
    sb = sb[sb["status"].isin(["WINNER", "LOSER"])].copy()
    for c in ("opening_ltp", "closing_ltp", "closing_fair_p", "overround"):
        sb[c] = pd.to_numeric(sb[c], errors="coerce")
    sb["won"] = (sb["status"] == "WINNER").astype(int)

    # Filter to 4-runner singles markets with exactly 1 winner and valid odds
    cnt = sb.groupby("market_id")["won"].agg(["count", "sum"])
    ok_ids = set(cnt[(cnt["count"] == 4) & (cnt["sum"] == 1)].index)
    sb = sb[sb["market_id"].isin(ok_ids)].copy()
    sb = sb[~sb["event_name"].astype(str).str.contains("/", na=False)].copy()

    rows = []
    for mid, grp in sb.groupby("market_id", sort=True):
        ev = str(grp["event_name"].iloc[0])
        if " v " not in ev:
            continue
        p1_raw, p2_raw = ev.split(" v ", 1)
        p1_n, p2_n = _norm(p1_raw), _norm(p2_raw)
        if not p1_n or not p2_n:
            continue

        # Map each runner to one of ('2-0', '2-1', '1-2', '0-2') relative to (p1, p2)
        slots: dict[str, pd.Series] = {}
        ok_parse = True
        for _, r in grp.iterrows():
            rn = str(r["runner_name"]).strip()
            m = re.match(r"^(.*)\s+(2-0|2-1)$", rn)
            if not m:
                ok_parse = False
                break
            pname = _norm(m.group(1))
            sc = m.group(2)
            # Match pname to p1_n or p2_n
            m1 = (pname == p1_n) or _name_match(pname, p1_n) or _name_match(p1_n, pname)
            m2 = (pname == p2_n) or _name_match(pname, p2_n) or _name_match(p2_n, pname)
            if m1 and not m2:
                key = "2-0" if sc == "2-0" else "2-1"
            elif m2 and not m1:
                key = "0-2" if sc == "2-0" else "1-2"
            else:
                # Fallback exact token overlap
                s1 = len(set(pname.split()) & set(p1_n.split()))
                s2 = len(set(pname.split()) & set(p2_n.split()))
                if s1 > s2:
                    key = "2-0" if sc == "2-0" else "2-1"
                elif s2 > s1:
                    key = "0-2" if sc == "2-0" else "1-2"
                else:
                    ok_parse = False
                    break
            slots[key] = r
        if not ok_parse or set(slots.keys()) != {"2-0", "2-1", "1-2", "0-2"}:
            continue

        keys = ("2-0", "2-1", "1-2", "0-2")
        cl_o = np.array([float(slots[k]["closing_ltp"]) for k in keys])
        op_o = np.array([float(slots[k]["opening_ltp"]) for k in keys])
        won = np.array([int(slots[k]["won"]) for k in keys])
        y4 = int(np.argmax(won))

        cl_ok = bool(np.all(np.isfinite(cl_o)) and np.all(cl_o > 1.01))
        op_ok = bool(np.all(np.isfinite(op_o)) and np.all(op_o > 1.01))
        if not (cl_ok or op_ok):
            continue
        cl_ov = float(np.sum(1.0 / cl_o)) if cl_ok else float("nan")
        op_ov = float(np.sum(1.0 / op_o)) if op_ok else float("nan")
        cl_p = (1.0 / cl_o) / cl_ov if cl_ok else np.full(4, np.nan)
        op_p = (1.0 / op_o) / op_ov if op_ok else np.full(4, np.nan)

        rows.append({
            "market_id": mid,
            "event_id": grp["event_id"].iloc[0],
            "event_name": ev,
            "dt_bf": pd.to_datetime(str(grp["market_time"].iloc[0])[:10], errors="coerce"),
            "p1_norm": p1_n,
            "p2_norm": p2_n,
            "p1_last": _last_name(p1_n),
            "p2_last": _last_name(p2_n),
            "k_pair": tuple(sorted([_last_name(p1_n), _last_name(p2_n)])),
            "y4": y4,
            "y_ss": 1 if y4 in (0, 3) else 0,
            "p1_won": 1 if y4 in (0, 1) else 0,
            "cl_ok": cl_ok and (0.95 <= cl_ov <= 1.18),
            "op_ok": op_ok and (0.95 <= op_ov <= 1.18),
            "cl_ov": cl_ov,
            "op_ov": op_ov,
            "cl_p20": cl_p[0], "cl_p21": cl_p[1], "cl_p12": cl_p[2], "cl_p02": cl_p[3],
            "cl_o20": cl_o[0], "cl_o21": cl_o[1], "cl_o12": cl_o[2], "cl_o02": cl_o[3],
            "op_p20": op_p[0], "op_p21": op_p[1], "op_p12": op_p[2], "op_p02": op_p[3],
            "op_o20": op_o[0], "op_o21": op_o[1], "op_o12": op_o[2], "op_o02": op_o[3],
        })

    out = pd.DataFrame(rows)
    out["cl_pm"] = out["cl_p20"] + out["cl_p21"]
    out["op_pm"] = out["op_p20"] + out["op_p21"]
    return out


def load_tour_archive(tour: str, min_year: int = 2018) -> pd.DataFrame:
    """Load strictly chronological Sackmann 2018-2026 + TML 2026 matches for ATP or WTA."""
    use_cols = {
        "tourney_date", "tourney_name", "tourney_level", "surface", "indoor",
        "match_num", "round", "score", "best_of",
        "winner_id", "winner_name", "winner_ht", "winner_age",
        "loser_id", "loser_name", "loser_ht", "loser_age",
        "w_ace", "w_svpt", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_svpt", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    }
    gh_dir = RAW_DIR / "github" / tour
    parts: list[pd.DataFrame] = []

    # 1. TML 2026 (full season Jan-Nov 2026 with indoor flag!) — highest priority for 2026 main tour
    tml_fp = RAW_DIR / "tml" / f"tml_{tour}_2026.parquet"
    if tml_fp.exists():
        d = pd.read_parquet(tml_fp)
        cols = [c for c in d.columns if c in use_cols]
        d = d[cols].copy()
        d["src_tier"] = "main"
        d["src_prio"] = 0
        parts.append(d)

    for yr in range(min_year, 2027):
        p_main = gh_dir / f"{tour}_matches_{yr}.csv"
        if p_main.exists():
            try:
                d = pd.read_csv(p_main, usecols=lambda c: c in use_cols, low_memory=False)
                if not d.empty:
                    d["src_tier"] = "main"
                    d["src_prio"] = 1
                    parts.append(d)
            except Exception:
                pass
        if tour == "atp":
            p_ch = gh_dir / f"atp_matches_qual_chall_{yr}.csv"
            if p_ch.exists():
                try:
                    d = pd.read_csv(p_ch, usecols=lambda c: c in use_cols, low_memory=False)
                    if not d.empty:
                        d["src_tier"] = "chall"
                        d["src_prio"] = 2
                        parts.append(d)
                except Exception:
                    pass
        else:
            p_qi = gh_dir / f"wta_matches_qual_itf_{yr}.csv"
            if p_qi.exists():
                try:
                    d = pd.read_csv(p_qi, usecols=lambda c: c in use_cols, low_memory=False)
                    if not d.empty:
                        lv = d["tourney_level"].astype(str).str.strip().str.upper()
                        d = d[lv.isin({"C", "I", "G", "P", "PM", "W"})].copy()
                        if not d.empty:
                            d["src_tier"] = "chall"
                            d["src_prio"] = 2
                            parts.append(d)
                except Exception:
                    pass

    df = pd.concat(parts, ignore_index=True)
    df["tour"] = tour
    df["dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["dt", "winner_name", "loser_name"]).copy()
    df = df[~df["score"].astype(str).str.upper().str.contains("W/O|DEF|UNP", na=False)].copy()
    df["surf"] = df["surface"].fillna("Hard").astype(str).str.lower().map(
        lambda s: "clay" if "clay" in s else ("grass" if "grass" in s else "hard")
    )
    df["indoor_flag"] = df.get("indoor", pd.Series("", index=df.index)).fillna("").astype(str).str.upper().map(
        lambda s: 1.0 if s == "I" else 0.0
    )
    # Also detect indoor from known indoor tournament names when indoor col missing
    tlow = df["tourney_name"].fillna("").astype(str).str.lower()
    known_indoor = tlow.str.contains(
        r"indoor|rotterdam|montpellier|marseille|dallas|delray|vienna|basel|paris masters|stockholm|antwerp|metz|astana|sofia|moscow|st\.? petersburg|tour finals|next gen|linz|ostrava|cluj|angers|limoges",
        regex=True,
    )
    df["indoor_flag"] = np.where(df["indoor_flag"] > 0, 1.0, np.where(known_indoor & (df["surf"] == "hard"), 1.0, 0.0))

    df["w_norm"] = df["winner_name"].map(_norm)
    df["l_norm"] = df["loser_name"].map(_norm)
    df["w_last"] = df["w_norm"].map(_last_name)
    df["l_last"] = df["l_norm"].map(_last_name)
    df["k_pair"] = [tuple(sorted([a, b])) for a, b in zip(df["w_last"], df["l_last"])]
    df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper()
    df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(int)
    df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(int)

    for c in ("winner_ht", "loser_ht", "w_ace", "w_svpt", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
              "l_ace", "l_svpt", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced", "best_of"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")

    df = df.sort_values(["dt", "src_prio", "tourney_name", "round_ord", "mnum"])
    # Deduplicate TML 2026 vs Sackmann 2026 on (week-bucket, w_norm, l_norm, round_str)
    df["wk"] = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days // 10
    df = df.drop_duplicates(subset=["wk", "w_norm", "l_norm", "round_str"], keep="first")
    df = df.drop(columns=["wk"]).sort_values(["dt", "tourney_name", "round_ord", "mnum"]).reset_index(drop=True)
    return df


def run_causal_servebot_state(df: pd.DataFrame, tour: str) -> pd.DataFrame:
    """Strictly causal single-pass state: Opponent-Adjusted Serve/Return Kalman, Ace, Hold, Height,
    Tournament CPI SPW, and Online Adaptive Kalman skill (for Full-Model p_match)."""
    n = len(df)
    mean_ht = TOUR_MEAN_HT[tour]
    mean_ace = TOUR_MEAN_ACE[tour]
    mean_hold = TOUR_MEAN_HOLD[tour]

    # Player states keyed by normalized full name (consistent across TML + Sackmann + Challengers!)
    srv_a: dict[str, float] = {}
    srv_av: dict[str, float] = {}
    ret_b: dict[str, float] = {}
    ret_bv: dict[str, float] = {}
    srv_as: dict[tuple[str, str], float] = {}
    ret_bs: dict[tuple[str, str], float] = {}
    sr_d: dict[str, int] = {}
    sr_n: dict[str, int] = {}

    ace_ewma: dict[str, float] = {}
    ace_n: dict[str, int] = {}
    hold_ewma: dict[str, float] = {}
    hold_n: dict[str, int] = {}
    ht_map: dict[str, float] = {}

    # Causal tournament CPI SPW (strictly prior editions/matches!)
    t_spw_sum: dict[tuple[str, str], float] = {}
    t_spw_cnt: dict[tuple[str, str], int] = {}

    # Causal Adaptive Kalman for Full-Model p_match
    kal_mu: dict[str, float] = {}
    kal_p: dict[str, float] = {}
    kal_d: dict[str, int] = {}
    kal_smu: dict[tuple[str, str], float] = {}

    dts = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days.values
    wns = df["w_norm"].values
    lns = df["l_norm"].values
    surfs = df["surf"].values
    tiers = df["src_tier"].values
    tnames = df["tourney_name"].fillna("").astype(str).str.lower().values
    ind = df["indoor_flag"].values
    w_ht = df["winner_ht"].values
    l_ht = df["loser_ht"].values
    w_sv = df["w_svpt"].values
    w_1w = df["w_1stWon"].values
    w_2w = df["w_2ndWon"].values
    w_ac = df["w_ace"].values
    w_sg = df["w_SvGms"].values
    w_bf = df["w_bpFaced"].values
    w_bs = df["w_bpSaved"].values
    l_sv = df["l_svpt"].values
    l_1w = df["l_1stWon"].values
    l_2w = df["l_2ndWon"].values
    l_ac = df["l_ace"].values
    l_sg = df["l_SvGms"].values
    l_bf = df["l_bpFaced"].values
    l_bs = df["l_bpSaved"].values

    # Output pre-match arrays
    d1_m_arr = np.empty(n, dtype=np.float64)
    d2_m_arr = np.empty(n, dtype=np.float64)
    d_v_arr = np.empty(n, dtype=np.float64)
    ace_m_arr = np.empty(n, dtype=np.float64)
    hold_m_arr = np.empty(n, dtype=np.float64)
    ht_m_arr = np.empty(n, dtype=np.float64)
    cpi_spw_arr = np.empty(n, dtype=np.float64)
    p_kal_arr = np.empty(n, dtype=np.float64)
    ep_var_arr = np.empty(n, dtype=np.float64)
    obs_spw_arr = np.full(n, np.nan, dtype=np.float64)
    min_sr_n_arr = np.zeros(n, dtype=np.int32)

    sr_q_day = 0.000035
    sr_q_match = 0.0010
    sr_p0 = 0.075

    for i in range(n):
        w, l, s, t, d = wns[i], lns[i], surfs[i], tiers[i], int(dts[i])
        base_s = BASE_SPW_TOUR_SURF[(tour, s)]
        beta_s = math.log(base_s / (1.0 - base_s))
        tn = tnames[i]

        # Pre-match SR posterior
        if w in srv_a:
            sa_w, rb_w = srv_a[w], ret_b[w]
            dt_w = max(0, d - sr_d[w])
            sav_w = min(0.11, srv_av[w] + sr_q_day * dt_w) + sr_q_match
            rbv_w = min(0.11, ret_bv[w] + sr_q_day * dt_w) + sr_q_match
        else:
            sa_w, rb_w = 0.0, 0.0
            sav_w, rbv_w = sr_p0, sr_p0
        if l in srv_a:
            sa_l, rb_l = srv_a[l], ret_b[l]
            dt_l = max(0, d - sr_d[l])
            sav_l = min(0.11, srv_av[l] + sr_q_day * dt_l) + sr_q_match
            rbv_l = min(0.11, ret_bv[l] + sr_q_day * dt_l) + sr_q_match
        else:
            sa_l, rb_l = 0.0, 0.0
            sav_l, rbv_l = sr_p0, sr_p0

        sas_w, sas_l = srv_as.get((w, s), 0.0), srv_as.get((l, s), 0.0)
        rbs_w, rbs_l = ret_bs.get((w, s), 0.0), ret_bs.get((l, s), 0.0)

        d1_m = beta_s + sa_w + sas_w + rb_l + rbs_l
        d2_m = beta_s + sa_l + sas_l + rb_w + rbs_w
        d1_v = sav_w + rbv_l
        d2_v = sav_l + rbv_w
        d1_m_arr[i] = d1_m
        d2_m_arr[i] = d2_m
        d_v_arr[i] = 0.5 * (d1_v + d2_v)
        min_sr_n_arr[i] = min(sr_n.get(w, 0), sr_n.get(l, 0))

        # Shrunk Ace & Hold pre-match
        nw_a, nl_a = ace_n.get(w, 0), ace_n.get(l, 0)
        aw = (nw_a * ace_ewma.get(w, mean_ace) + 6.0 * mean_ace) / (nw_a + 6.0)
        al = (nl_a * ace_ewma.get(l, mean_ace) + 6.0 * mean_ace) / (nl_a + 6.0)
        ace_m_arr[i] = 0.5 * (aw + al)

        nw_h, nl_h = hold_n.get(w, 0), hold_n.get(l, 0)
        hw = (nw_h * hold_ewma.get(w, mean_hold) + 6.0 * mean_hold) / (nw_h + 6.0)
        hl = (nl_h * hold_ewma.get(l, mean_hold) + 6.0 * mean_hold) / (nl_h + 6.0)
        hold_m_arr[i] = 0.5 * (hw + hl)

        # Height (static bio attribute, fallback to tour mean)
        hw_cm = float(w_ht[i]) if np.isfinite(w_ht[i]) and 140.0 <= w_ht[i] <= 220.0 else ht_map.get(w, mean_ht)
        hl_cm = float(l_ht[i]) if np.isfinite(l_ht[i]) and 140.0 <= l_ht[i] <= 220.0 else ht_map.get(l, mean_ht)
        ht_m_arr[i] = 0.5 * (hw_cm + hl_cm)

        # Strictly causal tournament CPI SPW (Empirical Bayes prior_n = 40)
        tc = t_spw_cnt.get((tn, s), 0)
        ts = t_spw_sum.get((tn, s), 0.0)
        cpi_spw_arr[i] = (ts + 40.0 * base_s) / (tc + 40.0)

        # Online Adaptive Kalman pre-match p_match
        prior_k = 0.35 if t == "main" else -0.25
        if w in kal_mu:
            mw = kal_mu[w]
            pw = min(1.20, kal_p[w] + 0.00055 * max(0, d - kal_d[w])) + 0.008
        else:
            mw, pw = prior_k, 0.65
        if l in kal_mu:
            ml = kal_mu[l]
            pl = min(1.20, kal_p[l] + 0.00055 * max(0, d - kal_d[l])) + 0.008
        else:
            ml, pl = prior_k, 0.65
        sw_k, sl_k = kal_smu.get((w, s), 0.0), kal_smu.get((l, s), 0.0)
        v_tot = pw + pl
        eta = ((mw - ml) + 0.35 * (sw_k - sl_k)) / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)
        pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta))))
        p_kal_arr[i] = pk
        ep_var_arr[i] = min(0.25, 0.02 + 0.15 * v_tot)

        # --- POST-MATCH STRICTLY CAUSAL UPDATES ---
        info = max(0.05, pk * (1.0 - pk))
        denom = 1.0 + v_tot * info
        err = 1.0 - pk
        kal_mu[w] = mw + (pw / denom) * err
        kal_mu[l] = ml - (pl / denom) * err
        kal_p[w] = max(0.015, pw * (1.0 - (pw * info) / denom))
        kal_p[l] = max(0.015, pl * (1.0 - (pl * info) / denom))
        kal_d[w] = d
        kal_d[l] = d
        kal_smu[(w, s)] = 0.96 * sw_k + 0.12 * err
        kal_smu[(l, s)] = 0.96 * sl_k - 0.12 * err

        if np.isfinite(w_ht[i]) and 140.0 <= w_ht[i] <= 220.0:
            ht_map[w] = float(w_ht[i])
        if np.isfinite(l_ht[i]) and 140.0 <= l_ht[i] <= 220.0:
            ht_map[l] = float(l_ht[i])

        if np.isfinite(w_sv[i]) and np.isfinite(l_sv[i]) and w_sv[i] >= 20 and l_sv[i] >= 20:
            spw_w = (w_1w[i] + w_2w[i]) / w_sv[i]
            spw_l = (l_1w[i] + l_2w[i]) / l_sv[i]
            if np.isfinite(spw_w) and np.isfinite(spw_l) and 0.15 <= spw_w <= 0.95 and 0.15 <= spw_l <= 0.95:
                m_spw = (w_1w[i] + w_2w[i] + l_1w[i] + l_2w[i]) / (w_sv[i] + l_sv[i])
                obs_spw_arr[i] = m_spw
                t_spw_sum[(tn, s)] = t_spw_sum.get((tn, s), 0.0) + m_spw
                t_spw_cnt[(tn, s)] = t_spw_cnt.get((tn, s), 0) + 1

                p1_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d1_m))))
                p2_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d2_m))))
                n1_eff = min(float(w_sv[i]), 90.0) * 0.25
                n2_eff = min(float(l_sv[i]), 90.0) * 0.25
                r1_inv = n1_eff * max(0.08, p1_hat * (1.0 - p1_hat))
                r2_inv = n2_eff * max(0.08, p2_hat * (1.0 - p2_hat))
                den1 = 1.0 + d1_v * r1_inv
                den2 = 1.0 + d2_v * r2_inv
                e1, e2 = spw_w - p1_hat, spw_l - p2_hat
                srv_a[w] = max(-0.85, min(0.85, sa_w + (sav_w * n1_eff / den1) * e1))
                ret_b[l] = max(-0.85, min(0.85, rb_l + (rbv_l * n1_eff / den1) * e1))
                srv_a[l] = max(-0.85, min(0.85, sa_l + (sav_l * n2_eff / den2) * e2))
                ret_b[w] = max(-0.85, min(0.85, rb_w + (rbv_w * n2_eff / den2) * e2))
                srv_av[w] = max(0.004, sav_w * (1.0 - (sav_w * r1_inv) / den1))
                ret_bv[l] = max(0.004, rbv_l * (1.0 - (rbv_l * r1_inv) / den1))
                srv_av[l] = max(0.004, sav_l * (1.0 - (sav_l * r2_inv) / den2))
                ret_bv[w] = max(0.004, rbv_w * (1.0 - (rbv_w * r2_inv) / den2))
                sr_d[w], sr_d[l] = d, d
                sr_n[w] = sr_n.get(w, 0) + 1
                sr_n[l] = sr_n.get(l, 0) + 1
                srv_as[(w, s)] = max(-0.35, min(0.35, 0.96 * sas_w + 0.14 * e1))
                ret_bs[(l, s)] = max(-0.35, min(0.35, 0.96 * rbs_l + 0.14 * e1))
                srv_as[(l, s)] = max(-0.35, min(0.35, 0.96 * sas_l + 0.14 * e2))
                ret_bs[(w, s)] = max(-0.35, min(0.35, 0.96 * rbs_w + 0.14 * e2))

                if np.isfinite(w_ac[i]) and np.isfinite(l_ac[i]):
                    ace_ewma[w] = 0.88 * ace_ewma.get(w, mean_ace) + 0.12 * (float(w_ac[i]) / float(w_sv[i]))
                    ace_ewma[l] = 0.88 * ace_ewma.get(l, mean_ace) + 0.12 * (float(l_ac[i]) / float(l_sv[i]))
                    ace_n[w] = ace_n.get(w, 0) + 1
                    ace_n[l] = ace_n.get(l, 0) + 1
                if (
                    np.isfinite(w_sg[i]) and w_sg[i] >= 4 and np.isfinite(w_bf[i]) and np.isfinite(w_bs[i])
                    and np.isfinite(l_sg[i]) and l_sg[i] >= 4 and np.isfinite(l_bf[i]) and np.isfinite(l_bs[i])
                ):
                    hw_o = max(0.0, min(1.0, 1.0 - max(0.0, w_bf[i] - w_bs[i]) / w_sg[i]))
                    hl_o = max(0.0, min(1.0, 1.0 - max(0.0, l_bf[i] - l_bs[i]) / l_sg[i]))
                    hold_ewma[w] = 0.88 * hold_ewma.get(w, mean_hold) + 0.12 * hw_o
                    hold_ewma[l] = 0.88 * hold_ewma.get(l, mean_hold) + 0.12 * hl_o
                    hold_n[w] = hold_n.get(w, 0) + 1
                    hold_n[l] = hold_n.get(l, 0) + 1

    out = df[["dt", "tour", "src_tier", "tourney_name", "tourney_level", "surf", "indoor_flag",
              "w_norm", "l_norm", "w_last", "l_last", "k_pair", "round_str", "best_of", "score"]].copy()
    out["d1_m"] = d1_m_arr
    out["d2_m"] = d2_m_arr
    out["d_mean_avg"] = 0.5 * (d1_m_arr + d2_m_arr)
    out["spw_sr_mean"] = 1.0 / (1.0 + np.exp(-np.clip(out["d_mean_avg"].values, -6.0, 6.0)))
    out["spw_sr_avgp"] = 0.5 * (
        1.0 / (1.0 + np.exp(-np.clip(d1_m_arr, -6.0, 6.0)))
        + 1.0 / (1.0 + np.exp(-np.clip(d2_m_arr, -6.0, 6.0)))
    )
    out["spw_surf"] = [BASE_SPW_TOUR_SURF[(tour, s)] for s in surfs]
    out["spw_scalar"] = BASE_SPW_TOUR[tour]
    out["ace_m"] = ace_m_arr
    out["hold_m"] = hold_m_arr
    out["ht_m"] = ht_m_arr
    out["cpi_spw"] = cpi_spw_arr
    out["p_kal"] = p_kal_arr
    out["ep_var"] = ep_var_arr
    out["obs_spw"] = obs_spw_arr
    out["min_sr_n"] = min_sr_n_arr
    return out


def fit_servebot_spw_calibrator(hist: pd.DataFrame, tour: str) -> tuple[Ridge, list[str]]:
    """Calibrate matchup `base_spw` Ridge predictor STRICTLY on 2019-2025 Bo3 matches (zero 2026 leakage)."""
    tr = hist[(hist["dt"] >= pd.Timestamp("2019-01-01")) & (hist["dt"] < pd.Timestamp("2026-01-01")) & hist["obs_spw"].notna()].copy()
    feats = ["spw_sr_avgp", "spw_surf", "cpi_spw", "ace_m", "hold_m", "ht_z", "indoor_flag"]
    tr["ht_z"] = (tr["ht_m"] - TOUR_MEAN_HT[tour]) / 10.0
    X = tr[feats].values.astype(np.float64)
    y = tr["obs_spw"].values.astype(np.float64)
    reg = Ridge(alpha=50.0)
    reg.fit(X, y)
    pred_tr = reg.predict(X)
    r2 = 1.0 - np.var(y - pred_tr) / np.var(y)
    # Compare against spw_surf R2 on 2019-2025
    r2_surf = 1.0 - np.var(y - tr["spw_surf"].values) / np.var(y)
    print(f"  [{tour.upper()} Serve-Bot SPW Calibrator (2019-25 n={len(tr):,})] R2_surf={r2_surf:.4f} -> R2_full={r2:.4f} | coefs={dict(zip(feats, np.round(reg.coef_, 4)))} int={reg.intercept_:.4f}")
    return reg, feats


def join_setbetting_to_archive(sb: pd.DataFrame, arch: pd.DataFrame) -> pd.DataFrame:
    """Join 2026 Betfair SET_BETTING markets to 2026 TML/Sackmann matches with winner verification."""
    a26 = arch[arch["dt"] >= pd.Timestamp("2025-12-28")].copy()
    m = sb.merge(a26, on="k_pair", how="inner")
    m["gap"] = (m["dt_bf"] - m["dt"]).dt.days
    m = m[m["gap"].between(-3, 14)].copy()

    def _valid_and_orient(r: pd.Series) -> int:
        # Return +1 if p1==winner & p2==loser, -1 if p1==loser & p2==winner, 0 if invalid
        c1 = _name_match(r["p1_norm"], r["w_norm"]) and _name_match(r["p2_norm"], r["l_norm"])
        c2 = _name_match(r["p1_norm"], r["l_norm"]) and _name_match(r["p2_norm"], r["w_norm"])
        if c1 and int(r["p1_won"]) == 1:
            return 1
        if c2 and int(r["p1_won"]) == 0:
            return -1
        return 0

    m["orient"] = m.apply(_valid_and_orient, axis=1)
    m = m[m["orient"] != 0].copy()
    # Prefer main tour over chall if duplicate, then smallest abs(gap)
    m["t_prio"] = np.where(m["src_tier"] == "main", 0, 1)
    m["abs_gap"] = m["gap"].abs()
    m = m.sort_values(["t_prio", "abs_gap"]).drop_duplicates("market_id", keep="first").reset_index(drop=True)
    # Orient p_kal to p1
    m["p_kal_p1"] = np.where(m["orient"] == 1, m["p_kal"].values, 1.0 - m["p_kal"].values)
    # Group label
    m["cohort"] = np.where(
        (m["tour"] == "atp") & (m["src_tier"] == "main"), "ATP Main Tour",
        np.where((m["tour"] == "wta") & (m["src_tier"] == "main"), "WTA Main Tour",
                 np.where(m["tour"] == "atp", "ATP Challengers", "WTA 125/Quali"))
    )
    return m


def _eval_sb_roi(y4: np.ndarray, p_mod: np.ndarray, p_mkt: np.ndarray, odds: np.ndarray, edge: float = 0.02) -> tuple[int, float, float]:
    """Flat-stake Set Betting ROI across all 4 outcomes with edge >= `edge` (net 2% comm, odds <= 15)."""
    pnls = []
    for k in range(4):
        b = ((p_mod[:, k] - p_mkt[:, k]) >= edge) & (odds[:, k] > 1.01) & (odds[:, k] <= 15.0)
        if np.any(b):
            pnl = np.where(y4[b] == k, (odds[b, k] - 1.0) * 0.98, -1.0)
            pnls.append(pnl)
    if not pnls:
        return 0, float("nan"), float("nan")
    all_p = np.concatenate(pnls)
    _, pv = _paired_t_p(all_p)
    return len(all_p), float(np.mean(all_p)) * 100.0, pv


def eval_cohort(
    label: str,
    df: pd.DataFrame,
    mode: str = "close",
    anchor: str = "market",
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
) -> dict[str, dict[str, float]]:
    """Evaluate 4-way LL, Straight-Sets LL, paired dLL/p-values, and ROI for each `base_spw` spec."""
    ok_col = "cl_ok" if mode == "close" else "op_ok"
    pfx = "cl" if mode == "close" else "op"
    sub = df[df[ok_col]].copy().reset_index(drop=True)
    if len(sub) < 20:
        print(f"\n=== {label} [{mode.upper()} | anchor={anchor}] (n={len(sub)} — too few) ===")
        return {}

    y4 = sub["y4"].values.astype(int)
    y_ss = sub["y_ss"].values.astype(float)
    p_mkt4 = sub[[f"{pfx}_p20", f"{pfx}_p21", f"{pfx}_p12", f"{pfx}_p02"]].values
    o_mkt4 = sub[[f"{pfx}_o20", f"{pfx}_o21", f"{pfx}_o12", f"{pfx}_o02"]].values
    p_mkt_ss = p_mkt4[:, 0] + p_mkt4[:, 3]
    p_match_anchor = sub[f"{pfx}_pm"].values if anchor == "market" else sub["p_kal_p1"].values

    v_bf4 = _ll4_vec(y4, p_mkt4)
    v_bfss = _ll2_vec(y_ss, p_mkt_ss)

    print(
        f"\n=== {label} [{mode.upper()} | anchor={anchor}] (n={len(sub):,} | emp_SS={y_ss.mean()*100:.1f}% | BF_SS={p_mkt_ss.mean()*100:.1f}%) ==="
    )
    print(f"  Betfair {mode.title():5s} Market      | 4W LL={v_bf4.mean():.5f} | SS LL={v_bfss.mean():.5f}")

    specs = [
        ("spw_scalar", "1. Scalar Tour SPW (0.635/0.560)"),
        ("spw_surf", "2. Tour x Surface SPW (v7.2)"),
        ("spw_sr_avgp", "3. Matchup Opp-Adj SR SPW"),
        ("spw_servebot", "4. Matchup ServeBot Full SPW"),
        ("spw_sr_cpi", "5. Matchup SR + CPI + Indoor SPW"),
        ("spw_prod_atp_sr", "6. Prod ATP ServeBot SR (w=0.85+Ind)"),
    ]
    base_v4: np.ndarray | None = None
    base_vss: np.ndarray | None = None
    surf_v4: np.ndarray | None = None
    results: dict[str, dict[str, float]] = {}

    for col, nm in specs:
        bspw = np.clip(sub[col].values.astype(np.float64), 0.48, 0.74)
        sb = dmg.price_set_betting_from_match_prob(
            p_match_anchor,
            base_spw=bspw,
            epistemic_var=sub["ep_var"].values if anchor != "market" else 0.04,
            best_of=3,
            sigma_form=sigma_form,
            rho_form=rho_form,
        )
        pm4 = sb[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values
        pm_ss = sb["p_straight_sets"].values
        v4 = _ll4_vec(y4, pm4)
        vss = _ll2_vec(y_ss, pm_ss)

        if base_v4 is None:
            base_v4, base_vss = v4, vss
            d_sc, p_sc = 0.0, 1.0
            d_ss_sc, p_ss_sc = 0.0, 1.0
        else:
            d_sc = float(np.mean(v4 - base_v4))
            _, p_sc = _paired_t_p(v4 - base_v4)
            d_ss_sc = float(np.mean(vss - base_vss))
            _, p_ss_sc = _paired_t_p(vss - base_vss)

        if col == "spw_surf":
            surf_v4 = v4
        d_sf, p_sf = (float(np.mean(v4 - surf_v4)), _paired_t_p(v4 - surf_v4)[1]) if (surf_v4 is not None and col != "spw_surf") else (0.0, 1.0)
        d_bf, p_bf = float(np.mean(v4 - v_bf4)), _paired_t_p(v4 - v_bf4)[1]
        d_bf_ss, p_bf_ss = float(np.mean(vss - v_bfss)), _paired_t_p(vss - v_bfss)[1]
        nb2, roi2, pv2 = _eval_sb_roi(y4, pm4, p_mkt4, o_mkt4, edge=0.02)
        nb3, roi3, pv3 = _eval_sb_roi(y4, pm4, p_mkt4, o_mkt4, edge=0.03)

        sf_str = f" dSurf={d_sf:+.5f}(p={p_sf:.3g})" if (surf_v4 is not None and col not in ("spw_scalar", "spw_surf")) else ""
        print(
            f"  {nm:33s} | 4W={v4.mean():.5f} (vsBF={d_bf:+.5f}, p={p_bf:.3g}; dSc={d_sc:+.5f}, p={p_sc:.3g}{sf_str})"
            f" | SS={vss.mean():.5f} (vsBF={d_bf_ss:+.5f}, dSc={d_ss_sc:+.5f}, p={p_ss_sc:.3g}, meanSS={pm_ss.mean()*100:.1f}%)"
            f" | >=2pp:{nb2:4d}b {roi2:+5.2f}% | >=3pp:{nb3:4d}b {roi3:+5.2f}%"
        )
        results[col] = {
            "n": float(len(sub)), "ll4": float(v4.mean()), "ll_ss": float(vss.mean()),
            "d_bf4": d_bf, "p_bf4": p_bf, "d_sc4": d_sc, "p_sc4": p_sc,
            "d_sf4": d_sf, "p_sf4": p_sf, "d_sc_ss": d_ss_sc, "p_sc_ss": p_ss_sc,
            "nb2": float(nb2), "roi2": roi2, "nb3": float(nb3), "roi3": roi3,
        }

    # Diagnostic: Serve-Bot vs Grinder tercile breakdown on ATP Main Tour
    if "ATP Main" in label and anchor == "market" and mode == "close":
        q1, q2 = np.quantile(sub["spw_servebot"].values, [0.33, 0.67])
        print(f"  [Serve-Bot Tercile Check on {label} (cutoffs {q1:.3f} / {q2:.3f})]:")
        for tlbl, mask in [
            ("Low-SPW Grinders (bot 33%)", sub["spw_servebot"].values <= q1),
            ("Mid-SPW Balanced (mid 33%)", (sub["spw_servebot"].values > q1) & (sub["spw_servebot"].values <= q2)),
            ("High-SPW Serve-Bots (top 33%)", sub["spw_servebot"].values > q2),
        ]:
            s_sub = sub[mask]
            sb_sc = dmg.price_set_betting_from_match_prob(s_sub["cl_pm"].values, base_spw=s_sub["spw_scalar"].values, epistemic_var=0.04, best_of=3, sigma_form=sigma_form, rho_form=rho_form)
            sb_bot = dmg.price_set_betting_from_match_prob(s_sub["cl_pm"].values, base_spw=s_sub["spw_servebot"].values, epistemic_var=0.04, best_of=3, sigma_form=sigma_form, rho_form=rho_form)
            l_sc = _ll4_vec(s_sub["y4"].values, sb_sc[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values)
            l_bot = _ll4_vec(s_sub["y4"].values, sb_bot[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values)
            l_bf = _ll4_vec(s_sub["y4"].values, s_sub[["cl_p20", "cl_p21", "cl_p12", "cl_p02"]].values)
            bf_ss = (s_sub["cl_p20"] + s_sub["cl_p02"]).mean()
            print(
                f"    {tlbl:30s} (n={len(s_sub):3d}, spw={s_sub['spw_servebot'].mean():.3f}): "
                f"empSS={s_sub['y_ss'].mean()*100:4.1f}% BF_SS={bf_ss*100:4.1f}% Sc_SS={sb_sc['p_straight_sets'].mean()*100:4.1f}% Bot_SS={sb_bot['p_straight_sets'].mean()*100:4.1f}% | "
                f"4W LL: BF={l_bf.mean():.5f} Sc={l_sc.mean():.5f} Bot={l_bot.mean():.5f} (dBot-Sc={np.mean(l_bot-l_sc):+.5f}, p={_paired_t_p(l_bot-l_sc)[1]:.3g})"
            )
    return results


def eval_ridge_v7_creative_overlap(jm: pd.DataFrame) -> None:
    """Cross-verify exact `ridge_tennis_v7_0day` (`ridge_d1_mean + ridge_d2_mean`) + `creative_tennis_features`
    on the Jan-May 2026 overlap!"""
    r7_fp = SCRATCH_DIR / "ridge_tennis_v7_0day_2015_2026.parquet"
    cf_fp = SCRATCH_DIR / "creative_tennis_features_2010_2026.parquet"
    elo_fp = SCRATCH_DIR / "elo_raw_ratings_full.parquet"
    if not (r7_fp.exists() and cf_fp.exists() and elo_fp.exists()):
        return
    r7 = pd.read_parquet(r7_fp)
    r7 = r7[r7["date"] >= pd.Timestamp("2026-01-01")].copy()
    cf = pd.read_parquet(cf_fp, columns=["date", "tour", "winner_uid", "loser_uid", "court_spw_idx", "court_ace_idx", "ace_w", "ace_l"])
    cf = cf[cf["date"] >= pd.Timestamp("2026-01-01")].copy()
    names = pd.read_parquet(elo_fp, columns=["winner_uid", "winner_name", "loser_uid", "loser_name"])
    u2n = dict(zip(names["winner_uid"], names["winner_name"]))
    u2n.update(dict(zip(names["loser_uid"], names["loser_name"])))

    rc = r7.merge(cf, on=["date", "tour", "winner_uid", "loser_uid"], how="left")
    rc["w_norm"] = rc["winner_uid"].map(lambda u: _norm(u2n.get(u, "")))
    rc["l_norm"] = rc["loser_uid"].map(lambda u: _norm(u2n.get(u, "")))
    rc["k_pair"] = [tuple(sorted([_last_name(a), _last_name(b)])) for a, b in zip(rc["w_norm"], rc["l_norm"])]

    j2 = jm.merge(
        rc[["date", "tour", "k_pair", "w_norm", "l_norm", "ridge_d1_mean", "ridge_d2_mean", "court_spw_idx", "ace_w", "ace_l"]],
        on=["tour", "k_pair"],
        suffixes=("", "_r7"),
    )
    j2 = j2[(j2["dt_bf"] - j2["date"]).dt.days.between(-3, 14)].copy()
    j2 = j2[j2["w_norm"] == j2["w_norm_r7"]].drop_duplicates("market_id").reset_index(drop=True)
    if len(j2) < 30:
        return

    print(f"\n=== Cross-Check vs Production `ridge_tennis_v7_0day` + `creative_tennis_features` (Jan-May 2026 n={len(j2):,}) ===")
    for tour_k in ("atp", "wta"):
        s = j2[(j2["tour"] == tour_k) & j2["cl_ok"]].copy()
        if len(s) < 20:
            continue
        y4 = s["y4"].values.astype(int)
        y_ss = s["y_ss"].values.astype(float)
        pm = s["cl_pm"].values
        p_bf4 = s[["cl_p20", "cl_p21", "cl_p12", "cl_p02"]].values
        v_bf = _ll4_vec(y4, p_bf4)

        spw_r7 = 0.5 * (
            1.0 / (1.0 + np.exp(-np.clip(s["ridge_d1_mean"].values, -6.0, 6.0)))
            + 1.0 / (1.0 + np.exp(-np.clip(s["ridge_d2_mean"].values, -6.0, 6.0)))
        )
        spw_r7_cpi = np.where(
            s["court_spw_idx"].notna(),
            np.clip(0.75 * spw_r7 + 0.25 * s["court_spw_idx"].fillna(BASE_SPW_TOUR[tour_k]).values, 0.48, 0.74),
            np.clip(spw_r7, 0.48, 0.74),
        )
        print(f"  [{tour_k.upper()} Jan-May 2026 n={len(s):,}] BF Close 4W LL={v_bf.mean():.5f}")
        v_base = None
        for lbl, bspw in [
            ("Scalar Tour SPW", s["spw_scalar"].values),
            ("Tour x Surface SPW", s["spw_surf"].values),
            ("Ridge v7 0.5*(sig(d1)+sig(d2))", np.clip(spw_r7, 0.48, 0.74)),
            ("Ridge v7 + Creative court_spw", spw_r7_cpi),
        ]:
            sb = dmg.price_set_betting_from_match_prob(pm, base_spw=bspw, epistemic_var=0.04, best_of=3, sigma_form=0.22, rho_form=0.85)
            v4 = _ll4_vec(y4, sb[["p_2_0", "p_2_1", "p_1_2", "p_0_2"]].values)
            vss = _ll2_vec(y_ss, sb["p_straight_sets"].values)
            if v_base is None:
                v_base = v4
            d0, p0 = float(np.mean(v4 - v_base)), _paired_t_p(v4 - v_base)[1]
            print(f"    {lbl:32s} | 4W={v4.mean():.5f} (vsBF={np.mean(v4-v_bf):+.5f}, dSc={d0:+.5f}, p={p0:.3g}) | SS={vss.mean():.5f}")


def main() -> None:
    t0 = time.time()
    sb = load_betfair_setbetting()
    print(
        f"Loaded clean 4-runner Betfair 2026 SET_BETTING singles markets: n={len(sb):,} "
        f"(Close clean={int(sb['cl_ok'].sum()):,}, Open clean={int(sb['op_ok'].sum()):,})"
    )

    arch_parts = []
    for tour in ("atp", "wta"):
        raw_t = load_tour_archive(tour, min_year=2018)
        st = run_causal_servebot_state(raw_t, tour=tour)
        reg, feats = fit_servebot_spw_calibrator(st, tour=tour)
        st["ht_z"] = (st["ht_m"] - TOUR_MEAN_HT[tour]) / 10.0
        st["spw_servebot"] = np.clip(reg.predict(st[feats].values.astype(np.float64)), 0.48, 0.74)
        # Clean, production-friendly formula using ONLY fields available in `v7_ratings.parquet` + CPI/indoor:
        # 50% matchup SR mean + 35% CPI/surface + indoor (+0.015 ATP hard indoor)
        ind_bump = 0.015 * st["indoor_flag"].values if tour == "atp" else 0.008 * st["indoor_flag"].values
        st["spw_sr_cpi"] = np.clip(0.50 * st["spw_sr_avgp"].values + 0.50 * st["cpi_spw"].values + ind_bump, 0.48, 0.74)
        # Shipped production formula in `export_v7_live_ratings.py::compute_matchup_base_spw`:
        # ATP w_sr=0.85 (2019-2025 historical OLS slope=0.839) + indoor hard +0.04 logit; WTA w_sr=0.0
        env_lgt = np.log(st["spw_surf"].values / (1.0 - st["spw_surf"].values))
        sr_shift = st["d_mean_avg"].values - env_lgt
        w_sr = 0.85 if tour == "atp" else 0.0
        ind_lgt = np.where((tour == "atp") & (st["indoor_flag"].values > 0) & (st["surf"].values == "hard"), 0.04, 0.0)
        st["spw_prod_atp_sr"] = np.clip(1.0 / (1.0 + np.exp(-(env_lgt + w_sr * sr_shift + ind_lgt))), 0.48, 0.74)
        arch_parts.append(st)
    arch = pd.concat(arch_parts, ignore_index=True)

    # Historical 2019-2025 empirical Bo3 Straight-Sets check by SPW quintile (diagnostic on 20k+ matches!)
    print("\n=== Historical 2019-2025 Bo3 Empirical Straight-Sets Rate by Matchup SPW Tercile (Zero 2026 Data) ===")
    for tour in ("atp", "wta"):
        h = arch[(arch["tour"] == tour) & (arch["src_tier"] == "main") & (arch["dt"] >= "2019-01-01") & (arch["dt"] < "2026-01-01") & (arch["best_of"].fillna(3) == 3)].copy()
        # Count completed sets from score
        def _nsets(sc: Any) -> int:
            if not isinstance(sc, str) or "RET" in sc.upper():
                return 0
            toks = [t for t in sc.split() if re.match(r"^\d+-\d+", t)]
            return len(toks)
        h["nsets"] = h["score"].map(_nsets)
        h = h[h["nsets"].isin([2, 3])].copy()
        h["is_ss"] = (h["nsets"] == 2).astype(float)
        # Control for skill gap: evaluate close matches |p_kal - 0.5| <= 0.15
        hc = h[(h["p_kal"] - 0.5).abs() <= 0.15]
        q1, q2 = np.quantile(hc["spw_servebot"].values, [0.33, 0.67])
        for lbl, m in [
            ("Grinders (bot 33%)", hc["spw_servebot"] <= q1),
            ("Balanced (mid 33%)", (hc["spw_servebot"] > q1) & (hc["spw_servebot"] <= q2)),
            ("Serve-Bots (top 33%)", hc["spw_servebot"] > q2),
        ]:
            sub = hc[m]
            print(f"  {tour.upper()} close matches | {lbl:20s} (n={len(sub):4d}, spw={sub['spw_servebot'].mean():.3f}): emp_SS={sub['is_ss'].mean()*100:.2f}% (obs_spw={sub['obs_spw'].mean():.3f})")

    jm = join_setbetting_to_archive(sb, arch)
    print(f"\nJoined 2026 Betfair SET_BETTING to TML/Sackmann 2026: n={len(jm):,} verified markets")
    print("  Cohort counts:", jm["cohort"].value_counts().to_dict())

    # 1. Pure Set-Betting Structure (Market-Anchored p_match) — Close & Open
    for cohort_lbl, sub_df in [
        ("ALL Matched 2026", jm),
        ("ATP Main Tour", jm[jm["cohort"] == "ATP Main Tour"]),
        ("WTA Main Tour", jm[jm["cohort"] == "WTA Main Tour"]),
        ("Challengers (ATP Chall + WTA 125/Q)", jm[jm["src_tier"] == "chall"]),
    ]:
        eval_cohort(cohort_lbl, sub_df, mode="close", anchor="market")
        eval_cohort(cohort_lbl, sub_df, mode="open", anchor="market")

    # 2. Full Model (Causal Kalman p_match + 2D GH Set Betting) — Close & Open
    print("\n" + "=" * 95)
    print("FULL MODEL EVALUATION (Causal Model p_match + 2D GH Set Betting)")
    print("=" * 95)
    for cohort_lbl, sub_df in [
        ("ATP Main Tour", jm[jm["cohort"] == "ATP Main Tour"]),
        ("WTA Main Tour", jm[jm["cohort"] == "WTA Main Tour"]),
        ("Challengers (ATP Chall + WTA 125/Q)", jm[jm["src_tier"] == "chall"]),
    ]:
        eval_cohort(cohort_lbl, sub_df, mode="close", anchor="model")
        eval_cohort(cohort_lbl, sub_df, mode="open", anchor="model")

    # 3. Cross-check production Ridge v7 + Creative features on Jan-May 2026 overlap
    eval_ridge_v7_creative_overlap(jm)

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
