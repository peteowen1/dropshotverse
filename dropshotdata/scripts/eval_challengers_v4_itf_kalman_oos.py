"""ATP Challengers v4: 126k+ ITF Futures + Online Adaptive Kalman + Opponent-Adjusted
Serve/Return 2D GH Physics + Rank/Age/Surface/Fatigue — Strictly Walk-Forward OOS (2023-2026).

Evaluates strictly out-of-sample (expanding yearly window, zero lookahead, exact P1 <-> P2
antisymmetry) on ALL matched 2023-2026 Betfair Exchange ATP Challengers (Close & Balanced Open
`0.98 <= op_ov <= 1.10`):
  - Close LL & Balanced Open LL (paired dLL and p-values vs Kalman baseline and vs Betfair)
  - Optimal logit blend alpha vs Betfair Balanced Open and Close (walk-forward OOS + full)
  - >=3pp and >=5pp Balanced Open ROI (net 2% Betfair commission, odds <= 8.0)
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
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import tennis_physics_gh as gh

RAW_ATP_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw\github\atp")
BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4,
    "ER": 5, "RR": 6,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

BASE_SPW_SURF = {"hard": 0.635, "clay": 0.610, "grass": 0.662}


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


def _paired_t_p(diff: np.ndarray) -> tuple[float, float]:
    if len(diff) < 5:
        return float("nan"), float("nan")
    sd = float(np.std(diff, ddof=1))
    if sd <= 1e-12:
        return 0.0, 1.0
    t = float(np.mean(diff)) / (sd / math.sqrt(len(diff)))
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(t))))
    return t, p


def _parse_score_sets_games(score: Any) -> tuple[int, int, int, int, bool]:
    """Return (sets_w, sets_l, games_w, games_l, is_ret) cleanly from Sackmann score string."""
    if not isinstance(score, str) or not score.strip():
        return 0, 0, 0, 0, False
    s_up = score.upper()
    is_ret = ("RET" in s_up) or ("ABD" in s_up)
    sw = sl = gw = gl = 0
    for tok in s_up.split():
        m = re.match(r"^(\d+)-(\d+)(?:\(\d+\))?$", tok)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        # Ignore super-tiebreak 10-point third set for games, count as set
        if a >= 10 or b >= 10:
            if a > b:
                sw += 1
            elif b > a:
                sl += 1
            continue
        gw += a
        gl += b
        if max(a, b) >= 6 and abs(a - b) >= 1 and not (a == 6 and b == 5) and not (a == 5 and b == 6):
            if a > b:
                sw += 1
            elif b > a:
                sl += 1
    return sw, sl, gw, gl, is_ret


def load_atp_all_tiers(min_year: int = 2015) -> pd.DataFrame:
    """Load ATP Main + Challengers/Quali + ITF Futures in strict chronological round order."""
    use_cols = {
        "tourney_id", "tourney_date", "tourney_name", "tourney_level", "surface",
        "match_num", "round", "score", "best_of", "minutes",
        "winner_id", "winner_name", "winner_entry", "winner_hand", "winner_ht", "winner_age",
        "winner_rank", "winner_rank_points",
        "loser_id", "loser_name", "loser_entry", "loser_hand", "loser_ht", "loser_age",
        "loser_rank", "loser_rank_points",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    }
    parts: list[pd.DataFrame] = []
    for yr in range(min_year, 2027):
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
            d["src_tier"] = tier
            parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df["dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["dt", "winner_name", "loser_name"]).copy()
    df = df[~df["score"].astype(str).str.upper().str.contains("W/O|DEF|UNP", na=False)].copy()

    df["surf"] = df["surface"].fillna("Hard").astype(str).str.lower().map(
        lambda s: "clay" if "clay" in s else ("grass" if "grass" in s else "hard")
    )
    df["level_str"] = df["tourney_level"].fillna("").astype(str).str.strip().str.upper()
    df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["w_norm"] = df["winner_name"].map(_norm)
    df["l_norm"] = df["loser_name"].map(_norm)
    df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper()
    df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(int)
    df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(int)

    for col in (
        "winner_age", "loser_age", "winner_ht", "loser_ht",
        "winner_rank", "loser_rank", "winner_rank_points", "loser_rank_points",
        "minutes", "best_of",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    ):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")

    tier_prio = {"main": 0, "chall": 1, "futures": 2}
    df["_tp"] = df["src_tier"].map(tier_prio).fillna(3)
    df = df.sort_values(["dt", "tourney_name", "round_ord", "mnum", "_tp"])
    df = df.drop_duplicates(subset=["dt", "w_id", "l_id", "round_str"], keep="first")
    df = df.drop(columns=["_tp"]).reset_index(drop=True)
    return df


def build_causal_challenger_features(df: pd.DataFrame) -> pd.DataFrame:
    """Single-pass strictly-causal feature builder over Main + Challengers + ITF Futures.

    Produces features oriented as `(winner - loser)` for every `chall` row (to be randomly
    flipped 50/50 and antisymmetrically augmented during training/eval).
    """
    n = len(df)

    # Priors by tier (first-ever seen player)
    prior_kal = {"main": 0.40, "chall": -0.25, "futures": -0.95}
    prior_elo = {"main": 1560.0, "chall": 1460.0, "futures": 1350.0}
    prior_sr = {"main": 0.06, "chall": -0.02, "futures": -0.10}
    k_tier = {"main": 26.0, "chall": 24.0, "futures": 18.0}

    # 1. Fast Adaptive Kalman (proven winners: q_day=0.00055, q_match=0.008, p0=0.65)
    kal_mu: dict[str, float] = {}
    kal_p: dict[str, float] = {}
    kal_d: dict[str, int] = {}
    kal_smu: dict[tuple[str, str], float] = {}

    # 2. Slow-horizon Kalman (career ceiling; fast - slow = momentum!)
    kal2_mu: dict[str, float] = {}
    kal2_p: dict[str, float] = {}

    # 3. Elo + Set Elo + Game Elo
    elo_o: dict[str, float] = {}
    elo_s: dict[tuple[str, str], float] = {}
    set_elo: dict[str, float] = {}
    game_elo: dict[str, float] = {}

    # 4. Opponent-adjusted Serve/Return Kalman (logit scale around surface base SPW)
    srv_a: dict[str, float] = {}
    srv_av: dict[str, float] = {}
    ret_b: dict[str, float] = {}   # negative = strong returner (lowers opp serve logit)
    ret_bv: dict[str, float] = {}
    srv_as: dict[tuple[str, str], float] = {}
    ret_bs: dict[tuple[str, str], float] = {}
    sr_d: dict[str, int] = {}
    sr_n: dict[str, int] = {}

    # 5. Causal Ace / Hold / 2nd-serve EWMA (opponent-adjusted via simple tour baseline)
    ace_ewma: dict[str, float] = {}
    hold_ewma: dict[str, float] = {}
    ret_brk_ewma: dict[str, float] = {}

    # 6. History, H2H, Fatigue, Surface recency, Tier mix
    n_prior: dict[str, int] = {}
    n_itf: dict[str, int] = {}
    n_main: dict[str, int] = {}
    n_surf: dict[tuple[str, str], int] = {}
    last_surf_d: dict[tuple[str, str], int] = {}
    load14: dict[str, float] = {}
    load14_d: dict[str, int] = {}
    min14: dict[str, float] = {}
    t_cnt: dict[tuple[str, str], int] = {}
    h2h: dict[tuple[str, str], int] = {}
    last_ht: dict[str, float] = {}
    last_rank: dict[str, float] = {}
    last_rp: dict[str, float] = {}

    # Extract arrays for fast tight Python loop
    dts = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days.values
    wids = df["w_id"].values
    lids = df["l_id"].values
    surfs = df["surf"].values
    tiers = df["src_tier"].values
    levels = df["level_str"].values
    tnames = df["tourney_name"].fillna("").values
    tids = df["tourney_id"].fillna("").astype(str).values
    scores = df["score"].values
    w_ages = df["winner_age"].values
    l_ages = df["loser_age"].values
    w_hts = df["winner_ht"].values
    l_hts = df["loser_ht"].values
    w_hands = df["winner_hand"].fillna("").astype(str).values
    l_hands = df["loser_hand"].fillna("").astype(str).values
    w_ranks = df["winner_rank"].values
    l_ranks = df["loser_rank"].values
    w_rps = df["winner_rank_points"].values
    l_rps = df["loser_rank_points"].values
    w_ent = df["winner_entry"].fillna("").astype(str).str.upper().values
    l_ent = df["loser_entry"].fillna("").astype(str).str.upper().values
    mins = df["minutes"].values

    w_svpt = df["w_svpt"].values
    w_1w = df["w_1stWon"].values
    w_2w = df["w_2ndWon"].values
    w_ace = df["w_ace"].values
    w_svg = df["w_SvGms"].values
    w_bpf = df["w_bpFaced"].values
    w_bps = df["w_bpSaved"].values

    l_svpt = df["l_svpt"].values
    l_1w = df["l_1stWon"].values
    l_2w = df["l_2ndWon"].values
    l_ace = df["l_ace"].values
    l_svg = df["l_SvGms"].values
    l_bpf = df["l_bpFaced"].values
    l_bps = df["l_bpSaved"].values

    # Collect rows only for `src_tier == "chall"` from 2017+ (train 2017-2025, eval 2023-2026)
    out_rows: list[dict[str, Any]] = []
    min_rec_day = int((pd.Timestamp("2017-01-01") - pd.Timestamp("1970-01-01")).days)

    q_day = 0.00055
    q_match = 0.008
    p0 = 0.65

    q2_day = 0.00018
    q2_match = 0.003
    p2_0 = 0.55

    sr_q_day = 0.00004
    sr_q_match = 0.0012
    sr_p0 = 0.08

    for i in range(n):
        w, l, s, t, d = wids[i], lids[i], surfs[i], tiers[i], int(dts[i])
        tid = tids[i]
        beta_s = math.log(BASE_SPW_SURF[s] / (1.0 - BASE_SPW_SURF[s]))

        # --- 1. Fast Adaptive Kalman pre-match ---
        if w in kal_mu:
            mw = kal_mu[w]
            dt_w = max(0, d - kal_d[w])
            pw = min(1.20, kal_p[w] + q_day * dt_w) + q_match
        else:
            mw = prior_kal[t]
            dt_w = 180
            pw = p0
        if l in kal_mu:
            ml = kal_mu[l]
            dt_l = max(0, d - kal_d[l])
            pl = min(1.20, kal_p[l] + q_day * dt_l) + q_match
        else:
            ml = prior_kal[t]
            dt_l = 180
            pl = p0

        sw_k = kal_smu.get((w, s), 0.0)
        sl_k = kal_smu.get((l, s), 0.0)
        eta_k = (mw - ml) + 0.35 * (sw_k - sl_k)
        v_tot = pw + pl
        atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)
        kal_logit = eta_k * atten
        pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, kal_logit))))

        # --- 2. Slow Kalman pre-match ---
        if w in kal2_mu:
            mw2 = kal2_mu[w]
            pw2 = min(1.0, kal2_p[w] + q2_day * dt_w) + q2_match
        else:
            mw2 = prior_kal[t]
            pw2 = p2_0
        if l in kal2_mu:
            ml2 = kal2_mu[l]
            pl2 = min(1.0, kal2_p[l] + q2_day * dt_l) + q2_match
        else:
            ml2 = prior_kal[t]
            pl2 = p2_0
        v2 = pw2 + pl2
        kal2_logit = (mw2 - ml2) / math.sqrt(1.0 + (math.pi / 8.0) * v2)
        pk2 = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, kal2_logit))))

        # --- 3. Fixed-K Elo + Set Elo + Game Elo pre-match ---
        ew0 = elo_o.get(w, prior_elo[t])
        el0 = elo_o.get(l, prior_elo[t])
        ews = elo_s.get((w, s), ew0)
        els = elo_s.get((l, s), el0)
        e_diff = 0.65 * (ew0 - el0) + 0.35 * (ews - els)
        pe = 1.0 / (1.0 + 10.0 ** (-e_diff / 400.0))

        sew = set_elo.get(w, prior_elo[t])
        sel = set_elo.get(l, prior_elo[t])
        gew = game_elo.get(w, prior_elo[t])
        gel = game_elo.get(l, prior_elo[t])

        # --- 4. Opponent-adjusted Serve/Return Kalman pre-match ---
        if w in srv_a:
            sa_w = srv_a[w]
            rb_w = ret_b[w]
            dt_sr_w = max(0, d - sr_d[w])
            sav_w = min(0.12, srv_av[w] + sr_q_day * dt_sr_w) + sr_q_match
            rbv_w = min(0.12, ret_bv[w] + sr_q_day * dt_sr_w) + sr_q_match
        else:
            sa_w = prior_sr[t]
            rb_w = -prior_sr[t]
            sav_w = sr_p0
            rbv_w = sr_p0
        if l in srv_a:
            sa_l = srv_a[l]
            rb_l = ret_b[l]
            dt_sr_l = max(0, d - sr_d[l])
            sav_l = min(0.12, srv_av[l] + sr_q_day * dt_sr_l) + sr_q_match
            rbv_l = min(0.12, ret_bv[l] + sr_q_day * dt_sr_l) + sr_q_match
        else:
            sa_l = prior_sr[t]
            rb_l = -prior_sr[t]
            sav_l = sr_p0
            rbv_l = sr_p0

        sas_w = srv_as.get((w, s), 0.0)
        sas_l = srv_as.get((l, s), 0.0)
        rbs_w = ret_bs.get((w, s), 0.0)
        rbs_l = ret_bs.get((l, s), 0.0)

        d1_m = beta_s + sa_w + sas_w + rb_l + rbs_l
        d2_m = beta_s + sa_l + sas_l + rb_w + rbs_w
        d1_v = sav_w + rbv_l
        d2_v = sav_l + rbv_w

        # --- 5. Fatigue / Load / Bio / Rank / H2H pre-match ---
        ld14_w = load14.get(w, 0.0) * math.exp(-max(0, d - load14_d.get(w, d)) / 14.0)
        ld14_l = load14.get(l, 0.0) * math.exp(-max(0, d - load14_d.get(l, d)) / 14.0)
        m14_w = min14.get(w, 0.0) * math.exp(-max(0, d - load14_d.get(w, d)) / 14.0)
        m14_l = min14.get(l, 0.0) * math.exp(-max(0, d - load14_d.get(l, d)) / 14.0)

        # Record Challenger row (2017+) BEFORE state update!
        if t == "chall" and d >= min_rec_day:
            rk_w = float(w_ranks[i]) if np.isfinite(w_ranks[i]) and w_ranks[i] > 0 else last_rank.get(w, 600.0)
            rk_l = float(l_ranks[i]) if np.isfinite(l_ranks[i]) and l_ranks[i] > 0 else last_rank.get(l, 600.0)
            rp_w = float(w_rps[i]) if np.isfinite(w_rps[i]) and w_rps[i] >= 0 else last_rp.get(w, 0.0)
            rp_l = float(l_rps[i]) if np.isfinite(l_rps[i]) and l_rps[i] >= 0 else last_rp.get(l, 0.0)
            ag_w = float(w_ages[i]) if np.isfinite(w_ages[i]) else 24.5
            ag_l = float(l_ages[i]) if np.isfinite(l_ages[i]) else 24.5
            ht_w = float(w_hts[i]) if np.isfinite(w_hts[i]) and w_hts[i] > 140 else last_ht.get(w, 185.0)
            ht_l = float(l_hts[i]) if np.isfinite(l_hts[i]) and l_hts[i] > 140 else last_ht.get(l, 185.0)

            nw = n_prior.get(w, 0)
            nl = n_prior.get(l, 0)
            nsr_w = sr_n.get(w, 0)
            nsr_l = sr_n.get(l, 0)
            itf_sh_w = n_itf.get(w, 0) / max(1, nw)
            itf_sh_l = n_itf.get(l, 0) / max(1, nl)
            main_sh_w = n_main.get(w, 0) / max(1, nw)
            main_sh_l = n_main.get(l, 0) / max(1, nl)

            surf_rec_w = 1.0 if (d - last_surf_d.get((w, s), d - 999)) <= 35 else 0.0
            surf_rec_l = 1.0 if (d - last_surf_d.get((l, s), d - 999)) <= 35 else 0.0
            tcnt_w = t_cnt.get((w, tid), 0)
            tcnt_l = t_cnt.get((l, tid), 0)
            h2h_diff = h2h.get((w, l), 0) - h2h.get((l, w), 0)

            log_rk_diff = math.log(max(1.0, rk_l)) - math.log(max(1.0, rk_w))
            log_rp_diff = math.log1p(max(0.0, rp_w)) - math.log1p(max(0.0, rp_l))

            out_rows.append({
                "idx": i,
                "dt": df["dt"].iat[i],
                "year": df["dt"].iat[i].year,
                "tourney_name": tnames[i],
                "level_str": levels[i],
                "round_str": df["round_str"].iat[i],
                "surf": s,
                "w_id": w,
                "l_id": l,
                "w_norm": df["w_norm"].iat[i],
                "l_norm": df["l_norm"].iat[i],
                "seen_both": (w in kal_mu) and (l in kal_mu),
                "p_elo": pe,
                "p_kal": pk,
                "p_hyb": 0.5 * pe + 0.5 * pk,
                # Signed features (W - L):
                "kal_logit": kal_logit,
                "kal_mu_diff": mw - ml,
                "kal_surf_diff": sw_k - sl_k,
                "kal_p_diff": pw - pl,
                "kal_p_sum": v_tot,  # unsigned!
                "kal2_logit": kal2_logit,
                "kal_mom_diff": (mw - mw2) - (ml - ml2),
                "elo_diff": ew0 - el0,
                "elo_surf_diff": ews - els,
                "set_elo_diff": sew - sel,
                "game_elo_diff": gew - gel,
                "d1_m": d1_m,
                "d2_m": d2_m,
                "d1_v": d1_v,
                "d2_v": d2_v,
                "sr_dmean_diff": d1_m - d2_m,
                "sr_dmean_sum": d1_m + d2_m,  # unsigned!
                "sr_dvar_sum": d1_v + d2_v,   # unsigned!
                "sr_dvar_diff": d1_v - d2_v,
                "sr_surf_diff": (sas_w - sas_l) - (rbs_w - rbs_l),
                "ace_diff": ace_ewma.get(w, 0.075) - ace_ewma.get(l, 0.075),
                "hold_diff": hold_ewma.get(w, 0.78) - hold_ewma.get(l, 0.78),
                "brk_diff": ret_brk_ewma.get(w, 0.22) - ret_brk_ewma.get(l, 0.22),
                "log_rank_diff": log_rk_diff,
                "log_rp_diff": log_rp_diff,
                "kal_vs_rank": kal_logit - 0.55 * log_rk_diff,
                "age_diff": ag_w - ag_l,
                "young_rise_diff": max(0.0, 22.0 - ag_w) * max(0.0, mw - mw2) - max(0.0, 22.0 - ag_l) * max(0.0, ml - ml2),
                "ht_diff": ht_w - ht_l,
                "lefty_diff": (1.0 if w_hands[i] == "L" else 0.0) - (1.0 if l_hands[i] == "L" else 0.0),
                "log_days_diff": math.log1p(min(365, dt_w)) - math.log1p(min(365, dt_l)),
                "load14_diff": ld14_w - ld14_l,
                "min14_diff": math.log1p(m14_w) - math.log1p(m14_l),
                "tcnt_diff": float(tcnt_w - tcnt_l),
                "surf_rec_diff": surf_rec_w - surf_rec_l,
                "surf_n_diff": math.log1p(n_surf.get((w, s), 0)) - math.log1p(n_surf.get((l, s), 0)),
                "n_prior_diff": math.log1p(nw) - math.log1p(nl),
                "n_sr_diff": math.log1p(nsr_w) - math.log1p(nsr_l),
                "itf_share_diff": itf_sh_w - itf_sh_l,
                "main_share_diff": main_sh_w - main_sh_l,
                "qual_entry_diff": (1.0 if w_ent[i] == "Q" else 0.0) - (1.0 if l_ent[i] == "Q" else 0.0),
                "wc_entry_diff": (1.0 if w_ent[i] == "WC" else 0.0) - (1.0 if l_ent[i] == "WC" else 0.0),
                "ll_entry_diff": (1.0 if w_ent[i] == "LL" else 0.0) - (1.0 if l_ent[i] == "LL" else 0.0),
                "h2h_diff": float(max(-3, min(3, h2h_diff))),
                "is_clay": 1.0 if s == "clay" else 0.0,   # unsigned!
                "is_grass": 1.0 if s == "grass" else 0.0, # unsigned!
                "is_quali": 1.0 if levels[i] != "C" else 0.0, # unsigned!
            })

        # ==================== POST-MATCH STRICTLY-CAUSAL UPDATES ====================
        # 1. Fast Kalman EKF update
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

        # 2. Slow Kalman update
        info2 = max(0.05, pk2 * (1.0 - pk2))
        denom2 = 1.0 + v2 * info2
        err2 = 1.0 - pk2
        kal2_mu[w] = mw2 + (pw2 / denom2) * err2
        kal2_mu[l] = ml2 - (pl2 / denom2) * err2
        kal2_p[w] = max(0.010, pw2 * (1.0 - (pw2 * info2) / denom2))
        kal2_p[l] = max(0.010, pl2 * (1.0 - (pl2 * info2) / denom2))

        # 3. Elo + Set Elo + Game Elo updates
        kt = k_tier[t]
        elo_o[w] = ew0 + kt * (1.0 - pe)
        elo_o[l] = el0 - kt * (1.0 - pe)
        elo_s[(w, s)] = ews + 0.7 * kt * (1.0 - pe)
        elo_s[(l, s)] = els - 0.7 * kt * (1.0 - pe)

        sw_cnt, sl_cnt, gw_cnt, gl_cnt, is_ret = _parse_score_sets_games(scores[i])
        if not is_ret and (sw_cnt + sl_cnt) >= 2:
            set_frac = sw_cnt / (sw_cnt + sl_cnt)
            ps_e = 1.0 / (1.0 + 10.0 ** ((sel - sew) / 400.0))
            ks = 22.0 if t != "futures" else 16.0
            set_elo[w] = sew + ks * (set_frac - ps_e)
            set_elo[l] = sel - ks * (set_frac - ps_e)
        if not is_ret and (gw_cnt + gl_cnt) >= 12:
            # Map game fraction around 0.5 into Elo update
            g_frac = gw_cnt / (gw_cnt + gl_cnt)
            pg_e = 1.0 / (1.0 + 10.0 ** ((gel - gew) / 400.0))
            kg = 26.0 if t != "futures" else 18.0
            game_elo[w] = gew + kg * (g_frac - pg_e)
            game_elo[l] = gel - kg * (g_frac - pg_e)

        # 4. Opponent-adjusted Serve/Return Kalman update (when serve stats present)
        if np.isfinite(w_svpt[i]) and np.isfinite(l_svpt[i]) and w_svpt[i] >= 20 and l_svpt[i] >= 20:
            spw_w = (w_1w[i] + w_2w[i]) / w_svpt[i]
            spw_l = (l_1w[i] + l_2w[i]) / l_svpt[i]
            if np.isfinite(spw_w) and np.isfinite(spw_l) and 0.15 <= spw_w <= 0.95 and 0.15 <= spw_l <= 0.95:
                p1_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d1_m))))
                p2_hat = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, d2_m))))
                # Overdispersion-calibrated Fisher info on serve logit
                n1_eff = min(float(w_svpt[i]), 90.0) * 0.25
                n2_eff = min(float(l_svpt[i]), 90.0) * 0.25
                r1_inv = n1_eff * max(0.08, p1_hat * (1.0 - p1_hat))
                r2_inv = n2_eff * max(0.08, p2_hat * (1.0 - p2_hat))
                # Innovation on logit scale via single Newton/EKF step: (y - p) / (p*(1-p)) * (p*(1-p)) = (y - p)
                # EKF gain: K_a = sav / (1/r_inv + d_v) -> delta = (sav * n_eff) / (1 + d_v * r_inv) * (spw - p_hat)
                den1 = 1.0 + d1_v * r1_inv
                den2 = 1.0 + d2_v * r2_inv
                e1 = spw_w - p1_hat
                e2 = spw_l - p2_hat
                srv_a[w] = max(-0.85, min(0.85, sa_w + (sav_w * n1_eff / den1) * e1))
                ret_b[l] = max(-0.85, min(0.85, rb_l + (rbv_l * n1_eff / den1) * e1))
                srv_a[l] = max(-0.85, min(0.85, sa_l + (sav_l * n2_eff / den2) * e2))
                ret_b[w] = max(-0.85, min(0.85, rb_w + (rbv_w * n2_eff / den2) * e2))
                srv_av[w] = max(0.004, sav_w * (1.0 - (sav_w * r1_inv) / den1))
                ret_bv[l] = max(0.004, rbv_l * (1.0 - (rbv_l * r1_inv) / den1))
                srv_av[l] = max(0.004, sav_l * (1.0 - (sav_l * r2_inv) / den2))
                ret_bv[w] = max(0.004, rbv_w * (1.0 - (rbv_w * r2_inv) / den2))
                sr_d[w] = d
                sr_d[l] = d
                sr_n[w] = sr_n.get(w, 0) + 1
                sr_n[l] = sr_n.get(l, 0) + 1

                # Slow surface serve/return residual
                srv_as[(w, s)] = max(-0.35, min(0.35, 0.96 * sas_w + 0.14 * e1))
                ret_bs[(l, s)] = max(-0.35, min(0.35, 0.96 * rbs_l + 0.14 * e1))
                srv_as[(l, s)] = max(-0.35, min(0.35, 0.96 * sas_l + 0.14 * e2))
                ret_bs[(w, s)] = max(-0.35, min(0.35, 0.96 * rbs_w + 0.14 * e2))

                # Ace & Hold EWMA
                if np.isfinite(w_ace[i]) and np.isfinite(l_ace[i]):
                    ace_ewma[w] = 0.88 * ace_ewma.get(w, 0.075) + 0.12 * (float(w_ace[i]) / float(w_svpt[i]))
                    ace_ewma[l] = 0.88 * ace_ewma.get(l, 0.075) + 0.12 * (float(l_ace[i]) / float(l_svpt[i]))
                if (
                    np.isfinite(w_svg[i]) and w_svg[i] >= 4 and np.isfinite(w_bpf[i]) and np.isfinite(w_bps[i])
                    and np.isfinite(l_svg[i]) and l_svg[i] >= 4 and np.isfinite(l_bpf[i]) and np.isfinite(l_bps[i])
                ):
                    hw = max(0.0, min(1.0, 1.0 - max(0.0, w_bpf[i] - w_bps[i]) / w_svg[i]))
                    hl = max(0.0, min(1.0, 1.0 - max(0.0, l_bpf[i] - l_bps[i]) / l_svg[i]))
                    hold_ewma[w] = 0.88 * hold_ewma.get(w, 0.78) + 0.12 * hw
                    hold_ewma[l] = 0.88 * hold_ewma.get(l, 0.78) + 0.12 * hl
                    ret_brk_ewma[w] = 0.88 * ret_brk_ewma.get(w, 0.22) + 0.12 * (1.0 - hl)
                    ret_brk_ewma[l] = 0.88 * ret_brk_ewma.get(l, 0.22) + 0.12 * (1.0 - hw)

        # 5. Bookkeeping updates
        n_prior[w] = n_prior.get(w, 0) + 1
        n_prior[l] = n_prior.get(l, 0) + 1
        if t == "futures":
            n_itf[w] = n_itf.get(w, 0) + 1
            n_itf[l] = n_itf.get(l, 0) + 1
        elif t == "main":
            n_main[w] = n_main.get(w, 0) + 1
            n_main[l] = n_main.get(l, 0) + 1
        n_surf[(w, s)] = n_surf.get((w, s), 0) + 1
        n_surf[(l, s)] = n_surf.get((l, s), 0) + 1
        last_surf_d[(w, s)] = d
        last_surf_d[(l, s)] = d
        load14[w] = ld14_w + 1.0
        load14[l] = ld14_l + 1.0
        mm = float(mins[i]) if np.isfinite(mins[i]) and 15.0 <= mins[i] <= 360.0 else 95.0
        min14[w] = m14_w + mm
        min14[l] = m14_l + mm
        load14_d[w] = d
        load14_d[l] = d
        t_cnt[(w, tid)] = t_cnt.get((w, tid), 0) + 1
        t_cnt[(l, tid)] = t_cnt.get((l, tid), 0) + 1
        h2h[(w, l)] = h2h.get((w, l), 0) + 1
        if np.isfinite(w_hts[i]) and w_hts[i] > 140:
            last_ht[w] = float(w_hts[i])
        if np.isfinite(l_hts[i]) and l_hts[i] > 140:
            last_ht[l] = float(l_hts[i])
        if np.isfinite(w_ranks[i]) and w_ranks[i] > 0:
            last_rank[w] = float(w_ranks[i])
        if np.isfinite(l_ranks[i]) and l_ranks[i] > 0:
            last_rank[l] = float(l_ranks[i])
        if np.isfinite(w_rps[i]) and w_rps[i] >= 0:
            last_rp[w] = float(w_rps[i])
        if np.isfinite(l_rps[i]) and l_rps[i] >= 0:
            last_rp[l] = float(l_rps[i])

    ch = pd.DataFrame(out_rows)
    # Vectorized 2D GH exact serve/return match physics!
    p_gh14 = gh.p_match_gh_vec(
        ch["d1_m"].values, ch["d1_v"].values,
        ch["d2_m"].values, ch["d2_v"].values,
        best_of=3, sigma_form=0.14, rho_form=0.85, n_quad=5,
    )
    p_gh14_rev = gh.p_match_gh_vec(
        ch["d2_m"].values, ch["d2_v"].values,
        ch["d1_m"].values, ch["d1_v"].values,
        best_of=3, sigma_form=0.14, rho_form=0.85, n_quad=5,
    )
    # Exact antisymmetrized 2D GH logit
    ch["gh_logit_14"] = 0.5 * (_logit(p_gh14) - _logit(p_gh14_rev))
    ch["p_sr_gh"] = _sigmoid(ch["gh_logit_14"].values)

    p_gh22 = gh.p_match_gh_vec(
        ch["d1_m"].values, ch["d1_v"].values,
        ch["d2_m"].values, ch["d2_v"].values,
        best_of=3, sigma_form=0.22, rho_form=0.85, n_quad=5,
    )
    p_gh22_rev = gh.p_match_gh_vec(
        ch["d2_m"].values, ch["d2_v"].values,
        ch["d1_m"].values, ch["d1_v"].values,
        best_of=3, sigma_form=0.22, rho_form=0.85, n_quad=5,
    )
    ch["gh_logit_22"] = 0.5 * (_logit(p_gh22) - _logit(p_gh22_rev))
    ch["gh_vs_kal"] = ch["gh_logit_14"] - ch["kal_logit"]
    return ch


SIGNED_FEATURES = [
    "kal_logit", "kal_mu_diff", "kal_surf_diff", "kal_p_diff",
    "kal2_logit", "kal_mom_diff",
    "elo_diff", "elo_surf_diff", "set_elo_diff", "game_elo_diff",
    "gh_logit_14", "gh_logit_22", "gh_vs_kal",
    "sr_dmean_diff", "sr_dvar_diff", "sr_surf_diff",
    "ace_diff", "hold_diff", "brk_diff",
    "log_rank_diff", "log_rp_diff", "kal_vs_rank",
    "age_diff", "young_rise_diff", "ht_diff", "lefty_diff",
    "log_days_diff", "load14_diff", "min14_diff", "tcnt_diff",
    "surf_rec_diff", "surf_n_diff", "n_prior_diff", "n_sr_diff",
    "itf_share_diff", "main_share_diff",
    "qual_entry_diff", "wc_entry_diff", "ll_entry_diff", "h2h_diff",
]
UNSIGNED_FEATURES = ["kal_p_sum", "sr_dmean_sum", "sr_dvar_sum", "is_clay", "is_grass", "is_quali"]
ALL_FEATURES = SIGNED_FEATURES + UNSIGNED_FEATURES


def run_walk_forward_models(ch: pd.DataFrame) -> pd.DataFrame:
    """Strict expanding-window walk-forward training (2023, 2024, 2025, 2026) with exact antisymmetry."""
    import xgboost as xgb

    eval_years = [2023, 2024, 2025, 2026]
    preds = []

    for yr in eval_years:
        tr = ch[ch["year"] < yr].copy()
        te = ch[ch["year"] == yr].copy()
        if te.empty:
            continue

        # 1. Antisymmetric L2 Logistic Regression (signed features only -> exact odd symmetry, intercept=0!)
        X_tr_s = np.nan_to_num(tr[SIGNED_FEATURES].values.astype(np.float64), nan=0.0)
        X_te_s = np.nan_to_num(te[SIGNED_FEATURES].values.astype(np.float64), nan=0.0)

        # Augment both orientations for exact symmetry
        X_tr_aug = np.vstack([X_tr_s, -X_tr_s])
        y_tr_aug = np.concatenate([np.ones(len(tr)), np.zeros(len(tr))])

        scaler = StandardScaler(with_mean=False)
        X_tr_sc = scaler.fit_transform(X_tr_aug)
        X_te_sc = scaler.transform(X_te_s)

        lr = LogisticRegression(C=0.08, fit_intercept=False, max_iter=500)
        lr.fit(X_tr_sc, y_tr_aug)
        lg_tr_pos = lr.decision_function(scaler.transform(X_tr_s))
        lg_te_lr = lr.decision_function(X_te_sc)

        # 2. Antisymmetric XGBoost Offset on top of LogReg base_margin (captures nonlinear interactions:
        #    e.g. uncertainty x skill, clay x serve, age x momentum, rank x kalman!)
        X_tr_all = np.nan_to_num(tr[ALL_FEATURES].values.astype(np.float64), nan=0.0)
        X_tr_all_rev = X_tr_all.copy()
        X_tr_all_rev[:, : len(SIGNED_FEATURES)] *= -1.0
        X_tr_x = np.vstack([X_tr_all, X_tr_all_rev])
        bm_tr = np.concatenate([lg_tr_pos, -lg_tr_pos])

        X_te_all = np.nan_to_num(te[ALL_FEATURES].values.astype(np.float64), nan=0.0)
        X_te_all_rev = X_te_all.copy()
        X_te_all_rev[:, : len(SIGNED_FEATURES)] *= -1.0

        dtr = xgb.DMatrix(X_tr_x, label=y_tr_aug, base_margin=bm_tr)
        dte_f = xgb.DMatrix(X_te_all, base_margin=lg_te_lr)
        dte_r = xgb.DMatrix(X_te_all_rev, base_margin=-lg_te_lr)

        # Standalone XGBoost (no base margin) for ensemble diversity
        dtr_raw = xgb.DMatrix(X_tr_x, label=y_tr_aug)
        dte_f_raw = xgb.DMatrix(X_te_all)
        dte_r_raw = xgb.DMatrix(X_te_all_rev)

        params_off = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 3,
            "learning_rate": 0.03,
            "subsample": 0.80,
            "colsample_bytree": 0.70,
            "min_child_weight": 80,
            "reg_lambda": 25.0,
            "reg_alpha": 2.0,
            "tree_method": "hist",
            "seed": 42 + yr,
            "nthread": 4,
        }
        bst_off = xgb.train(params_off, dtr, num_boost_round=180, verbose_eval=False)
        lg_te_off = 0.5 * (
            bst_off.predict(dte_f, output_margin=True) - bst_off.predict(dte_r, output_margin=True)
        )

        params_raw = dict(params_off, max_depth=4, learning_rate=0.035, min_child_weight=60, reg_lambda=15.0)
        bst_raw = xgb.train(params_raw, dtr_raw, num_boost_round=280, verbose_eval=False)
        lg_te_raw = 0.5 * (
            bst_raw.predict(dte_f_raw, output_margin=True) - bst_raw.predict(dte_r_raw, output_margin=True)
        )

        te["p_v4_lr"] = _sigmoid(lg_te_lr)
        te["p_v4_off"] = _sigmoid(lg_te_off)
        te["p_v4_xgb"] = _sigmoid(lg_te_raw)
        te["p_v4_ens"] = _sigmoid(0.35 * lg_te_lr + 0.45 * lg_te_off + 0.20 * lg_te_raw)

        # Also fit a minimal "Kalman+Rank+Age" ablation to isolate feature contributions
        abl_cols = ["kal_logit", "kal_surf_diff", "kal2_logit", "log_rank_diff", "log_rp_diff", "age_diff"]
        Xa_tr = np.nan_to_num(tr[abl_cols].values.astype(np.float64), nan=0.0)
        Xa_te = np.nan_to_num(te[abl_cols].values.astype(np.float64), nan=0.0)
        sc_a = StandardScaler(with_mean=False)
        Xa_tr_s = sc_a.fit_transform(np.vstack([Xa_tr, -Xa_tr]))
        lr_a = LogisticRegression(C=0.1, fit_intercept=False, max_iter=300)
        lr_a.fit(Xa_tr_s, y_tr_aug)
        te["p_kal_rk_age"] = _sigmoid(lr_a.decision_function(sc_a.transform(Xa_te)))

        preds.append(te)

        # Print top standardized LR weights for final fold (2026)
        if yr == 2026:
            coefs = pd.Series(lr.coef_[0], index=SIGNED_FEATURES).reindex(
                pd.Series(np.abs(lr.coef_[0]), index=SIGNED_FEATURES).sort_values(ascending=False).index
            )
            print("\nTop 12 standardized Challenger v4 LogReg weights (trained on 2017-2025):")
            for k, v in coefs.head(12).items():
                print(f"  {k:22s}: {v:+.4f}")

    return pd.concat(preds, ignore_index=True)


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
    res["op_p_w"] = np.where(
        (res["op_ov"] >= 0.98) & (res["op_ov"] <= 1.10) & (res["op_o_w"] > 1.01) & (res["op_o_l"] > 1.01),
        (1.0 / res["op_o_w"]) / res["op_ov"],
        np.nan,
    )
    return res


def join_betfair(df: pd.DataFrame, bf: pd.DataFrame) -> pd.DataFrame:
    sub = df.copy()
    sub["w_last"] = sub["w_norm"].map(_last_name)
    sub["l_last"] = sub["l_norm"].map(_last_name)
    jm = sub.merge(bf, on=["w_last", "l_last"], suffixes=("", "_bf"))
    jm = jm[(jm["w_norm"].str[:1] == jm["w_norm_bf"].str[:1]) & (jm["l_norm"].str[:1] == jm["l_norm_bf"].str[:1])]
    jm["gap"] = (jm["bf_date"] - jm["dt"]).dt.days
    jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= 10)].copy()
    jm["abs_gap"] = jm["gap"].abs()
    jm = jm.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(["dt", "w_id", "l_id", "round_str"]).copy()
    jm = jm[jm["cl_p_w"].notna() & (jm["cl_p_w"] > 0.01) & (jm["cl_p_w"] < 0.99)].copy()
    return jm.sort_values("market_id").reset_index(drop=True)


def _optimal_blend(y: np.ndarray, p_mkt: np.ndarray, p_mod: np.ndarray) -> tuple[float, float, float, float]:
    """Fit logit blend alpha in [0, 1]: p = sigmoid((1-a)*logit(p_mkt) + a*logit(p_mod)).
    Returns (alpha, ll_blend, dLL_vs_mkt, p_val_vs_mkt).
    """
    lm = _logit(p_mkt)
    ld = _logit(p_mod)
    ll_m = _ll_vec(y, p_mkt)

    def obj(a: float) -> float:
        pb = _sigmoid((1.0 - a) * lm + a * ld)
        return float(np.mean(_ll_vec(y, pb)))

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    a_opt = float(res.x)
    pb = _sigmoid((1.0 - a_opt) * lm + a_opt * ld)
    ll_b = _ll_vec(y, pb)
    _, pv = _paired_t_p(ll_b - ll_m)
    return a_opt, float(np.mean(ll_b)), float(np.mean(ll_b - ll_m)), pv


def _wf_blend_oos(jm: pd.DataFrame, yy: np.ndarray, p_mkt: np.ndarray, p_mod: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Strictly walk-forward blend on 2024-2026 (fit alpha on strictly prior years)."""
    yrs = jm["year"].values
    lm = _logit(p_mkt)
    ld = _logit(p_mod)
    pb_all = np.full(len(yy), np.nan)
    for yr in (2024, 2025, 2026):
        tr = mask & (yrs < yr)
        te = mask & (yrs == yr)
        if tr.sum() < 100 or te.sum() < 50:
            continue
        a, _, _, _ = _optimal_blend(yy[tr], p_mkt[tr], p_mod[tr])
        pb_all[te] = _sigmoid((1.0 - a) * lm[te] + a * ld[te])
    ok = np.isfinite(pb_all)
    ll_m = _ll_vec(yy[ok], p_mkt[ok])
    ll_b = _ll_vec(yy[ok], pb_all[ok])
    _, pv = _paired_t_p(ll_b - ll_m)
    return float(np.mean(ll_b)), float(np.mean(ll_b - ll_m)), pv


def eval_slice(label: str, jm: pd.DataFrame) -> None:
    rng = np.random.default_rng(42)
    flip = rng.random(len(jm)) < 0.5
    yy = np.where(flip, 0.0, 1.0)
    cl_p = np.where(flip, 1.0 - jm["cl_p_w"].values, jm["cl_p_w"].values)
    op_ok = jm["op_p_w"].notna().values
    op_p = np.where(flip, 1.0 - jm["op_p_w"].fillna(0.5).values, jm["op_p_w"].fillna(0.5).values)
    o_op_1 = np.where(flip, jm["op_o_l"].values, jm["op_o_w"].values)
    o_op_0 = np.where(flip, jm["op_o_w"].values, jm["op_o_l"].values)
    o_cl_1 = np.where(flip, jm["cl_o_l"].values, jm["cl_o_w"].values)
    o_cl_0 = np.where(flip, jm["cl_o_w"].values, jm["cl_o_l"].values)

    v_cl = _ll_vec(yy, cl_p)
    v_op = _ll_vec(yy[op_ok], op_p[op_ok])
    p_kal_b = np.where(flip, 1.0 - jm["p_kal"].values, jm["p_kal"].values)
    v_kal_cl = _ll_vec(yy, p_kal_b)
    v_kal_op = _ll_vec(yy[op_ok], p_kal_b[op_ok])

    print(f"\n================ {label} (n={len(jm):,} Close | n={int(op_ok.sum()):,} BalOpen | seen_both={jm['seen_both'].mean()*100:.1f}%) ================")
    print(f"  Betfair Close LL = {v_cl.mean():.5f} | Betfair BalOpen LL = {v_op.mean():.5f}")

    models = [
        ("p_elo", "Fixed-K Elo (+ITF)"),
        ("p_kal", "Online Kalman (+ITF)"),
        ("p_sr_gh", "Opp-Adj SR 2D-GH Only"),
        ("p_kal_rk_age", "Kalman + Rank + Age"),
        ("p_v4_lr", "Chall v4 LogReg"),
        ("p_v4_xgb", "Chall v4 XGB"),
        ("p_v4_off", "Chall v4 XGB-Offset"),
        ("p_v4_ens", "Chall v4 Ensemble"),
    ]

    for col, nm in models:
        pm = np.where(flip, 1.0 - jm[col].values, jm[col].values)
        vm_cl = _ll_vec(yy, pm)
        vm_op = _ll_vec(yy[op_ok], pm[op_ok])
        _, p_vs_kal = _paired_t_p(vm_cl - v_kal_cl)
        _, p_vs_bfop = _paired_t_p(vm_op - v_op)

        a_op, ll_bop, d_bop, p_bop = _optimal_blend(yy[op_ok], op_p[op_ok], pm[op_ok])
        a_cl, ll_bcl, d_bcl, p_bcl = _optimal_blend(yy, cl_p, pm)

        # >=3pp & >=5pp Balanced Open ROI (2% comm, odds <= 8.0)
        rois = []
        for edge in (0.03, 0.05):
            b1 = op_ok & ((pm - op_p) >= edge) & (o_op_1 > 1.01) & (o_op_1 <= 8.0)
            b0 = op_ok & (((1.0 - pm) - (1.0 - op_p)) >= edge) & (o_op_0 > 1.01) & (o_op_0 <= 8.0)
            pnl = np.concatenate([
                np.where(yy[b1] == 1, (o_op_1[b1] - 1.0) * 0.98, -1.0),
                np.where(yy[b0] == 0, (o_op_0[b0] - 1.0) * 0.98, -1.0),
            ])
            roi = float(np.mean(pnl)) * 100.0 if len(pnl) > 0 else float("nan")
            _, pv_roi = _paired_t_p(pnl) if len(pnl) >= 10 else (float("nan"), float("nan"))
            rois.append((len(pnl), roi, pv_roi))

        print(
            f"  {nm:21s} | Cl={vm_cl.mean():.5f} (dKal={vm_cl.mean()-v_kal_cl.mean():+.5f}, p={p_vs_kal:.3g})"
            f" | Op={vm_op.mean():.5f} (vsBF={vm_op.mean()-v_op.mean():+.5f}, p={p_vs_bfop:.3g})"
            f" | BlOp a={a_op:.2f} d={d_bop:+.5f}(p={p_bop:.3g}) | BlCl a={a_cl:.2f} d={d_bcl:+.5f}(p={p_bcl:.3g})"
            f" | >=3pp:{rois[0][0]:4d}b {rois[0][1]:+5.2f}%(p={rois[0][2]:.3g}) | >=5pp:{rois[1][0]:4d}b {rois[1][1]:+5.2f}%(p={rois[1][2]:.3g})"
        )

    # Strictly walk-forward blend (2024-2026) and year-by-year breakdown for Chall v4 Ensemble
    pm_ens = np.where(flip, 1.0 - jm["p_v4_ens"].values, jm["p_v4_ens"].values)
    wf_op_ll, wf_op_d, wf_op_p = _wf_blend_oos(jm, yy, op_p, pm_ens, op_ok)
    wf_cl_ll, wf_cl_d, wf_cl_p = _wf_blend_oos(jm, yy, cl_p, pm_ens, np.ones(len(jm), dtype=bool))
    print(f"  [Strict WF 2024-26 Blend (Chall v4 Ens)] BalOpen: LL={wf_op_ll:.5f} dBF={wf_op_d:+.5f} (p={wf_op_p:.4g}) | Close: LL={wf_cl_ll:.5f} dBF={wf_cl_d:+.5f} (p={wf_cl_p:.4g})")

    # Year-by-year table for Chall v4 Ensemble
    print("  Year-by-year (Chall v4 Ensemble vs Betfair Balanced Open & Close):")
    for yr in (2023, 2024, 2025, 2026):
        m_yr = jm["year"].values == yr
        m_op = m_yr & op_ok
        if m_yr.sum() < 20:
            continue
        l_mod_cl = _ll_vec(yy[m_yr], pm_ens[m_yr]).mean()
        l_bf_cl = _ll_vec(yy[m_yr], cl_p[m_yr]).mean()
        l_mod_op = _ll_vec(yy[m_op], pm_ens[m_op]).mean()
        l_bf_op = _ll_vec(yy[m_op], op_p[m_op]).mean()
        b1 = m_op & ((pm_ens - op_p) >= 0.03) & (o_op_1 > 1.01) & (o_op_1 <= 8.0)
        b0 = m_op & (((1.0 - pm_ens) - (1.0 - op_p)) >= 0.03) & (o_op_0 > 1.01) & (o_op_0 <= 8.0)
        pnl3 = np.concatenate([
            np.where(yy[b1] == 1, (o_op_1[b1] - 1.0) * 0.98, -1.0),
            np.where(yy[b0] == 0, (o_op_0[b0] - 1.0) * 0.98, -1.0),
        ])
        b1_5 = m_op & ((pm_ens - op_p) >= 0.05) & (o_op_1 > 1.01) & (o_op_1 <= 8.0)
        b0_5 = m_op & (((1.0 - pm_ens) - (1.0 - op_p)) >= 0.05) & (o_op_0 > 1.01) & (o_op_0 <= 8.0)
        pnl5 = np.concatenate([
            np.where(yy[b1_5] == 1, (o_op_1[b1_5] - 1.0) * 0.98, -1.0),
            np.where(yy[b0_5] == 0, (o_op_0[b0_5] - 1.0) * 0.98, -1.0),
        ])
        print(
            f"    {yr}: n={m_yr.sum():4d} (Op={m_op.sum():4d}) | Cl={l_mod_cl:.5f} (BF {l_bf_cl:.5f}, d={l_mod_cl-l_bf_cl:+.5f})"
            f" | Op={l_mod_op:.5f} (BF {l_bf_op:.5f}, d={l_mod_op-l_bf_op:+.5f})"
            f" | >=3pp: {len(pnl3):4d}b {100*pnl3.mean() if len(pnl3) else np.nan:+5.2f}%"
            f" | >=5pp: {len(pnl5):4d}b {100*pnl5.mean() if len(pnl5) else np.nan:+5.2f}%"
        )


def main() -> None:
    t0 = time.time()
    print("Loading ATP Main + Challengers/Quali + ITF Futures (2015-2026)...", flush=True)
    df = load_atp_all_tiers(min_year=2015)
    print(
        f"Loaded {len(df):,} ATP matches "
        f"(main={(df['src_tier']=='main').sum():,}, chall={(df['src_tier']=='chall').sum():,}, "
        f"futures={(df['src_tier']=='futures').sum():,}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    t1 = time.time()
    ch = build_causal_challenger_features(df)
    print(f"Built causal Challenger features for {len(ch):,} rows (2017-2026) in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    oos = run_walk_forward_models(ch)
    print(f"Completed strict expanding walk-forward OOS (2023-2026, n={len(oos):,}) in {time.time()-t2:.1f}s", flush=True)

    bf = load_betfair_tennis()
    jm_all = join_betfair(oos, bf)
    eval_slice("ATP Challengers + Tour Quali ALL (2023-2026 OOS)", jm_all)

    jm_pure = jm_all[jm_all["level_str"] == "C"].reset_index(drop=True)
    eval_slice("ATP Pure Challengers ONLY (level=='C', 2023-2026 OOS)", jm_pure)

    print(f"\nTotal elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
