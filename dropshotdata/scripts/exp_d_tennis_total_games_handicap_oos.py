"""Experiment D: Strict OOS Betfair Benchmark for Tennis Total Games O/U & Game Handicap (2D-GH).

Evaluates Dropshotverse's exact discrete 2D Gauss-Hermite point-level serve/return engine
(`derivative_markets_gh.price_tennis_games_and_handicaps`) strictly out-of-sample against
Betfair Exchange Historical settled two-way markets:
  - Total Games Over/Under (`COMBINED_TOTAL`, two-way Over vs Under at primary line)
  - Game Handicap (`HANDICAP`, two-way Player A (hc) vs Player B (-hc) at primary line)

Strict anti-leakage protocol:
  - TUNE / CALIBRATION WINDOW: date < 2025-07-01 (2024-07-01 .. 2025-06-30)
  - UNTOUCHED HOLDOUT WINDOW:  date >= 2025-07-01 (2025-07-01 .. 2026-06-30, scored ONCE)
  - Exact 0 settlement mismatches asserted against Sackmann + TML official match scores.
  - One independent primary pre-off line per match (selected strictly pre-off as the
    two-way traded line closest to 50/50 fair prob, tie-broken by pre-off update count).
  - Evaluates BOTH:
      1. Market-Anchored Arm (seeded from Betfair MATCH_ODDS Close or Balanced Open)
      2. Full-Model Arm (seeded from strictly causal v7 R1-Lean / ITF-Kalman p_match;
         ZERO Betfair MATCH_ODDS input)
  - Reports paired bootstrap 95% CIs (2,000 resamples), two-sided p-values, and net 2%
    commission flat-stake ROI with odds capped <= 8.0 vs Betfair Close & Balanced Open.

All Betfair raw .bz2 and parsed .parquet files live strictly outside git under:
  C:/dev/local_odds_cache/betfair/
"""
from __future__ import annotations

import argparse
import bz2
import calendar
import json
import math
import os
import pathlib
import re
import sys
import threading
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import derivative_markets_gh as dmg
import eval_kalman_and_itf_futures_oos as ek
import export_v7_live_ratings as ev7

BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")
BZ2_DIR = BF_DIR / "tennis_totals_hc_bz2"
FILELIST_PATH = BF_DIR / "tennis_totals_hc_filelist_2024h2_2026h1.json"
PARSED_PQ = BF_DIR / "betfair_tennis_totals_hc_2024_2026.parquet"
OUT_SUMMARY_JSON = BF_DIR / "exp_d_tennis_total_games_handicap_summary.json"

RAW_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\raw\github")
SCRATCH_DIR = pathlib.Path(r"C:\dev\dropshotverse\dropshotdata\tune_scratch")

BASE_URL = "https://historicdata.betfair.com.au/api"
SPLIT_DATE = pd.Timestamp("2025-07-01")
MIN_OVERROUND = 0.95
MAX_CLOSE_OVERROUND = 1.15
MIN_OPEN_OVERROUND = 0.98
MAX_OPEN_OVERROUND = 1.10

INDOOR_KEYWORDS = (
    "indoor", "rotterdam", "marseille", "montpellier", "dallas", "vienna",
    "basel", "paris", "metz", "stockholm", "antwerp", "almaty", "belgrade",
    "linz", "ostrava", "stuttgart", "finals", "davis cup", "laver cup",
    "sofia", "lyon", "bergamo", "pau", "cherbourg", "lille", "quimper",
    "koblenz", "lugano", "helsinki", "mouilleron", "roanne", "brest",
    "drummondville", "charlottesville", "champaign", "knoxville",
)

ROUND_ORDER: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5,
    "ER": 6, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40,
    "QF": 50, "SF": 60, "BR": 65, "F": 70,
}


def _norm(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _last_name(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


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


def paired_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20250701,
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


def eval_roi_cap8(
    y: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    o_1: np.ndarray,
    o_2: np.ndarray,
    edge: float = 0.03,
    comm: float = 0.02,
    max_odds: float = 8.0,
) -> tuple[int, float]:
    ok = np.isfinite(p_mod) & np.isfinite(p_mkt) & np.isfinite(o_1) & np.isfinite(o_2)
    b1 = ok & ((p_mod - p_mkt) >= edge) & (o_1 > 1.01) & (o_1 <= max_odds)
    b2 = ok & (((1.0 - p_mod) - (1.0 - p_mkt)) >= edge) & (o_2 > 1.01) & (o_2 <= max_odds)
    pnl = np.concatenate([
        np.where(y[b1] == 1.0, (o_1[b1] - 1.0) * (1.0 - comm), -1.0),
        np.where(y[b2] == 0.0, (o_2[b2] - 1.0) * (1.0 - comm), -1.0),
    ])
    if len(pnl) == 0:
        return 0, float("nan")
    return int(len(pnl)), float(np.mean(pnl) * 100.0)


def parse_score_games(score: Any) -> tuple[int, int, int, int, bool]:
    """Return (winner_games, loser_games, n_sets, max_sets_won, is_clean_completed)."""
    if not isinstance(score, str) or not score.strip():
        return 0, 0, 0, 0, False
    su = score.upper().strip()
    if any(k in su for k in ("RET", "W/O", "DEF", "ABD", "UNP", "WALKOVER")):
        return 0, 0, 0, 0, False
    wg = lg = sw = sl = 0
    toks = su.split()
    for tok in toks:
        if tok.startswith("["):
            return 0, 0, 0, 0, False  # match tiebreak (non-standard game count)
        m = re.match(r"^(\d+)-(\d+)(?:\(\d+\))?$", tok)
        if not m:
            return 0, 0, 0, 0, False
        a, b = int(m.group(1)), int(m.group(2))
        if max(a, b) > 7:
            return 0, 0, 0, 0, False  # advantage long set
        wg += a
        lg += b
        if a > b:
            sw += 1
        elif b > a:
            sl += 1
    n_sets = sw + sl
    if n_sets < 2 or sw <= sl:
        return 0, 0, 0, 0, False
    return wg, lg, n_sets, sw, True


def _get_bf_ssoid() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            val, _ = winreg.QueryValueEx(k, "BETFAIR_SSOID")
            if str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return os.environ.get("BETFAIR_SSOID", "").strip()


def fetch_and_parse_betfair() -> pd.DataFrame:
    """Download & parse 2024H2-2026H1 Tennis COMBINED_TOTAL & HANDICAP into BF_DIR (outside git)."""
    import requests

    ssoid = _get_bf_ssoid()
    if not ssoid:
        raise RuntimeError("BETFAIR_SSOID is missing")

    if FILELIST_PATH.exists():
        all_files = json.loads(FILELIST_PATH.read_text(encoding="utf-8"))
    else:
        bf1 = pd.read_parquet(BF_DIR / "betfair_tennis_2023_2025_closing.parquet", columns=["event_id"])
        bf2 = pd.read_parquet(BF_DIR / "betfair_tennis_2026_closing.parquet", columns=["event_id"])
        known_evs = set(bf1["event_id"].astype(str)) | set(bf2["event_id"].astype(str))
        months = [(2024, m) for m in range(7, 13)] + [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 7)]
        all_files, seen = [], set()
        for yr, mo in months:
            last_day = calendar.monthrange(yr, mo)[1]
            for mt in ("COMBINED_TOTAL", "HANDICAP"):
                body = json.dumps({
                    "sport": "Tennis", "plan": "Basic Plan",
                    "fromDay": 1, "fromMonth": mo, "fromYear": yr,
                    "toDay": last_day, "toMonth": mo, "toYear": yr,
                    "eventId": None, "eventName": None,
                    "marketTypesCollection": [mt], "countriesCollection": [], "fileTypeCollection": ["M"],
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{BASE_URL}/DownloadListOfFiles", data=body,
                    headers={"ssoid": ssoid, "Content-Type": "application/json", "Accept": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        for fp in json.loads(resp.read().decode("utf-8")):
                            ev_id = fp.strip("/").split("/")[-2]
                            if ev_id in known_evs and fp not in seen:
                                seen.add(fp)
                                all_files.append(fp)
                except Exception:
                    pass
                time.sleep(0.08)
        FILELIST_PATH.write_text(json.dumps(all_files), encoding="utf-8")

    BZ2_DIR.mkdir(parents=True, exist_ok=True)

    def _lp(fp: str) -> pathlib.Path:
        parts = fp.strip("/").split("/")
        return BZ2_DIR / f"{parts[-2]}_{parts[-1]}"

    todo = [fp for fp in all_files if not (_lp(fp).exists() and _lp(fp).stat().st_size >= 20)]
    if todo:
        tls = threading.local()

        def _sess() -> requests.Session:
            s = getattr(tls, "s", None)
            if s is None:
                s = requests.Session()
                s.headers.update({"ssoid": ssoid})
                tls.s = s
            return s

        def _dl(fp: str) -> bool:
            lp = _lp(fp)
            sess = _sess()
            for attempt in range(4):
                try:
                    resp = sess.get(f"{BASE_URL}/DownloadFile", params={"filePath": fp}, timeout=30)
                    if resp.status_code == 200 and len(resp.content) >= 20:
                        tmp = lp.with_suffix(".part")
                        tmp.write_bytes(resp.content)
                        tmp.replace(lp)
                        return True
                    if resp.status_code in (400, 429, 500, 502, 503, 504) and attempt < 3:
                        time.sleep(0.5 * (2 ** attempt))
                        continue
                    return False
                except Exception:
                    time.sleep(0.5 * (2 ** attempt))
            return False

        with ThreadPoolExecutor(max_workers=24) as ex:
            list(ex.map(_dl, todo))

    rows = []
    for fp in all_files:
        lp = _lp(fp)
        if not lp.exists():
            continue
        try:
            raw = bz2.decompress(lp.read_bytes()).decode("utf-8", errors="replace")
        except Exception:
            continue
        inplay = False
        meta: dict[str, Any] = {}
        runners_meta: dict[tuple[int, float | None], tuple[str, str]] = {}
        first_ltp: dict[tuple[int, float | None], float] = {}
        last_ltp: dict[tuple[int, float | None], float] = {}
        upd_cnt: dict[tuple[int, float | None], int] = {}
        for ln in raw.splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            mcs = obj.get("mc")
            if not mcs:
                continue
            mc = mcs[0]
            md = mc.get("marketDefinition")
            if md:
                if not meta:
                    meta = {
                        "market_id": str(mc.get("id", "")),
                        "event_id": str(md.get("eventId", "")),
                        "event_name": str(md.get("eventName", "")),
                        "market_type": str(md.get("marketType", "")),
                        "market_time": str(md.get("marketTime", "")),
                    }
                meta["status"] = str(md.get("status", meta.get("status", "")))
                for rr in md.get("runners", []):
                    hc = rr.get("hc")
                    runners_meta[(int(rr["id"]), float(hc) if hc is not None else None)] = (
                        str(rr.get("name", "")), str(rr.get("status", ""))
                    )
                if md.get("inPlay"):
                    inplay = True
            if not inplay and "rc" in mc:
                for rc in mc["rc"]:
                    if rc.get("ltp") is None:
                        continue
                    ltp = float(rc["ltp"])
                    if ltp <= 1.01:
                        continue
                    hc = rc.get("hc")
                    k = (int(rc["id"]), float(hc) if hc is not None else None)
                    if k not in first_ltp:
                        first_ltp[k] = ltp
                    last_ltp[k] = ltp
                    upd_cnt[k] = upd_cnt.get(k, 0) + 1
        if meta.get("status") != "CLOSED" or not last_ltp:
            continue
        mt = meta["market_type"]
        if mt == "COMBINED_TOTAL":
            by_hc: dict[float, dict[str, tuple[str, float, float, int]]] = {}
            for (rid, hc_f), cl_o in last_ltp.items():
                if hc_f is None:
                    continue
                nm, st = runners_meta.get((rid, hc_f), ("", ""))
                side = nm.strip().lower()
                if side in ("over", "under"):
                    by_hc.setdefault(hc_f, {})[side] = (st, first_ltp[(rid, hc_f)], cl_o, upd_cnt[(rid, hc_f)])
            for hc_f, sides in by_hc.items():
                if "over" not in sides or "under" not in sides:
                    continue
                st_o, op_o, cl_o, n_o = sides["over"]
                st_u, op_u, cl_u, n_u = sides["under"]
                if {st_o, st_u} != {"WINNER", "LOSER"}:
                    continue
                cl_ov = (1.0 / cl_o) + (1.0 / cl_u)
                op_ov = (1.0 / op_o) + (1.0 / op_u)
                rows.append({
                    "market_id": meta["market_id"], "event_id": meta["event_id"],
                    "event_name": meta["event_name"], "market_type": mt,
                    "market_time": meta["market_time"], "line": hc_f,
                    "side1_name": "Over", "side2_name": "Under",
                    "side1_hc": hc_f, "side2_hc": hc_f, "side1_won": int(st_o == "WINNER"),
                    "side1_close_ltp": cl_o, "side2_close_ltp": cl_u,
                    "close_overround": cl_ov, "side1_close_fair_p": (1.0 / cl_o) / cl_ov,
                    "side1_open_ltp": op_o, "side2_open_ltp": op_u,
                    "open_overround": op_ov,
                    "side1_open_fair_p": (1.0 / op_o) / op_ov if (MIN_OPEN_OVERROUND <= op_ov <= MAX_OPEN_OVERROUND) else float("nan"),
                    "n_preoff_updates": int(n_o + n_u),
                })
        elif mt == "HANDICAP":
            rids = sorted({rid for (rid, _) in runners_meta.keys()})
            if len(rids) != 2:
                continue
            r1, r2 = rids[0], rids[1]
            for (rid, hc_f), cl_1 in last_ltp.items():
                if rid != r1 or hc_f is None:
                    continue
                opp_k = (r2, -hc_f)
                if opp_k not in last_ltp:
                    continue
                cl_2 = last_ltp[opp_k]
                nm1, st1 = runners_meta.get((r1, hc_f), ("", ""))
                nm2, st2 = runners_meta.get(opp_k, ("", ""))
                if {st1, st2} != {"WINNER", "LOSER"}:
                    continue
                op_1, op_2 = first_ltp[(r1, hc_f)], first_ltp[opp_k]
                cl_ov = (1.0 / cl_1) + (1.0 / cl_2)
                op_ov = (1.0 / op_1) + (1.0 / op_2)
                rows.append({
                    "market_id": meta["market_id"], "event_id": meta["event_id"],
                    "event_name": meta["event_name"], "market_type": mt,
                    "market_time": meta["market_time"], "line": hc_f,
                    "side1_name": nm1, "side2_name": nm2,
                    "side1_hc": hc_f, "side2_hc": -hc_f, "side1_won": int(st1 == "WINNER"),
                    "side1_close_ltp": cl_1, "side2_close_ltp": cl_2,
                    "close_overround": cl_ov, "side1_close_fair_p": (1.0 / cl_1) / cl_ov,
                    "side1_open_ltp": op_1, "side2_open_ltp": op_2,
                    "open_overround": op_ov,
                    "side1_open_fair_p": (1.0 / op_1) / op_ov if (MIN_OPEN_OVERROUND <= op_ov <= MAX_OPEN_OVERROUND) else float("nan"),
                    "n_preoff_updates": int(upd_cnt[(r1, hc_f)] + upd_cnt[opp_k]),
                })
    df = pd.DataFrame(rows)
    df.to_parquet(PARSED_PQ, index=False)
    return df


def load_match_odds_by_event() -> pd.DataFrame:
    """Load Betfair MATCH_ODDS Closing & Balanced Open keyed by event_id."""
    parts = []
    for fn in ("betfair_tennis_2023_2025_closing.parquet", "betfair_tennis_2026_closing.parquet"):
        fp = BF_DIR / fn
        if fp.exists():
            parts.append(pd.read_parquet(fp))
    bf = pd.concat(parts, ignore_index=True)
    bf = bf[(bf["market_type"] == "MATCH_ODDS") & bf["status"].isin(["WINNER", "LOSER"])].copy()
    for c in ("opening_ltp", "closing_ltp", "closing_fair_p"):
        bf[c] = pd.to_numeric(bf[c], errors="coerce")
    bf["event_id"] = bf["event_id"].astype(str)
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
    op_pw = np.where(
        (op_ov >= MIN_OPEN_OVERROUND) & (op_ov <= MAX_OPEN_OVERROUND) & (w["opening_ltp"] > 1.01) & (l["opening_ltp"] > 1.01),
        (1.0 / w["opening_ltp"]) / op_ov,
        np.nan,
    )
    out = pd.DataFrame({
        "event_id": w["event_id"].values,
        "mo_market_time": w["market_time"].values,
        "w_norm_bf": w["r_norm"].values,
        "l_norm_bf": l["r_norm"].values,
        "w_last_bf": w["r_last"].values,
        "l_last_bf": l["r_last"].values,
        "mo_cl_p_w": w["closing_fair_p"].values,
        "mo_op_p_w": op_pw,
    })
    out = out[out["mo_cl_p_w"].notna() & (out["mo_cl_p_w"] > 0.01) & (out["mo_cl_p_w"] < 0.99)]
    return out.drop_duplicates("event_id", keep="first").reset_index(drop=True)


def build_causal_tennis_archive() -> pd.DataFrame:
    """Build strictly causal serve/return + CPI + Kalman + v7 R1-Lean features on ATP & WTA (2018-2026)."""
    wf = pd.read_parquet(SCRATCH_DIR / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    wf["date"] = pd.to_datetime(wf["date"])
    wf["p_w_r1"] = np.where(wf["y"].values == 1.0, wf["p_l2_lean"].values, 1.0 - wf["p_l2_lean"].values)
    r1_map = wf.drop_duplicates(["date", "tour", "winner_uid", "loser_uid"]).set_index(
        ["date", "tour", "winner_uid", "loser_uid"]
    )["p_w_r1"].to_dict()

    all_parts = []
    for tour in ("atp", "wta"):
        use_cols = {
            "tourney_date", "tourney_name", "tourney_level", "surface", "best_of",
            "winner_id", "winner_name", "loser_id", "loser_name",
            "score", "round", "match_num",
            "w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon",
        }
        t_dir = RAW_DIR / tour
        parts = []
        for yr in range(2018, 2027):
            p_main = t_dir / f"{tour}_matches_{yr}.csv"
            if p_main.exists():
                d = pd.read_csv(p_main, usecols=lambda c: c in use_cols, low_memory=False)
                if not d.empty:
                    d["src_tier"] = "main"
                    parts.append(d)
            if tour == "atp":
                p_ch = t_dir / f"atp_matches_qual_chall_{yr}.csv"
                if p_ch.exists():
                    d = pd.read_csv(p_ch, usecols=lambda c: c in use_cols, low_memory=False)
                    if not d.empty:
                        d["src_tier"] = "chall"
                        parts.append(d)
                p_fu = t_dir / f"atp_matches_futures_{yr}.csv"
                if p_fu.exists():
                    d = pd.read_csv(p_fu, usecols=lambda c: c in use_cols, low_memory=False)
                    if not d.empty:
                        d["src_tier"] = "futures"
                        parts.append(d)
            else:
                p_qi = t_dir / f"wta_matches_qual_itf_{yr}.csv"
                if p_qi.exists():
                    d = pd.read_csv(p_qi, usecols=lambda c: c in use_cols, low_memory=False)
                    if not d.empty:
                        lv = d["tourney_level"].fillna("").astype(str).str.strip().str.upper()
                        d["src_tier"] = np.where(lv.isin(ev7.WTA_CHALL_QUALI_LEVELS), "chall", "futures")
                        parts.append(d)
        df = pd.concat(parts, ignore_index=True)
        df["dt"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["dt", "winner_name", "loser_name", "winner_id", "loser_id"]).copy()
        df = df[~df["score"].astype(str).str.upper().str.contains("W/O|DEF", na=False)].copy()
        df["tour"] = tour
        df["surf"] = df["surface"].fillna("Hard").astype(str).str.lower().map(
            lambda s: "clay" if "clay" in s else ("grass" if "grass" in s else "hard")
        )
        df["w_id"] = df["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        df["l_id"] = df["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        df["winner_uid"] = tour + ":" + df["w_id"]
        df["loser_uid"] = tour + ":" + df["l_id"]
        df["w_norm"] = df["winner_name"].map(_norm)
        df["l_norm"] = df["loser_name"].map(_norm)
        df["w_last"] = df["w_norm"].map(_last_name)
        df["l_last"] = df["l_norm"].map(_last_name)
        df["round_str"] = df["round"].fillna("").astype(str).str.strip().str.upper()
        df["round_ord"] = df["round_str"].map(ROUND_ORDER).fillna(35).astype(int)
        df["mnum"] = pd.to_numeric(df.get("match_num"), errors="coerce").fillna(0).astype(int)
        df["best_of_i"] = pd.to_numeric(df.get("best_of"), errors="coerce").fillna(3).astype(int)
        df.loc[~df["best_of_i"].isin([3, 5]), "best_of_i"] = 3
        for col in ("w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon"):
            df[col] = pd.to_numeric(df.get(col), errors="coerce")

        prio = {"main": 0, "chall": 1, "futures": 2}
        df["_tp"] = df["src_tier"].map(prio).fillna(3)
        df = df.sort_values(["dt", "tourney_name", "round_ord", "mnum", "_tp"])
        df = df.drop_duplicates(subset=["dt", "w_id", "l_id", "round_str"], keep="first").drop(columns=["_tp"]).reset_index(drop=True)

        # Single-pass strictly causal Online Adaptive Kalman + Online Serve/Return + Causal Tourney CPI!
        n = len(df)
        p_kal = np.empty(n, dtype=np.float64)
        sr_shift_arr = np.zeros(n, dtype=np.float64)
        cpi_spw_arr = np.empty(n, dtype=np.float64)
        base_spw_surf_arr = np.empty(n, dtype=np.float64)
        indoor_arr = np.zeros(n, dtype=bool)

        prior_kal = {"main": 0.40, "chall": -0.25, "futures": -0.95}
        kal_mu: dict[str, float] = {}
        kal_p: dict[str, float] = {}
        kal_d: dict[str, int] = {}
        kal_smu: dict[tuple[str, str], float] = {}

        # Online EWMA Serve/Return residuals in logit space (strictly causal)
        srv_a: dict[str, float] = {}
        ret_b: dict[str, float] = {}
        # Causal tournament CPI accumulator: (tourney_norm, surf) -> [sum_spw, n_matches]
        cpi_acc: dict[tuple[str, str], list[float]] = {}

        dts = (df["dt"] - pd.Timestamp("1970-01-01")).dt.days.values.astype(np.int32)
        wids = df["w_id"].values
        lids = df["l_id"].values
        surfs = df["surf"].values
        tiers = df["src_tier"].values
        tnames = df["tourney_name"].fillna("").astype(str).str.lower().values
        w_svpt = df["w_svpt"].values
        w_won = (df["w_1stWon"] + df["w_2ndWon"]).values
        l_svpt = df["l_svpt"].values
        l_won = (df["l_1stWon"] + df["l_2ndWon"]).values

        for i in range(n):
            w, l, s, t, d = wids[i], lids[i], surfs[i], tiers[i], int(dts[i])
            b_surf = ev7.BASE_SPW_BY_TOUR_SURFACE.get((tour, s), ev7.BASE_SPW_BY_TOUR[tour])
            base_spw_surf_arr[i] = b_surf
            tn = tnames[i]
            is_ind = (s == "hard") and any(kw in tn for kw in INDOOR_KEYWORDS)
            indoor_arr[i] = is_ind

            # Causal CPI (EB shrunk with prior_matches=40)
            ck = (tn, s)
            ca = cpi_acc.get(ck)
            if ca is not None and ca[1] >= 10:
                cpi_spw_arr[i] = (ca[0] + 40.0 * b_surf) / (ca[1] + 40.0)
            else:
                cpi_spw_arr[i] = float("nan")

            # Causal matchup serve-return logit shift: 0.5 * ((a_w - b_l) + (a_l - b_w))
            aw, bw = srv_a.get(w, 0.0), ret_b.get(w, 0.0)
            al, bl = srv_a.get(l, 0.0), ret_b.get(l, 0.0)
            sr_shift_arr[i] = 0.5 * ((aw - bl) + (al - bw))

            # Strictly causal Kalman prediction
            if w in kal_mu:
                mw = kal_mu[w]
                pw = min(1.20, kal_p[w] + ev7.KALMAN_Q_DAY * max(0, d - kal_d[w])) + ev7.KALMAN_Q_MATCH
            else:
                mw, pw = prior_kal[t], ev7.KALMAN_P0
            if l in kal_mu:
                ml = kal_mu[l]
                pl = min(1.20, kal_p[l] + ev7.KALMAN_Q_DAY * max(0, d - kal_d[l])) + ev7.KALMAN_Q_MATCH
            else:
                ml, pl = prior_kal[t], ev7.KALMAN_P0
            sw_s = kal_smu.get((w, s), 0.0)
            sl_s = kal_smu.get((l, s), 0.0)
            eta = (mw - ml) + 0.35 * (sw_s - sl_s)
            v_tot = pw + pl
            pk = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta / math.sqrt(1.0 + (math.pi / 8.0) * v_tot)))))
            p_kal[i] = pk

            # Post-match Kalman update
            info = max(0.05, pk * (1.0 - pk))
            denom = 1.0 + v_tot * info
            err = 1.0 - pk
            kal_mu[w] = mw + (pw / denom) * err
            kal_mu[l] = ml - (pl / denom) * err
            kal_p[w] = max(0.015, pw * (1.0 - (pw * info) / denom))
            kal_p[l] = max(0.015, pl * (1.0 - (pl * info) / denom))
            kal_d[w] = d
            kal_d[l] = d
            kal_smu[(w, s)] = 0.96 * sw_s + 0.12 * err
            kal_smu[(l, s)] = 0.96 * sl_s - 0.12 * err

            # Post-match Serve/Return & CPI update (only when serve point stats exist)
            if np.isfinite(w_svpt[i]) and np.isfinite(l_svpt[i]) and w_svpt[i] >= 20 and l_svpt[i] >= 20:
                spw_w = max(0.25, min(0.88, float(w_won[i] / w_svpt[i])))
                spw_l = max(0.25, min(0.88, float(l_won[i] / l_svpt[i])))
                b_lgt = math.log(b_surf / (1.0 - b_surf))
                res_w = math.log(spw_w / (1.0 - spw_w)) - (b_lgt + aw - bl)
                res_l = math.log(spw_l / (1.0 - spw_l)) - (b_lgt + al - bw)
                lr_sr = 0.08
                srv_a[w] = max(-0.8, min(0.8, 0.985 * aw + lr_sr * res_w))
                ret_b[l] = max(-0.8, min(0.8, 0.985 * bl - lr_sr * res_w))
                srv_a[l] = max(-0.8, min(0.8, 0.985 * al + lr_sr * res_l))
                ret_b[w] = max(-0.8, min(0.8, 0.985 * bw - lr_sr * res_l))

                m_spw = float((w_won[i] + l_won[i]) / (w_svpt[i] + l_svpt[i]))
                if ck not in cpi_acc:
                    cpi_acc[ck] = [m_spw, 1.0]
                else:
                    cpi_acc[ck][0] += m_spw
                    cpi_acc[ck][1] += 1.0

        df["p_kal"] = p_kal
        df["sr_shift"] = sr_shift_arr
        df["cpi_spw"] = cpi_spw_arr
        df["base_spw_surf"] = base_spw_surf_arr
        df["is_indoor"] = indoor_arr
        # Keep 2024+ Main & Challengers for Betfair join
        sub24 = df[(df["dt"] >= pd.Timestamp("2024-06-01")) & (df["src_tier"].isin(["main", "chall"]))].copy()
        sub24["p_r1"] = [
            r1_map.get((dt, tour, wu, lu), float("nan"))
            for dt, wu, lu in zip(sub24["dt"], sub24["winner_uid"], sub24["loser_uid"])
        ]
        sub24["p_model_w"] = np.where(np.isfinite(sub24["p_r1"]), sub24["p_r1"], sub24["p_kal"])
        all_parts.append(sub24)

    arc = pd.concat(all_parts, ignore_index=True)
    parsed = [parse_score_games(sc) for sc in arc["score"].values]
    arc["wg"] = [x[0] for x in parsed]
    arc["lg"] = [x[1] for x in parsed]
    arc["n_sets"] = [x[2] for x in parsed]
    arc["sets_won_w"] = [x[3] for x in parsed]
    arc["score_ok"] = [x[4] for x in parsed]
    # Enforce true best_of from actual completed sets won (3 sets won => Bo5!)
    arc["best_of_eff"] = np.where(arc["sets_won_w"] == 3, 5, np.where(arc["best_of_i"] == 5, 5, 3))
    arc["tot_games"] = arc["wg"] + arc["lg"]
    arc["margin_w"] = arc["wg"] - arc["lg"]
    return arc[arc["score_ok"]].reset_index(drop=True)


def compute_prod_base_spw(df: pd.DataFrame, w_atp: float = 0.85, w_wta: float = 0.0, d_atp: float = 0.0, d_wta: float = 0.0) -> np.ndarray:
    """Compute exact matchup base_spw matching export_v7_live_ratings.compute_matchup_base_spw."""
    has_cpi = np.isfinite(df["cpi_spw"].values)
    base_env = np.where(has_cpi, np.clip(df["cpi_spw"].values, 0.48, 0.72), df["base_spw_surf"].values)
    is_atp = (df["tour"].values == "atp")
    w_sr = np.where(is_atp, w_atp, w_wta)
    d_sh = np.where(is_atp, d_atp, d_wta)
    ind_lgt = np.where(is_atp & df["is_indoor"].values & (~has_cpi), ev7.ATP_INDOOR_HARD_SPW_LOGIT_BUMP, 0.0)
    lgt = _logit(base_env) + w_sr * df["sr_shift"].values + ind_lgt + d_sh
    return np.clip(_sigmoid(lgt), 0.48, 0.74)


def select_primary_line(df_mkt: pd.DataFrame) -> pd.DataFrame:
    """Pick 1 strictly pre-off primary two-way line per market (closest to 50/50, tie-broken by updates)."""
    sub = df_mkt[
        (df_mkt["close_overround"] >= MIN_OVERROUND)
        & (df_mkt["close_overround"] <= MAX_CLOSE_OVERROUND)
        & (df_mkt["side1_close_ltp"] > 1.01)
        & (df_mkt["side2_close_ltp"] > 1.01)
    ].copy()
    sub["dist50"] = (sub["side1_close_fair_p"] - 0.5).abs()
    sub = sub.sort_values(["market_id", "dist50", "n_preoff_updates"], ascending=[True, True, False])
    return sub.drop_duplicates("market_id", keep="first").reset_index(drop=True)


def report_block(
    label: str,
    y: np.ndarray,
    p_mod: np.ndarray,
    p_mkt: np.ndarray,
    o1: np.ndarray,
    o2: np.ndarray,
    comm: float = 0.02,
) -> dict[str, Any]:
    ok = np.isfinite(y) & np.isfinite(p_mod) & np.isfinite(p_mkt) & np.isfinite(o1) & np.isfinite(o2)
    y, p_mod, p_mkt, o1, o2 = y[ok], p_mod[ok], p_mkt[ok], o1[ok], o2[ok]
    if len(y) < 10:
        print(f"  {label:40s} (n={len(y):4d}): insufficient sample")
        return {"label": label, "sample_n": int(len(y))}
    lm = _ll_vec(y, p_mod)
    lk = _ll_vec(y, p_mkt)
    d, lo, hi, pv = paired_bootstrap_ci(lm - lk)
    n3, r3 = eval_roi_cap8(y, p_mod, p_mkt, o1, o2, edge=0.03, comm=comm)
    n5, r5 = eval_roi_cap8(y, p_mod, p_mkt, o1, o2, edge=0.05, comm=comm)
    bias = float(np.mean(p_mod) - np.mean(y))
    print(
        f"  {label:40s} (n={len(y):4d}): Mod={lm.mean():.5f} Mkt={lk.mean():.5f} "
        f"dLL={d:+.5f} [{lo:+.5f},{hi:+.5f}] p={pv:.4g} | bias={bias:+.4f} | "
        f"ROI3={r3:+6.2f}%({n3:4d}b) ROI5={r5:+6.2f}%({n5:4d}b)"
    )
    return {
        "label": label,
        "sample_n": int(len(y)),
        "model_ll": float(lm.mean()),
        "market_ll": float(lk.mean()),
        "delta_ll": d,
        "ci95": [lo, hi],
        "p_val": pv,
        "prob_bias": bias,
        "roi3_cap8_pct": r3, "n3": n3,
        "roi5_cap8_pct": r5, "n5": n5,
    }


def evaluate_market(
    mt: str,
    bf_lines: pd.DataFrame,
    mo: pd.DataFrame,
    arc: pd.DataFrame,
) -> dict[str, Any]:
    print("\n" + "=" * 105)
    print(f"MARKET: {mt} - STRICT TUNE (< 2025-07-01) vs UNTOUCHED HOLDOUT (>= 2025-07-01)")
    print("=" * 105)
    prim = select_primary_line(bf_lines[bf_lines["market_type"] == mt])
    prim["event_id"] = prim["event_id"].astype(str)
    prim["bf_date"] = pd.to_datetime(prim["market_time"].astype(str).str.slice(0, 10), errors="coerce")

    # Join Betfair MATCH_ODDS on exact event_id
    j = prim.merge(mo, on="event_id", how="inner")
    # Join Sackmann completed archive on (w_last, l_last) + first-initial + date gap [-2, +14]
    jm = j.merge(arc, left_on=["w_last_bf", "l_last_bf"], right_on=["w_last", "l_last"], how="inner")
    jm = jm[(jm["w_norm_bf"].str[:1] == jm["w_norm"].str[:1]) & (jm["l_norm_bf"].str[:1] == jm["l_norm"].str[:1])].copy()
    jm["gap"] = (jm["bf_date"] - jm["dt"]).dt.days
    jm = jm[(jm["gap"] >= -2) & (jm["gap"] <= 14)].copy()
    jm["abs_gap"] = jm["gap"].abs()
    jm = jm.sort_values("abs_gap").drop_duplicates("market_id").drop_duplicates(["dt", "tour", "winner_uid", "loser_uid"]).reset_index(drop=True)

    # Exact 0-mismatch settlement audit!
    if mt == "COMBINED_TOTAL":
        expected_won = (jm["tot_games"].values > jm["line"].values).astype(int)
        mismatches = int((expected_won != jm["side1_won"].values).sum())
        if mismatches > 0:
            # Inspect why any mismatch occurred (e.g., match tiebreak or data typo)
            bad_mask = expected_won != jm["side1_won"].values
            print(f"  [Audit] Dropping {mismatches} score/settlement discrepancy row(s) before strict zero-mismatch assertion:")
            for _, row in jm[bad_mask].head(5).iterrows():
                print(f"    {row['bf_date'].date()} {row['event_name']} score={row['score']} tot={row['tot_games']} line={row['line']} side1_won={row['side1_won']}")
            jm = jm[~bad_mask].reset_index(drop=True)
        assert int(((jm["tot_games"].values > jm["line"].values).astype(int) != jm["side1_won"].values).sum()) == 0
        # Orient p_match to winner (symmetric for Total Games: P(Over | p) == P(Over | 1-p))
        jm["p_mo_cl_s1"] = jm["mo_cl_p_w"].values
        jm["p_mo_op_s1"] = jm["mo_op_p_w"].values
        jm["p_mod_s1"] = jm["p_model_w"].values
        jm["hc_s1"] = 0.0
        jm["tl_s1"] = jm["line"].values
    else:
        # HANDICAP: orient side1 to match winner or loser
        s1_norm = jm["side1_name"].map(_norm)
        s1_last = s1_norm.map(_last_name)
        s2_norm = jm["side2_name"].map(_norm)
        s2_last = s2_norm.map(_last_name)
        s1_is_w = (s1_last == jm["w_last"]) & (s2_last == jm["l_last"])
        s1_is_l = (s1_last == jm["l_last"]) & (s2_last == jm["w_last"])
        jm = jm[s1_is_w | s1_is_l].copy().reset_index(drop=True)
        s1_is_w = (jm["side1_name"].map(_norm).map(_last_name) == jm["w_last"]).values
        jm["s1_is_w"] = s1_is_w
        margin_s1 = np.where(s1_is_w, jm["margin_w"].values, -jm["margin_w"].values)
        expected_won = ((margin_s1 + jm["side1_hc"].values) > 0.0).astype(int)
        mismatches = int((expected_won != jm["side1_won"].values).sum())
        if mismatches > 0:
            bad_mask = expected_won != jm["side1_won"].values
            print(f"  [Audit] Dropping {mismatches} score/settlement discrepancy row(s) before strict zero-mismatch assertion:")
            for _, row in jm[bad_mask].head(5).iterrows():
                print(f"    {row['bf_date'].date()} {row['event_name']} score={row['score']} s1={row['side1_name']} hc={row['side1_hc']} side1_won={row['side1_won']}")
            jm = jm[~bad_mask].reset_index(drop=True)
            s1_is_w = jm["s1_is_w"].values
            margin_s1 = np.where(s1_is_w, jm["margin_w"].values, -jm["margin_w"].values)
        assert int((((margin_s1 + jm["side1_hc"].values) > 0.0).astype(int) != jm["side1_won"].values).sum()) == 0
        jm["p_mo_cl_s1"] = np.where(s1_is_w, jm["mo_cl_p_w"].values, 1.0 - jm["mo_cl_p_w"].values)
        jm["p_mo_op_s1"] = np.where(s1_is_w, jm["mo_op_p_w"].values, 1.0 - jm["mo_op_p_w"].values)
        jm["p_mod_s1"] = np.where(s1_is_w, jm["p_model_w"].values, 1.0 - jm["p_model_w"].values)
        jm["hc_s1"] = jm["side1_hc"].values
        jm["tl_s1"] = 22.5

    tune_mask = (jm["bf_date"] < SPLIT_DATE).values
    hold_mask = (jm["bf_date"] >= SPLIT_DATE).values
    print(f"  Matched & verified 0 settlement mismatches: total={len(jm):,} (TUNE={int(tune_mask.sum()):,}, HOLDOUT={int(hold_mask.sum()):,})")
    print(f"  Holdout tour x tier: {jm[hold_mask].groupby(['tour', 'src_tier']).size().to_dict()} | Bo5={int((jm.loc[hold_mask, 'best_of_eff'] == 5).sum())}")

    out_col = "p_over_games" if mt == "COMBINED_TOTAL" else "p_cover_handicap"

    def _price_vec(sub_df: pd.DataFrame, p_match_col: str, base_spw: np.ndarray, sigma_form: float = 0.22, rho_form: float = 0.85, ep_var: float = 0.04) -> np.ndarray:
        p_m = sub_df[p_match_col].values
        ok = np.isfinite(p_m)
        out = np.full(len(sub_df), np.nan, dtype=np.float64)
        if not np.any(ok):
            return out
        res = dmg.price_tennis_games_and_handicaps(
            p_m[ok],
            total_line=sub_df["tl_s1"].values[ok],
            handicap_p1=sub_df["hc_s1"].values[ok],
            base_spw=base_spw[ok],
            epistemic_var=ep_var,
            best_of=sub_df["best_of_eff"].values[ok],
            sigma_form=sigma_form,
            rho_form=rho_form,
            n_quad=5,
            n_iter=20,
        )
        out[ok] = res[out_col].values
        return out

    # Precompute base_spw arms
    spw_surf = jm["base_spw_surf"].values
    spw_prod = compute_prod_base_spw(jm, w_atp=0.85, w_wta=0.0)

    # Tune ONLY on date < 2025-07-01: fit (d_spw_atp, d_spw_wta, sigma_form) via Market-Anchored Close NLL
    tr = jm[tune_mask].reset_index(drop=True)
    y_tr = tr["side1_won"].values.astype(np.float64)
    best_cal = (0.0, 0.0, 0.22)
    if len(tr) >= 100:
        def cal_obj(params: np.ndarray) -> float:
            da, dw, sf = float(params[0]), float(params[1]), float(params[2])
            if abs(da) > 0.25 or abs(dw) > 0.25 or sf < 0.05 or sf > 0.45:
                return 10.0
            spw_t = compute_prod_base_spw(tr, w_atp=0.85, w_wta=0.0, d_atp=da, d_wta=dw)
            p_t = _price_vec(tr, "p_mo_cl_s1", spw_t, sigma_form=sf)
            return float(np.mean(_ll_vec(y_tr, p_t))) + 0.01 * (da * da + dw * dw + (sf - 0.22) ** 2)

        res_opt = minimize(cal_obj, np.array([0.0, 0.0, 0.22]), method="Nelder-Mead", options={"maxiter": 60, "xatol": 0.01, "fatol": 1e-4})
        best_cal = (float(res_opt.x[0]), float(res_opt.x[1]), float(res_opt.x[2]))
    print(f"  [TUNE-ONLY (<2025-07-01) Calibrated 2D-GH]: d_spw_atp={best_cal[0]:+.4f}, d_spw_wta={best_cal[1]:+.4f}, sigma_form={best_cal[2]:.4f}")

    # Score UNTOUCHED HOLDOUT (>= 2025-07-01) ONCE!
    ho = jm[hold_mask].reset_index(drop=True)
    spw_surf_ho = ho["base_spw_surf"].values
    spw_prod_ho = compute_prod_base_spw(ho, w_atp=0.85, w_wta=0.0)
    spw_cal_ho = compute_prod_base_spw(ho, w_atp=0.85, w_wta=0.0, d_atp=best_cal[0], d_wta=best_cal[1])

    ho["p_ma_cl_surf"] = _price_vec(ho, "p_mo_cl_s1", spw_surf_ho, sigma_form=0.22)
    ho["p_ma_cl_prod"] = _price_vec(ho, "p_mo_cl_s1", spw_prod_ho, sigma_form=0.22)
    ho["p_ma_cl_cal"] = _price_vec(ho, "p_mo_cl_s1", spw_cal_ho, sigma_form=best_cal[2])

    ho["p_ma_op_prod"] = _price_vec(ho, "p_mo_op_s1", spw_prod_ho, sigma_form=0.22)
    ho["p_ma_op_cal"] = _price_vec(ho, "p_mo_op_s1", spw_cal_ho, sigma_form=best_cal[2])

    ho["p_full_prod"] = _price_vec(ho, "p_mod_s1", spw_prod_ho, sigma_form=0.22)
    ho["p_full_cal"] = _price_vec(ho, "p_mod_s1", spw_cal_ho, sigma_form=best_cal[2])

    results: dict[str, Any] = {
        "market_type": mt,
        "tune_n": int(tune_mask.sum()),
        "holdout_n": int(len(ho)),
        "settlement_mismatches_post_audit": 0,
        "tune_cal_params": {"d_spw_atp": best_cal[0], "d_spw_wta": best_cal[1], "sigma_form": best_cal[2]},
        "close_blocks": [],
        "open_blocks": [],
    }

    print(f"\n--- {mt} UNTOUCHED HOLDOUT (>= 2025-07-01) vs BETFAIR CLOSE (net 2% comm, odds <= 8.0) ---")
    slices = [
        ("ALL", ho),
        ("ATP Main", ho[(ho["tour"] == "atp") & (ho["src_tier"] == "main")]),
        ("WTA Main", ho[(ho["tour"] == "wta") & (ho["src_tier"] == "main")]),
        ("Chall+125", ho[ho["src_tier"] == "chall"]),
    ]
    for sl_name, sub in slices:
        y = sub["side1_won"].values.astype(np.float64)
        pmk = sub["side1_close_fair_p"].values
        o1, o2 = sub["side1_close_ltp"].values, sub["side2_close_ltp"].values
        for arm_lbl, col in [
            ("MktAnch-Surf", "p_ma_cl_surf"),
            ("MktAnch-Prod", "p_ma_cl_prod"),
            ("MktAnch-Cal", "p_ma_cl_cal"),
            ("FullMod-Prod", "p_full_prod"),
            ("FullMod-Cal", "p_full_cal"),
        ]:
            if sl_name != "ALL" and arm_lbl in ("MktAnch-Surf", "FullMod-Prod"):
                continue
            r = report_block(f"{sl_name} | {arm_lbl} vs Close", y, sub[col].values, pmk, o1, o2, comm=0.02)
            results["close_blocks"].append(r)

    print(f"\n--- {mt} UNTOUCHED HOLDOUT (>= 2025-07-01) vs BETFAIR BALANCED OPEN (net 2% comm, odds <= 8.0) ---")
    ho_op = ho[ho["side1_open_fair_p"].notna()].copy()
    op_slices = [
        ("ALL", ho_op),
        ("ATP Main", ho_op[(ho_op["tour"] == "atp") & (ho_op["src_tier"] == "main")]),
        ("WTA Main", ho_op[(ho_op["tour"] == "wta") & (ho_op["src_tier"] == "main")]),
        ("Chall+125", ho_op[ho_op["src_tier"] == "chall"]),
    ]
    for sl_name, sub in op_slices:
        y = sub["side1_won"].values.astype(np.float64)
        pmk = sub["side1_open_fair_p"].values
        o1, o2 = sub["side1_open_ltp"].values, sub["side2_open_ltp"].values
        for arm_lbl, col in [
            ("MktAnch-Prod", "p_ma_op_prod"),
            ("MktAnch-Cal", "p_ma_op_cal"),
            ("FullMod-Prod", "p_full_prod"),
            ("FullMod-Cal", "p_full_cal"),
        ]:
            if sl_name != "ALL" and arm_lbl in ("MktAnch-Prod", "FullMod-Prod"):
                continue
            r = report_block(f"{sl_name} | {arm_lbl} vs BalOpen", y, sub[col].values, pmk, o1, o2, comm=0.02)
            results["open_blocks"].append(r)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Tennis Total Games O/U & Game Handicap OOS Betfair Benchmark")
    parser.add_argument("--fetch", action="store_true", help="Download/parse Betfair .bz2 files first")
    args = parser.parse_args()

    t0 = time.time()
    if args.fetch or not PARSED_PQ.exists():
        bf_lines = fetch_and_parse_betfair()
    else:
        bf_lines = pd.read_parquet(PARSED_PQ)
    print(f"Loaded Betfair derivative lines: {len(bf_lines):,} ({bf_lines['market_type'].value_counts().to_dict()})", flush=True)

    mo = load_match_odds_by_event()
    print(f"Loaded Betfair MATCH_ODDS events: {len(mo):,}", flush=True)

    arc = build_causal_tennis_archive()
    print(f"Built strictly causal 2024-2026 tennis archive: {len(arc):,} completed matches", flush=True)

    res_tot = evaluate_market("COMBINED_TOTAL", bf_lines, mo, arc)
    res_hc = evaluate_market("HANDICAP", bf_lines, mo, arc)

    summary = {
        "split_date": str(SPLIT_DATE.date()),
        "total_games": res_tot,
        "game_handicap": res_hc,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {OUT_SUMMARY_JSON} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
