"""First-Ever 2026 Betfair Exchange Closing-Line Benchmark for Dropshotverse Tennis.

Solves the 2026 Pinnacle gap (tennis-data.co.uk stopped PSW/PSL in Jan 2026,
leaving only n=148 Pinnacle matches in 2026) by joining Betfair Historical
Basic Plan 2026 MATCH_ODDS closing prices (C:/dev/local_odds_cache/betfair/)
onto our strictly OOS 2026 clean forward predictions.

Benchmark ONLY (never a model input).
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from market_compare import key_from_full

SCRATCH = _common.SCRATCH
BF_DIR = Path("C:/dev/local_odds_cache/betfair/tennis_2026_bz2")
BF_FULL = Path("C:/dev/local_odds_cache/betfair/betfair_tennis_2026_closing.parquet")
BF_SNAP = Path("C:/dev/local_odds_cache/betfair/betfair_tennis_2026_snapshot.parquet")
PY_PARSE = Path("C:/dev/oddsdata/inst/scripts/parse_betfair_bz2_fast.py")

clip = lambda x: np.clip(np.asarray(x, dtype=float), 1e-6, 1.0 - 1e-6)
lgt = lambda x: np.log(clip(x) / (1.0 - clip(x)))
sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
ll = lambda y, x: -(y * np.log(clip(x)) + (1.0 - y) * np.log(1.0 - clip(x)))


def norm_player(name: str) -> str:
    """Canonical surname + first-initial key matching dropshotverse market_compare.key_from_full."""
    s = str(name or "").strip()
    if not s:
        return ""
    return key_from_full(s)


def main() -> None:
    t0 = time.time()
    if not BF_FULL.exists() and BF_DIR.exists():
        subprocess.run([sys.executable, str(PY_PARSE), str(BF_DIR), str(BF_SNAP)], check=True)
    bf_path = BF_FULL if BF_FULL.exists() else BF_SNAP
    bf = pd.read_parquet(bf_path)

    mo = bf[(bf["market_type"] == "MATCH_ODDS") & bf["closing_fair_p"].notna() & (bf["closing_ltp"] > 1.0)].copy()
    cnt = mo.groupby("market_id").size()
    mo = mo[mo["market_id"].isin(cnt[cnt == 2].index)].copy()
    mo["bf_date"] = pd.to_datetime(mo["open_date"].astype(str).str.slice(0, 10), errors="coerce")
    mo["pkey"] = mo["runner_name"].map(norm_player)

    # Collapse each 2-runner market into both (p1, p2) orientations
    g = mo.sort_values(["market_id", "runner_id"]).groupby("market_id")
    r0 = g.nth(0).reset_index()
    r1 = g.nth(1).reset_index()
    m_bf = pd.DataFrame({
        "market_id": r0["market_id"],
        "bf_date": r0["bf_date"],
        "w_k": r0["pkey"], "l_k": r1["pkey"],
        "p_w_bf": r0["closing_fair_p"].values, "p_l_bf": r1["closing_fair_p"].values,
        "o_w_bf": r0["closing_ltp"].values, "o_l_bf": r1["closing_ltp"].values,
        "s_w_bf": r0["status"].values, "s_l_bf": r1["status"].values,
    })
    bf_pair = pd.concat([
        m_bf,
        m_bf.rename(columns={
            "w_k": "l_k", "l_k": "w_k",
            "p_w_bf": "p_l_bf", "p_l_bf": "p_w_bf",
            "o_w_bf": "o_l_bf", "o_l_bf": "o_w_bf",
            "s_w_bf": "s_l_bf", "s_l_bf": "s_w_bf",
        }),
    ], ignore_index=True)
    print(f"Loaded {len(m_bf):,} 2-way Betfair Tennis 2026 MATCH_ODDS markets ({m_bf['bf_date'].min().date()} to {m_bf['bf_date'].max().date()})")

    # Load ALL 2026 dropshotverse OOS predictions (not just tennis-data.co.uk joined!)
    # Use wf_v7_tennis_physics_offset_2019_2026.parquet (2026 clean forward) + uid->name map
    p26 = pd.read_parquet(SCRATCH / "wf_v7_tennis_physics_offset_2019_2026.parquet")
    p26 = p26[p26["year"] == 2026].copy()

    names = pd.read_parquet(SCRATCH / "elo_raw_ratings_full.parquet",
                            columns=["winner_uid", "winner_name", "loser_uid", "loser_name"])
    uid2name = dict(zip(names["winner_uid"], names["winner_name"]))
    uid2name.update(dict(zip(names["loser_uid"], names["loser_name"])))

    p26["w_k"] = p26["winner_uid"].map(lambda u: norm_player(uid2name.get(u, "")))
    p26["l_k"] = p26["loser_uid"].map(lambda u: norm_player(uid2name.get(u, "")))

    j = p26.merge(bf_pair, on=["w_k", "l_k"], how="inner")
    j["gap"] = (j["bf_date"] - j["date"]).dt.days
    j = j[(j["gap"] >= -2) & (j["gap"] <= 14)].copy()
    j = j.sort_values("gap").drop_duplicates(subset=["date", "tour", "winner_uid", "loser_uid"], keep="first")

    # Verify winner settlement status (filters out retirements / walkovers / name collisions!)
    settled = j["s_w_bf"].isin(["WINNER", "LOSER"]) & j["s_l_bf"].isin(["WINNER", "LOSER"])
    j = j[settled].copy()
    agree = (j["s_w_bf"] == "WINNER").mean() if len(j) > 0 else 0.0
    j = j[j["s_w_bf"] == "WINNER"].copy()

    # Orient Betfair closing probability & odds to side A (matching y)
    y = j["y"].values.astype(float)
    j["p_bf_a"] = np.where(y == 1.0, j["p_w_bf"].values, j["p_l_bf"].values)
    j["o_bf_a"] = np.where(y == 1.0, j["o_w_bf"].values, j["o_l_bf"].values)
    j["o_bf_b"] = np.where(y == 1.0, j["o_l_bf"].values, j["o_w_bf"].values)

    print(f"\n================ 2026 CLEAN FORWARD TENNIS vs BETFAIR CLOSING (n={len(j):,} verified, agree={100*agree:.2f}%) ================")
    if len(j) < 30:
        print("Too few 2026 matches joined yet — waiting for more months to download.")
        return

    ll_k = ll(y, j["p_bf_a"].values)
    ll_b = ll(y, j["p_base_fix"].values)
    for nm, col in [
        ("M0_ConfigD_Base", "p_base_fix"),
        ("M1_v6_Round1_Ens", "p_v6_r1"),
        ("M3_v7_FatigueSurf", "p_m3_fatigue"),
        ("R1_v7_PhysicsOffset", "p_l2_lean"),
    ]:
        la = ll(y, j[col].values)
        db = la - ll_b; dk = la - ll_k
        tb = db.mean() / max(db.std(ddof=1) / np.sqrt(len(db)), 1e-12)
        tk = dk.mean() / max(dk.std(ddof=1) / np.sqrt(len(dk)), 1e-12)
        pk = 2.0 * (1.0 - stats.norm.cdf(abs(tk)))
        print(f"  {nm:20s} | Mod={la.mean():.5f} | BF={ll_k.mean():.5f} | vs BF={dk.mean():+.5f} (p={pk:.4f}) | dBase={db.mean():+.5f} (t={tb:+.2f})")

    # Betfair 2026 closing edge ladder (2% commission, max_odds <= 8.0)
    print("\n--- 2026 Betfair Closing Edge Ladder (max_odds <= 8.0, 2% comm) ---")
    for edge in (0.02, 0.03, 0.05):
        for lbl, col in [("Base", "p_base_fix"), ("v6_R1", "p_v6_r1"), ("R1_v7", "p_l2_lean")]:
            pA = j[col].values; pM = j["p_bf_a"].values
            oA = j["o_bf_a"].values; oB = j["o_bf_b"].values
            bA = (pA - pM >= edge) & (oA <= 8.0)
            bB = ((1 - pA) - (1 - pM) >= edge) & (oB <= 8.0)
            pnl = np.where(bA, np.where(y == 1, 0.98 * (oA - 1), -1), 0) + \
                  np.where(bB, np.where(y == 0, 0.98 * (oB - 1), -1), 0)
            nb = int(bA.sum() + bB.sum())
            print(f"  edge>={int(edge*100)}pp | {lbl:7s}: n={nb:4d}, PnL={pnl.sum():+6.2f}u, ROI={100*pnl.sum()/max(nb,1):+.2f}%")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
