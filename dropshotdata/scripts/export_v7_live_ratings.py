"""Export Dropshotverse v7 Live Ratings & 2D GH Set-Betting Matchup Pricer.

Produces `dropshotdata/blog/v7_ratings.parquet` using the OOS-proven v7
Two-Horizon Ridge Bradley-Terry + Surface Offset model (`ridge_tennis_ratings.py`)
across BOTH ATP and WTA (including Challengers/Qualifiers/ITF in the joint graph),
and provides `price_v7_matchup()` pairing exact epistemic-variance-attenuated
win probabilities with 2D Gauss-Hermite Set Betting (`derivative_markets_gh.py`).

Verified OOS (2023-2026):
  - WTA Tour R1_v7_Lean: +4.15% ROI (>=5pp) vs Pinnacle Close (n=6,428), +2.98% vs Betfair Close
  - 2D GH Set Betting (sex-specific base SPW 0.635 ATP / 0.560 WTA):
      WTA beats Betfair Close LL outright (-0.0047 4W, -0.0033 SS, n=197);
      Challengers beat Betfair Close LL outright (-0.0044, n=55); +16.9% Open ROI
  - ATP Tour Opening: Clear Favs >=65% beat Betfair Open LL (-0.0042, a*=0.70)
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bridge_tennismylife as bridge
import derivative_markets_gh as dmg
import hierarchical_model as hm
import ridge_tennis_ratings as rtr
from simulate_tournament import DD

BLOG_DIR = DD / "blog"
OUT_PATH = BLOG_DIR / "v7_ratings.parquet"
BASE_SPW_BY_TOUR = {"atp": 0.635, "wta": 0.560}
SURF_COL = {"hard": "ridge_bt_hard", "clay": "ridge_bt_clay", "grass": "ridge_bt_grass"}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x)))))


def price_v7_matchup(
    r1: dict,
    r2: dict,
    tour: str = "wta",
    surface: str = "Hard",
    best_of: int = 3,
    sigma_form: float = 0.22,
    rho_form: float = 0.85,
) -> dict[str, float]:
    """Price exact antisymmetric v7 match win prob + 2D GH 4-way Set Betting.

    Uses epistemic-variance probit attenuation (`1 / sqrt(1 + (pi/8) * var_sum)`)
    on the Two-Horizon Ridge BT + Surface Offset differential, then seeds
    `price_set_betting_from_match_prob()` with sex-specific base serve point win rate.
    """
    t_key = str(tour or "wta").lower()
    s_key = str(surface or "Hard").lower()
    scol = SURF_COL.get(s_key, "ridge_bt_hard")

    theta1 = float(r1.get("ridge_bt_overall", 0.0)) + float(r1.get(scol, 0.0))
    theta2 = float(r2.get("ridge_bt_overall", 0.0)) + float(r2.get(scol, 0.0))
    var1 = max(0.0, float(r1.get("ridge_bt_var", 0.04)))
    var2 = max(0.0, float(r2.get("ridge_bt_var", 0.04)))

    # Probit-logistic epistemic attenuation guarantees P(A,B) + P(B,A) == 1.0
    atten = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * (var1 + var2))
    p_win_1 = _sigmoid((theta1 - theta2) * atten)
    p_win_1 = max(1e-4, min(1.0 - 1e-4, p_win_1))

    base_spw = BASE_SPW_BY_TOUR.get(t_key, 0.600)
    sb = dmg.price_set_betting_from_match_prob(
        np.array([p_win_1]),
        base_spw=base_spw,
        epistemic_var=float(min(0.25, var1 + var2)),
        best_of=int(best_of),
        sigma_form=sigma_form,
        rho_form=rho_form,
    )
    out: dict[str, float] = {
        "p_win_1": float(p_win_1),
        "p_win_2": float(1.0 - p_win_1),
        "exp_total_games": float(sb["exp_total_games"].iloc[0]),
        "p_tiebreak_match": float(sb["p_tiebreak_match"].iloc[0]),
    }
    if int(best_of) == 3:
        p20 = float(sb["p_2_0"].iloc[0])
        p21 = float(sb["p_2_1"].iloc[0])
        p12 = float(sb["p_1_2"].iloc[0])
        p02 = float(sb["p_0_2"].iloc[0])
        out.update({
            "p_2_0": p20, "p_2_1": p21, "p_1_2": p12, "p_0_2": p02,
            "p_straight_sets": p20 + p02,
        })
    else:
        for k in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"):
            out[k] = float(sb[k].iloc[0])
        out["p_straight_sets"] = out["p_3_0"] + out["p_0_3"]
    return out


def build_v7_ratings_table(bridged_df: pd.DataFrame) -> pd.DataFrame:
    """Fit latest-date Two-Horizon Ridge BT + Surface Offsets for ATP & WTA."""
    updated_at = datetime.now(timezone.utc).isoformat()
    # Latest name per player uid
    nm_w = bridged_df[["date", "winner_uid", "winner_name"]].rename(columns={"winner_uid": "uid", "winner_name": "name"})
    nm_l = bridged_df[["date", "loser_uid", "loser_name"]].rename(columns={"loser_uid": "uid", "loser_name": "name"})
    nm_all = pd.concat([nm_w, nm_l], ignore_index=True).sort_values("date")
    uid2name = nm_all.drop_duplicates("uid", keep="last").set_index("uid")["name"].to_dict()

    rows = []
    for tour in ("atp", "wta"):
        sub = bridged_df[bridged_df["tour"] == tour].copy()
        if sub.empty:
            continue
        prep = rtr.prepare_ridge_archive(sub)
        as_of_days = int(prep["days"].max())
        as_of_dt = pd.Timestamp(sub["date"].max()).strftime("%Y-%m-%d")
        snap = rtr.fit_ridge_bt_snapshot(prep, as_of_days=as_of_days)
        if not snap:
            continue

        # Keep players active in the last 18 months (covers Tour + Challengers + injury comebacks)
        cut_dt = pd.Timestamp(sub["date"].max()) - pd.Timedelta(days=545)
        rec = sub[sub["date"] >= cut_dt]
        active = set(rec["winner_uid"]) | set(rec["loser_uid"])
        p2i = snap["p2i"]
        ov = snap["overall"]
        ov_v = snap["overall_var"]
        fd = snap["fast_delta"]
        sv = snap["surf"]
        em = snap["eff_matches"]
        base_spw = BASE_SPW_BY_TOUR[tour]

        for uid, idx in p2i.items():
            if uid not in active:
                continue
            rows.append({
                "player_id": uid,
                "player_name": uid2name.get(uid, uid),
                "tour": tour,
                "ridge_bt_overall": round(float(ov[idx]), 4),
                "ridge_bt_hard": round(float(sv[0, idx]), 4),
                "ridge_bt_clay": round(float(sv[1, idx]), 4),
                "ridge_bt_grass": round(float(sv[2, idx]), 4),
                "ridge_bt_fast_delta": round(float(fd[idx]), 4),
                "ridge_bt_var": round(float(ov_v[idx]), 5),
                "eff_matches": round(float(em[idx]), 2),
                "base_spw": base_spw,
                "model_version": "v7",
                "ratings_as_of": as_of_dt,
                "updated_at": updated_at,
            })

    df_out = pd.DataFrame(rows).sort_values(["tour", "ridge_bt_overall"], ascending=[True, False]).reset_index(drop=True)
    return df_out


def main() -> None:
    t0 = time.time()
    print("=== Building Dropshotverse v7 Two-Horizon Ridge BT Ratings (ATP + WTA) ===", flush=True)
    try:
        bridged_raw = bridge.load_matches_with_bridge(hm)
    except Exception as exc:
        print(f"  WARN: tennismylife bridge fetch unavailable ({exc}); using local cached archive", flush=True)
        bridged_raw = hm.load_matches()
    bridged_df, _ = hm.prepare(bridged_raw)
    v7_df = build_v7_ratings_table(bridged_df)

    # Structural anchors before writing
    for tour in ("atp", "wta"):
        sub = v7_df[v7_df["tour"] == tour]
        if len(sub) < 150:
            raise SystemExit(f"v7_ratings anchor FAIL: {tour} only has {len(sub)} rows")
        print(f"  [{tour.upper()}] {len(sub):,} active players (as of {sub['ratings_as_of'].iloc[0]}). Top 5:")
        print(sub[["player_name", "ridge_bt_overall", "ridge_bt_hard", "ridge_bt_clay", "ridge_bt_grass", "eff_matches"]].head(5).to_string(index=False))

    BLOG_DIR.mkdir(parents=True, exist_ok=True)
    v7_df.to_parquet(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(v7_df):,} rows) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
