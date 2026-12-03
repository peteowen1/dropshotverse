"""Issue #1, second diagnostic: is the point-level serve logit d (d1_mean/d2_mean)
on the right scale? Regress OBSERVED serve points won (regime-A matches only,
state taken BEFORE the match) on d:  k ~ Binomial(n, sigmoid(a + b*d)).
b < 1 means the state's spread is too wide (overconfident) before p_match ever
amplifies it. (a, b) are fitted per tour on the 2022-23 tune window only, then
applied unchanged to 2024-25, and the plug-in p_match is re-scored.

usage: diagnose_hier_tail_slope.py TUNE_PARQUET HOLDOUT_PARQUET
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hierarchical_model as h
from diagnose_hier_tail import show

KEY = ["date", "tour", "winner_uid", "loser_uid"]


def with_points(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    m = preds.merge(df, on=KEY, how="inner", suffixes=("", "_x"))
    assert len(m) > 0.9 * len(preds), (len(m), len(preds))
    return m


def fit_ab(m: pd.DataFrame) -> tuple[float, float]:
    d = np.r_[m.d1_mean, m.d2_mean]
    n = np.r_[m.w_svpt, m.l_svpt]
    k = np.r_[m.w_won, m.l_won]
    f = lambda t: -(k * (t[0] + t[1] * d) - n * np.logaddexp(0, t[0] + t[1] * d)).sum()
    r = minimize(f, [0.0, 1.0], method="BFGS")
    return float(r.x[0]), float(r.x[1])


def recal_p(preds: pd.DataFrame, ab: dict) -> np.ndarray:
    out = np.empty(len(preds))
    for i, r in enumerate(preds.itertuples(index=False)):
        a, b = ab[r.tour]
        out[i] = h.p_match(h.sigmoid(a + b * r.d1_mean), h.sigmoid(a + b * r.d2_mean), int(r.best_of))
    return out


if __name__ == "__main__":
    tune, hold = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
    df, _ = h.load_prepared()
    df = df[df.has_points & (df.level_file == "tour")][KEY + ["w_svpt", "w_won", "l_svpt", "l_won"]]
    mt, mh = with_points(tune, df), with_points(hold, df)
    ab = {t: fit_ab(mt[mt.tour == t]) for t in ("atp", "wta")}
    print("fit on 2022-23 (a, b):", {t: tuple(round(x, 3) for x in v) for t, v in ab.items()})
    print("same fit re-estimated on 2024-25 raw d (slope should stay <1):",
          {t: tuple(round(x, 3) for x in fit_ab(mh[mh.tour == t])) for t in ("atp", "wta")})
    # out-of-sample check that recalibrated d is on scale: slope of d' on 2024-25 serve points
    mh2 = mh.copy()
    for c in ("d1_mean", "d2_mean"):
        mh2[c] = [ab[t][0] + ab[t][1] * v for t, v in zip(mh2.tour, mh2[c])]
    print("slope of RECALIBRATED d on 2024-25 serve points (want ~1):",
          {t: tuple(round(x, 3) for x in fit_ab(mh2[mh2.tour == t])) for t in ("atp", "wta")})
    for tag, p in (("2022-23", tune), ("2024-25", hold)):
        show(f"{tag} plug-in (as shipped)", p.p_winner_hier.to_numpy())
        show(f"{tag} plug-in, d recalibrated", recal_p(p, ab))
