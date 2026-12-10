"""Issue #1: why does hierarchical_model's standalone p_winner_hier have a
catastrophic tail? Takes two replay outputs of hierarchical_model.py (the
2022-23 tune window and the 2024-25 holdout, same params), and scores:

  plug-in      p_match(sigmoid(d1_mean), sigmoid(d2_mean))     (what run() writes)
  posterior    E[p_match(sigmoid(d1), sigmoid(d2))], d1~N(d1_mean,d1_var*s),
               d2~N(d2_mean,d2_var*s), by 2-D Gauss-Hermite; s = variance scale

d1/d2 are the winner's and loser's serve-point logits; the state keeps them
independent (d1 = winner alpha - loser beta, d2 = loser alpha - winner beta).
The scale s is chosen on the 2022-23 file ONLY and then applied once to 2024-25.

usage: diagnose_hier_tail.py TUNE_PARQUET HOLDOUT_PARQUET
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hierarchical_model as h

NODES, WTS = np.polynomial.hermite_e.hermegauss(9)   # probabilists' Hermite
WTS = WTS / WTS.sum()
GRID = np.round(np.arange(-8.0, 8.0001, 0.1), 10)      # d is a point-level logit; clipped to this range
_INTERP: dict = {}


def _interp(bo: int):
    """p_match(sigmoid(d1), sigmoid(d2), bo) tabulated on GRID x GRID, bicubic.
    The direct per-match 2-D quadrature was ~5 min per scale (p_match is slow at
    extreme p); the table costs ~10 s and linear interpolation at a 0.1 step is
    checked in __main__ against exact p_match."""
    if bo not in _INTERP:
        from scipy.interpolate import RegularGridInterpolator
        tab = np.array([[h.p_match(h.sigmoid(a), h.sigmoid(b), bo) for b in GRID] for a in GRID])
        _INTERP[bo] = RegularGridInterpolator((GRID, GRID), tab, method="cubic")
    return _INTERP[bo]


def posterior_p(d: pd.DataFrame, scale: float) -> np.ndarray:
    out = np.zeros(len(d))
    m1, m2 = d.d1_mean.to_numpy(), d.d2_mean.to_numpy()
    s1, s2 = np.sqrt(d.d1_var.to_numpy() * scale), np.sqrt(d.d2_var.to_numpy() * scale)
    bo = d.best_of.to_numpy().astype(int)
    for b in (3, 5):
        idx = np.where(bo == b)[0]
        f = _interp(b)
        for a, wa in zip(NODES, WTS):
            for c, wc in zip(NODES, WTS):
                x = np.clip(m1[idx] + s1[idx] * a, GRID[0], GRID[-1])
                y = np.clip(m2[idx] + s2[idx] * c, GRID[0], GRID[-1])
                out[idx] += wa * wc * f(np.c_[x, y])
    return out


def score(p: np.ndarray) -> dict:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    nll = -np.log(p)
    top = np.sort(nll)[::-1]
    return dict(n=len(p), logloss=nll.mean(), brier=((1 - p) ** 2).mean(), acc=(p > .5).mean(),
                lt10=(p < .10).mean(), lt1=(p < .01).mean(), min_p=p.min(),
                top50_share=top[:50].sum() / nll.sum())


def show(tag: str, p: np.ndarray) -> None:
    s = score(p)
    print(f"{tag:<28} n={s['n']} ll={s['logloss']:.5f} brier={s['brier']:.5f} acc={s['acc']:.4f} "
          f"p<10%={s['lt10']:.4f} p<1%={s['lt1']:.4f} min={s['min_p']:.2e} top50={s['top50_share']:.4f}",
          flush=True)


if __name__ == "__main__":
    tune = pd.read_parquet(sys.argv[1])
    hold = pd.read_parquet(sys.argv[2])
    err = np.abs(posterior_p(hold, 0.0) - hold.p_winner_hier.to_numpy())
    print(f"interpolation check (scale=0 vs exact p_match, all holdout rows): max abs err {err.max():.2e}, mean {err.mean():.2e}")
    assert err.max() < 5e-4, err.max()
    scales = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    print("== 2022-23 tune window (selects the scale) ==")
    tune_ll = {}
    for s in scales:
        p = posterior_p(tune, s)
        show(f"scale={s}", p)
        tune_ll[s] = score(p)["logloss"]
    best = min(tune_ll, key=tune_ll.get)
    print(f"\nbest scale on tune window: {best}\n== 2024-25 holdout (read once) ==")
    for s in sorted({0.0, 1.0, best}):
        p = posterior_p(hold, s)
        show(f"scale={s}", p)

    # Pete's objection to a floor was that it caps genuinely lopsided matches.
    # Check the favourite end directly: each row is mirrored (p, 1) and (1-p, 0)
    # so a bucket holds both favourites and underdogs; scale 1.0 only.
    print("\n== calibration by bucket, 2024-25, both orientations (plug-in vs posterior scale=1.0) ==")
    edges = [0, .01, .05, .10, .20, .35, .50, .65, .80, .90, .95, .99, 1.0001]
    p_pi, p_pp = hold.p_winner_hier.to_numpy(), posterior_p(hold, 1.0)
    for tag, p in (("plug-in", p_pi), ("posterior", p_pp)):
        pp = np.r_[p, 1 - p]; yy = np.r_[np.ones(len(p)), np.zeros(len(p))]
        b = pd.cut(pp, edges, right=False)
        g = pd.DataFrame({"b": b, "p": pp, "y": yy}).groupby("b", observed=True).agg(n=("y", "size"), mean_p=("p", "mean"), win_rate=("y", "mean"))
        print(tag); print(g.round(4).to_string())
