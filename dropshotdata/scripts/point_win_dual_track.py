"""Dual-Track Tennis Terminal Point-Win & Serve/Return Quality (`p_point_geo` vs `p_point_full`).

Implements Layer 1 (Terminal Point-Win) of the Cross-Verse Dual-Track In-Game Modeling
Convention (`C:/dev/MODELING-PLAYBOOK.md` Section 11), pairing directly with Layer 2
(`wp_neutral.py` / `wp_full`):

  - **Track A (`p_point_geo`):** 100% player-blind baseline serve-point win probability
    conditioned strictly on tour (ATP/WTA), surface (Hard/Clay/Grass/Carpet), format
    (Bo3/Bo5), point score / break-point / game-point / deuce / tiebreak leverage, and
    match set/game state. Powers fair, exact zero-sum player attribution:
      * ``serve_poae = y_srv - p_point_geo``
      * ``return_poae = -serve_poae`` (exact ``serve_poae + return_poae == 0.0``)
      * ``clutch_poae_srv = leverage * serve_poae`` (exact zero-sum clutch credit)

  - **Track B (`p_point_full`):** Strictly causal pre-match server + returner hold, break,
    surface, and pressure/clutch skill anchored directly on Track A ``logit(p_point_geo)``
    with zero intercept and unit Track-A offset:
      ``logit(p_point_full) = logit(p_point_geo) + X_skill @ beta``
    Updated strictly post-match (``date < match_date``) — zero within-match or future
    leakage, zero skill absorption in Track A, and exact neutral-player identity:
    whenever server & returner both carry league-average (zero) skill,
    ``p_point_full == p_point_geo`` identically to machine precision.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import _common
from market_compare import key_from_full
from wp_neutral import resolve_neutral_serve_prob, wp_neutral, wpa_neutral

DD = _common.DD
RAW_DIR = _common.RAW
SCRATCH_DIR = _common.SCRATCH

VALID_SURFACES = frozenset({"hard", "clay", "grass", "carpet"})

POINT_GEO_FEATURES: tuple[str, ...] = (
    "is_wta",
    "is_clay",
    "is_grass",
    "is_bo5",
    "is_wta_x_clay",
    "is_wta_x_grass",
    "is_tiebreak",
    "is_break_point",
    "is_double_bp",
    "is_game_point",
    "is_deuce",
    "is_ad_srv",
    "is_ad_ret",
    "pt_diff_srv",
    "is_wta_x_tb",
    "is_wta_x_bp",
    "is_deciding_set",
    "is_late_set",
    "serving_for_set",
    "serving_to_stay",
    "set_diff_srv",
    "game_diff_srv",
    "neutral_leverage",
    "high_leverage",
)

POINT_FULL_SKILL_FEATURES: tuple[str, ...] = (
    "srv_skill_ov",
    "srv_skill_surf",
    "ret_skill_ov",
    "ret_skill_surf",
    "srv_pbp_poae",
    "ret_pbp_poae",
    "srv_bp_clutch_x_bp",
    "ret_bp_clutch_x_bp",
    "srv_clutch_x_lev",
    "ret_clutch_x_lev",
    "srv_skill_x_tb",
    "ret_skill_x_tb",
)

_SCORE_TOKEN_MAP: dict[str, int] = {
    "0": 0,
    "15": 1,
    "30": 2,
    "40": 3,
    "AD": 4,
    "A": 4,
}


def _clip_p(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    pc = _clip_p(p, eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    yv = np.asarray(y, dtype=np.float64)
    return -(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc))


def _norm_surface(surface: str | None) -> str:
    s = str(surface or "Hard").strip().lower()
    if "clay" in s:
        return "clay"
    if "grass" in s:
        return "grass"
    if "carpet" in s:
        return "carpet"
    return "hard"


def _norm_tour(tour: str | None) -> str:
    t = str(tour or "atp").strip().lower()
    return "wta" if t in ("wta", "w", "women", "2") else "atp"


def norm_player_name(name: str | None) -> str:
    """Canonical normalized player key for cross-dataset causal matching."""
    s = str(name or "").strip()
    if not s:
        return ""
    s_clean = re.sub(r"\s+", " ", s.replace("-", " ").replace("'", "")).strip()
    return key_from_full(s_clean)


def parse_point_pair(pts_str: str, is_tiebreak: bool) -> tuple[int, int]:
    """Parse server-first point score string like ``'40-30'``, ``'AD-40'``, or ``'6-5'``."""
    s = str(pts_str or "0-0").strip().upper()
    parts = s.split("-")
    if len(parts) != 2:
        return 0, 0
    a_raw, b_raw = parts[0].strip(), parts[1].strip()
    if is_tiebreak:
        try:
            return max(0, int(a_raw)), max(0, int(b_raw))
        except ValueError:
            return 0, 0
    a = _SCORE_TOKEN_MAP.get(a_raw)
    b = _SCORE_TOKEN_MAP.get(b_raw)
    if a is None or b is None:
        try:
            a = int(a_raw)
            b = int(b_raw)
        except ValueError:
            return 0, 0
    # Canonicalize advantage / deuce
    if a >= 3 and b >= 3:
        d = a - b
        return (3, 3) if d == 0 else ((4, 3) if d > 0 else (3, 4))
    return min(max(a, 0), 4), min(max(b, 0), 4)


def compute_neutral_leverage_cached(
    tour: str,
    surface: str,
    best_of: int,
    sets_srv: int,
    sets_ret: int,
    games_srv: int,
    games_ret: int,
    pts_srv: int,
    pts_ret: int,
    deciding_tb_10: bool = False,
) -> float:
    """Compute exact player-blind neutral point leverage using ``wp_neutral``."""
    bo = 5 if int(best_of) >= 5 else 3
    need = 3 if bo == 5 else 2
    s1 = min(max(int(sets_srv), 0), need - 1)
    s2 = min(max(int(sets_ret), 0), need - 1)
    g1 = min(max(int(games_srv), 0), 6)
    g2 = min(max(int(games_ret), 0), 6)
    in_tb = (g1 == 6 and g2 == 6)
    if in_tb:
        # Cap extended tiebreaks symmetrically so cache stays small & exact
        tb_cap = 11 if (deciding_tb_10 and s1 == need - 1 and s2 == need - 1) else 8
        if pts_srv >= tb_cap and pts_ret >= tb_cap:
            diff = max(-1, min(1, pts_srv - pts_ret))
            p1, p2 = (tb_cap, tb_cap) if diff == 0 else ((tb_cap + 1, tb_cap) if diff > 0 else (tb_cap, tb_cap + 1))
        else:
            p1 = min(max(int(pts_srv), 0), tb_cap + 1)
            p2 = min(max(int(pts_ret), 0), tb_cap + 1)
    else:
        p1, p2 = int(pts_srv), int(pts_ret)
        if p1 >= 3 and p2 >= 3:
            d = p1 - p2
            p1, p2 = (3, 3) if d == 0 else ((4, 3) if d > 0 else (3, 4))
        else:
            p1 = min(max(p1, 0), 3)
            p2 = min(max(p2, 0), 3)
    res = wpa_neutral(
        sets1=s1,
        sets2=s2,
        games1=g1,
        games2=g2,
        p1_serves=True,
        p1_won_point=True,
        best_of=bo,
        points1=p1,
        points2=p2,
        tour=tour,
        surface=surface,
        deciding_tb_10=deciding_tb_10,
    )
    return float(max(0.0, min(1.0, res["leverage"])))


def extract_point_geo_features(df: pd.DataFrame) -> np.ndarray:
    """Extract strictly player-blind Track A feature matrix ``(N, len(POINT_GEO_FEATURES))``.

    Required columns in ``df``:
      ``tour``, ``surface``, ``best_of``, ``sets_srv``, ``sets_ret``,
      ``games_srv``, ``games_ret``, ``pts_srv``, ``pts_ret``
    Optional column: ``deciding_tb_10`` (defaults to False).

    Zero player identity columns are ever read.
    """
    n = len(df)
    if n == 0:
        return np.zeros((0, len(POINT_GEO_FEATURES)), dtype=np.float64)

    tours = df["tour"].astype(str).str.lower().to_numpy()
    surfs = df["surface"].astype(str).str.lower().to_numpy()
    bo = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).to_numpy(dtype=np.int32)
    s_srv = pd.to_numeric(df["sets_srv"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    s_ret = pd.to_numeric(df["sets_ret"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    g_srv = pd.to_numeric(df["games_srv"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    g_ret = pd.to_numeric(df["games_ret"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    p_srv = pd.to_numeric(df["pts_srv"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    p_ret = pd.to_numeric(df["pts_ret"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    tb10 = (
        df["deciding_tb_10"].to_numpy(dtype=bool)
        if "deciding_tb_10" in df.columns
        else np.zeros(n, dtype=bool)
    )

    is_wta = (tours == "wta").astype(np.float64)
    is_clay = (surfs == "clay").astype(np.float64)
    is_grass = (surfs == "grass").astype(np.float64)
    is_bo5 = (bo >= 5).astype(np.float64)
    is_tb = ((g_srv == 6) & (g_ret == 6)).astype(np.float64)
    not_tb = 1.0 - is_tb

    is_bp = (not_tb > 0.5) & (p_ret >= 3) & (p_ret > p_srv)
    is_double_bp = (not_tb > 0.5) & (p_ret == 3) & (p_srv <= 1)
    is_gp = (not_tb > 0.5) & (p_srv >= 3) & (p_srv > p_ret)
    is_deuce = (not_tb > 0.5) & (p_srv >= 3) & (p_ret >= 3) & (p_srv == p_ret)
    is_ad_srv = (not_tb > 0.5) & (p_srv >= 4) & (p_srv > p_ret)
    is_ad_ret = (not_tb > 0.5) & (p_ret >= 4) & (p_ret > p_srv)
    pt_diff_srv = np.clip(p_srv - p_ret, -3, 3).astype(np.float64) / 3.0

    need = np.where(bo >= 5, 3, 2)
    is_deciding = ((s_srv == need - 1) & (s_ret == need - 1)).astype(np.float64)
    is_late_set = ((g_srv >= 4) & (g_ret >= 4) & (not_tb > 0.5)).astype(np.float64)
    serving_for_set = ((not_tb > 0.5) & (g_srv >= 5) & (g_srv > g_ret)).astype(np.float64)
    serving_to_stay = ((not_tb > 0.5) & (g_ret >= 5) & (g_ret > g_srv)).astype(np.float64)
    set_diff_srv = np.clip(s_srv - s_ret, -2, 2).astype(np.float64) / 2.0
    game_diff_srv = np.clip(g_srv - g_ret, -5, 5).astype(np.float64) / 5.0

    # Exact scoreboard-only neutral leverage via cached wp_neutral lookup over unique states
    if "neutral_leverage" in df.columns and df["neutral_leverage"].notna().all():
        lev = df["neutral_leverage"].to_numpy(dtype=np.float64)
    else:
        lev = np.empty(n, dtype=np.float64)
        cache: dict[tuple[Any, ...], float] = {}
        for i in range(n):
            bo_i = 5 if bo[i] >= 5 else 3
            need_i = 3 if bo_i == 5 else 2
            s1_i = min(max(int(s_srv[i]), 0), need_i - 1)
            s2_i = min(max(int(s_ret[i]), 0), need_i - 1)
            g1_i = min(max(int(g_srv[i]), 0), 6)
            g2_i = min(max(int(g_ret[i]), 0), 6)
            p1_i = int(p_srv[i])
            p2_i = int(p_ret[i])
            if g1_i == 6 and g2_i == 6:
                cap = 11 if (tb10[i] and s1_i == need_i - 1 and s2_i == need_i - 1) else 8
                if p1_i >= cap and p2_i >= cap:
                    d_i = max(-1, min(1, p1_i - p2_i))
                    p1_i, p2_i = (cap, cap) if d_i == 0 else ((cap + 1, cap) if d_i > 0 else (cap, cap + 1))
                else:
                    p1_i = min(max(p1_i, 0), cap + 1)
                    p2_i = min(max(p2_i, 0), cap + 1)
            else:
                if p1_i >= 3 and p2_i >= 3:
                    d_i = p1_i - p2_i
                    p1_i, p2_i = (3, 3) if d_i == 0 else ((4, 3) if d_i > 0 else (3, 4))
                else:
                    p1_i = min(max(p1_i, 0), 3)
                    p2_i = min(max(p2_i, 0), 3)
            key = (tours[i], surfs[i], bo_i, s1_i, s2_i, g1_i, g2_i, p1_i, p2_i, bool(tb10[i]))
            val = cache.get(key)
            if val is None:
                val = compute_neutral_leverage_cached(*key)
                cache[key] = val
            lev[i] = val

    high_lev = (lev >= 0.04).astype(np.float64)

    X = np.column_stack([
        is_wta,
        is_clay,
        is_grass,
        is_bo5,
        is_wta * is_clay,
        is_wta * is_grass,
        is_tb,
        is_bp.astype(np.float64),
        is_double_bp.astype(np.float64),
        is_gp.astype(np.float64),
        is_deuce.astype(np.float64),
        is_ad_srv.astype(np.float64),
        is_ad_ret.astype(np.float64),
        pt_diff_srv,
        is_wta * is_tb,
        is_wta * is_bp.astype(np.float64),
        is_deciding,
        is_late_set,
        serving_for_set,
        serving_to_stay,
        set_diff_srv,
        game_diff_srv,
        lev,
        high_lev,
    ])
    return X


@dataclass
class PointGeoModel:
    """Track A: 100% player-blind serve-point win probability model (``p_point_geo``)."""

    intercept: float
    coef: np.ndarray
    feature_names: tuple[str, ...] = POINT_GEO_FEATURES
    l2_reg: float = 10.0
    train_n_points: int = 0
    train_max_date: str = ""

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(X, dtype=np.float64) @ self.coef

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(X))

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(extract_point_geo_features(df))

    def predict_single(
        self,
        *,
        tour: str = "atp",
        surface: str = "Hard",
        best_of: int = 3,
        sets_srv: int = 0,
        sets_ret: int = 0,
        games_srv: int = 0,
        games_ret: int = 0,
        pts_srv: int = 0,
        pts_ret: int = 0,
        deciding_tb_10: bool = False,
    ) -> float:
        row = pd.DataFrame([{
            "tour": _norm_tour(tour),
            "surface": _norm_surface(surface),
            "best_of": int(best_of),
            "sets_srv": int(sets_srv),
            "sets_ret": int(sets_ret),
            "games_srv": int(games_srv),
            "games_ret": int(games_ret),
            "pts_srv": int(pts_srv),
            "pts_ret": int(pts_ret),
            "deciding_tb_10": bool(deciding_tb_10),
        }])
        return float(self.predict_df(row)[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "intercept": float(self.intercept),
            "coef": [float(v) for v in self.coef],
            "feature_names": list(self.feature_names),
            "l2_reg": float(self.l2_reg),
            "train_n_points": int(self.train_n_points),
            "train_max_date": str(self.train_max_date),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PointGeoModel":
        return cls(
            intercept=float(d["intercept"]),
            coef=np.asarray(d["coef"], dtype=np.float64),
            feature_names=tuple(d["feature_names"]),
            l2_reg=float(d.get("l2_reg", 10.0)),
            train_n_points=int(d.get("train_n_points", 0)),
            train_max_date=str(d.get("train_max_date", "")),
        )


def fit_point_geo_model(
    df: pd.DataFrame,
    y_col: str = "srv_won",
    l2_reg: float = 10.0,
    X_precomputed: np.ndarray | None = None,
) -> PointGeoModel:
    """Fit player-blind Track A logistic model on point-level training data."""
    X = extract_point_geo_features(df) if X_precomputed is None else np.asarray(X_precomputed, dtype=np.float64)
    y = df[y_col].to_numpy(dtype=np.float64)
    n, k = X.shape
    p_bar = float(np.clip(np.mean(y), 0.1, 0.9))
    w0 = np.zeros(k + 1, dtype=np.float64)
    w0[0] = math.log(p_bar / (1.0 - p_bar))

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = theta[0] + X @ theta[1:]
        p = _sigmoid(eta)
        loss = float(np.mean(_binary_logloss(y, p))) + 0.5 * (l2_reg / n) * float(np.dot(theta[1:], theta[1:]))
        diff = (p - y) / n
        g0 = float(np.sum(diff))
        gk = (X.T @ diff) + (l2_reg / n) * theta[1:]
        grad = np.empty_like(theta)
        grad[0] = g0
        grad[1:] = gk
        return loss, grad

    res = minimize(obj_and_grad, w0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 200})
    max_dt = str(pd.to_datetime(df["date"]).max().date()) if "date" in df.columns and len(df) > 0 else ""
    return PointGeoModel(
        intercept=float(res.x[0]),
        coef=res.x[1:].copy(),
        feature_names=POINT_GEO_FEATURES,
        l2_reg=float(l2_reg),
        train_n_points=int(n),
        train_max_date=max_dt,
    )


def compute_point_attribution(
    y_srv_won: np.ndarray | float,
    p_point_geo: np.ndarray | float,
    leverage: np.ndarray | float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute exact zero-sum Track A serve/return point attribution above expectation.

    Guarantees ``serve_poae + return_poae == 0.0`` and
    ``clutch_poae_srv + clutch_poae_ret == 0.0`` identically on every point.
    """
    y = np.asarray(y_srv_won, dtype=np.float64)
    pg = np.asarray(p_point_geo, dtype=np.float64)
    lev = np.asarray(leverage, dtype=np.float64)
    serve_poae = y - pg
    return_poae = -serve_poae
    clutch_srv = lev * serve_poae
    clutch_ret = -clutch_srv
    return {
        "serve_poae": serve_poae,
        "return_poae": return_poae,
        "clutch_poae_srv": clutch_srv,
        "clutch_poae_ret": clutch_ret,
    }


@dataclass
class _PlayerPointSkill:
    # Match-archive opponent-adjusted serve/return skill (overall + per surface)
    arc_srv_ov: float = 0.0
    arc_srv_n: float = 0.0
    arc_ret_ov: float = 0.0
    arc_ret_n: float = 0.0
    arc_srv_sf: dict[str, tuple[float, float]] = field(default_factory=dict)
    arc_ret_sf: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Break-point clutch excess (above normal serve / return rate)
    bp_srv_ex: float = 0.0
    bp_srv_n: float = 0.0
    bp_ret_ex: float = 0.0
    bp_ret_n: float = 0.0
    # Point-by-point Track A POAE accumulators (strictly post-match updated)
    pbp_srv_sum: float = 0.0
    pbp_srv_n: float = 0.0
    pbp_ret_sum: float = 0.0
    pbp_ret_n: float = 0.0
    pbp_clutch_srv_sum: float = 0.0
    pbp_clutch_srv_w: float = 0.0
    pbp_clutch_ret_sum: float = 0.0
    pbp_clutch_ret_w: float = 0.0
    last_day: int = -100000


class CausalServeReturnTracker:
    """Strictly causal match-by-match Serve/Return & Clutch quality tracker anchored on Track A.

    Every rating read for a match on ``date`` reflects ONLY matches completed strictly
    before ``date`` (or earlier rounds completed before this match). Zero within-match
    updates and zero future peek.
    """

    def __init__(
        self,
        *,
        hl_days: float = 365.0,
        prior_arc_ov: float = 350.0,
        prior_arc_sf: float = 250.0,
        prior_pbp: float = 450.0,
        prior_bp: float = 45.0,
        prior_clutch: float = 12.0,
    ) -> None:
        self.hl_days = float(hl_days)
        self.prior_arc_ov = float(prior_arc_ov)
        self.prior_arc_sf = float(prior_arc_sf)
        self.prior_pbp = float(prior_pbp)
        self.prior_bp = float(prior_bp)
        self.prior_clutch = float(prior_clutch)
        self._state: dict[tuple[str, str], _PlayerPointSkill] = {}

    def _get(self, tour: str, pkey: str) -> _PlayerPointSkill:
        k = (tour, pkey)
        st = self._state.get(k)
        if st is None:
            st = _PlayerPointSkill()
            self._state[k] = st
        return st

    def _decay(self, st: _PlayerPointSkill, day: int) -> None:
        if st.last_day < -50000 or day <= st.last_day:
            return
        dt = float(day - st.last_day)
        g = math.pow(0.5, dt / self.hl_days)
        st.arc_srv_ov *= g
        st.arc_srv_n *= g
        st.arc_ret_ov *= g
        st.arc_ret_n *= g
        for sf in list(st.arc_srv_sf.keys()):
            s_v, n_v = st.arc_srv_sf[sf]
            st.arc_srv_sf[sf] = (s_v * g, n_v * g)
        for sf in list(st.arc_ret_sf.keys()):
            r_v, n_v = st.arc_ret_sf[sf]
            st.arc_ret_sf[sf] = (r_v * g, n_v * g)
        st.bp_srv_ex *= g
        st.bp_srv_n *= g
        st.bp_ret_ex *= g
        st.bp_ret_n *= g
        st.pbp_srv_sum *= g
        st.pbp_srv_n *= g
        st.pbp_ret_sum *= g
        st.pbp_ret_n *= g
        st.pbp_clutch_srv_sum *= g
        st.pbp_clutch_srv_w *= g
        st.pbp_clutch_ret_sum *= g
        st.pbp_clutch_ret_w *= g

    def get_player_skill(self, tour: str, pkey: str, surface: str, day: int) -> dict[str, float]:
        """Read strictly pre-match shrunk serve/return/clutch skills (0.0 for unseen player)."""
        t = _norm_tour(tour)
        sf = _norm_surface(surface)
        st = self._state.get((t, pkey))
        if st is None:
            return {
                "srv_ov": 0.0,
                "srv_sf": 0.0,
                "ret_ov": 0.0,
                "ret_sf": 0.0,
                "pbp_srv": 0.0,
                "pbp_ret": 0.0,
                "bp_srv": 0.0,
                "bp_ret": 0.0,
                "clutch_srv": 0.0,
                "clutch_ret": 0.0,
                "eff_srv_pts": 0.0,
                "eff_ret_pts": 0.0,
            }
        dt = max(0.0, float(day - st.last_day)) if st.last_day > -50000 else 0.0
        g = math.pow(0.5, dt / self.hl_days) if dt > 0.0 else 1.0

        srv_ov = (st.arc_srv_ov * g) / (st.arc_srv_n * g + self.prior_arc_ov)
        ret_ov = (st.arc_ret_ov * g) / (st.arc_ret_n * g + self.prior_arc_ov)

        sf_s_sum, sf_s_n = st.arc_srv_sf.get(sf, (0.0, 0.0))
        sf_r_sum, sf_r_n = st.arc_ret_sf.get(sf, (0.0, 0.0))
        # Surface skill shrunk toward overall skill!
        srv_sf = (sf_s_sum * g + self.prior_arc_sf * srv_ov) / (sf_s_n * g + self.prior_arc_sf)
        ret_sf = (sf_r_sum * g + self.prior_arc_sf * ret_ov) / (sf_r_n * g + self.prior_arc_sf)

        pbp_srv = (st.pbp_srv_sum * g) / (st.pbp_srv_n * g + self.prior_pbp)
        pbp_ret = (st.pbp_ret_sum * g) / (st.pbp_ret_n * g + self.prior_pbp)

        bp_srv = (st.bp_srv_ex * g) / (st.bp_srv_n * g + self.prior_bp)
        bp_ret = (st.bp_ret_ex * g) / (st.bp_ret_n * g + self.prior_bp)

        clutch_srv = (st.pbp_clutch_srv_sum * g) / (st.pbp_clutch_srv_w * g + self.prior_clutch)
        clutch_ret = (st.pbp_clutch_ret_sum * g) / (st.pbp_clutch_ret_w * g + self.prior_clutch)

        return {
            "srv_ov": srv_ov,
            "srv_sf": srv_sf,
            "ret_ov": ret_ov,
            "ret_sf": ret_sf,
            "pbp_srv": pbp_srv,
            "pbp_ret": pbp_ret,
            "bp_srv": bp_srv,
            "bp_ret": bp_ret,
            "clutch_srv": clutch_srv,
            "clutch_ret": clutch_ret,
            "eff_srv_pts": st.arc_srv_n * g,
            "eff_ret_pts": st.arc_ret_n * g,
        }

    def update_from_match_boxscore(
        self,
        *,
        tour: str,
        surface: str,
        day: int,
        p1_key: str,
        p2_key: str,
        p1_svpt: float,
        p1_svwon: float,
        p2_svpt: float,
        p2_svwon: float,
        p1_bp_saved: float = np.nan,
        p1_bp_faced: float = np.nan,
        p2_bp_saved: float = np.nan,
        p2_bp_faced: float = np.nan,
    ) -> None:
        """Strictly post-match opponent-adjusted boxscore update anchored on Track A baseline."""
        if not p1_key or not p2_key:
            return
        t = _norm_tour(tour)
        sf = _norm_surface(surface)
        p_base = resolve_neutral_serve_prob(tour=t, surface=sf)

        # Read PRE-match opponent skills before mutating either player!
        sk1 = self.get_player_skill(t, p1_key, sf, day)
        sk2 = self.get_player_skill(t, p2_key, sf, day)

        st1 = self._get(t, p1_key)
        st2 = self._get(t, p2_key)
        self._decay(st1, day)
        self._decay(st2, day)

        # Update P1 serving vs P2 returning
        if np.isfinite(p1_svpt) and p1_svpt >= 10.0 and np.isfinite(p1_svwon):
            obs_spw = float(np.clip(p1_svwon / p1_svpt, 0.0, 1.0))
            # Opponent-adjusted excess above Track A baseline:
            # P1 serve quality removes P2's pre-match return skill; P2 return quality removes P1's pre-match serve skill
            srv_resid = (obs_spw - (p_base - sk2["ret_sf"])) * p1_svpt
            ret_resid = ((p_base + sk1["srv_sf"]) - obs_spw) * p1_svpt
            st1.arc_srv_ov += srv_resid
            st1.arc_srv_n += p1_svpt
            s_prev, n_prev = st1.arc_srv_sf.get(sf, (0.0, 0.0))
            st1.arc_srv_sf[sf] = (s_prev + srv_resid, n_prev + p1_svpt)

            st2.arc_ret_ov += ret_resid
            st2.arc_ret_n += p1_svpt
            r_prev, nr_prev = st2.arc_ret_sf.get(sf, (0.0, 0.0))
            st2.arc_ret_sf[sf] = (r_prev + ret_resid, nr_prev + p1_svpt)

            if np.isfinite(p1_bp_faced) and p1_bp_faced >= 1.0 and np.isfinite(p1_bp_saved):
                # Break point save excess above player's own normal serve rate in that match
                # (controls for overall serve quality so bp_srv measures PURE break-point clutch!)
                bp_ex_s = float(p1_bp_saved) - obs_spw * float(p1_bp_faced)
                st1.bp_srv_ex += bp_ex_s
                st1.bp_srv_n += float(p1_bp_faced)
                # Returner break-point conversion excess above normal return rate (1 - obs_spw)
                bp_conv = float(p1_bp_faced - p1_bp_saved)
                bp_ex_r = bp_conv - (1.0 - obs_spw) * float(p1_bp_faced)
                st2.bp_ret_ex += bp_ex_r
                st2.bp_ret_n += float(p1_bp_faced)

        # Update P2 serving vs P1 returning
        if np.isfinite(p2_svpt) and p2_svpt >= 10.0 and np.isfinite(p2_svwon):
            obs_spw = float(np.clip(p2_svwon / p2_svpt, 0.0, 1.0))
            srv_resid = (obs_spw - (p_base - sk1["ret_sf"])) * p2_svpt
            ret_resid = ((p_base + sk2["srv_sf"]) - obs_spw) * p2_svpt
            st2.arc_srv_ov += srv_resid
            st2.arc_srv_n += p2_svpt
            s_prev, n_prev = st2.arc_srv_sf.get(sf, (0.0, 0.0))
            st2.arc_srv_sf[sf] = (s_prev + srv_resid, n_prev + p2_svpt)

            st1.arc_ret_ov += ret_resid
            st1.arc_ret_n += p2_svpt
            r_prev, nr_prev = st1.arc_ret_sf.get(sf, (0.0, 0.0))
            st1.arc_ret_sf[sf] = (r_prev + ret_resid, nr_prev + p2_svpt)

            if np.isfinite(p2_bp_faced) and p2_bp_faced >= 1.0 and np.isfinite(p2_bp_saved):
                bp_ex_s = float(p2_bp_saved) - obs_spw * float(p2_bp_faced)
                st2.bp_srv_ex += bp_ex_s
                st2.bp_srv_n += float(p2_bp_faced)
                bp_conv = float(p2_bp_faced - p2_bp_saved)
                bp_ex_r = bp_conv - (1.0 - obs_spw) * float(p2_bp_faced)
                st1.bp_ret_ex += bp_ex_r
                st1.bp_ret_n += float(p2_bp_faced)

        st1.last_day = max(st1.last_day, day)
        st2.last_day = max(st2.last_day, day)

    def update_from_pbp_match(
        self,
        *,
        tour: str,
        surface: str,
        day: int,
        srv_keys: np.ndarray,
        ret_keys: np.ndarray,
        y_srv_won: np.ndarray,
        p_geo: np.ndarray,
        leverage: np.ndarray,
    ) -> None:
        """Strictly post-match update from point-level Track A POAE residuals."""
        t = _norm_tour(tour)
        sf = _norm_surface(surface)
        unique_players = set(srv_keys.tolist()) | set(ret_keys.tolist())
        unique_players.discard("")
        if not unique_players:
            return
        pre = {pk: self.get_player_skill(t, pk, sf, day) for pk in unique_players}
        for pk in unique_players:
            st = self._get(t, pk)
            self._decay(st, day)

        poae = y_srv_won - p_geo
        for pk in unique_players:
            st = self._get(t, pk)
            m_s = srv_keys == pk
            if np.any(m_s):
                # Opponent-adjusted point POAE: subtract opponent's pre-match PBP return skill
                opp_keys = ret_keys[m_s]
                opp_r = np.array([pre[ok]["pbp_ret"] for ok in opp_keys], dtype=np.float64)
                adj = poae[m_s] + opp_r
                st.pbp_srv_sum += float(np.sum(adj))
                st.pbp_srv_n += float(np.sum(m_s))
                w_lev = leverage[m_s]
                st.pbp_clutch_srv_sum += float(np.sum(w_lev * adj))
                st.pbp_clutch_srv_w += float(np.sum(w_lev))
            m_r = ret_keys == pk
            if np.any(m_r):
                opp_keys = srv_keys[m_r]
                opp_s = np.array([pre[ok]["pbp_srv"] for ok in opp_keys], dtype=np.float64)
                adj = -poae[m_r] + opp_s
                st.pbp_ret_sum += float(np.sum(adj))
                st.pbp_ret_n += float(np.sum(m_r))
                w_lev = leverage[m_r]
                st.pbp_clutch_ret_sum += float(np.sum(w_lev * adj))
                st.pbp_clutch_ret_w += float(np.sum(w_lev))
            st.last_day = max(st.last_day, day)


def build_point_full_skill_matrix(
    srv_skills: list[dict[str, float]],
    ret_skills: list[dict[str, float]],
    X_geo: np.ndarray,
) -> np.ndarray:
    """Build Track B causal pre-match skill feature matrix aligned with Track A ``X_geo``."""
    n = len(srv_skills)
    idx_bp = POINT_GEO_FEATURES.index("is_break_point")
    idx_tb = POINT_GEO_FEATURES.index("is_tiebreak")
    idx_lev = POINT_GEO_FEATURES.index("neutral_leverage")
    is_bp = X_geo[:, idx_bp]
    is_tb = X_geo[:, idx_tb]
    lev = X_geo[:, idx_lev]

    srv_ov = np.array([s["srv_ov"] for s in srv_skills], dtype=np.float64)
    srv_sf = np.array([s["srv_sf"] for s in srv_skills], dtype=np.float64)
    ret_ov = np.array([r["ret_ov"] for r in ret_skills], dtype=np.float64)
    ret_sf = np.array([r["ret_sf"] for r in ret_skills], dtype=np.float64)
    pbp_s = np.array([s["pbp_srv"] for s in srv_skills], dtype=np.float64)
    pbp_r = np.array([r["pbp_ret"] for r in ret_skills], dtype=np.float64)
    bp_s = np.array([s["bp_srv"] for s in srv_skills], dtype=np.float64)
    bp_r = np.array([r["bp_ret"] for r in ret_skills], dtype=np.float64)
    cl_s = np.array([s["clutch_srv"] for s in srv_skills], dtype=np.float64)
    cl_r = np.array([r["clutch_ret"] for r in ret_skills], dtype=np.float64)

    return np.column_stack([
        srv_ov,
        srv_sf,
        ret_ov,
        ret_sf,
        pbp_s,
        pbp_r,
        bp_s * is_bp,
        bp_r * is_bp,
        cl_s * lev,
        cl_r * lev,
        srv_sf * is_tb,
        ret_sf * is_tb,
    ])


@dataclass
class PointFullModel:
    """Track B: Strictly causal pre-match player-aware point model anchored on ``p_point_geo``.

    Uses exact zero intercept and unit Track-A logit offset:
      ``logit(p_point_full) = logit(p_point_geo) + X_skill @ coef``
    guaranteeing exact neutral-player identity ``p_point_full(0) == p_point_geo``!
    """

    geo_model: PointGeoModel
    coef: np.ndarray
    skill_features: tuple[str, ...] = POINT_FULL_SKILL_FEATURES
    l2_reg: float = 200.0
    train_n_points: int = 0
    train_max_date: str = ""

    def predict_logit(self, X_geo: np.ndarray, X_skill: np.ndarray) -> np.ndarray:
        base_logit = self.geo_model.predict_logit(X_geo)
        return base_logit + np.asarray(X_skill, dtype=np.float64) @ self.coef

    def predict_proba(self, X_geo: np.ndarray, X_skill: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(X_geo, X_skill))

    def predict_single(
        self,
        *,
        srv_skill: dict[str, float] | None,
        ret_skill: dict[str, float] | None,
        tour: str = "atp",
        surface: str = "Hard",
        best_of: int = 3,
        sets_srv: int = 0,
        sets_ret: int = 0,
        games_srv: int = 0,
        games_ret: int = 0,
        pts_srv: int = 0,
        pts_ret: int = 0,
        deciding_tb_10: bool = False,
    ) -> float:
        row = pd.DataFrame([{
            "tour": _norm_tour(tour),
            "surface": _norm_surface(surface),
            "best_of": int(best_of),
            "sets_srv": int(sets_srv),
            "sets_ret": int(sets_ret),
            "games_srv": int(games_srv),
            "games_ret": int(games_ret),
            "pts_srv": int(pts_srv),
            "pts_ret": int(pts_ret),
            "deciding_tb_10": bool(deciding_tb_10),
        }])
        X_geo = extract_point_geo_features(row)
        zero = {
            "srv_ov": 0.0, "srv_sf": 0.0, "ret_ov": 0.0, "ret_sf": 0.0,
            "pbp_srv": 0.0, "pbp_ret": 0.0, "bp_srv": 0.0, "bp_ret": 0.0,
            "clutch_srv": 0.0, "clutch_ret": 0.0,
        }
        sk_s = {**zero, **(srv_skill or {})}
        sk_r = {**zero, **(ret_skill or {})}
        X_sk = build_point_full_skill_matrix([sk_s], [sk_r], X_geo)
        return float(self.predict_proba(X_geo, X_sk)[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "geo_model": self.geo_model.to_dict(),
            "coef": [float(v) for v in self.coef],
            "skill_features": list(self.skill_features),
            "l2_reg": float(self.l2_reg),
            "train_n_points": int(self.train_n_points),
            "train_max_date": str(self.train_max_date),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PointFullModel":
        return cls(
            geo_model=PointGeoModel.from_dict(d["geo_model"]),
            coef=np.asarray(d["coef"], dtype=np.float64),
            skill_features=tuple(d["skill_features"]),
            l2_reg=float(d.get("l2_reg", 200.0)),
            train_n_points=int(d.get("train_n_points", 0)),
            train_max_date=str(d.get("train_max_date", "")),
        )


def fit_point_full_model(
    geo_model: PointGeoModel,
    X_geo: np.ndarray,
    X_skill: np.ndarray,
    y_srv_won: np.ndarray,
    l2_reg: float = 200.0,
    train_max_date: str = "",
) -> PointFullModel:
    """Fit Track B causal skill offset anchored directly on ``logit(p_point_geo)``."""
    base_logit = geo_model.predict_logit(X_geo)
    X = np.asarray(X_skill, dtype=np.float64)
    y = np.asarray(y_srv_won, dtype=np.float64)
    n, k = X.shape
    w0 = np.zeros(k, dtype=np.float64)

    def obj_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = base_logit + X @ beta
        p = _sigmoid(eta)
        loss = float(np.mean(_binary_logloss(y, p))) + 0.5 * (l2_reg / n) * float(np.dot(beta, beta))
        grad = (X.T @ ((p - y) / n)) + (l2_reg / n) * beta
        return loss, grad

    res = minimize(obj_and_grad, w0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 200})
    return PointFullModel(
        geo_model=geo_model,
        coef=res.x.copy(),
        skill_features=POINT_FULL_SKILL_FEATURES,
        l2_reg=float(l2_reg),
        train_n_points=int(n),
        train_max_date=train_max_date,
    )


def load_mcp_points_corpus(
    mcp_dir: Path | None = None,
    min_year: int = 2015,
    max_year: int = 2026,
) -> pd.DataFrame:
    """Load clean Match Charting Project ATP+WTA point-by-point corpus (strictly <= max_year)."""
    if max_year >= 2027:
        raise ValueError("2027+ frozen holdout is strictly off-limits!")
    root = mcp_dir or (RAW_DIR / "mcp")
    parts: list[pd.DataFrame] = []
    for tour, mfile, pfiles in [
        ("atp", "charting-m-matches.parquet", ["charting-m-points-2010s.parquet", "charting-m-points-2020s.parquet"]),
        ("wta", "charting-w-matches.parquet", ["charting-w-points-2010s.parquet", "charting-w-points-2020s.parquet"]),
    ]:
        mp = root / mfile
        if not mp.exists():
            continue
        mm = pd.read_parquet(mp)
        mm["date"] = pd.to_datetime(mm["Date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        mm = mm.dropna(subset=["date"]).copy()
        mm["year"] = mm["date"].dt.year.astype(int)
        mm = mm[(mm["year"] >= min_year) & (mm["year"] <= max_year) & (mm["date"] < pd.Timestamp("2027-01-01"))].copy()
        mm["surface"] = mm["Surface"].astype(str).str.strip().str.lower()
        mm = mm[mm["surface"].isin(VALID_SURFACES)].copy()
        mm["best_of"] = pd.to_numeric(mm["Best of"], errors="coerce").fillna(3).astype(int)
        mm["p1_key"] = mm["Player 1"].map(norm_player_name)
        mm["p2_key"] = mm["Player 2"].map(norm_player_name)
        mm["is_slam"] = mm["Tournament"].astype(str).str.lower().str.contains(
            "australian open|roland garros|french open|wimbledon|us open", regex=True
        )
        mm["deciding_tb_10"] = mm["is_slam"] & (mm["year"] >= 2022)
        mm_keep = mm[
            ["match_id", "date", "year", "surface", "best_of", "p1_key", "p2_key", "Tournament", "Round", "deciding_tb_10"]
        ].drop_duplicates("match_id")

        for pf in pfiles:
            pp_path = root / pf
            if not pp_path.exists():
                continue
            pp = pd.read_parquet(pp_path, columns=["match_id", "Pt", "Set1", "Set2", "Gm1", "Gm2", "Pts", "Svr", "PtWinner"])
            pp = pp[pp["Svr"].isin([1, 2]) & pp["PtWinner"].isin([1, 2])].copy()
            j = pp.merge(mm_keep, on="match_id", how="inner")
            if j.empty:
                continue
            svr = j["Svr"].to_numpy(dtype=np.int32)
            s1 = pd.to_numeric(j["Set1"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
            s2 = pd.to_numeric(j["Set2"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
            g1 = pd.to_numeric(j["Gm1"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
            g2 = pd.to_numeric(j["Gm2"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)

            sets_srv = np.where(svr == 1, s1, s2)
            sets_ret = np.where(svr == 1, s2, s1)
            games_srv = np.where(svr == 1, g1, g2)
            games_ret = np.where(svr == 1, g2, g1)
            is_tb = (games_srv == 6) & (games_ret == 6)

            # Fast vectorized parse of MCP server-first Pts strings
            pts_arr = j["Pts"].astype(str).to_numpy()
            pts_srv = np.zeros(len(j), dtype=np.int32)
            pts_ret = np.zeros(len(j), dtype=np.int32)
            pt_cache: dict[tuple[str, bool], tuple[int, int]] = {}
            for i in range(len(j)):
                k_pt = (pts_arr[i], bool(is_tb[i]))
                v_pt = pt_cache.get(k_pt)
                if v_pt is None:
                    v_pt = parse_point_pair(pts_arr[i], bool(is_tb[i]))
                    pt_cache[k_pt] = v_pt
                pts_srv[i], pts_ret[i] = v_pt

            p1k = j["p1_key"].to_numpy()
            p2k = j["p2_key"].to_numpy()
            out = pd.DataFrame({
                "match_id": j["match_id"].to_numpy(),
                "date": j["date"].to_numpy(),
                "year": j["year"].to_numpy(dtype=np.int32),
                "tour": tour,
                "surface": j["surface"].to_numpy(),
                "best_of": j["best_of"].to_numpy(dtype=np.int32),
                "deciding_tb_10": j["deciding_tb_10"].to_numpy(dtype=bool),
                "pt_no": pd.to_numeric(j["Pt"], errors="coerce").fillna(0).to_numpy(dtype=np.int32),
                "sets_srv": sets_srv,
                "sets_ret": sets_ret,
                "games_srv": games_srv,
                "games_ret": games_ret,
                "pts_srv": pts_srv,
                "pts_ret": pts_ret,
                "srv_key": np.where(svr == 1, p1k, p2k),
                "ret_key": np.where(svr == 1, p2k, p1k),
                "srv_won": (j["Svr"].to_numpy() == j["PtWinner"].to_numpy()).astype(np.float64),
            })
            parts.append(out)

    if not parts:
        return pd.DataFrame()
    full = pd.concat(parts, ignore_index=True)
    full["days"] = (pd.to_datetime(full["date"]) - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    full = full.sort_values(["days", "match_id", "pt_no"], kind="mergesort").reset_index(drop=True)
    return full


def load_tour_archive_boxscores(
    raw_dir: Path | None = None,
    start_year: int = 2012,
    max_year: int = 2026,
) -> pd.DataFrame:
    """Load strictly <= max_year ATP+WTA match-level serve/return boxscores for causal seeding."""
    if max_year >= 2027:
        raise ValueError("2027+ frozen holdout is strictly off-limits!")
    root = raw_dir or (RAW_DIR / "github")
    usecols = [
        "tourney_id", "tourney_date", "surface", "round",
        "winner_name", "loser_name",
        "w_svpt", "w_1stWon", "w_2ndWon", "w_bpSaved", "w_bpFaced",
        "l_svpt", "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
    ]
    round_ord = {
        "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "ER": 5, "RR": 8,
        "R128": 10, "R64": 20, "R32": 30, "R16": 40, "QF": 50, "SF": 60, "BR": 65, "F": 70,
    }
    parts: list[pd.DataFrame] = []
    for tour in ("atp", "wta"):
        for yr in range(start_year, max_year + 1):
            fp = root / tour / f"{tour}_matches_{yr}.csv"
            if not fp.exists():
                continue
            d = pd.read_csv(fp, usecols=lambda c: c in usecols, low_memory=False)
            d["tour"] = tour
            parts.append(d)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df = df[df["date"] < pd.Timestamp("2027-01-01")].copy()
    df["days"] = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    df["surface"] = df["surface"].map(_norm_surface)
    df["round_ord"] = df["round"].astype(str).str.strip().map(round_ord).fillna(99).astype(np.int32)
    df["p1_key"] = df["winner_name"].map(norm_player_name)
    df["p2_key"] = df["loser_name"].map(norm_player_name)
    df["p1_svpt"] = pd.to_numeric(df["w_svpt"], errors="coerce")
    df["p1_svwon"] = pd.to_numeric(df["w_1stWon"], errors="coerce") + pd.to_numeric(df["w_2ndWon"], errors="coerce")
    df["p2_svpt"] = pd.to_numeric(df["l_svpt"], errors="coerce")
    df["p2_svwon"] = pd.to_numeric(df["l_1stWon"], errors="coerce") + pd.to_numeric(df["l_2ndWon"], errors="coerce")
    df["p1_bp_saved"] = pd.to_numeric(df["w_bpSaved"], errors="coerce")
    df["p1_bp_faced"] = pd.to_numeric(df["w_bpFaced"], errors="coerce")
    df["p2_bp_saved"] = pd.to_numeric(df["l_bpSaved"], errors="coerce")
    df["p2_bp_faced"] = pd.to_numeric(df["l_bpFaced"], errors="coerce")
    df = df.sort_values(["days", "tourney_id", "round_ord"], kind="mergesort").reset_index(drop=True)
    return df


def _ece_and_cal(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, float, float]:
    """Compute 10-bin ECE and logistic calibration slope & intercept."""
    pc = _clip_p(p)
    yv = np.asarray(y, dtype=np.float64)
    edges = np.quantile(pc, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = 0.0
    edges[-1] = 1.0
    ece = 0.0
    n = len(yv)
    for b in range(n_bins):
        m = (pc >= edges[b]) & (pc <= edges[b + 1] if b == n_bins - 1 else pc < edges[b + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(yv[m])) - float(np.mean(pc[m])))
    lp = _logit(pc)
    def cal_obj(ab: np.ndarray) -> tuple[float, np.ndarray]:
        eta = ab[0] + ab[1] * lp
        q = _sigmoid(eta)
        loss = float(np.mean(_binary_logloss(yv, q)))
        d = (q - yv) / n
        return loss, np.array([float(np.sum(d)), float(np.dot(d, lp))])
    res = minimize(cal_obj, np.array([0.0, 1.0]), jac=True, method="BFGS")
    return float(ece), float(res.x[1]), float(res.x[0])


def _match_cluster_bootstrap(
    diff_vec: np.ndarray,
    match_ids: np.ndarray,
    B: int = 2000,
    seed: int = 20261227,
) -> dict[str, float]:
    """Match-clustered paired bootstrap 95% CI and two-sided p-value."""
    _, inv = np.unique(match_ids, return_inverse=True)
    G = int(inv.max()) + 1
    cl_sum = np.bincount(inv, weights=diff_vec, minlength=G)
    cl_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    means = cl_sum[idx].sum(axis=1) / cl_cnt[idx].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    pval = float(min(1.0, 2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0))))
    return {
        "mean": float(np.mean(diff_vec)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": pval,
        "n_matches": int(G),
    }


def evaluate_dual_track_oos(
    train_end_year: int = 2024,
    test_years: tuple[int, ...] = (2025, 2026),
    min_year: int = 2015,
    l2_geo: float = 10.0,
    l2_full: float = 200.0,
) -> dict[str, Any]:
    """Run full strictly chronological OOS evaluation of Track A vs Track B on MCP 2025-2026."""
    t0 = time.time()
    max_yr = max(test_years)
    if max_yr >= 2027:
        raise ValueError("2027 frozen holdout must remain untouched!")

    pts = load_mcp_points_corpus(min_year=min_year, max_year=max_yr)
    arc = load_tour_archive_boxscores(start_year=min_year - 3, max_year=max_yr)
    print(f"Loaded MCP corpus: {len(pts):,} pts ({pts['match_id'].nunique():,} matches, {min_year}-{max_yr})", flush=True)
    print(f"Loaded Tour boxscores: {len(arc):,} matches ({min_year-3}-{max_yr})", flush=True)

    # 1. Extract Track A features (100% player-blind) and fit strictly on <= train_end_year
    X_geo = extract_point_geo_features(pts)
    tr_mask = pts["year"].to_numpy() <= train_end_year
    te_mask = pts["year"].isin(test_years).to_numpy()

    geo_model = fit_point_geo_model(pts.loc[tr_mask], l2_reg=l2_geo, X_precomputed=X_geo[tr_mask])
    p_geo_all = geo_model.predict_proba(X_geo)
    lev_all = X_geo[:, POINT_GEO_FEATURES.index("neutral_leverage")]

    # 2. Strictly chronological causal pass: interleave archive boxscores (< match_day) + PBP matches!
    #    IMPORTANT: update archive matches strictly BEFORE match_day (arc.days < pbp_match.days)
    #    so same-day or future matches NEVER leak into a match's pre-match skill!
    tracker = CausalServeReturnTracker()
    arc_days = arc["days"].to_numpy()
    arc_ptr = 0
    n_arc = len(arc)

    arc_tour = arc["tour"].to_numpy()
    arc_sf = arc["surface"].to_numpy()
    arc_p1 = arc["p1_key"].to_numpy()
    arc_p2 = arc["p2_key"].to_numpy()
    arc_p1_svpt = arc["p1_svpt"].to_numpy(dtype=np.float64)
    arc_p1_svwon = arc["p1_svwon"].to_numpy(dtype=np.float64)
    arc_p2_svpt = arc["p2_svpt"].to_numpy(dtype=np.float64)
    arc_p2_svwon = arc["p2_svwon"].to_numpy(dtype=np.float64)
    arc_p1_bps = arc["p1_bp_saved"].to_numpy(dtype=np.float64)
    arc_p1_bpf = arc["p1_bp_faced"].to_numpy(dtype=np.float64)
    arc_p2_bps = arc["p2_bp_saved"].to_numpy(dtype=np.float64)
    arc_p2_bpf = arc["p2_bp_faced"].to_numpy(dtype=np.float64)

    n_pts = len(pts)
    X_skill = np.zeros((n_pts, len(POINT_FULL_SKILL_FEATURES)), dtype=np.float64)

    # Group points by day so all matches on day d read strictly < d state, then update AFTER day d!
    pts_days = pts["days"].to_numpy()
    pts_mid = pts["match_id"].to_numpy()
    pts_tour = pts["tour"].to_numpy()
    pts_sf = pts["surface"].to_numpy()
    pts_sk = pts["srv_key"].to_numpy()
    pts_rk = pts["ret_key"].to_numpy()
    pts_y = pts["srv_won"].to_numpy(dtype=np.float64)

    # Boundaries by day
    day_changes = np.flatnonzero(np.concatenate([[True], pts_days[1:] != pts_days[:-1], [True]]))
    idx_bp = POINT_GEO_FEATURES.index("is_break_point")
    idx_tb = POINT_GEO_FEATURES.index("is_tiebreak")

    for di in range(len(day_changes) - 1):
        s_i, e_i = int(day_changes[di]), int(day_changes[di + 1])
        cur_day = int(pts_days[s_i])

        # Advance archive boxscore tracker strictly BEFORE cur_day (< cur_day)
        while arc_ptr < n_arc and int(arc_days[arc_ptr]) < cur_day:
            tracker.update_from_match_boxscore(
                tour=arc_tour[arc_ptr],
                surface=arc_sf[arc_ptr],
                day=int(arc_days[arc_ptr]),
                p1_key=arc_p1[arc_ptr],
                p2_key=arc_p2[arc_ptr],
                p1_svpt=arc_p1_svpt[arc_ptr],
                p1_svwon=arc_p1_svwon[arc_ptr],
                p2_svpt=arc_p2_svpt[arc_ptr],
                p2_svwon=arc_p2_svwon[arc_ptr],
                p1_bp_saved=arc_p1_bps[arc_ptr],
                p1_bp_faced=arc_p1_bpf[arc_ptr],
                p2_bp_saved=arc_p2_bps[arc_ptr],
                p2_bp_faced=arc_p2_bpf[arc_ptr],
            )
            arc_ptr += 1

        # Read pre-match skills for ALL matches on cur_day BEFORE updating any PBP match on cur_day
        # Cache unique (tour, surface, player) on cur_day
        skill_cache: dict[tuple[str, str, str], dict[str, float]] = {}
        for i in range(s_i, e_i):
            t_i, sf_i = pts_tour[i], pts_sf[i]
            k_s = (t_i, sf_i, pts_sk[i])
            sk_s = skill_cache.get(k_s)
            if sk_s is None:
                sk_s = tracker.get_player_skill(t_i, pts_sk[i], sf_i, cur_day)
                skill_cache[k_s] = sk_s
            k_r = (t_i, sf_i, pts_rk[i])
            sk_r = skill_cache.get(k_r)
            if sk_r is None:
                sk_r = tracker.get_player_skill(t_i, pts_rk[i], sf_i, cur_day)
                skill_cache[k_r] = sk_r

            bp_i = X_geo[i, idx_bp]
            tb_i = X_geo[i, idx_tb]
            lev_i = lev_all[i]
            X_skill[i, 0] = sk_s["srv_ov"]
            X_skill[i, 1] = sk_s["srv_sf"]
            X_skill[i, 2] = sk_r["ret_ov"]
            X_skill[i, 3] = sk_r["ret_sf"]
            X_skill[i, 4] = sk_s["pbp_srv"]
            X_skill[i, 5] = sk_r["pbp_ret"]
            X_skill[i, 6] = sk_s["bp_srv"] * bp_i
            X_skill[i, 7] = sk_r["bp_ret"] * bp_i
            X_skill[i, 8] = sk_s["clutch_srv"] * lev_i
            X_skill[i, 9] = sk_r["clutch_ret"] * lev_i
            X_skill[i, 10] = sk_s["srv_sf"] * tb_i
            X_skill[i, 11] = sk_r["ret_sf"] * tb_i

        # Post-day PBP updates (grouped by match_id on cur_day)
        day_mids = pts_mid[s_i:e_i]
        m_changes = np.flatnonzero(np.concatenate([[True], day_mids[1:] != day_mids[:-1], [True]]))
        for mi in range(len(m_changes) - 1):
            ms = s_i + int(m_changes[mi])
            me = s_i + int(m_changes[mi + 1])
            tracker.update_from_pbp_match(
                tour=pts_tour[ms],
                surface=pts_sf[ms],
                day=cur_day,
                srv_keys=pts_sk[ms:me],
                ret_keys=pts_rk[ms:me],
                y_srv_won=pts_y[ms:me],
                p_geo=p_geo_all[ms:me],
                leverage=lev_all[ms:me],
            )

    # 3. Fit Track B strictly on training points (<= train_end_year, after warm-up >= min_year + 1)
    tr_full = (pts["year"].to_numpy() >= min_year + 1) & tr_mask
    full_model = fit_point_full_model(
        geo_model=geo_model,
        X_geo=X_geo[tr_full],
        X_skill=X_skill[tr_full],
        y_srv_won=pts_y[tr_full],
        l2_reg=l2_full,
        train_max_date=geo_model.train_max_date,
    )
    p_full_all = full_model.predict_proba(X_geo, X_skill)

    # 4. Evaluate strictly OOS on held-out test_years (2025-2026)
    te_df = pts.loc[te_mask].copy().reset_index(drop=True)
    y_te = pts_y[te_mask]
    mids_te = pts_mid[te_mask]
    X_geo_te = X_geo[te_mask]
    X_sk_te = X_skill[te_mask]
    p_geo_te = p_geo_all[te_mask]
    p_full_te = p_full_all[te_mask]
    lev_te = lev_all[te_mask]

    # Baselines: (a) Constant tour avg (train empirical), (b) Tour x Surface avg (train empirical)
    tr_df = pts.loc[tr_mask]
    tour_avg_map = tr_df.groupby("tour")["srv_won"].mean().to_dict()
    ts_avg_map = tr_df.groupby(["tour", "surface"])["srv_won"].mean().to_dict()
    p_tour_te = te_df["tour"].map(tour_avg_map).to_numpy(dtype=np.float64)
    p_ts_te = np.array(
        [ts_avg_map.get((t, sf), tour_avg_map[t]) for t, sf in zip(te_df["tour"], te_df["surface"])],
        dtype=np.float64,
    )

    def _metrics(p: np.ndarray) -> dict[str, float]:
        ll_v = _binary_logloss(y_te, p)
        brier = float(np.mean((y_te - p) ** 2))
        ece, slope, intercept = _ece_and_cal(y_te, p)
        return {
            "ll": float(np.mean(ll_v)),
            "brier": brier,
            "ece": ece,
            "cal_slope": slope,
            "cal_intercept": intercept,
        }

    ll_tour = _binary_logloss(y_te, p_tour_te)
    ll_ts = _binary_logloss(y_te, p_ts_te)
    ll_geo = _binary_logloss(y_te, p_geo_te)
    ll_full = _binary_logloss(y_te, p_full_te)

    ci_geo_vs_ts = _match_cluster_bootstrap(ll_geo - ll_ts, mids_te)
    ci_full_vs_geo = _match_cluster_bootstrap(ll_full - ll_geo, mids_te)
    ci_full_vs_ts = _match_cluster_bootstrap(ll_full - ll_ts, mids_te)

    # Attribution & Invariant checks
    attr = compute_point_attribution(y_te, p_geo_te, lev_te)
    zero_sum_err = float(np.max(np.abs(attr["serve_poae"] + attr["return_poae"])))
    clutch_zs_err = float(np.max(np.abs(attr["clutch_poae_srv"] + attr["clutch_poae_ret"])))
    p_full_zero = full_model.predict_proba(X_geo_te, np.zeros_like(X_sk_te))
    neutral_id_err = float(np.max(np.abs(p_full_zero - p_geo_te)))

    # Anti-skill-absorption check (Playbook Section 11): odd-even match player reliability in OOS 2025-2026
    te_df["serve_poae_geo"] = attr["serve_poae"]
    te_df["return_poae_geo"] = attr["return_poae"]
    te_df["serve_resid_full"] = y_te - p_full_te
    te_df["return_resid_full"] = -(y_te - p_full_te)

    def _odd_even_corr(col: str, player_col: str, min_matches: int = 8) -> tuple[float, int]:
        pm = te_df.groupby([player_col, "match_id"], as_index=False).agg(
            val=(col, "mean"), n=(col, "size"), day=("days", "first")
        )
        pm = pm.sort_values([player_col, "day", "match_id"])
        pm["m_idx"] = pm.groupby(player_col).cumcount()
        cnt = pm.groupby(player_col)["match_id"].transform("count")
        pm = pm[cnt >= min_matches]
        even = pm[pm["m_idx"] % 2 == 0].groupby(player_col)["val"].mean()
        odd = pm[pm["m_idx"] % 2 == 1].groupby(player_col)["val"].mean()
        both = pd.concat([even.rename("e"), odd.rename("o")], axis=1).dropna()
        if len(both) < 10:
            return float("nan"), len(both)
        return float(both["e"].corr(both["o"])), int(len(both))

    r_srv_geo, n_p_srv = _odd_even_corr("serve_poae_geo", "srv_key")
    r_srv_full, _ = _odd_even_corr("serve_resid_full", "srv_key")
    r_ret_geo, n_p_ret = _odd_even_corr("return_poae_geo", "ret_key")
    r_ret_full, _ = _odd_even_corr("return_resid_full", "ret_key")

    # Multi-cut breakdown
    cuts: dict[str, dict[str, Any]] = {}
    cut_defs = [
        ("ATP", te_df["tour"].to_numpy() == "atp"),
        ("WTA", te_df["tour"].to_numpy() == "wta"),
        ("Hard", te_df["surface"].to_numpy() == "hard"),
        ("Clay", te_df["surface"].to_numpy() == "clay"),
        ("Grass", te_df["surface"].to_numpy() == "grass"),
        ("Year_2025", te_df["year"].to_numpy() == 2025),
        ("Year_2026", te_df["year"].to_numpy() == 2026),
        ("BreakPoints", X_geo_te[:, idx_bp] > 0.5),
        ("Tiebreaks", X_geo_te[:, idx_tb] > 0.5),
        ("DecidingSet", X_geo_te[:, POINT_GEO_FEATURES.index("is_deciding_set")] > 0.5),
        ("HighLeverage", X_geo_te[:, POINT_GEO_FEATURES.index("high_leverage")] > 0.5),
    ]
    for cname, mask_c in cut_defs:
        if int(np.sum(mask_c)) < 100:
            continue
        cuts[cname] = {
            "n_pts": int(np.sum(mask_c)),
            "srv_win_rate": float(np.mean(y_te[mask_c])),
            "ll_ts": float(np.mean(ll_ts[mask_c])),
            "ll_geo": float(np.mean(ll_geo[mask_c])),
            "ll_full": float(np.mean(ll_full[mask_c])),
            "d_geo_vs_ts": float(np.mean(ll_geo[mask_c] - ll_ts[mask_c])),
            "d_full_vs_geo": float(np.mean(ll_full[mask_c] - ll_geo[mask_c])),
            "mean_p_geo": float(np.mean(p_geo_te[mask_c])),
            "mean_p_full": float(np.mean(p_full_te[mask_c])),
        }

    result = {
        "n_train_pts": int(np.sum(tr_mask)),
        "n_test_pts": int(np.sum(te_mask)),
        "n_test_matches": int(te_df["match_id"].nunique()),
        "test_years": list(test_years),
        "metrics": {
            "TourAvg": _metrics(p_tour_te),
            "TourSurfaceAvg": _metrics(p_ts_te),
            "TrackA_p_point_geo": _metrics(p_geo_te),
            "TrackB_p_point_full": _metrics(p_full_te),
        },
        "bootstrap_ci": {
            "TrackA_vs_TourSurface": ci_geo_vs_ts,
            "TrackB_vs_TrackA": ci_full_vs_geo,
            "TrackB_vs_TourSurface": ci_full_vs_ts,
        },
        "invariants": {
            "max_zero_sum_poae_err": zero_sum_err,
            "max_zero_sum_clutch_err": clutch_zs_err,
            "max_neutral_identity_err": neutral_id_err,
            "mean_serve_poae_oos": float(np.mean(attr["serve_poae"])),
            "odd_even_corr_serve_geo": r_srv_geo,
            "odd_even_corr_serve_full_resid": r_srv_full,
            "odd_even_corr_return_geo": r_ret_geo,
            "odd_even_corr_return_full_resid": r_ret_full,
            "n_players_odd_even": n_p_srv,
        },
        "cuts": cuts,
        "geo_model": geo_model.to_dict(),
        "full_model": full_model.to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return result


def main() -> None:
    res = evaluate_dual_track_oos()
    print("\n================ DUAL-TRACK POINT-WIN OOS (MCP 2025-2026, 2027 UNTOUCHED) ================")
    print(f"Train pts (<=2024): {res['n_train_pts']:,} | Test pts (2025-2026): {res['n_test_pts']:,} ({res['n_test_matches']:,} matches) | {res['elapsed_sec']:.1f}s")
    for nm, m in res["metrics"].items():
        print(
            f"  {nm:22s} | LL={m['ll']:.5f} | Brier={m['brier']:.5f} | ECE={m['ece']:.5f} "
            f"| CalSlope={m['cal_slope']:.4f} | CalInt={m['cal_intercept']:+.4f}"
        )
    print("\n--- Match-Clustered Paired Bootstrap 95% CIs (B=2,000) ---")
    for k, v in res["bootstrap_ci"].items():
        print(f"  {k:24s}: dLL={v['mean']:+.5f} [{v['ci_lo']:+.5f}, {v['ci_hi']:+.5f}] p={v['p_value']:.4g} (G={v['n_matches']})")
    inv = res["invariants"]
    print("\n--- Invariants & Anti-Skill-Absorption (Odd-Even Match Reliability) ---")
    print(f"  Zero-sum POAE err={inv['max_zero_sum_poae_err']:.2e} | Clutch zero-sum err={inv['max_zero_sum_clutch_err']:.2e} | Neutral identity err={inv['max_neutral_identity_err']:.2e}")
    print(f"  OOS mean serve_poae={inv['mean_serve_poae_oos']:+.5f}")
    print(f"  Odd-Even Serve Corr (n={inv['n_players_odd_even']}): TrackA_POAE={inv['odd_even_corr_serve_geo']:+.4f} vs TrackB_Resid={inv['odd_even_corr_serve_full_resid']:+.4f}")
    print(f"  Odd-Even Return Corr (n={inv['n_players_odd_even']}): TrackA_POAE={inv['odd_even_corr_return_geo']:+.4f} vs TrackB_Resid={inv['odd_even_corr_return_full_resid']:+.4f}")
    print("\n--- Multi-Cut OOS Breakdown ---")
    for cn, c in res["cuts"].items():
        print(
            f"  {cn:14s} (n={c['n_pts']:7,d}, obs={c['srv_win_rate']:.4f}): "
            f"TS={c['ll_ts']:.5f} | Geo={c['ll_geo']:.5f} ({c['d_geo_vs_ts']:+.5f}) | "
            f"Full={c['ll_full']:.5f} (dFull-Geo={c['d_full_vs_geo']:+.5f})"
        )
    print("\n--- Fitted Track B Skill Coefs ---")
    for fn, cv in zip(res["full_model"]["skill_features"], res["full_model"]["coef"]):
        print(f"  {fn:22s}: {cv:+.4f}")

    out_p = SCRATCH_DIR / "dual_track_point_win_oos_2025_2026.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_p}")


if __name__ == "__main__":
    main()
