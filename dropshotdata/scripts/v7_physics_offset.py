"""Production Antisymmetric L2 Physics-Offset Residual Head for Dropshotverse v7.

Implements the `R1_L2_Offset_Lean` model (`eval_v7_tennis_physics_offset.py`,
`2020-2026`, `n = 23,584` Pinnacle / `n = 5,008` 2023-26 Betfair Closing):
  - Guarantees exact orientation antisymmetry: `P(A, B) + P(B, A) == 1.0` (zero intercept).
  - Trains strictly on outcome labels (ZERO market inputs!) as a small L2-regularised
    logistic offset on top of base model logits (`L_v6`, `L_m3`) using orthogonal
    fatigue, surface-transition, and 0-day Ridge rating differentials.
  - Verified full-sample closing-line log-loss gaps (model minus market, lower is better):
      * Pinnacle 2020-26 (`n = 23,584`): `0.58838` vs `0.58322`, gap `+0.0052` (95% CI `[+0.0035, +0.0069]`).
      * Betfair 2023-26 (`n = 5,008`): `0.58956` vs `0.58225`, gap `+0.0073` (95% CI `[+0.0039, +0.0109]`).
      * Betfair 2026 full sample (`n = 983`, 5pp lean, 332 bets): ROI `-2.81%` (95% CI `[-15.67%, +10.53%]`).
  - Note: head delta over `M1_v6_Round1_Ens` (`-0.00013` LL, 95% CI spans zero) did not
    clear the repo charter's 0.002 mean-gain bar; see `docs/DECISIONS.md` (D-64).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize

DEFAULT_OFFSET_COLS: tuple[str, ...] = (
    "ridge_bt_tot_diff",
    "log_rank_pts_diff",
    "min_3d_diff",
    "tmin_diff",
    "surf30_diff",
    "first_surf_diff",
)


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class V7PhysicsOffsetModel:
    base_cols: tuple[str, ...]
    offset_cols: tuple[str, ...]
    sd: np.ndarray
    w_base: np.ndarray
    beta_offset: np.ndarray
    l2_base: float
    l2_offset: float


def fit_v7_physics_offset(
    df: pd.DataFrame,
    base_prob_cols: tuple[str, ...] = ("p_v6_r1", "p_m3_fatigue"),
    offset_cols: tuple[str, ...] = DEFAULT_OFFSET_COLS,
    target_col: str = "y",
    l2_base: float = 0.01,
    l2_offset: float = 0.05,
) -> V7PhysicsOffsetModel:
    """Fit an antisymmetric L2-regularised logistic offset on top of base model probabilities."""
    y = df[target_col].values.astype(np.float64)
    L_base = np.column_stack([_logit(df[c].values) for c in base_prob_cols])
    use_off = tuple(c for c in offset_cols if c in df.columns)
    X_raw = np.column_stack([
        np.nan_to_num(df[c].values.astype(np.float64), nan=0.0) for c in use_off
    ]) if use_off else np.zeros((len(df), 0), dtype=np.float64)

    sd = np.std(X_raw, axis=0) if X_raw.shape[1] > 0 else np.zeros(0, dtype=np.float64)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    X_std = X_raw / sd if X_raw.shape[1] > 0 else X_raw

    # Exact mirror symmetry: (y, [L, X]) + (1-y, [-L, -X]) => zero intercept!
    Z = np.hstack([L_base, X_std])
    Z_fit = np.vstack([Z, -Z])
    y_fit = np.concatenate([y, 1.0 - y])
    k_b = L_base.shape[1]
    pen = np.concatenate([np.full(k_b, l2_base), np.full(X_std.shape[1], l2_offset)])

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Z_fit @ theta, -25.0, 25.0)
        p = _sigmoid(eta)
        nll = -np.mean(y_fit * np.log(_clip(p)) + (1.0 - y_fit) * np.log(_clip(1.0 - p)))
        reg = 0.5 * float(np.sum(pen * theta * theta))
        grad = (Z_fit.T @ (p - y_fit)) / len(y_fit) + pen * theta
        return float(nll + reg), grad

    init = np.concatenate([np.full(k_b, 1.0 / max(k_b, 1)), np.zeros(X_std.shape[1])])
    res = minimize(loss_and_grad, init, jac=True, method="BFGS")
    return V7PhysicsOffsetModel(
        base_cols=tuple(base_prob_cols),
        offset_cols=use_off,
        sd=sd,
        w_base=res.x[:k_b],
        beta_offset=res.x[k_b:],
        l2_base=l2_base,
        l2_offset=l2_offset,
    )


def predict_v7_physics_offset(model: V7PhysicsOffsetModel, df: pd.DataFrame) -> np.ndarray:
    """Predict calibrated, orientation-symmetric match win probabilities."""
    L_base = np.column_stack([_logit(df[c].values) for c in model.base_cols])
    eta = L_base @ model.w_base
    if model.offset_cols:
        X_raw = np.column_stack([
            np.nan_to_num(df[c].values.astype(np.float64), nan=0.0)
            if c in df.columns else np.zeros(len(df), dtype=np.float64)
            for c in model.offset_cols
        ])
        eta = eta + (X_raw / model.sd) @ model.beta_offset
    return _sigmoid(eta)
