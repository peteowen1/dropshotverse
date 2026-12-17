"""Production DropshotCareerNet ONNX + LightGBM Tennis Scorer (2014-2026 GPU export).

Scores upcoming ATP/WTA/Challenger/ITF fixtures using the exported Siamese Causal Transformer
(`dropshot_careernet.onnx`) + LightGBM (`dropshot_lgbm.txt`) trained on 457,083 ATP/WTA matches
(2014-2026; verified OOS 2025-26 Tour LL = 0.60171, -0.01243 vs live Elo baseline).

Symmetric inference: computes 0.5 * (P(A beats B) + (1 - P(B beats A))) so predictions are
strictly player-order invariant.

Usage:
  python scripts/score_careernet_onnx.py \\
    --history path/to/dropshot_matches_prod.parquet \\
    --fixtures path/to/upcoming_fixtures.parquet \\
    --out path/to/scored_fixtures.parquet \\
    [--model-dir C:/dev/_model-backups/gpu_2026]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd

DEFAULT_MODEL_DIR = Path(os.environ.get("DROPSHOT_GPU_MODEL_DIR", r"C:\dev\_model-backups\gpu_2026"))
SURF_MAP = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}
LVL_MAP = {"tour": 1.0, "chal": 0.6, "fut": 0.25, "qual_itf": 0.35}
SEQ_LEN = 16
F_HIST = 8


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _pack_hist(dq, cur_d: int, cur_s: int) -> tuple[np.ndarray, float, float, float]:
    out = np.zeros((SEQ_LEN, F_HIST), dtype=np.float32)
    m_len = len(dq)
    if m_len == 0:
        return out, 0.5, 3.5 / 6.0, 0.0
    wins_10, days_last, m14 = 0.0, 30.0, 0.0
    for k, (d0, wn, oro, ors, s0, lv) in enumerate(dq):
        dt = max(0.0, float(cur_d - d0))
        if k == m_len - 1:
            days_last = dt
        if dt <= 14.0:
            m14 += 1.0
        wins_10 += wn
        out[SEQ_LEN - m_len + k] = [
            wn,
            (oro - 1600.0) / 300.0,
            (ors - 1600.0) / 300.0,
            1.0 if s0 == cur_s else 0.0,
            1.0 if s0 == 0 else 0.0,
            1.0 if s0 == 1 else 0.0,
            math.log1p(min(dt, 365.0)) / 6.0,
            lv,
        ]
    return out, wins_10 / m_len, math.log1p(min(days_last, 365.0)) / 6.0, m14 / 10.0


def build_player_histories(hist_df: pd.DataFrame, cutoff_date: pd.Timestamp | None = None) -> dict[str, deque]:
    """Build strict pre-cutoff 16-match chronological history queues per player UID."""
    df = hist_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if cutoff_date is not None:
        df = df[df["date"] < cutoff_date]
    df = df.dropna(subset=["winner_uid", "loser_uid", "ro_winner", "ro_loser", "rs_winner", "rs_loser"]).sort_values("date")

    dates_ord = (df["date"].values.astype("datetime64[D]") - np.datetime64("2000-01-01")).astype(np.int32)
    surfs = np.array([SURF_MAP.get(str(s), 0) for s in df["surface"].values], dtype=np.int8)
    lvls = np.array([LVL_MAP.get(str(s), 0.5) for s in df["level_file"].values], dtype=np.float32)

    hist: dict[str, deque] = {}
    for wu, lu, d0, row, rsw, rol, rsl, s0, lv0 in zip(
        df["winner_uid"].astype(str).values,
        df["loser_uid"].astype(str).values,
        dates_ord,
        df["ro_winner"].values.astype(np.float32),
        df["rs_winner"].values.astype(np.float32),
        df["ro_loser"].values.astype(np.float32),
        df["rs_loser"].values.astype(np.float32),
        surfs,
        lvls,
    ):
        hist.setdefault(wu, deque(maxlen=SEQ_LEN)).append((int(d0), 1.0, float(rol), float(rsl), int(s0), float(lv0)))
        hist.setdefault(lu, deque(maxlen=SEQ_LEN)).append((int(d0), 0.0, float(row), float(rsw), int(s0), float(lv0)))
    return hist


def score_fixtures(
    fixtures: pd.DataFrame,
    hist: dict[str, deque],
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> pd.DataFrame:
    """Score fixtures DataFrame with columns:
    date, p1_uid, p2_uid, ro_1, ro_2, rs_1, rs_2, n_all_1, n_all_2, n_surf_1, n_surf_2,
    p1_elo, surface, level_file, best_of, tour
    """
    onnx_path = model_dir / "dropshot_careernet.onnx"
    lgbm_path = model_dir / "dropshot_lgbm.txt"
    meta_path = model_dir / "dropshot_careernet_meta.json"
    if not onnx_path.exists() or not lgbm_path.exists():
        raise FileNotFoundError(f"Missing Dropshot GPU model artifacts in {model_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    w_onnx = float(meta.get("blend_weights", {}).get("onnx", 0.50))
    w_lgbm = float(meta.get("blend_weights", {}).get("lgbm", 0.50))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    booster = lgb.Booster(model_file=str(lgbm_path))

    f = fixtures.copy().reset_index(drop=True)
    n = len(f)
    dates_ord = (pd.to_datetime(f["date"]).values.astype("datetime64[D]") - np.datetime64("2000-01-01")).astype(np.int32)
    seq_a = np.zeros((n, SEQ_LEN, F_HIST), dtype=np.float32)
    seq_b = np.zeros((n, SEQ_LEN, F_HIST), dtype=np.float32)
    tab_ab = np.zeros((n, 16), dtype=np.float32)
    tab_ba = np.zeros((n, 16), dtype=np.float32)

    for i, row in f.iterrows():
        d_i = int(dates_ord[i])
        s_i = SURF_MAP.get(str(row.get("surface", "Hard")), 0)
        lv_i = LVL_MAP.get(str(row.get("level_file", "tour")), 0.5)
        bo5 = 1.0 if float(row.get("best_of", 3)) == 5 else 0.0
        wta = 1.0 if str(row.get("tour", "atp")).lower() == "wta" else 0.0

        ua, ub = str(row["p1_uid"]), str(row["p2_uid"])
        roa, rob = float(row["ro_1"]), float(row["ro_2"])
        rsa, rsb = float(row["rs_1"]), float(row["rs_2"])
        naa, nab = float(row.get("n_all_1", 20.0)), float(row.get("n_all_2", 20.0))
        nsa, nsb = float(row.get("n_surf_1", 10.0)), float(row.get("n_surf_2", 10.0))
        pa = float(np.clip(row["p1_elo"], 1e-5, 1.0 - 1e-5))
        elo_logit = math.log(pa / (1.0 - pa))

        sa_i, wra, dla, m14a = _pack_hist(hist.get(ua, ()), d_i, s_i)
        sb_i, wrb, dlb, m14b = _pack_hist(hist.get(ub, ()), d_i, s_i)
        seq_a[i] = sa_i
        seq_b[i] = sb_i

        tab_ab[i] = [
            elo_logit, (roa - rob) / 250.0, (rsa - rsb) / 250.0,
            (roa - 1600.0) / 300.0, (rob - 1600.0) / 300.0,
            math.log1p(naa) / 6.0, math.log1p(nab) / 6.0, math.log1p(nsa) / 5.0, math.log1p(nsb) / 5.0,
            wra - wrb, dla - dlb, m14a - m14b, bo5, wta, 1.0 if s_i == 1 else 0.0, lv_i,
        ]
        tab_ba[i] = [
            -elo_logit, (rob - roa) / 250.0, (rsb - rsa) / 250.0,
            (rob - 1600.0) / 300.0, (roa - 1600.0) / 300.0,
            math.log1p(nab) / 6.0, math.log1p(naa) / 6.0, math.log1p(nsb) / 5.0, math.log1p(nsa) / 5.0,
            wrb - wra, dlb - dla, m14b - m14a, bo5, wta, 1.0 if s_i == 1 else 0.0, lv_i,
        ]

    # Symmetric forward + mirrored passes (strict order invariance)
    logits_ab = sess.run(None, {"seq_a": seq_a, "seq_b": seq_b, "tab_x": tab_ab})[0].reshape(-1)
    logits_ba = sess.run(None, {"seq_a": seq_b, "seq_b": seq_a, "tab_x": tab_ba})[0].reshape(-1)
    p_onnx = 0.5 * (_sigmoid(logits_ab) + (1.0 - _sigmoid(logits_ba)))

    p_lgb_ab = booster.predict(tab_ab)
    p_lgb_ba = booster.predict(tab_ba)
    p_lgbm = 0.5 * (p_lgb_ab + (1.0 - p_lgb_ba))

    f["p_careernet_onnx"] = np.clip(p_onnx, 1e-5, 1.0 - 1e-5)
    f["p_careernet_lgbm"] = np.clip(p_lgbm, 1e-5, 1.0 - 1e-5)
    f["p_careernet_blend"] = np.clip(w_onnx * f["p_careernet_onnx"] + w_lgbm * f["p_careernet_lgbm"], 1e-5, 1.0 - 1e-5)
    return f


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score tennis fixtures with DropshotCareerNet ONNX + LightGBM")
    ap.add_argument("--history", required=True, help="Historical matches parquet/csv (for strict prior 16-match sequences)")
    ap.add_argument("--fixtures", required=True, help="Upcoming fixtures parquet/csv to score")
    ap.add_argument("--out", required=True, help="Output scored parquet/csv path")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Directory containing dropshot_careernet.onnx & dropshot_lgbm.txt")
    ap.add_argument("--cutoff-date", default=None, help="Optional YYYY-MM-DD strict prior cutoff for history")
    args = ap.parse_args()

    hist_df = _read_table(Path(args.history))
    fix_df = _read_table(Path(args.fixtures))
    cutoff = pd.Timestamp(args.cutoff_date) if args.cutoff_date else pd.to_datetime(fix_df["date"]).min()
    hist = build_player_histories(hist_df, cutoff_date=cutoff)
    scored = score_fixtures(fix_df, hist, Path(args.model_dir))
    _write_table(scored, Path(args.out))
    print(f"[dropshot-careernet] Scored {len(scored):,} fixtures -> {args.out} (mean p_blend={scored['p_careernet_blend'].mean():.4f})")


if __name__ == "__main__":
    main()
