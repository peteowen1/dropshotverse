"""Export Tennis Dual-Track Serve & Return Skill Parquets (latest + monthly point-in-time).

Produces browser/hyparquet-safe SNAPPY-compressed Parquet tables in `dropshotdata/blog/`:
  1. serve-return-skill.parquet   (latest snapshot across ATP & WTA)
  2. serve-return-weekly.parquet  (strictly causal end-of-month snapshots from 2018-01 onward)

Uses the gauge-anchored opponent-adjusted causal serve/return tracker keyed directly on
canonical `player_id` (`atp:<id>`, `wta:<id>`) matching R2 `tennis/ratings.parquet` and
`tennis/v7_ratings.parquet`.

Runs cleanly from any working directory (repo root or `dropshotdata/scripts/`) on both
Windows and Linux GitHub Actions runners via `_common`.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common
import bridge_tennismylife as br
from point_win_dual_track import _norm_surface, _norm_tour

R2_PUBLIC_BASE = "https://pub-ee4bf5b599a047f9ac2b9facc1587008.r2.dev"
RAW_GH = _common.RAW / "github"

# Empirical tour x surface serve-point win baselines (2014-2026 tour average)
EMPIRICAL_SPW: dict[tuple[str, str], float] = {
    ("atp", "hard"): 0.6420,
    ("atp", "clay"): 0.6194,
    ("atp", "grass"): 0.6604,
    ("atp", "carpet"): 0.6600,
    ("wta", "hard"): 0.5670,
    ("wta", "clay"): 0.5536,
    ("wta", "grass"): 0.5876,
    ("wta", "carpet"): 0.5850,
}

ROUND_ORD: dict[str, int] = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "ER": 5, "RR": 8,
    "R128": 10, "R64": 20, "R32": 30, "R16": 40, "QF": 50, "SF": 60, "BR": 65, "F": 70,
}

# Strict JS/hyparquet-safe Arrow schemas (int32, float64, string, bool — NO int64 BigInts!)
LATEST_SCHEMA = pa.schema([
    ("player_id", pa.string()),
    ("player_name", pa.string()),
    ("tour", pa.string()),
    ("last_match_date", pa.string()),
    ("is_active", pa.bool_()),
    ("serve_pts", pa.int32()),
    ("return_pts", pa.int32()),
    ("serve_skill_100", pa.float64()),
    ("return_skill_100", pa.float64()),
    ("total_skill_100", pa.float64()),
    ("hard_skill_100", pa.float64()),
    ("clay_skill_100", pa.float64()),
    ("grass_skill_100", pa.float64()),
])

WEEKLY_SCHEMA = pa.schema([
    ("player_id", pa.string()),
    ("player_name", pa.string()),
    ("tour", pa.string()),
    ("ym", pa.string()),
    ("match_date", pa.string()),
    ("serve_skill_100", pa.float64()),
    ("return_skill_100", pa.float64()),
    ("total_skill_100", pa.float64()),
    ("cum_pts", pa.int32()),
])


class GaugeAnchoredServeReturnTracker:
    """Strictly causal opponent-adjusted serve/return skill tracker with zero-mean gauge anchoring.

    Eliminates the `(srv + c, ret + c)` nullspace drift of uncentered online updates by
    tracking an exponentially weighted running tour mean of opponent serve/return skill
    and anchoring surface splits as shrunk deltas around overall skill so `total_skill_100`
    is always coherent with `hard/clay/grass_skill_100`.
    """

    def __init__(
        self,
        *,
        hl_days: float = 365.0,
        prior_ov: float = 350.0,
        prior_sf: float = 250.0,
        mu_alpha: float = 0.0025,
    ) -> None:
        self.hl_days = float(hl_days)
        self.prior_ov = float(prior_ov)
        self.prior_sf = float(prior_sf)
        self.mu_alpha = float(mu_alpha)
        # state[(tour, pid)] = [srv_sum, srv_n, ret_sum, ret_n, last_day, sf_srv_dict, sf_ret_dict]
        self._st: dict[tuple[str, str], list] = {}
        self._mu_srv: dict[str, float] = {"atp": 0.0, "wta": 0.0}
        self._mu_ret: dict[str, float] = {"atp": 0.0, "wta": 0.0}

    def _get(self, tour: str, pid: str) -> list:
        k = (tour, pid)
        st = self._st.get(k)
        if st is None:
            st = [0.0, 0.0, 0.0, 0.0, -100000, {}, {}]
            self._st[k] = st
        return st

    def _decay(self, st: list, day: int) -> None:
        if st[4] < -50000 or day <= st[4]:
            return
        g = math.pow(0.5, float(day - st[4]) / self.hl_days)
        st[0] *= g
        st[1] *= g
        st[2] *= g
        st[3] *= g
        for d in (st[5], st[6]):
            for sf in list(d.keys()):
                s_v, n_v = d[sf]
                d[sf] = (s_v * g, n_v * g)

    def get_player_skill(self, tour: str, pid: str, surface: str, day: int) -> dict[str, float]:
        t = _norm_tour(tour)
        sf = _norm_surface(surface)
        st = self._st.get((t, pid))
        if st is None:
            return {
                "srv_ov": 0.0,
                "ret_ov": 0.0,
                "srv_sf": 0.0,
                "ret_sf": 0.0,
                "eff_srv_pts": 0.0,
                "eff_ret_pts": 0.0,
            }
        dt = max(0.0, float(day - st[4])) if st[4] > -50000 else 0.0
        g = math.pow(0.5, dt / self.hl_days) if dt > 0.0 else 1.0
        s_sum, s_n = st[0] * g, st[1] * g
        r_sum, r_n = st[2] * g, st[3] * g
        srv_ov = s_sum / (s_n + self.prior_ov)
        ret_ov = r_sum / (r_n + self.prior_ov)

        sf_s_sum, sf_s_n = st[5].get(sf, (0.0, 0.0))
        sf_r_sum, sf_r_n = st[6].get(sf, (0.0, 0.0))
        sf_s_sum *= g
        sf_s_n *= g
        sf_r_sum *= g
        sf_r_n *= g
        # Surface skill = overall skill + shrunk surface residual relative to overall raw mean
        raw_s_ov = (s_sum / s_n) if s_n > 1.0 else 0.0
        raw_r_ov = (r_sum / r_n) if r_n > 1.0 else 0.0
        srv_sf = srv_ov + (sf_s_sum - sf_s_n * raw_s_ov) / (sf_s_n + self.prior_sf)
        ret_sf = ret_ov + (sf_r_sum - sf_r_n * raw_r_ov) / (sf_r_n + self.prior_sf)
        return {
            "srv_ov": srv_ov,
            "ret_ov": ret_ov,
            "srv_sf": srv_sf,
            "ret_sf": ret_sf,
            "eff_srv_pts": s_n,
            "eff_ret_pts": r_n,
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
        **_unused,
    ) -> None:
        if not p1_key or not p2_key:
            return
        t = _norm_tour(tour)
        sf = _norm_surface(surface)
        p_base = EMPIRICAL_SPW.get((t, sf), 0.642 if t == "atp" else 0.567)

        sk1 = self.get_player_skill(t, p1_key, sf, day)
        sk2 = self.get_player_skill(t, p2_key, sf, day)
        mu_s = self._mu_srv[t]
        mu_r = self._mu_ret[t]

        # Gauge-centered opponent skills prevent (srv + c, ret + c) positive-feedback drift
        opp2_ret = sk2["ret_sf"] - mu_r
        opp1_srv = sk1["srv_sf"] - mu_s
        opp1_ret = sk1["ret_sf"] - mu_r
        opp2_srv = sk2["srv_sf"] - mu_s

        st1 = self._get(t, p1_key)
        st2 = self._get(t, p2_key)
        self._decay(st1, day)
        self._decay(st2, day)

        if np.isfinite(p1_svpt) and p1_svpt >= 10.0 and np.isfinite(p1_svwon):
            obs = float(np.clip(p1_svwon / p1_svpt, 0.0, 1.0))
            srv_res = (obs - (p_base - opp2_ret)) * p1_svpt
            ret_res = ((p_base + opp1_srv) - obs) * p1_svpt
            st1[0] += srv_res
            st1[1] += p1_svpt
            ps, pn = st1[5].get(sf, (0.0, 0.0))
            st1[5][sf] = (ps + srv_res, pn + p1_svpt)
            st2[2] += ret_res
            st2[3] += p1_svpt
            pr, prn = st2[6].get(sf, (0.0, 0.0))
            st2[6][sf] = (pr + ret_res, prn + p1_svpt)

        if np.isfinite(p2_svpt) and p2_svpt >= 10.0 and np.isfinite(p2_svwon):
            obs = float(np.clip(p2_svwon / p2_svpt, 0.0, 1.0))
            srv_res = (obs - (p_base - opp1_ret)) * p2_svpt
            ret_res = ((p_base + opp2_srv) - obs) * p2_svpt
            st2[0] += srv_res
            st2[1] += p2_svpt
            ps, pn = st2[5].get(sf, (0.0, 0.0))
            st2[5][sf] = (ps + srv_res, pn + p2_svpt)
            st1[2] += ret_res
            st1[3] += p2_svpt
            pr, prn = st1[6].get(sf, (0.0, 0.0))
            st1[6][sf] = (pr + ret_res, prn + p2_svpt)

        st1[4] = max(st1[4], day)
        st2[4] = max(st2[4], day)

        # Update running tour mean gauge anchor (strictly post-match)
        a = self.mu_alpha
        self._mu_srv[t] = (1.0 - a) * mu_s + a * 0.5 * (sk1["srv_ov"] + sk2["srv_ov"])
        self._mu_ret[t] = (1.0 - a) * mu_r + a * 0.5 * (sk1["ret_ov"] + sk2["ret_ov"])


def _load_reference_table(filename: str, r2_key: str, *, allow_network: bool = True) -> pd.DataFrame:
    """Load a reference ratings parquet, preferring a fresh local copy (<2h) over R2."""
    local_path = _common.BLOG / filename
    local_is_fresh = False
    if local_path.exists():
        age_sec = time.time() - local_path.stat().st_mtime
        local_is_fresh = age_sec < 7200.0
        if local_is_fresh:
            try:
                return pq.read_table(local_path, columns=["player_id", "player_name"]).to_pandas()
            except Exception as exc:
                _common.log(f"  WARN: local {filename} read failed ({exc}); trying R2 fallback")

    if allow_network:
        url = f"{R2_PUBLIC_BASE}/{r2_key}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dropshotverse-serve-return/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return pq.read_table(io.BytesIO(resp.read()), columns=["player_id", "player_name"]).to_pandas()
        except Exception as exc:
            _common.log(f"  WARN: R2 fetch {r2_key} failed ({exc}); falling back to local copy")

    if local_path.exists():
        try:
            return pq.read_table(local_path, columns=["player_id", "player_name"]).to_pandas()
        except Exception as exc:
            _common.log(f"  WARN: local fallback {filename} failed ({exc})")

    return pd.DataFrame(columns=["player_id", "player_name"])


def load_canonical_names(*, allow_network: bool = True) -> tuple[dict[str, str], pd.DataFrame]:
    """Build canonical `player_id -> player_name` map matching `ratings.parquet` & `v7_ratings.parquet`."""
    r2_v7 = _load_reference_table("v7_ratings.parquet", "tennis/v7_ratings.parquet", allow_network=allow_network)
    r2_rat = _load_reference_table("ratings.parquet", "tennis/ratings.parquet", allow_network=allow_network)

    canon_names: dict[str, str] = {}
    for df_ref in (r2_v7, r2_rat):
        if not df_ref.empty:
            for pid, pname in zip(df_ref["player_id"], df_ref["player_name"]):
                if pd.notna(pid) and pd.notna(pname):
                    canon_names[str(pid)] = str(pname)
    return canon_names, r2_rat


def load_all_matches(include_lower: bool = False) -> pd.DataFrame:
    """Load 2014-2025 frozen Sackmann archive + live 2026+ main-tour TML bridge."""
    usecols = {
        "tourney_id", "tourney_date", "tourney_level", "surface", "round",
        "winner_id", "loser_id", "winner_name", "loser_name",
        "w_svpt", "w_1stWon", "w_2ndWon", "w_bpSaved", "w_bpFaced",
        "l_svpt", "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
    }
    parts: list[pd.DataFrame] = []
    for tour in ("atp", "wta"):
        for yr in range(2014, 2026):
            fp = RAW_GH / tour / f"{tour}_matches_{yr}.csv"
            if fp.exists():
                d = pd.read_csv(fp, usecols=lambda c: c in usecols, low_memory=False)
                d["tour"] = tour
                d["level_file"] = "tour"
                parts.append(d)
            if include_lower:
                lpat = f"{tour}_matches_qual_chall_{yr}.csv" if tour == "atp" else f"{tour}_matches_qual_itf_{yr}.csv"
                lfp = RAW_GH / tour / lpat
                if lfp.exists():
                    dl = pd.read_csv(lfp, usecols=lambda c: c in usecols, low_memory=False)
                    dl["tour"] = tour
                    dl["level_file"] = "lower"
                    parts.append(dl)

        # Live 2026+ via bridge_tennismylife
        b_live = br.build_bridge(tour, include_lower=include_lower)
        if not b_live.empty:
            parts.append(b_live)

    if not parts:
        raise RuntimeError(f"No match archives found under {RAW_GH} and live bridge returned 0 rows")

    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date", "winner_id", "loser_id"]).copy()

    # Reject bogus future dates while allowing current/future seasons automatically
    max_allowed = pd.Timestamp.now("UTC").tz_localize(None).normalize() + pd.Timedelta(days=1)
    df = df[df["date"] <= max_allowed].copy()

    df["winner_id"] = pd.to_numeric(df["winner_id"], errors="coerce")
    df["loser_id"] = pd.to_numeric(df["loser_id"], errors="coerce")
    df = df.dropna(subset=["winner_id", "loser_id"]).copy()
    df["w_pid"] = df["tour"].astype(str).str.lower() + ":" + df["winner_id"].astype(np.int64).astype(str)
    df["l_pid"] = df["tour"].astype(str).str.lower() + ":" + df["loser_id"].astype(np.int64).astype(str)

    df["days"] = (df["date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    df["surface"] = df["surface"].map(_norm_surface)
    df["round_ord"] = df["round"].astype(str).str.strip().map(ROUND_ORD).fillna(99).astype(np.int32)
    df["p1_svpt"] = pd.to_numeric(df["w_svpt"], errors="coerce")
    df["p1_svwon"] = pd.to_numeric(df["w_1stWon"], errors="coerce") + pd.to_numeric(df["w_2ndWon"], errors="coerce")
    df["p2_svpt"] = pd.to_numeric(df["l_svpt"], errors="coerce")
    df["p2_svwon"] = pd.to_numeric(df["l_1stWon"], errors="coerce") + pd.to_numeric(df["l_2ndWon"], errors="coerce")
    df["p1_bp_saved"] = pd.to_numeric(df.get("w_bpSaved", np.nan), errors="coerce")
    df["p1_bp_faced"] = pd.to_numeric(df.get("w_bpFaced", np.nan), errors="coerce")
    df["p2_bp_saved"] = pd.to_numeric(df.get("l_bpSaved", np.nan), errors="coerce")
    df["p2_bp_faced"] = pd.to_numeric(df.get("l_bpFaced", np.nan), errors="coerce")

    has_box = (df["p1_svpt"].fillna(0) >= 10) | (df["p2_svpt"].fillna(0) >= 10)
    df = df[has_box].copy()
    df["tourney_id"] = df.get("tourney_id", pd.Series("", index=df.index)).fillna("").astype(str)
    df = df.sort_values(["days", "tourney_id", "round_ord"], kind="mergesort").reset_index(drop=True)
    return df


def _validate_frames(latest_df: pd.DataFrame, weekly_df: pd.DataFrame) -> None:
    """Hard sanity gates executed BEFORE writing any output parquet."""
    if len(latest_df) < 1500:
        raise RuntimeError(f"Sanity gate FAILED: latest_df has only {len(latest_df)} rows (expected >= 1500)")
    if len(weekly_df) < 40000:
        raise RuntimeError(f"Sanity gate FAILED: weekly_df has only {len(weekly_df)} rows (expected >= 40000)")

    for tour in ("atp", "wta"):
        n_act = int(((latest_df["tour"] == tour) & latest_df["is_active"]).sum())
        n_wk = int((weekly_df["tour"] == tour).sum())
        if n_act < 150:
            raise RuntimeError(f"Sanity gate FAILED: {tour.upper()} has only {n_act} active players (expected >= 150)")
        if n_wk < 10000:
            raise RuntimeError(f"Sanity gate FAILED: {tour.upper()} has only {n_wk} weekly rows (expected >= 10000)")

    for name, df, float_cols, req_cols in (
        (
            "serve-return-skill.parquet",
            latest_df,
            ["serve_skill_100", "return_skill_100", "total_skill_100", "hard_skill_100", "clay_skill_100", "grass_skill_100"],
            ["player_id", "player_name", "tour", "last_match_date", "is_active", "serve_pts", "return_pts"],
        ),
        (
            "serve-return-weekly.parquet",
            weekly_df,
            ["serve_skill_100", "return_skill_100", "total_skill_100"],
            ["player_id", "player_name", "tour", "ym", "match_date", "cum_pts"],
        ),
    ):
        for col in req_cols:
            if df[col].isna().any():
                raise RuntimeError(f"Sanity gate FAILED: {name} has nulls in required column {col}")
        for col in float_cols:
            vals = df[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise RuntimeError(f"Sanity gate FAILED: {name} has NaN/Inf in {col}")


def _write_and_verify_snappy(df: pd.DataFrame, schema: pa.Schema, out_path: Path) -> None:
    """Atomically write SNAPPY Parquet and verify codec + JS-safe schema (zero int64)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, tmp_path, compression="snappy")

    # Binary verification before atomic swap (close handle cleanly for Windows os.replace)
    with open(tmp_path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        num_rows = pf.metadata.num_rows
        codecs = {
            pf.metadata.row_group(r).column(c).compression
            for r in range(pf.num_row_groups)
            for c in range(pf.metadata.num_columns)
        }
        int64_cols = [fld.name for fld in pf.schema_arrow if str(fld.type) == "int64"]
    if num_rows != len(df):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Post-write check FAILED on {out_path.name}: row count mismatch")
    if codecs != {"SNAPPY"}:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Post-write check FAILED on {out_path.name}: expected SNAPPY, got {codecs}")
    if int64_cols:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Post-write check FAILED on {out_path.name}: JS-unsafe int64 columns {int64_cols}")

    os.replace(tmp_path, out_path)


def build_serve_return_parquets(out_dir: Path, *, allow_network: bool = True) -> tuple[Path, Path]:
    canon_names, ref_rat = load_canonical_names(allow_network=allow_network)

    # Main tour matches (ATP + WTA) give clean tour-calibrated Serve/Return ratings
    # without Challenger/ITF opponent-pool inflation.
    df = load_all_matches(include_lower=False)
    _common.log(
        f"Loaded Main Tour boxscore matches (2014+): {len(df):,}, "
        f"min_date={df['date'].min().date()}, max_date={df['date'].max().date()}"
    )
    for t in ("atp", "wta"):
        sub = df[df["tour"] == t]
        _common.log(f"  {t.upper()}: {len(sub):,} matches, max_date={sub['date'].max().date()}")

    tracker = GaugeAnchoredServeReturnTracker(
        hl_days=365.0,
        prior_ov=350.0,
        prior_sf=250.0,
    )

    meta: dict[tuple[str, str], dict] = {}

    def touch_meta(tour: str, pid: str, name: str, day: int, date_str: str, srv_add: float, ret_add: float) -> None:
        k = (tour, pid)
        m = meta.get(k)
        if m is None:
            m = {
                "player_id": pid,
                "player_name": canon_names.get(pid, name),
                "tour": tour,
                "last_day": day,
                "last_match_date": date_str,
                "serve_pts": 0.0,
                "return_pts": 0.0,
            }
            meta[k] = m
        else:
            if day >= m["last_day"]:
                m["last_day"] = day
                m["last_match_date"] = date_str
                if pid not in canon_names and name:
                    m["player_name"] = name
        if np.isfinite(srv_add) and srv_add >= 10.0:
            m["serve_pts"] += srv_add
        if np.isfinite(ret_add) and ret_add >= 10.0:
            m["return_pts"] += ret_add

    max_date = df["date"].max()
    max_month_end = max_date + pd.offsets.MonthEnd(0)
    snap_dates = pd.date_range("2018-01-31", max_month_end, freq="ME")
    snap_days = [int((d - pd.Timestamp("1970-01-01")).days) for d in snap_dates]
    snap_yms = [d.strftime("%Y-%m") for d in snap_dates]
    snap_strs = [d.strftime("%Y-%m-%d") for d in snap_dates]
    snap_idx = 0

    weekly_rows: list[dict] = []

    def take_snapshot(s_day: int, ym: str, mdate: str) -> None:
        # Strictly causal snapshot of all active players (played within 365 days, >= 200 decayed eff pts)
        for (tour, pid), m in meta.items():
            if s_day - m["last_day"] > 365:
                continue
            sk_h = tracker.get_player_skill(tour, pid, "hard", s_day)
            eff_tot = sk_h["eff_srv_pts"] + sk_h["eff_ret_pts"]
            if eff_tot < 200.0:
                continue
            s100 = sk_h["srv_ov"] * 100.0
            r100 = sk_h["ret_ov"] * 100.0
            weekly_rows.append({
                "player_id": pid,
                "player_name": m["player_name"],
                "tour": tour,
                "ym": ym,
                "match_date": mdate,
                "serve_skill_100": round(s100, 3),
                "return_skill_100": round(r100, 3),
                "total_skill_100": round(s100 + r100, 3),
                "cum_pts": int(round(m["serve_pts"] + m["return_pts"])),
            })

    days_arr = df["days"].to_numpy()
    dates_str = df["date"].dt.strftime("%Y-%m-%d").to_numpy()
    tours = df["tour"].to_numpy()
    surfs = df["surface"].to_numpy()
    wpids = df["w_pid"].to_numpy()
    lpids = df["l_pid"].to_numpy()
    wnames = df["winner_name"].astype(str).to_numpy()
    lnames = df["loser_name"].astype(str).to_numpy()
    p1_svpt = df["p1_svpt"].to_numpy(dtype=np.float64)
    p1_svwon = df["p1_svwon"].to_numpy(dtype=np.float64)
    p2_svpt = df["p2_svpt"].to_numpy(dtype=np.float64)
    p2_svwon = df["p2_svwon"].to_numpy(dtype=np.float64)
    p1_bps = df["p1_bp_saved"].to_numpy(dtype=np.float64)
    p1_bpf = df["p1_bp_faced"].to_numpy(dtype=np.float64)
    p2_bps = df["p2_bp_saved"].to_numpy(dtype=np.float64)
    p2_bpf = df["p2_bp_faced"].to_numpy(dtype=np.float64)

    for i in range(len(df)):
        cur_day = int(days_arr[i])
        while snap_idx < len(snap_days) and cur_day > snap_days[snap_idx]:
            take_snapshot(snap_days[snap_idx], snap_yms[snap_idx], snap_strs[snap_idx])
            snap_idx += 1

        tracker.update_from_match_boxscore(
            tour=tours[i],
            surface=surfs[i],
            day=cur_day,
            p1_key=wpids[i],
            p2_key=lpids[i],
            p1_svpt=p1_svpt[i],
            p1_svwon=p1_svwon[i],
            p2_svpt=p2_svpt[i],
            p2_svwon=p2_svwon[i],
            p1_bp_saved=p1_bps[i],
            p1_bp_faced=p1_bpf[i],
            p2_bp_saved=p2_bps[i],
            p2_bp_faced=p2_bpf[i],
        )
        touch_meta(tours[i], wpids[i], wnames[i], cur_day, dates_str[i], p1_svpt[i], p2_svpt[i])
        touch_meta(tours[i], lpids[i], lnames[i], cur_day, dates_str[i], p2_svpt[i], p1_svpt[i])

    # Flush remaining snapshots through max_date
    max_day = int(days_arr.max())
    max_date_str = str(max_date.date())
    while snap_idx < len(snap_days):
        sd = min(snap_days[snap_idx], max_day)
        take_snapshot(sd, snap_yms[snap_idx], max_date_str if snap_days[snap_idx] > max_day else snap_strs[snap_idx])
        snap_idx += 1

    # Latest skill snapshot as of max_day
    latest_rows: list[dict] = []
    for (tour, pid), m in meta.items():
        if m["serve_pts"] < 50 and m["return_pts"] < 50:
            continue
        sk_h = tracker.get_player_skill(tour, pid, "hard", max_day)
        sk_c = tracker.get_player_skill(tour, pid, "clay", max_day)
        sk_g = tracker.get_player_skill(tour, pid, "grass", max_day)
        s100 = sk_h["srv_ov"] * 100.0
        r100 = sk_h["ret_ov"] * 100.0
        is_act = (max_day - m["last_day"]) <= 365
        latest_rows.append({
            "player_id": pid,
            "player_name": m["player_name"],
            "tour": tour,
            "last_match_date": m["last_match_date"],
            "is_active": bool(is_act),
            "serve_pts": int(round(m["serve_pts"])),
            "return_pts": int(round(m["return_pts"])),
            "serve_skill_100": round(s100, 3),
            "return_skill_100": round(r100, 3),
            "total_skill_100": round(s100 + r100, 3),
            "hard_skill_100": round((sk_h["srv_sf"] + sk_h["ret_sf"]) * 100.0, 3),
            "clay_skill_100": round((sk_c["srv_sf"] + sk_c["ret_sf"]) * 100.0, 3),
            "grass_skill_100": round((sk_g["srv_sf"] + sk_g["ret_sf"]) * 100.0, 3),
        })

    latest_df = (
        pd.DataFrame(latest_rows)
        .sort_values(["tour", "total_skill_100"], ascending=[True, False])
        .reset_index(drop=True)
    )
    weekly_df = (
        pd.DataFrame(weekly_rows)
        .sort_values(["ym", "tour", "total_skill_100"], ascending=[True, True, False])
        .reset_index(drop=True)
    )

    _validate_frames(latest_df, weekly_df)

    p_latest = out_dir / "serve-return-skill.parquet"
    p_weekly = out_dir / "serve-return-weekly.parquet"
    _write_and_verify_snappy(latest_df, LATEST_SCHEMA, p_latest)
    _write_and_verify_snappy(weekly_df, WEEKLY_SCHEMA, p_weekly)

    _common.log(
        f"Wrote {p_latest}: {len(latest_df):,} rows ({p_latest.stat().st_size / 1024:.1f} KB, SNAPPY)"
    )
    _common.log(
        f"Wrote {p_weekly}: {len(weekly_df):,} rows across {weekly_df['ym'].nunique()} months "
        f"({p_weekly.stat().st_size / 1024:.1f} KB, SNAPPY)"
    )
    if not ref_rat.empty:
        matched = int(ref_rat["player_id"].isin(set(latest_df["player_id"])).sum())
        _common.log(
            f"Reference ratings.parquet join rate: {matched}/{len(ref_rat)} "
            f"({100.0 * matched / len(ref_rat):.1f}%)"
        )
    for t in ("atp", "wta"):
        top5 = latest_df[(latest_df["tour"] == t) & (latest_df["is_active"])].head(5)
        _common.log(f"\nTop 5 active {t.upper()} (total_skill_100):")
        _common.log(
            top5[["player_id", "player_name", "serve_skill_100", "return_skill_100", "total_skill_100"]].to_string(
                index=False
            )
        )

    return p_latest, p_weekly


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SNAPPY tennis serve/return skill parquets for ITG R2.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_common.BLOG,
        help="Output directory (defaults to dropshotdata/blog)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable network requests (use local cached TML feeds and local ratings parquets only)",
    )
    args = parser.parse_args()

    if args.offline:
        os.environ["DSV_LIVE_FEED_OFFLINE"] = "1"

    allow_net = not args.offline and os.environ.get("DSV_LIVE_FEED_OFFLINE", "0") != "1"
    build_serve_return_parquets(args.out_dir, allow_network=allow_net)


if __name__ == "__main__":
    main()
