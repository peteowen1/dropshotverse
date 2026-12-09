"""Plug-and-play client for LiveTennisAPI (livetennisapi.com) + Zenodo PBP archive.

Provides reliable, automated tour-wide Tennis point-by-point (ATP, WTA,
Challenger, ITF, Qualifying) with sub-second UTC timestamps, match statistics,
and structured player injury/stoppage/withdrawal feeds.

Environment variable:
    LIVETENNISAPI_KEY  API key from https://livetennisapi.com
                       (Free tier: live scores/fixtures, 100 req/day;
                        Basic $9.99/mo: completed matches + PBP history;
                        Pro $29.99/mo: live events, injuries, stoppages).

Usage:
    python ingest_livetennisapi.py --zenodo-sample
    python ingest_livetennisapi.py --live
    python ingest_livetennisapi.py --history --date-from 2026-11-01 --date-to 2026-11-30
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

API_BASE = "https://api.livetennisapi.com/v1"
ZENODO_RECORD_API = "https://zenodo.org/api/records/22048731"
UA = "dropshotverse-livetennisapi/1.0 (non-commercial research)"

REQUIRED_POINT_COLS = (
    "match_id",
    "sets_p1",
    "sets_p2",
    "games_p1",
    "games_p2",
    "points_p1",
    "points_p2",
    "server",
    "is_tiebreak",
    "timestamp_utc",
)


def _get_api_key(explicit_key: str | None = None) -> str:
    key = explicit_key or os.environ.get("LIVETENNISAPI_KEY", "").strip()
    if not key:
        renv = Path.home() / ".Renviron"
        if renv.exists():
            for line in renv.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("LIVETENNISAPI_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key:
        raise RuntimeError(
            "LIVETENNISAPI_KEY not found in environment or ~/.Renviron. "
            "Get a free or Basic ($9.99/mo) key at https://livetennisapi.com"
        )
    return key


class LiveTennisClient:
    """Thin zero-dependency HTTP client for LiveTennisAPI v1."""

    def __init__(self, api_key: str | None = None, base_url: str = API_BASE, timeout: int = 25):
        self.api_key = _get_api_key(api_key)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get(self, path: str, params: dict | None = None) -> dict | list:
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            clean = {k: v for k, v in params.items() if v is not None}
            if clean:
                url = f"{url}?{urlencode(clean)}"
        req = Request(
            url,
            headers={
                "User-Agent": UA,
                "Accept": "application/json",
                "X-API-Key": self.api_key,
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def live_matches(self) -> dict | list:
        return self.get("/matches", {"status": "live"})

    def match_points(self, match_id: str | int) -> dict | list:
        return self.get(f"/matches/{match_id}/points")

    def match_statistics(self, match_id: str | int) -> dict | list:
        return self.get(f"/matches/{match_id}/statistics")

    def match_withdrawals(self, match_id: str | int) -> dict | list:
        return self.get(f"/matches/{match_id}/withdrawals")

    def player_injuries(self, player_id: str | int) -> dict | list:
        return self.get(f"/players/{player_id}/injuries")

    def history_matches(self, date_from: str, date_to: str, limit: int = 200) -> dict | list:
        return self.get("/history/matches", {"from": date_from, "to": date_to, "limit": limit})


def normalise_points_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and type-normalise LiveTennisAPI point-by-point rows."""
    missing = [c for c in REQUIRED_POINT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Point table missing required columns: {missing}")
    out = df.copy()
    out["match_id"] = out["match_id"].astype(str)
    for c in ("sets_p1", "sets_p2"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    out["server"] = pd.to_numeric(out["server"], errors="coerce")
    out["is_tiebreak"] = out["is_tiebreak"].astype(bool)
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], errors="coerce", utc=True)
    return out


def fetch_zenodo_public_sample(out_dir: Path, force: bool = False) -> dict[str, int]:
    """Download & Parquet-cache the free Zenodo LiveTennisAPI public sample (DOI 10.5281/zenodo.22048731)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(ZENODO_RECORD_API, headers={"User-Agent": UA}), timeout=25) as r:
        meta = json.loads(r.read().decode("utf-8"))

    counts: dict[str, int] = {}
    for f in meta.get("files", []):
        key = f.get("key", "")
        if not key.endswith(".csv.gz"):
            continue
        gz_path = out_dir / key
        if not gz_path.exists() or gz_path.stat().st_size < 100 or force:
            with urlopen(Request(f["links"]["self"], headers={"User-Agent": UA}), timeout=60) as resp:
                gz_path.write_bytes(resp.read())
        df = pd.read_csv(gz_path, compression="gzip", low_memory=False)
        if "points" in key:
            df = normalise_points_df(df)
        pq_path = out_dir / key.replace(".csv.gz", ".parquet")
        df.to_parquet(pq_path, index=False)
        counts[key] = int(len(df))
        print(f"  [ZENODO] {key:32s} -> {len(df):8d} rows ({pq_path.stat().st_size/1e6:.2f} MB)", flush=True)
    return counts


def main() -> None:
    root_raw = Path(__file__).resolve().parents[1] / "raw" / "livetennisapi"
    ap = argparse.ArgumentParser(description="Ingest LiveTennisAPI live/historical PBP & injuries.")
    ap.add_argument("--zenodo-sample", action="store_true", help="Pull & verify free Zenodo PBP sample")
    ap.add_argument("--live", action="store_true", help="Fetch current live matches (requires LIVETENNISAPI_KEY)")
    ap.add_argument("--history", action="store_true", help="Fetch historical matches (requires Basic+ key)")
    ap.add_argument("--date-from", default="2026-11-01")
    ap.add_argument("--date-to", default="2026-11-30")
    ap.add_argument("--out-dir", type=Path, default=root_raw)
    args = ap.parse_args()

    if args.zenodo_sample:
        fetch_zenodo_public_sample(args.out_dir / "zenodo_sample")
        return

    client = LiveTennisClient()
    if args.live:
        data = client.live_matches()
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_p = args.out_dir / "live_matches_latest.json"
        out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[OK] Saved live matches -> {out_p}")
    if args.history:
        data = client.history_matches(args.date_from, args.date_to)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_p = args.out_dir / f"history_{args.date_from}_{args.date_to}.json"
        out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[OK] Saved history -> {out_p}")


if __name__ == "__main__":
    main()
