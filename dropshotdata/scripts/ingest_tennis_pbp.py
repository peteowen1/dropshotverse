"""Resilient Multi-Source Tennis Point-by-Point & Shot-by-Shot Ingester.

Addresses the Aug 2026 removal of JeffSackmann/tennis_atp & tennis_slam_pointbypoint
by combining three independent, verified-live sources into gitignored
``dropshotdata/raw/`` Parquet archives:

1. **Match Charting Project (LIVE & UPDATED):**
   ``JeffSackmann/tennis_MatchChartingProject`` (still active as of late 2026) —
   shot-by-shot rally, serve-direction, return-depth, and point-by-point CSVs
   for ATP & WTA.
2. **Historical 4-Slam Point-by-Point Archive (2011–2024):**
   ``Aneeshers/tennis-sackmann-archive/slam_pointbypoint`` — community mirror of
   Australian Open, Roland Garros, Wimbledon, and US Open point tapes.
3. **Ongoing Live Grand Slam Point Tapes (2025+):**
   Handled directly by ``capture_usopen.py --slam usopen|wimbledon`` against
   official IBM SlamTracker JSON feeds, plus ``ingest_tml_2026.py`` for daily
   ATP & WTA match/serve stats from ``stats.tennismylife.org``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

UA = {"User-Agent": "dropshotverse-pbp-ingest/1.0 (non-commercial research)"}

MCP_BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master"
MCP_CORE_FILES = [
    "charting-m-matches.csv",
    "charting-w-matches.csv",
    "charting-m-points-2020s.csv",
    "charting-w-points-2020s.csv",
    "charting-m-points-2010s.csv",
    "charting-w-points-2010s.csv",
]

ANEESHERS_API = "https://api.github.com/repos/Aneeshers/tennis-sackmann-archive/contents/slam_pointbypoint"
ANEESHERS_RAW = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/slam_pointbypoint"


def _download(url: str, dest: Path, force: bool = False, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000 and not force:
        return dest
    req = Request(url, headers=UA)
    with urlopen(req, timeout=timeout) as r:
        data = r.read()
    dest.write_bytes(data)
    return dest


def ingest_mcp(
    out_dir: Path,
    files: list[str] | None = None,
    force: bool = False,
) -> dict[str, int]:
    """Download Match Charting Project CSVs and persist Parquet mirrors."""
    target_files = files or MCP_CORE_FILES
    counts: dict[str, int] = {}
    for fname in target_files:
        csv_p = _download(f"{MCP_BASE}/{fname}", out_dir / fname, force=force)
        df = pd.read_csv(csv_p, low_memory=False)
        pq_p = out_dir / fname.replace(".csv", ".parquet")
        df.to_parquet(pq_p, index=False)
        counts[fname] = int(len(df))
        print(f"  [MCP] {fname:32s} -> {len(df):9d} rows ({pq_p.stat().st_size/1e6:.1f} MB)", flush=True)
    return counts


def ingest_slam_pbp_archive(
    out_dir: Path,
    min_year: int = 2011,
    max_year: int = 2024,
    force: bool = False,
) -> dict[str, int]:
    """Mirror historical 4-Slam point-by-point CSVs from Aneeshers/tennis-sackmann-archive."""
    with urlopen(Request(ANEESHERS_API, headers=UA), timeout=30) as r:
        entries = json.loads(r.read().decode("utf-8"))

    counts: dict[str, int] = {}
    for item in entries:
        name = item.get("name", "")
        if not name.endswith(".csv"):
            continue
        # Filenames look like '2024-ausopen-points.csv' or '2024-ausopen-matches.csv'
        parts = name.split("-")
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        yr = int(parts[0])
        if yr < min_year or yr > max_year:
            continue
        url = item.get("download_url") or f"{ANEESHERS_RAW}/{name}"
        csv_p = _download(url, out_dir / name, force=force)
        counts[name] = int(csv_p.stat().st_size)
    print(
        f"  [SLAM_PBP] Cached {len(counts)} files ({min_year}..{max_year}, "
        f"{sum(counts.values())/1e6:.1f} MB) -> {out_dir}",
        flush=True,
    )
    return counts


def main() -> None:
    root_raw = Path(__file__).resolve().parents[1] / "raw"
    ap = argparse.ArgumentParser(description="Ingest Tennis point-by-point & shot-by-shot archives.")
    ap.add_argument("--mcp", action="store_true", help="Pull Match Charting Project CSVs -> Parquet")
    ap.add_argument("--slam-pbp", action="store_true", help="Pull 4-Slam PBP archive (2011..2024)")
    ap.add_argument("--min-year", type=int, default=2011)
    ap.add_argument("--max-year", type=int, default=2024)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    run_mcp = args.mcp or (not args.mcp and not args.slam_pbp)
    run_slam = args.slam_pbp or (not args.mcp and not args.slam_pbp)

    if run_mcp:
        print("=== Pulling JeffSackmann/tennis_MatchChartingProject ===", flush=True)
        ingest_mcp(root_raw / "mcp", force=args.force)
    if run_slam:
        print(f"=== Pulling 4-Slam PBP Archive ({args.min_year}..{args.max_year}) ===", flush=True)
        ingest_slam_pbp_archive(root_raw / "slam_pbp", min_year=args.min_year, max_year=args.max_year, force=args.force)


if __name__ == "__main__":
    main()
