"""Fetch and validate TennisMyLife (TML) 2026 Tour Match Feeds for dropshotverse.

Pulls up-to-date 2026 ATP (and optional WTA) match-level CSVs with serve stats
from https://stats.tennismylife.org/data/, validates required Sackmann-compatible
columns and serve-stat completeness, and writes clean local files under
``dropshotdata/raw/tml/`` for full-year 2026 scoring and Betfair benchmarking.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

TML_URLS = {
    "atp": "https://stats.tennismylife.org/data/{year}.csv",
    "wta": "https://stats.tennismylife.org/data/{year}_wta.csv",
}

REQUIRED_COLS = [
    "tourney_date",
    "surface",
    "winner_name",
    "loser_name",
    "w_svpt",
    "w_1stWon",
    "w_2ndWon",
    "l_svpt",
    "l_1stWon",
    "l_2ndWon",
]


def validate_tml_dataframe(df: pd.DataFrame, tour: str = "atp") -> dict:
    """Validate required columns, parse dates, and compute serve-stat coverage."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"TML {tour} CSV missing required columns: {missing}")

    dates = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
    has_serve = (
        pd.to_numeric(df["w_svpt"], errors="coerce").fillna(0) > 0
    ) & (
        pd.to_numeric(df["l_svpt"], errors="coerce").fillna(0) > 0
    )
    return {
        "tour": tour,
        "n_matches": int(len(df)),
        "min_date": str(dates.min().date()) if dates.notna().any() else None,
        "max_date": str(dates.max().date()) if dates.notna().any() else None,
        "serve_coverage": float(has_serve.mean()) if len(df) > 0 else 0.0,
    }


def fetch_tml_year(
    year: int = 2026,
    tour: str = "atp",
    out_dir: str | Path = "dropshotdata/raw/tml",
    timeout: int = 30,
) -> tuple[Path, dict]:
    """Download a single TML year CSV, validate it, and persist CSV + Parquet."""
    tour_l = tour.lower().strip()
    if tour_l not in TML_URLS:
        raise ValueError(f"Unsupported tour '{tour}'; expected one of {list(TML_URLS)}")

    url = TML_URLS[tour_l].format(year=int(year))
    req = Request(url, headers={"User-Agent": "dropshotverse-tml-ingest/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / f"tml_{tour_l}_{int(year)}.csv"
    csv_path.write_bytes(raw)

    df = pd.read_csv(csv_path, low_memory=False)
    stats = validate_tml_dataframe(df, tour=tour_l)
    pq_path = out_path / f"tml_{tour_l}_{int(year)}.parquet"
    df.to_parquet(pq_path, index=False)
    return csv_path, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest TennisMyLife (TML) match CSVs.")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--tours", nargs="+", default=["atp"])
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "raw" / "tml",
    )
    args = ap.parse_args()
    for tour in args.tours:
        try:
            p, st = fetch_tml_year(year=args.year, tour=tour, out_dir=args.out_dir)
            print(
                f"[OK] {st['tour'].upper()} {args.year}: {st['n_matches']} matches "
                f"({st['min_date']} .. {st['max_date']}), serve={100*st['serve_coverage']:.1f}% -> {p}"
            )
        except Exception as exc:
            print(f"[WARN] {tour.upper()} {args.year} failed: {exc}")


if __name__ == "__main__":
    main()
