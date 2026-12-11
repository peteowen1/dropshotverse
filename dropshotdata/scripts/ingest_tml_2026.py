"""Fetch and validate live 2026+ TennisMyLife (TML) & WTA Lower-Tier Match Feeds.

Replaces dead Jeff Sackmann 2026+ CSVs across all active tiers:
  - ATP Main Tour:       stats.tennismylife.org/data/{year}.csv + ongoing_tourneys.csv
  - ATP Challengers:     stats.tennismylife.org/data/{year}_challenger.csv + challenger_ongoing_tourneys.csv
  - ATP Tour Qualifying: stats.tennismylife.org/data/atp_quali/{year}_atp_quali.csv
  - WTA Main Tour:       stats.tennismylife.org/data/{year}_wta.csv + wta_ongoing_tourneys.csv
  - WTA 125K & Quali:    api.wtatennis.com/tennis via fetch_wta_lower_matches.py

Writes validated local CSV + Parquet caches under ``dropshotdata/raw/tml/``
(and ``dropshotdata/raw/wta_api/`` for WTA 125K + Qualifying).
"""
from __future__ import annotations

import argparse
import datetime as dt
import urllib.error
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

UA = "dropshotverse-live-ingest/2.0 (non-commercial research)"

TML_URLS = {
    "atp": "https://stats.tennismylife.org/data/{year}.csv",
    "atp_challenger": "https://stats.tennismylife.org/data/{year}_challenger.csv",
    "atp_quali": "https://stats.tennismylife.org/data/atp_quali/{year}_atp_quali.csv",
    "wta": "https://stats.tennismylife.org/data/{year}_wta.csv",
}

TML_ONGOING_URLS = {
    "atp": "https://stats.tennismylife.org/data/ongoing_tourneys.csv",
    "atp_challenger": "https://stats.tennismylife.org/data/challenger_ongoing_tourneys.csv",
    "wta": "https://stats.tennismylife.org/data/wta_ongoing_tourneys.csv",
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

    dates = pd.to_datetime(df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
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
    """Download a single TML seasonal CSV, validate it, and persist CSV + Parquet."""
    tour_l = tour.lower().strip()
    if tour_l not in TML_URLS:
        raise ValueError(f"Unsupported feed '{tour}'; expected one of {list(TML_URLS)}")

    url = TML_URLS[tour_l].format(year=int(year))
    req = Request(url, headers={"User-Agent": UA})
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


def fetch_tml_ongoing(
    feed: str,
    out_dir: str | Path = "dropshotdata/raw/tml",
    timeout: int = 30,
) -> tuple[Path, dict]:
    """Download an ongoing-tournaments CSV from TennisMyLife (0 rows is valid off-season)."""
    feed_l = feed.lower().strip()
    if feed_l not in TML_ONGOING_URLS:
        raise ValueError(f"Unsupported ongoing feed '{feed}'; expected one of {list(TML_ONGOING_URLS)}")

    url = TML_ONGOING_URLS[feed_l]
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / f"tml_{feed_l}_ongoing.csv"
    csv_path.write_bytes(raw)

    df = pd.read_csv(csv_path, low_memory=False)
    stats = validate_tml_dataframe(df, tour=f"{feed_l}_ongoing")
    pq_path = out_path / f"tml_{feed_l}_ongoing.parquet"
    df.to_parquet(pq_path, index=False)
    return csv_path, stats


def fetch_all_live_feeds(
    years: list[int] | None = None,
    out_dir: str | Path | None = None,
    include_wta_lower: bool = True,
    refresh_wta_calendar: bool = False,
) -> dict[str, dict]:
    """Fetch all active 2026+ TML feeds (main, challenger, quali, ongoing) and WTA 125K/Quali."""
    today = dt.date.today()
    years = years or list(range(2026, max(today.year, 2026) + 1))
    tml_dir = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parents[1] / "raw" / "tml"
    summary: dict[str, dict] = {}

    for yr in years:
        for feed in ("atp", "atp_challenger", "atp_quali", "wta"):
            key = f"{feed}_{yr}"
            try:
                p, st = fetch_tml_year(year=yr, tour=feed, out_dir=tml_dir)
                summary[key] = st
                print(
                    f"[OK] {feed.upper():15s} {yr}: {st['n_matches']:5d} matches "
                    f"({st['min_date']} .. {st['max_date']}), serve={100*st['serve_coverage']:.1f}% -> {p.name}",
                    flush=True,
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 404 and yr == today.year and today.month == 1:
                    print(f"[WARN] {feed.upper()} {yr} not published yet (404 in Jan)", flush=True)
                else:
                    print(f"[WARN] {feed.upper()} {yr} HTTP {exc.code}: {exc.reason}", flush=True)
            except Exception as exc:
                print(f"[WARN] {feed.upper()} {yr} failed: {exc}", flush=True)

    for feed in ("atp", "atp_challenger", "wta"):
        key = f"{feed}_ongoing"
        try:
            p, st = fetch_tml_ongoing(feed=feed, out_dir=tml_dir)
            summary[key] = st
            print(
                f"[OK] {key.upper():20s}: {st['n_matches']:5d} matches "
                f"({st['min_date']} .. {st['max_date']}), serve={100*st['serve_coverage']:.1f}% -> {p.name}",
                flush=True,
            )
        except Exception as exc:
            print(f"[WARN] {key.upper()} failed: {exc}", flush=True)

    if include_wta_lower:
        try:
            import fetch_wta_lower_matches as fwta
            wta_frames = []
            for yr in years:
                df_w = fwta.fetch_wta_lower_year(
                    yr, refresh_calendar=refresh_wta_calendar, today=today
                )
                if not df_w.empty:
                    wta_frames.append(df_w)
            if wta_frames:
                wta_all = pd.concat(wta_frames, ignore_index=True)
                dts = pd.to_datetime(wta_all["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
                summary["wta_lower"] = {
                    "tour": "wta_lower",
                    "n_matches": int(len(wta_all)),
                    "min_date": str(dts.min().date()) if dts.notna().any() else None,
                    "max_date": str(dts.max().date()) if dts.notna().any() else None,
                    "serve_coverage": 0.0,
                }
        except Exception as exc:
            print(f"[WARN] WTA lower (125K/Quali) fetch failed: {exc}", flush=True)

    return summary


def main() -> None:
    today = dt.date.today()
    ap = argparse.ArgumentParser(description="Ingest live 2026+ TennisMyLife (TML) & WTA 125K/Quali feeds.")
    ap.add_argument(
        "--year",
        type=int,
        default=None,
        help="Single season year (default: all live seasons 2026..current year)",
    )
    ap.add_argument(
        "--tours",
        nargs="+",
        default=None,
        help="Optional subset of TML feeds (atp, atp_challenger, atp_quali, wta). Omit to fetch all live feeds.",
    )
    ap.add_argument("--no-wta-lower", action="store_true", help="Skip WTA 125K + Qualifying API refresh")
    ap.add_argument("--refresh-wta-calendar", action="store_true", help="Force WTA API calendar refresh")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "raw" / "tml",
    )
    args = ap.parse_args()

    if args.tours is not None:
        yr = args.year or today.year
        for tour in args.tours:
            try:
                p, st = fetch_tml_year(year=yr, tour=tour, out_dir=args.out_dir)
                print(
                    f"[OK] {st['tour'].upper()} {yr}: {st['n_matches']} matches "
                    f"({st['min_date']} .. {st['max_date']}), serve={100*st['serve_coverage']:.1f}% -> {p}"
                )
            except Exception as exc:
                print(f"[WARN] {tour.upper()} {yr} failed: {exc}")
        return

    years = [args.year] if args.year is not None else list(range(2026, max(today.year, 2026) + 1))
    fetch_all_live_feeds(
        years=years,
        out_dir=args.out_dir,
        include_wta_lower=not args.no_wta_lower,
        refresh_wta_calendar=args.refresh_wta_calendar,
    )


if __name__ == "__main__":
    main()
