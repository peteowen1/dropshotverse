"""Fetch live 2026+ WTA 125K (Main + Qualifying) and WTA Tour Qualifying matches.

Uses the public WTA REST API (`api.wtatennis.com/tennis`, the same endpoint
already used by `fetch_wta_upcoming.py`) to replace the dead Sackmann
`wta_matches_qual_itf_2026.csv` feed for WTA 125K and WTA Tour/Slam Qualifying.

Design rules:
  - Polite spacing between live HTTP requests and immutable local disk caching
    of finished past tournaments (`dropshotdata/raw/wta_api/matches/`), so
    repeated runs only query active or recently finished events (typically 0-3
    HTTP requests per daily run).
  - Writes a flat Sackmann-compatible CSV (`dropshotdata/raw/wta_api/wta_lower_{year}.csv`)
    that `bridge_tennismylife.py` merges cleanly for `year >= 2026`.
  - Gracefully returns the cached CSV if offline or if the upstream API is
    temporarily unreachable.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import _common

DD = _common.DD
BASE = "https://api.wtatennis.com/tennis"
UA = (
    "dropshotverse/0.2 (non-commercial research; "
    "github.com/peteowen1/dropshotverse)"
)
WTA_API_DIR = DD / "raw" / "wta_api"
MATCH_CACHE_DIR = WTA_API_DIR / "matches"

PAGE_SIZE = 100
MAX_PAGES = 20
PAUSE_SECONDS = 0.25
FIRST_LIVE_SEASON = 2026

# Verified against TML 2026_wta.csv and WTA API match set scores:
#   2 = Player A won (normal), 4 = Player A won (opponent RET), 6 = Player A won (W/O)
#   3 = Player B won (normal), 5 = Player B won (opponent RET), 7 = Player B won (W/O)
A_WIN_CODES = frozenset({"2", "4", "6", "8"})
B_WIN_CODES = frozenset({"3", "5", "7", "9"})
RET_WIN_CODES = frozenset({"4", "5"})
WO_WIN_CODES = frozenset({"6", "7"})

LEVEL_TO_SACKMANN = {
    "WTA 125": "C",
    "WTA 250": "I",
    "WTA 500": "P",
    "WTA 1000": "PM",
    "Grand Slam": "G",
}

OUT_COLS = [
    "tourney_id",
    "tourney_name",
    "surface",
    "draw_size",
    "tourney_level",
    "tourney_date",
    "match_num",
    "winner_id",
    "winner_name",
    "winner_ioc",
    "loser_id",
    "loser_name",
    "loser_ioc",
    "score",
    "best_of",
    "round",
    "w_svpt",
    "w_1stWon",
    "w_2ndWon",
    "l_svpt",
    "l_1stWon",
    "l_2ndWon",
]


def _log(msg: str) -> None:
    print(msg, flush=True)


def _get_json(path: str, timeout: int = 25) -> dict[str, Any]:
    req = urllib.request.Request(
        BASE + path,
        headers={"User-Agent": UA, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_surface(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if "clay" in s:
        return "Clay"
    if "grass" in s:
        return "Grass"
    if "carpet" in s:
        return "Carpet"
    if "hard" in s:
        return "Hard"
    return "Hard"


def _normalize_score(raw_score: Any, winner_code: str) -> str:
    s = str(raw_score or "").strip()
    s = s.replace(",", " ")
    s = re.sub(r"Ret['’]?d\.?", "RET", s, flags=re.IGNORECASE)
    s = re.sub(r"\bDef\.?\b", "DEF", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    if winner_code in WO_WIN_CODES:
        if "W/O" not in s.upper():
            return "W/O"
        return s
    if winner_code in RET_WIN_CODES:
        if "RET" not in s.upper():
            return f"{s} RET".strip()
    return s


def _map_round(draw_level: str, round_id: Any, draw_size: int | None) -> str:
    dl = str(draw_level or "").strip().upper()
    rid = str(round_id or "").strip().upper()
    if dl == "Q":
        if rid in {"1", "Q1"}:
            return "Q1"
        if rid in {"2", "Q2"}:
            return "Q2"
        if rid in {"3", "Q3"}:
            return "Q3"
        if rid in {"4", "Q4"}:
            return "Q4"
        return "Q1"

    if rid in {"F", "FINAL"}:
        return "F"
    if rid in {"S", "SF"}:
        return "SF"
    if rid in {"Q", "QF"}:
        return "QF"
    if rid in {"RR", "0"}:
        return "RR"

    ds = int(draw_size or 32)
    if ds >= 96:
        round_map = {"1": "R128", "2": "R64", "3": "R32", "4": "R16"}
    elif ds >= 48:
        round_map = {"1": "R64", "2": "R32", "3": "R16"}
    elif ds >= 24:
        round_map = {"1": "R32", "2": "R16"}
    else:
        round_map = {"1": "R16", "2": "QF"}
    return round_map.get(rid, "R32")


def _parse_match_date(match: dict[str, Any], fallback_date: str) -> int | None:
    ts = str(match.get("MatchTimeStamp") or "").strip()
    if len(ts) >= 10 and ts[4] == "-" and ts[7] == "-":
        cand = ts[:10].replace("-", "")
        if cand.isdigit() and len(cand) == 8:
            return int(cand)
    fb = str(fallback_date or "").strip()[:10].replace("-", "")
    if fb.isdigit() and len(fb) == 8:
        return int(fb)
    return None


def _full_name(first: Any, last: Any) -> str:
    f = str(first or "").strip()
    l = str(last or "").strip()
    return " ".join(part for part in (f, l) if part)


def parse_tournament_matches(
    tourney: dict[str, Any],
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Convert a single WTA API `/matches` payload into Sackmann-schema rows.

    Keeps:
      - All completed singles matches (Main + Qualifying) for `WTA 125` events.
      - Completed singles Qualifying matches (`DrawLevelType == 'Q'`) for
        WTA 250 / 500 / 1000 / Grand Slam events (Main Draw is covered by TML).
    """
    level = str(tourney.get("level") or "").strip()
    if level not in LEVEL_TO_SACKMANN:
        return []
    keep_draw_levels = {"M", "Q"} if level == "WTA 125" else {"Q"}

    gid = (tourney.get("tournamentGroup") or {}).get("id")
    year = tourney.get("year")
    title = str(tourney.get("title") or "").strip()
    start_date = str(tourney.get("startDate") or "").strip()
    surface = _normalize_surface(tourney.get("surface"))
    draw_size = tourney.get("singlesDrawSize")
    t_level = LEVEL_TO_SACKMANN[level]
    tourney_id = f"{year}-WTA-{gid}"

    rows: list[dict[str, Any]] = []
    for idx, m in enumerate(payload.get("matches") or [], start=1):
        if str(m.get("DrawMatchType") or "").strip().upper() != "S":
            continue
        if str(m.get("MatchState") or "").strip().upper() != "F":
            continue
        dl = str(m.get("DrawLevelType") or "").strip().upper()
        if dl not in keep_draw_levels:
            continue

        w_code = str(m.get("Winner") or "").strip()
        if w_code in A_WIN_CODES:
            w_side, l_side = "A", "B"
        elif w_code in B_WIN_CODES:
            w_side, l_side = "B", "A"
        else:
            continue

        w_name = _full_name(m.get(f"PlayerNameFirst{w_side}"), m.get(f"PlayerNameLast{w_side}"))
        l_name = _full_name(m.get(f"PlayerNameFirst{l_side}"), m.get(f"PlayerNameLast{l_side}"))
        if not w_name or not l_name or w_name.lower() == "bye" or l_name.lower() == "bye":
            continue

        t_date = _parse_match_date(m, start_date)
        if t_date is None:
            continue

        score = _normalize_score(m.get("ScoreString"), w_code)
        if not score:
            continue

        rows.append(
            {
                "tourney_id": tourney_id,
                "tourney_name": title,
                "surface": surface,
                "draw_size": draw_size,
                "tourney_level": t_level,
                "tourney_date": t_date,
                "match_num": idx,
                "winner_id": m.get(f"PlayerID{w_side}"),
                "winner_name": w_name,
                "winner_ioc": m.get(f"PlayerCountry{w_side}") or "",
                "loser_id": m.get(f"PlayerID{l_side}"),
                "loser_name": l_name,
                "loser_ioc": m.get(f"PlayerCountry{l_side}") or "",
                "score": score,
                "best_of": 3,
                "round": _map_round(dl, m.get("RoundID"), draw_size),
                "w_svpt": np.nan,
                "w_1stWon": np.nan,
                "w_2ndWon": np.nan,
                "l_svpt": np.nan,
                "l_1stWon": np.nan,
                "l_2ndWon": np.nan,
            }
        )
    return rows


def fetch_season_calendar(
    year: int,
    cache_dir: Path = WTA_API_DIR,
    refresh: bool = False,
    today: dt.date | None = None,
) -> list[dict[str, Any]]:
    """Fetch full-year WTA tournament calendar with polite caching."""
    today = today or dt.date.today()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cal_cache = cache_dir / f"calendar_live_{year}.json"

    if cal_cache.exists() and not refresh:
        age_hours = (time.time() - cal_cache.stat().st_mtime) / 3600.0
        if year < today.year or age_hours < 12.0:
            return json.loads(cal_cache.read_text(encoding="utf-8"))

    d_from = f"{year}-01-01"
    d_to = f"{year}-12-31"
    events: list[dict[str, Any]] = []
    for page in range(MAX_PAGES):
        data = _get_json(
            f"/tournaments/?from={d_from}&to={d_to}&page={page}&pageSize={PAGE_SIZE}"
        )
        content = data.get("content") or []
        events.extend(content)
        if len(content) < PAGE_SIZE:
            break
        time.sleep(PAUSE_SECONDS)

    cal_cache.write_text(json.dumps(events), encoding="utf-8")
    return events


def fetch_wta_lower_year(
    year: int,
    cache_dir: Path = WTA_API_DIR,
    refresh_calendar: bool = False,
    today: dt.date | None = None,
    allow_network: bool = True,
) -> pd.DataFrame:
    """Fetch (or load cached) WTA 125K + WTA Tour Qualifying matches for `year`."""
    today = today or dt.date.today()
    out_csv = cache_dir / f"wta_lower_{year}.csv"
    match_dir = cache_dir / "matches"
    match_dir.mkdir(parents=True, exist_ok=True)

    if not allow_network:
        if out_csv.exists():
            return pd.read_csv(out_csv, low_memory=False)
        return pd.DataFrame(columns=OUT_COLS)

    try:
        events = fetch_season_calendar(
            year, cache_dir=cache_dir, refresh=refresh_calendar, today=today
        )
    except Exception as exc:
        _log(f"  [wta_lower] WARN: calendar fetch failed for {year} ({exc}); falling back to cached CSV")
        if out_csv.exists():
            return pd.read_csv(out_csv, low_memory=False)
        return pd.DataFrame(columns=OUT_COLS)

    today_str = today.isoformat()
    settled_cutoff = (today - dt.timedelta(days=5)).isoformat()
    relevant = [
        t
        for t in events
        if str(t.get("level") or "").strip() in LEVEL_TO_SACKMANN
        and str(t.get("startDate") or "9999-99-99") <= today_str
    ]
    # Deduplicate by tournament group id (calendar can occasionally list duplicates)
    by_gid: dict[int, dict[str, Any]] = {}
    for t in relevant:
        gid = (t.get("tournamentGroup") or {}).get("id")
        if gid is not None:
            by_gid[int(gid)] = t

    all_rows: list[dict[str, Any]] = []
    n_fetched = 0
    n_cached = 0
    n_failed = 0

    for gid, t in sorted(by_gid.items(), key=lambda kv: str(kv[1].get("startDate") or "")):
        ev_cache = match_dir / f"{year}_{gid}.json"
        end_date = str(t.get("endDate") or t.get("startDate") or "")
        is_settled = (str(t.get("status") or "").lower() == "past") and (end_date < settled_cutoff)

        payload: dict[str, Any] | None = None
        if ev_cache.exists() and is_settled:
            try:
                payload = json.loads(ev_cache.read_text(encoding="utf-8"))
                n_cached += 1
            except Exception:
                payload = None

        if payload is None:
            # Also reuse recent cache if < 6h old unless refresh_calendar is forced
            if ev_cache.exists() and not refresh_calendar:
                age_hours = (time.time() - ev_cache.stat().st_mtime) / 3600.0
                if age_hours < 6.0:
                    try:
                        payload = json.loads(ev_cache.read_text(encoding="utf-8"))
                        n_cached += 1
                    except Exception:
                        payload = None

        if payload is None:
            try:
                payload = _get_json(f"/tournaments/{gid}/{year}/matches")
                ev_cache.write_text(json.dumps(payload), encoding="utf-8")
                n_fetched += 1
                time.sleep(PAUSE_SECONDS)
            except Exception:
                n_failed += 1
                if ev_cache.exists():
                    try:
                        payload = json.loads(ev_cache.read_text(encoding="utf-8"))
                    except Exception:
                        payload = None

        if payload is not None:
            all_rows.extend(parse_tournament_matches(t, payload))

    if not all_rows:
        if out_csv.exists():
            return pd.read_csv(out_csv, low_memory=False)
        return pd.DataFrame(columns=OUT_COLS)

    df = pd.DataFrame(all_rows, columns=OUT_COLS)
    df = df.drop_duplicates(
        subset=["tourney_id", "round", "winner_name", "loser_name", "score"],
        keep="last",
    ).reset_index(drop=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    dt_s = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
    _log(
        f"  [wta_lower] {year}: {len(df):,} matches "
        f"({dt_s.min().date()} .. {dt_s.max().date()}), "
        f"events={len(by_gid)} (fetched={n_fetched}, cached={n_cached}, failed={n_failed}) -> {out_csv.name}"
    )
    return df


def fetch_wta_lower_seasons(
    first_year: int = FIRST_LIVE_SEASON,
    today: dt.date | None = None,
    cache_dir: Path = WTA_API_DIR,
    refresh_calendar: bool = False,
    allow_network: bool = True,
) -> pd.DataFrame:
    """Fetch and stack all live WTA 125K + Tour Qualifying seasons (`first_year..today.year`)."""
    today = today or dt.date.today()
    frames = []
    for yr in range(first_year, max(today.year, first_year) + 1):
        df = fetch_wta_lower_year(
            yr,
            cache_dir=cache_dir,
            refresh_calendar=refresh_calendar,
            today=today,
            allow_network=allow_network,
        )
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=OUT_COLS)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fetch live 2026+ WTA 125K and WTA Tour Qualifying matches from api.wtatennis.com."
    )
    ap.add_argument("--year", type=int, default=None, help="Single season year (default: 2026..current year)")
    ap.add_argument("--refresh", action="store_true", help="Force calendar and recent-event refresh")
    ap.add_argument("--out-dir", type=Path, default=WTA_API_DIR)
    args = ap.parse_args()

    if args.year is not None:
        fetch_wta_lower_year(args.year, cache_dir=args.out_dir, refresh_calendar=args.refresh)
    else:
        fetch_wta_lower_seasons(cache_dir=args.out_dir, refresh_calendar=args.refresh)


if __name__ == "__main__":
    main()
