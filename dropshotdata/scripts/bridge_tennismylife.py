"""Live 2026+ match feed bridge replacing dead Jeff Sackmann CSVs across all tiers.

Sackmann's GitHub repos (`tennis_atp`, `tennis_wta`) went 404 on 2026-08-27,
leaving local 2026 snapshots frozen at late May / early June 2026. This bridge
treats Sackmann strictly as a frozen historical archive (`<= 2025-12-31`) and
supplies ALL 2026+ matches from active, open public feeds:

  - ATP Main Tour (`level_file='tour'`):
      stats.tennismylife.org/data/{year}.csv + ongoing_tourneys.csv
  - ATP Challengers & Tour Qualifying (`level_file='lower'`):
      stats.tennismylife.org/data/{year}_challenger.csv
      + challenger_ongoing_tourneys.csv
      + atp_quali/{year}_atp_quali.csv
  - WTA Main Tour (`level_file='tour'`):
      stats.tennismylife.org/data/{year}_wta.csv + wta_ongoing_tourneys.csv
  - WTA 125K (Main + Qualifying) & WTA Tour Qualifying (`level_file='lower'`):
      api.wtatennis.com/tennis via `fetch_wta_lower_matches.py`

Read-only with respect to `elo_baseline.py` / `hierarchical_model.py`: builds a
bridge DataFrame with their exact expected schema and feeds it in via
`load_matches_with_bridge()` after filtering the Sackmann archive to `<= 2025`.

Player ID crosswalk:
  - Maps live player names back to frozen `<= 2025` Sackmann IDs across main,
    qual_chall, qual_itf, and futures archives (`_archive_names`), so graduating
    ITF/Challenger players connect to their full historical record.
  - Collision-safe `loose_keys` fallback handles punctuation, surname-first order,
    middle names, and Hispanic double surnames (e.g. "Luis Carlos Alvarez Valdes"
    <-> "Luis Carlos Alvarez"), dropping any ambiguous key automatically.
  - Genuinely new players get a stable synthetic numeric ID (`900_000_000 + hash`)
    that never collides with 5-6 digit Sackmann IDs.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import _common

DD = _common.DD
TML_CACHE_DIR = DD / "raw" / "tml"
CACHE_TTL_HOURS = float(os.environ.get("DSV_LIVE_FEED_CACHE_HOURS", "3.0"))
UA = "dropshotverse/0.2 (non-commercial research)"

# Live feeds replace Sackmann for ALL seasons >= 2026; Sackmann is strictly
# a frozen historical archive <= 2025-12-31.
FIRST_TML_SEASON = 2026
ARCHIVE_MAX_DATE = pd.Timestamp("2025-12-31")
ARCHIVE_MAX_INT = 20251231
BRIDGE_CUTOFF = ARCHIVE_MAX_DATE  # backwards-compatible alias

TML_URL_PATTERNS = {
    "atp": "https://stats.tennismylife.org/data/{year}.csv",
    "wta": "https://stats.tennismylife.org/data/{year}_wta.csv",
    "atp_challenger": "https://stats.tennismylife.org/data/{year}_challenger.csv",
    "atp_quali": "https://stats.tennismylife.org/data/atp_quali/{year}_atp_quali.csv",
}

TML_ONGOING_URLS = {
    "atp": "https://stats.tennismylife.org/data/ongoing_tourneys.csv",
    "atp_challenger": "https://stats.tennismylife.org/data/challenger_ongoing_tourneys.csv",
    "wta": "https://stats.tennismylife.org/data/wta_ongoing_tourneys.csv",
}

BRIDGE_COLS = [
    "tourney_date",
    "tourney_level",
    "surface",
    "score",
    "best_of",
    "round",
    "winner_id",
    "loser_id",
    "winner_name",
    "loser_name",
    "w_svpt",
    "w_1stWon",
    "w_2ndWon",
    "l_svpt",
    "l_1stWon",
    "l_2ndWon",
]

STAT_COLS = ["w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon"]

# Hand-verified overrides for real name-order/hyphenation/transliteration mismatches
# between live feeds (TML / WTA API / Slam draws) and the frozen Sackmann archive.
# Keys and values are live/archive spellings (post accent-strip/lower).
MANUAL_NAME_OVERRIDES = {
    "felix auger-aliassime": "felix auger aliassime",
    "jan-lennard struff": "jan lennard struff",
    "j j wolf": "j j wolf",
    "aleksandr shevchenko": "alexander shevchenko",
    "abdullah shelbayh": "abedallah shelbayh",
    "andy andrade": "andres andrade",
    "khumoyun sultanov": "khumoun sultanov",
    "guto miguel": "luis guto miguel",
    "m rifki fitriadi": "fitriadi m rifqi",
    "anastasiia sobolieva": "anastasiya soboleva",
    "mayar sherif ahmed abdelaziz": "mayar sherif",
    "nadiia kichenok": "nadiya kichenok",
    "tara wuerth": "tara wurth",
    "mariia kozyreva": "maria kozyreva",
    "giorgia pedone": "georgia pedone",
    "yara bartashevich": "yaroslava bartashevich",
    "aran teixido garcia": "maria aran teixido garcia",
    "maria herazo": "maria fernanda herazo gonzalez",
}

SYNTHETIC_ID_FLOOR = 900_000_000

# A looser match is only trusted for an archive id that has played this recently.
LOOSE_MIN_YEAR = 2022


def log(m: str) -> None:
    print(m, flush=True)


def tml_seasons(today: dt.date | None = None) -> list[int]:
    """Every live season the bridge reads: FIRST_TML_SEASON up to today's year."""
    today = today or dt.date.today()
    return list(range(FIRST_TML_SEASON, max(today.year, FIRST_TML_SEASON) + 1))


def tml_url(feed: str, year: int) -> str:
    return TML_URL_PATTERNS[feed].format(year=year)


def _fetch_csv_cached(
    url: str,
    cache_path: Path,
    reader=None,
    allow_404: bool = False,
) -> pd.DataFrame | None:
    """Fetch a CSV URL with local disk caching and graceful offline fallback."""
    if reader is not None:
        try:
            return reader(url, low_memory=False)
        except urllib.error.HTTPError as e:
            if allow_404 and e.code == 404:
                return None
            raise

    offline = os.environ.get("DSV_LIVE_FEED_OFFLINE", "0") == "1"
    if cache_path.exists():
        age_h = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if offline or age_h < CACHE_TTL_HOURS:
            try:
                return pd.read_csv(cache_path, low_memory=False)
            except Exception:
                pass

    if offline:
        return None

    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(raw)
        return pd.read_csv(io.BytesIO(raw), low_memory=False)
    except urllib.error.HTTPError as e:
        if allow_404 and e.code == 404:
            return None
        if cache_path.exists():
            log(f"  WARN: {url} returned HTTP {e.code}; falling back to cached {cache_path.name}")
            return pd.read_csv(cache_path, low_memory=False)
        raise
    except Exception as exc:
        if cache_path.exists():
            log(f"  WARN: {url} failed ({exc}); falling back to cached {cache_path.name}")
            return pd.read_csv(cache_path, low_memory=False)
        if allow_404:
            log(f"  WARN: optional feed {url} unavailable ({exc}); skipping")
            return None
        raise


def read_tml(feed: str, today: dt.date | None = None, reader=None) -> pd.DataFrame:
    """Stack every live season's CSV for `feed` (`atp`, `wta`, `atp_challenger`, `atp_quali`).

    A new season's file that is not published yet (404 in January) is skipped
    with a warning; any other missing required season raises unless cached.
    """
    today = today or dt.date.today()
    frames = []
    for year in tml_seasons(today):
        url = tml_url(feed, year)
        cache_path = TML_CACHE_DIR / f"tml_{feed}_{year}.csv"
        is_jan_new_year = year == today.year and today.month == 1
        df = _fetch_csv_cached(url, cache_path, reader=reader, allow_404=is_jan_new_year)
        if df is None:
            if is_jan_new_year:
                log(
                    f"  WARN: {url} is not published yet (404); the new season "
                    f"has no matches in {feed} until it is"
                )
            continue
        if len(df):
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def read_tml_ongoing(feed: str, reader=None) -> pd.DataFrame:
    """Fetch TennisMyLife ongoing-tournaments CSV for `feed` (`atp`, `atp_challenger`, `wta`)."""
    url = TML_ONGOING_URLS.get(feed)
    if not url:
        return pd.DataFrame()
    cache_path = TML_CACHE_DIR / f"tml_{feed}_ongoing.csv"
    df = _fetch_csv_cached(url, cache_path, reader=reader, allow_404=True)
    if df is None or df.empty:
        return pd.DataFrame()
    return df


def _dedupe_live_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate non-empty live frames and drop duplicates across yearly + ongoing files."""
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return pd.DataFrame()
    df = pd.concat(non_empty, ignore_index=True)
    df["date"] = pd.to_datetime(
        df["tourney_date"].astype(str).str.slice(0, 8),
        format="%Y%m%d",
        errors="coerce",
    )
    df = df[df["date"] > ARCHIVE_MAX_DATE].copy()
    if df.empty:
        return df

    # Dedup key: prefer tourney_id when present alongside round + players.
    # Ongoing files can briefly overlap with the seasonal file on Monday rollover.
    if {"tourney_id", "round", "winner_name", "loser_name"}.issubset(df.columns):
        df["_dk_tid"] = df["tourney_id"].fillna("").astype(str).str.strip()
        df["_dk_rnd"] = df["round"].fillna("").astype(str).str.strip().str.upper()
        df["_dk_w"] = df["winner_name"].fillna("").astype(str).str.strip().str.lower()
        df["_dk_l"] = df["loser_name"].fillna("").astype(str).str.strip().str.lower()
        df = df.drop_duplicates(
            subset=["_dk_tid", "_dk_rnd", "_dk_w", "_dk_l"], keep="last"
        ).drop(columns=["_dk_tid", "_dk_rnd", "_dk_w", "_dk_l"])
    elif {"tourney_date", "round", "winner_name", "loser_name"}.issubset(df.columns):
        df = df.drop_duplicates(
            subset=["tourney_date", "round", "winner_name", "loser_name"], keep="last"
        )
    return df.reset_index(drop=True)


def _repair_mojibake(s: str) -> str:
    """Repair double-encoded UTF-8 sequences such as 'JoÃƒÂ£o' -> 'João' safely."""
    out = s
    for _ in range(3):
        if "Ã" not in out and "Â" not in out:
            break
        fixed = None
        for enc in ("cp1252", "latin-1"):
            try:
                cand = out.encode(enc).decode("utf-8")
                if cand != out:
                    fixed = cand
                    break
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        if fixed is None:
            break
        out = fixed
    return out


def strip_accents(s: str) -> str:
    repaired = _repair_mojibake(str(s))
    return "".join(c for c in unicodedata.normalize("NFD", repaired) if unicodedata.category(c) != "Mn")


def norm(name: str) -> str:
    return strip_accents(str(name)).lower().strip()


def is_synthetic_uid(uid: str | None) -> bool:
    """True when `uid` is a placeholder (`tour:NEW_...`) or synthetic 9e8+ TML id."""
    if not uid or not isinstance(uid, str):
        return True
    raw = uid.split(":", 1)[1] if ":" in uid else uid
    if raw.startswith("NEW_"):
        return True
    if raw.isdigit():
        return int(raw) >= SYNTHETIC_ID_FLOOR
    return False


def resolve_player_uid(
    name: str,
    tour: str,
    name_to_id: dict[str, int] | None = None,
    loose: dict[str, int] | None = None,
) -> str | None:
    """Resolve `name` to a canonical archive uid `f'{tour}:{id}'`, or None.

    Uses the exact archive map (including MANUAL_NAME_OVERRIDES) first, then the
    collision-safe `loose_keys` fallback over active players (`>= LOOSE_MIN_YEAR`).
    """
    if not name or not str(name).strip():
        return None
    n2i = build_name_to_id(tour) if name_to_id is None else name_to_id
    l2i = build_loose_name_to_id(tour) if loose is None else loose
    key = norm(name)
    if key in n2i:
        return f"{tour}:{n2i[key]}"
    mapped = MANUAL_NAME_OVERRIDES.get(key)
    if mapped and mapped in n2i:
        return f"{tour}:{n2i[mapped]}"
    hit = next((l2i[k] for k in loose_keys(name) if k in l2i), None)
    if hit is not None:
        return f"{tour}:{hit}"
    return None


def canonicalize_uid(
    uid: str,
    name: str | None,
    tour: str,
    name_to_id: dict[str, int] | None = None,
    loose: dict[str, int] | None = None,
) -> str:
    """Map a synthetic/placeholder uid back to its canonical archive uid when known."""
    if not is_synthetic_uid(uid) or not name:
        return uid
    resolved = resolve_player_uid(name, tour, name_to_id=name_to_id, loose=loose)
    return resolved if resolved is not None else uid


def _tokens(name: str) -> list[str]:
    """Accent-stripped, lower-cased words, letters only ("J.J. Wolf" -> j, j, wolf)."""
    return [t for t in re.split(r"[^a-z]+", strip_accents(str(name)).lower()) if t]


def loose_keys(name: str) -> list[str]:
    """Keys tried, strictest first, when the exact `norm` key misses.

    Handles:
      letters      "Elena Gabriela Ruse" / "Elena-Gabriela Ruse", "J.J. Wolf" / "J. J. Wolf"
      sorted       "Xinyu Wang" / "Wang Xinyu" (surname first)
      first+last   "Gabriela Knutson" / "Gabriela Andrea Knutson" (middle name)
      drop-last    "Luis Carlos Alvarez Valdes" / "Luis Carlos Alvarez" (Hispanic double surname)
    """
    toks = _tokens(name)
    if not toks:
        return []
    keys = ["".join(toks)]
    if len(toks) >= 2:
        keys.append("".join(sorted(toks)))
        keys.append(toks[0] + toks[-1])
    if len(toks) >= 3:
        keys.append("".join(toks[:-1]))
    return list(dict.fromkeys(keys))


def synthetic_id(name: str) -> int:
    h = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 99_999_999
    return 900_000_000 + h


_ARCHIVE_NAMES_CACHE: dict[tuple[str, str, int, int], pd.DataFrame] = {}
_NAME_TO_ID_CACHE: dict[tuple[str, str, int], dict[str, int]] = {}
_LOOSE_NAME_TO_ID_CACHE: dict[tuple[str, str, int, int], dict[str, int]] = {}


def _archive_names(tour: str, min_year: int = 1995) -> pd.DataFrame:
    """Every (name, id, year) in the frozen Sackmann archive (`<= 2025`) across
    tour-level, qual_chall, qual_itf, and futures files, in deterministic order.
    """
    cache_key = (str(DD), tour, int(min_year), int(FIRST_TML_SEASON))
    cached = _ARCHIVE_NAMES_CACHE.get(cache_key)
    if cached is not None:
        return cached
    frames = []
    for suffix in ("", "_qual_chall", "_qual_itf", "_futures"):
        for year in range(int(min_year), FIRST_TML_SEASON):
            p = DD / f"raw/github/{tour}/{tour}_matches{suffix}_{year}.csv"
            if not p.exists():
                continue
            try:
                f = pd.read_csv(
                    p,
                    low_memory=False,
                    usecols=["winner_id", "winner_name", "loser_id", "loser_name"],
                )
            except Exception:
                continue
            if f.empty:
                continue
            names = np.column_stack([f["winner_name"].values, f["loser_name"].values]).ravel()
            ids = np.column_stack([f["winner_id"].values, f["loser_id"].values]).ravel()
            ok = pd.notna(ids) & pd.notna(names)
            if not ok.any():
                continue
            sub = pd.DataFrame({"name": names[ok], "id": ids[ok], "year": np.int16(year)})
            # Deduplicating within each file keeping last occurrence preserves exact
            # global last-occurrence and (name, id) set semantics while cutting rows ~20x.
            sub = sub.drop_duplicates(subset=["name", "id"], keep="last")
            frames.append(sub)
    if not frames:
        res = pd.DataFrame({"name": [], "id": [], "year": []})
    else:
        res = pd.concat(frames, ignore_index=True)
    _ARCHIVE_NAMES_CACHE[cache_key] = res
    return res


def build_name_to_id(tour: str) -> dict[str, int]:
    """Frozen archive's winner_name/loser_name -> winner_id/loser_id (last occurrence wins)."""
    cache_key = (str(DD), tour, int(FIRST_TML_SEASON))
    cached = _NAME_TO_ID_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    long = _archive_names(tour, min_year=1995)
    name_to_id: dict[str, int] = {}
    if len(long):
        uniq = pd.Series(long["name"].unique())
        key_of = dict(zip(uniq, uniq.map(norm)))
        long = long.assign(key=long["name"].map(key_of))
        last = long.drop_duplicates(subset="key", keep="last")
        name_to_id = dict(zip(last["key"], last["id"].astype("int64").map(int)))
    for alias_key, archive_key in MANUAL_NAME_OVERRIDES.items():
        if archive_key in name_to_id:
            name_to_id[alias_key] = name_to_id[archive_key]
    _NAME_TO_ID_CACHE[cache_key] = name_to_id
    return dict(name_to_id)


def build_loose_name_to_id(tour: str) -> dict[str, int]:
    """`loose_keys` key -> id, over archive ids seen in LOOSE_MIN_YEAR..2025.

    Any key reaching more than one archive id is dropped (collision-safe).
    """
    cache_key = (str(DD), tour, int(LOOSE_MIN_YEAR), int(FIRST_TML_SEASON))
    cached = _LOOSE_NAME_TO_ID_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    # Reuse already-cached full archive if available; otherwise scan only LOOSE_MIN_YEAR..2025
    full_cached = _ARCHIVE_NAMES_CACHE.get((str(DD), tour, 1995, int(FIRST_TML_SEASON)))
    long = full_cached if full_cached is not None else _archive_names(tour, min_year=LOOSE_MIN_YEAR)
    long = long[long["year"] >= LOOSE_MIN_YEAR].drop_duplicates(subset=["name", "id"])
    rows = [(key, int(i)) for name, i in zip(long["name"], long["id"]) for key in loose_keys(name)]
    if not rows:
        _LOOSE_NAME_TO_ID_CACHE[cache_key] = {}
        return {}
    keyed = pd.DataFrame(rows, columns=["key", "id"]).drop_duplicates()
    unique = keyed[keyed.groupby("key")["id"].transform("nunique") == 1]
    res = dict(zip(unique["key"], unique["id"]))
    _LOOSE_NAME_TO_ID_CACHE[cache_key] = res
    return dict(res)


def _resolve_ids_and_format(
    df: pd.DataFrame,
    tour: str,
    level_file: str,
    name_to_id: dict[str, int],
    loose: dict[str, int],
) -> tuple[pd.DataFrame, int, int]:
    """Resolve player names to frozen archive IDs (or stable synthetic IDs) and normalize columns."""
    if df.empty:
        return pd.DataFrame(columns=BRIDGE_COLS + ["tour", "level_file"]), 0, 0

    work = df.copy()
    n_new = 0
    n_loose = 0
    for side in ("winner", "loser"):
        ids = []
        for name in work[f"{side}_name"]:
            key = norm(name)
            if key in name_to_id:
                ids.append(name_to_id[key])
                continue
            hit = next((loose[k] for k in loose_keys(name) if k in loose), None)
            if hit is not None:
                ids.append(hit)
                n_loose += 1
            else:
                ids.append(synthetic_id(key))
                n_new += 1
        work[f"{side}_id"] = ids

    for c in BRIDGE_COLS:
        if c not in work.columns:
            work[c] = np.nan
    out = work[BRIDGE_COLS].copy()
    for c in STAT_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["best_of"] = pd.to_numeric(out["best_of"], errors="coerce").fillna(3).astype(int)
    out["tour"] = tour
    out["level_file"] = level_file
    return out, n_loose, n_new


def _read_wta_lower(today: dt.date | None = None) -> pd.DataFrame:
    """Load live 2026+ WTA 125K + WTA Tour Qualifying matches via `fetch_wta_lower_matches`."""
    try:
        import fetch_wta_lower_matches as fwta
    except Exception as exc:
        log(f"  WARN: fetch_wta_lower_matches import failed ({exc}); skipping WTA lower feed")
        return pd.DataFrame()

    offline = os.environ.get("DSV_LIVE_FEED_OFFLINE", "0") == "1"
    try:
        return fwta.fetch_wta_lower_seasons(
            first_year=FIRST_TML_SEASON,
            today=today,
            allow_network=not offline,
        )
    except Exception as exc:
        log(f"  WARN: WTA lower feed refresh failed ({exc}); trying cached CSVs")
        return fwta.fetch_wta_lower_seasons(
            first_year=FIRST_TML_SEASON,
            today=today,
            allow_network=False,
        )


def build_bridge(
    tour: str,
    include_lower: bool = True,
    today: dt.date | None = None,
) -> pd.DataFrame:
    """Build live 2026+ match DataFrame for `tour` (`atp` or `wta`) across tour + lower tiers."""
    today = today or dt.date.today()
    seasons = tml_seasons(today)
    log(f"[{tour}] loading live feeds for {seasons[0]}-{seasons[-1]} (replacing dead Sackmann 2026+)...")

    name_to_id = build_name_to_id(tour)
    loose = build_loose_name_to_id(tour)
    parts: list[pd.DataFrame] = []

    # 1. Main Tour (TennisMyLife seasonal + ongoing)
    tour_raw = _dedupe_live_frames([read_tml(tour, today=today), read_tml_ongoing(tour)])
    tour_out, l_t, n_t = _resolve_ids_and_format(tour_raw, tour, "tour", name_to_id, loose)
    if not tour_out.empty:
        max_dt = pd.to_datetime(
            tour_out["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce"
        ).max()
        log(
            f"  [{tour}:tour]  {len(tour_out):,} rows through {max_dt.date()} "
            f"(loose={l_t}, new_ids={n_t})"
        )
        parts.append(tour_out)

    # 2. Lower Tier (ATP Challengers + ATP Quali via TML; WTA 125K + WTA Quali via WTA API)
    if include_lower:
        if tour == "atp":
            ch_raw = _dedupe_live_frames(
                [
                    read_tml("atp_challenger", today=today),
                    read_tml_ongoing("atp_challenger"),
                ]
            )
            quali_raw = _dedupe_live_frames([read_tml("atp_quali", today=today)])
            lower_raw = _dedupe_live_frames([ch_raw, quali_raw])
        else:
            lower_raw = _dedupe_live_frames([_read_wta_lower(today=today)])

        lower_out, l_l, n_l = _resolve_ids_and_format(lower_raw, tour, "lower", name_to_id, loose)
        if not lower_out.empty:
            max_dt = pd.to_datetime(
                lower_out["tourney_date"].astype(str).str.slice(0, 8),
                format="%Y%m%d",
                errors="coerce",
            ).max()
            log(
                f"  [{tour}:lower] {len(lower_out):,} rows through {max_dt.date()} "
                f"(loose={l_l}, new_ids={n_l})"
            )
            parts.append(lower_out)
        else:
            log(f"  WARN: [{tour}:lower] returned 0 rows for {seasons[0]}-{seasons[-1]}")

    if not parts:
        return pd.DataFrame(columns=BRIDGE_COLS + ["tour", "level_file"])
    return pd.concat(parts, ignore_index=True)


def filter_frozen_archive(archive: pd.DataFrame) -> pd.DataFrame:
    """Keep Sackmann archive rows strictly <= 2025-12-31 (never dead 2026 Sackmann)."""
    if archive.empty or "tourney_date" not in archive.columns:
        return archive
    dt_int = pd.to_numeric(archive["tourney_date"].astype(str).str.slice(0, 8), errors="coerce")
    keep = dt_int <= ARCHIVE_MAX_INT
    n_dropped = int((~keep).sum())
    if n_dropped:
        log(f"  filtered {n_dropped:,} frozen Sackmann 2026+ rows (archive capped at <= 2025-12-31)")
    return archive.loc[keep].copy()


def load_matches_with_bridge(
    loader_module,
    include_lower: bool = True,
    min_year: int | None = None,
) -> pd.DataFrame:
    """Load frozen Sackmann archive (`<= 2025`) and append live 2026+ feeds (TML + WTA API).

    Works unchanged with `elo_baseline`, `elo_raw_ratings_for_xgb`, and
    `hierarchical_model`. Callers pass the result straight into that same
    module's `prepare()`.
    """
    if min_year is not None:
        try:
            raw_arch = loader_module.load_matches(min_year=min_year)
        except TypeError:
            raw_arch = loader_module.load_matches()
    else:
        raw_arch = loader_module.load_matches()
    archive = filter_frozen_archive(raw_arch)
    del raw_arch
    bridges = [build_bridge(tour, include_lower=include_lower) for tour in ("atp", "wta")]
    combined = pd.concat([archive, *bridges], ignore_index=True)
    log(
        f"combined: {len(archive):,} frozen archive rows (<= 2025) + "
        f"{sum(len(b) for b in bridges):,} live 2026+ rows = {len(combined):,}"
    )
    return combined


def compute_feed_freshness(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize exact max date and 2026+ row counts per (tour, level_file)."""
    out: dict[str, Any] = {
        "archive_cutoff": "2025-12-31",
        "sources": {
            "atp_tour": "tennismylife (2026+ yearly + ongoing)",
            "atp_lower": "tennismylife (2026+ challenger + ongoing + atp_quali)",
            "wta_tour": "tennismylife (2026+ wta + ongoing)",
            "wta_lower": "api.wtatennis.com (2026+ WTA 125K + tour qualifying)",
            "historical_archive": "sackmann (frozen <= 2025)",
        },
        "max_dates": {},
        "rows_2026_plus": {},
    }
    if df is None or df.empty:
        return out

    if "date" in df.columns:
        dts = pd.to_datetime(df["date"], errors="coerce")
    else:
        dts = pd.to_datetime(
            df["tourney_date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce"
        )
    tours = df["tour"].astype(str).str.lower() if "tour" in df.columns else pd.Series("", index=df.index)
    levels = (
        df["level_file"].astype(str).str.lower()
        if "level_file" in df.columns
        else pd.Series("", index=df.index)
    )

    for tour in ("atp", "wta"):
        for lf in ("tour", "lower", "futures"):
            key = f"{tour}_{lf}"
            mask = (tours == tour) & (levels == lf)
            sub_dt = dts[mask].dropna()
            if not sub_dt.empty:
                out["max_dates"][key] = str(sub_dt.max().date())
                out["rows_2026_plus"][key] = int((sub_dt > ARCHIVE_MAX_DATE).sum())
            else:
                out["max_dates"][key] = None
                out["rows_2026_plus"][key] = 0
    return out
