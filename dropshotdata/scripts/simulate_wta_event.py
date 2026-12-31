"""Forecast an upcoming WTA event from its entry list, before the draw exists.

Option B of docs/plans/between-events-ratings.md. The US Open forecast was
hand-built around usopen.org's feeds; this is the generic version for any WTA
event whose field `fetch_wta_upcoming.py` can resolve. First target: Beijing
2026 (tournament group 1020, WTA 1000, 96 draw, starts 2026-09-30).

WHAT IT DOES
  1. Reads the event row from the cached WTA calendar (start date, surface,
     draw size, level) and the entrants file the fetcher wrote.
  2. Builds the field: archive uids, numeric seeds. An entrant the archive
     cannot rate gets a synthetic uid and a fresh rating state, exactly as the
     US Open forecast treated Merida and Wang.
  3. Rates the field as of the event start with the shipped XGBoost pairwise
     model (hier snapshot at start date, current Elo, playstyle), one matrix
     per round, antisymmetrised.
  4. Simulates seeding-consistent random brackets. A 96 draw is 128 slots with
     32 BYES sitting opposite seeds 1 to 32; a bye always loses. Slots the
     entry list has not filled yet (qualifiers land the week before) are TBD
     placeholders that play like the weakest entrant, so a provisional run is
     conservative rather than flattering.
  5. Refuses to publish unless the field is complete and seeded; a partial or
     unseeded run is written only with --allow-partial and tagged
     source="provisional".
  6. Writes rows keyed by tournament_id into blog/upcoming_predictions.parquet,
     replacing that tournament's previous rows and keeping every other event
     that has not started yet. Every write also drops events whose start_date
     is before --as-of (default: today, UTC), and the draw JSON and pairwise
     table keep only the events left in the parquet. If the event asked for has
     itself started, it is not forecast: before any model work the three files
     are pruned the same way and the run ends. That can leave them empty (same
     columns, no rows), which is a valid state.
     The locked US Open tables are never touched.

ANCHORS, decided before looking: title probabilities sum to 1; every seed
holds p_r64 = 1 (the bye); the top seed is top 5 by title probability; no NaN.
A FAIL refuses the write.

LEVEL CODE: the model's tourney_level categorical uses the archive's codes.
Beijing 2025 is "PM" in wta_matches_2025.csv (checked). Mapping used here:
WTA 1000 with a 96 draw -> PM; other WTA 1000 -> P; WTA 500 -> P; WTA 250 -> I;
Grand Slam -> G. Anything else refuses rather than guesses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import _common
from event_tables import calendar_date, prune_started
import bridge_tennismylife as bridge
import hierarchical_model as hm
import simulate_tournament_updating as stu
from simulate_tournament import STAGE_ORDER, standard_seed_positions
from simulate_tournament_xgb import build_round_pred_matrices
from xgb_bt_rating import build_h2h_dict, build_player_table, load_age_table, train_bagged_model

REF = _common.DD / "reference"
CACHE = _common.RAW / "wta_api"
OUT_DEFAULT = _common.BLOG / "upcoming_predictions.parquet"
PUBLIC_URL = "https://pub-ee4bf5b599a047f9ac2b9facc1587008.r2.dev/tennis/upcoming_predictions.parquet"
# Separate from the US Open's own tennis/draw.json and tennis/pairwise.parquet
# on purpose - those are rebuilt hourly by a live workflow reading ESPN, and
# this script must never be able to touch that file's Slam-only "tournaments"
# list. SAME schema as both (slots: [{slot, section, player_id, name, seed,
# nation, entry}] and long-format {tournament_id, tour, round, player_id_a,
# player_id_b, p_a_beats_b}) so a blog page can read either family with the
# same rendering code, once one exists for this one.
OUT_DRAW_DEFAULT = _common.BLOG / "upcoming_draw.json"
PUBLIC_DRAW_URL = "https://pub-ee4bf5b599a047f9ac2b9facc1587008.r2.dev/tennis/upcoming_draw.json"
OUT_PAIRWISE_DEFAULT = _common.BLOG / "upcoming_pairwise.parquet"
PUBLIC_PAIRWISE_URL = "https://pub-ee4bf5b599a047f9ac2b9facc1587008.r2.dev/tennis/upcoming_pairwise.parquet"
BYE = "BYE"
TBD = "TBD"


def log(m: str = "") -> None:
    print(m, flush=True)


# The public R2 bucket answers 403 to urllib's default "Python-urllib" agent,
# even for files that exist, so every read of the published copy sends one.
HTTP_HEADERS = {"User-Agent": "dropshotverse-simulate_wta_event"}


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=15) as r:                 # noqa: S310
        return r.read().decode("utf-8")


def _is_missing(e: BaseException) -> bool:
    """True only when the file genuinely does not exist yet (first run).

    Any other failure (timeout, 403, 5xx, a malformed file, a missing key)
    is NOT "nothing to merge": treating it as such writes this event alone
    and wipes every other published event, so callers re-raise it instead.
    """
    if isinstance(e, FileNotFoundError):
        return True
    return isinstance(e, urllib.error.HTTPError) and e.code == 404


def read_existing_parquet(local: Path, url: str) -> pd.DataFrame | None:
    """The table to merge into: the local copy, else the published one.

    Returns None only when neither exists. Every other read failure raises,
    so the caller writes nothing rather than a single-event table.
    """
    if local.exists():
        return pd.read_parquet(local)
    try:
        return pd.read_parquet(url, storage_options=HTTP_HEADERS)
    except Exception as e:                                              # noqa: BLE001
        if _is_missing(e):
            return None
        raise


def read_existing_draw(local: Path, url: str) -> dict | None:
    """Same rule as read_existing_parquet, for the draw JSON."""
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    try:
        return json.loads(_fetch_text(url))
    except Exception as e:                                              # noqa: BLE001
        if _is_missing(e):
            return None
        raise


def prune_published(args, as_of: pd.Timestamp) -> None:
    """Rewrite the three published files without the events that have started.

    The target event has already started, so it is not forecast. The tables
    are still pruned, and every event may go: an empty table is written with
    the same columns, and the draw file with no tournaments. A file that
    exists nowhere is not created.
    """
    out, draw_out, pw_out = Path(args.out), Path(args.out_draw), Path(args.out_pairwise)
    prev = read_existing_parquet(out, PUBLIC_URL)
    if prev is None:
        log("no existing table: nothing to prune, nothing written")
        return
    kept, dropped = prune_started(prev, as_of)
    log(f"dropping started event(s) from the table: {dropped}")
    keep_ids = set(kept["tournament_id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(out, index=False)
    log(f"wrote {out} ({len(kept):,} rows, {len(keep_ids)} event(s))")

    existing = read_existing_draw(draw_out, PUBLIC_DRAW_URL)
    if existing is not None:
        payload = {"tournaments": [t for t in existing["tournaments"] if t.get("tournament_id") in keep_ids]}
        draw_out.parent.mkdir(parents=True, exist_ok=True)
        draw_out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        log(f"wrote {draw_out} ({len(payload['tournaments'])} event(s))")

    pw_prev = read_existing_parquet(pw_out, PUBLIC_PAIRWISE_URL)
    if pw_prev is not None:
        pw_kept = pw_prev[pw_prev["tournament_id"].isin(keep_ids)].copy()
        pw_out.parent.mkdir(parents=True, exist_ok=True)
        pw_kept.to_parquet(pw_out, index=False)
        log(f"wrote {pw_out} ({len(pw_kept):,} rows, {pw_kept['tournament_id'].nunique()} event(s))")


# ------------------------------------------------------------------ inputs
def calendar_row(group_id: int, year: int) -> dict:
    hits = []
    # `cal_*_p*.json` and not `cal_*.json`: the second also matches the
    # pre-paging cache files, which hold only the first 100 tournaments of
    # their window. Reading one of those here is how a fixed fetch still
    # produces "that event does not exist".
    for p in sorted(CACHE.glob("cal_*_p*.json")):
        body = json.loads(p.read_text(encoding="utf-8"))
        items = body if isinstance(body, list) else next((v for v in body.values() if isinstance(v, list)), [])
        for t in items:
            g = t.get("tournamentGroup") or {}
            if int(g.get("id", -1)) == group_id and int(t.get("year", 0)) == year:
                hits.append(t)
    if not hits:
        raise SystemExit(f"no cached calendar row for group {group_id} {year}; run "
                         f"fetch_wta_upcoming.py with a window covering the event first")
    return hits[-1]


def level_code(level: str, draw: int) -> str:
    lv = (level or "").strip().upper()
    if lv in ("G", "M", "PM", "P", "I", "A"):
        return lv
    if "SLAM" in lv:
        return "G"
    if "1000" in lv or "MASTERS" in lv:
        return "PM" if draw >= 96 else "P"
    if "500" in lv:
        return "P"
    if "250" in lv:
        return "I"
    raise SystemExit(f"unmapped tour level {level!r}; add it to level_code() with an archive check")


def expected_seeds(draw: int) -> int:
    """Tour convention: 8 seeds to a 32 draw, 16 to a 64, 32 to a 96 or 128."""
    return 8 if draw <= 32 else 16 if draw <= 64 else 32


def load_entrants(group_id: int, year: int, refetch: bool) -> list[dict]:
    path = REF / f"wta_{group_id}_{year}_entrants.json"
    if refetch or not path.exists():
        log(f"fetching entry list for {group_id} {year} via fetch_wta_upcoming.py ...")
        r = subprocess.run([sys.executable, str(_common.SCRIPTS / "fetch_wta_upcoming.py"),
                            "--fetch", str(group_id), "--year", str(year),
                            "--from", f"{year}-01-01", "--to", f"{year}-12-31"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        for line in r.stdout.splitlines()[-12:]:
            log("  | " + line)
        if r.returncode != 0 or not path.exists():
            raise SystemExit("entry list fetch failed or was refused (coverage); see lines above")
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_official_id(raw) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def build_field(
    entrants: list[dict],
    tour: str,
    *,
    resolve_missing: bool = False,
) -> dict:
    uids, names, seed_map, official_ids = [], {}, {}, {}
    synthetic = []
    name_to_id = bridge.build_name_to_id(tour) if resolve_missing else None
    loose = bridge.build_loose_name_to_id(tour) if resolve_missing else None
    for e in entrants:
        raw_uid = e.get("uid")
        # A non-string uid (float NaN from an old entrants file predating the
        # fetch_wta_upcoming.py fix, or any other bad value) must be treated
        # as missing, not kept - `raw_uid or fallback` alone lets NaN through
        # (it's truthy), mixing float and str and crashing the uid sort below.
        has_real_uid = isinstance(raw_uid, str) and bool(raw_uid.strip())
        uid = raw_uid.strip() if has_real_uid else None
        if uid is None and resolve_missing:
            uid = bridge.resolve_player_uid(
                e["name"], tour, name_to_id=name_to_id, loose=loose
            )
        elif uid is not None and resolve_missing:
            uid = bridge.canonicalize_uid(
                uid, e.get("name"), tour, name_to_id=name_to_id, loose=loose
            )
        if not uid:
            uid = f"{tour}:NEW_{e['name'].replace(' ', '_')}"
            synthetic.append(e["name"])
        uids.append(uid)
        names[uid] = e["name"]
        oid = _clean_official_id(e.get("official_id") if "official_id" in e else e.get("wta_id"))
        if oid is not None:
            official_ids[uid] = oid
        s = str(e.get("seed", "")).strip()
        if s.isdigit():
            seed_map[uid] = int(s)
    uids = sorted(set(uids))
    return {
        "field_uids": uids,
        "names": names,
        "seed_map": seed_map,
        "official_ids": official_ids,
        "synthetic": synthetic,
    }


# ------------------------------------------------------------------ bracket with byes
def random_bracket_with_byes(field_uids: list[str], seed_map: dict[str, int], n_slots: int,
                             n_byes: int, rng: np.random.Generator) -> list[str]:
    """Seeds to their tier anchors (randomised within tier, as
    simulate_tournament.build_random_bracket does), then a BYE in the slot
    paired with each of the top n_byes seeds, unseeded entrants at random in
    the rest, and TBD placeholders for slots the entry list has not filled."""
    slot_seed = standard_seed_positions(n_slots)
    bracket: list[str | None] = [None] * n_slots
    seeded = sorted(seed_map.items(), key=lambda kv: kv[1])
    seed_to_uid = {s: u for u, s in seeded}
    tiers: dict[int, list[int]] = {}
    for slot, s in enumerate(slot_seed):
        tier = 1 if s <= 1 else 2 ** math.ceil(math.log2(s))
        tiers.setdefault(tier, []).append(slot)
    seed_slot: dict[int, int] = {}
    for tier in sorted(tiers):
        prev = tier // 2 if tier > 1 else 0
        nums = [s for s in seed_to_uid if prev < s <= tier]
        slots = list(tiers[tier])
        rng.shuffle(slots)
        for s, slot in zip(sorted(nums), slots):
            bracket[slot] = seed_to_uid[s]
            seed_slot[s] = slot
    # byes opposite the top seeds, in seed order; if fewer seeds than byes the
    # rest of the byes go opposite the remaining seeds' tier slots at random
    bye_left = n_byes
    for s in sorted(seed_slot):
        if bye_left == 0:
            break
        partner = seed_slot[s] ^ 1
        if bracket[partner] is None:
            bracket[partner] = BYE
            bye_left -= 1
    # Everything else at random: leftover byes (only when the field has fewer
    # seeds than byes, i.e. a provisional run), then unseeded entrants, then
    # TBD for slots the entry list has not filled. Random rather than
    # first-free so leftover byes do not cluster at the top of the draw and
    # meet each other.
    unseeded = [u for u in field_uids if u not in seed_map]
    rng.shuffle(unseeded)
    free = [i for i in range(n_slots) if bracket[i] is None]
    rng.shuffle(free)
    if len(unseeded) > len(free) - bye_left:
        raise SystemExit(f"entry list ({len(field_uids)} entrants) does not fit the {n_slots - n_byes} main-draw "
                         f"slots: alternates or unwithdrawn entrants still listed; re-run nearer the event")
    for i in free:
        if bye_left > 0:
            bracket[i] = BYE
            bye_left -= 1
        elif unseeded:
            bracket[i] = unseeded.pop()
        else:
            bracket[i] = TBD
    return bracket  # type: ignore[return-value]


def simulate_bracket(bracket: list[str], idx: dict[str, int], matrices: dict[str, np.ndarray],
                     weakest: int, rng: np.random.Generator) -> dict[str, str]:
    """simulate_frozen_xgb with BYE (always loses) and TBD (plays like the
    weakest rated entrant). Supports any power-of-2 bracket size (4..128) so
    28/32/48/56/64/96/128 tour draws always terminate at 'W' (issue #43)."""
    n_rounds = int(round(math.log2(len(bracket)))) if len(bracket) > 1 else 0
    start_idx = max(0, (len(STAGE_ORDER) - 1) - n_rounds)
    reached = {u: STAGE_ORDER[start_idx] for u in bracket if u not in (BYE, TBD)}
    current = list(bracket)
    r = start_idx
    while len(current) > 1:
        M = matrices[STAGE_ORDER[r]]
        nxt = []
        for k in range(0, len(current), 2):
            a, b = current[k], current[k + 1]
            if a == BYE and b == BYE:
                nxt.append(BYE)
                continue
            if b == BYE:
                nxt.append(a)
                continue
            if a == BYE:
                nxt.append(b)
                continue
            ia = weakest if a == TBD else idx[a]
            ib = weakest if b == TBD else idx[b]
            p_a = 0.5 if (a == TBD and b == TBD) else M[ia, ib]
            nxt.append(a if rng.random() < p_a else b)
        r += 1
        stage = STAGE_ORDER[r] if r < len(STAGE_ORDER) else "W"
        for u in nxt:
            if u not in (BYE, TBD):
                reached[u] = stage
        current = nxt
    return reached


def build_estimated_draw(bracket: list[str], names: dict[str, str], seed_map: dict[str, int],
                         n_slots: int) -> list[dict]:
    """One representative bracket (from a FIXED seed, so it is stable across
    re-runs of this same field rather than a different draw every publish) in
    the exact tennis/draw.json slot shape, so a page can eventually read
    either family with the same rendering code.

    This is NOT the real draw - the real one does not exist yet before the
    seeding ceremony. player_id/name are BYE or TBD (this file's own
    sentinels) where the bracket has no real entrant, matching how
    simulate_bracket already treats those slots rather than inventing a
    second convention for the same two states.

    `section` follows the same "eighth of a 128-slot draw" convention the US
    Open pages use, computed from slot position so it needs no separate
    seeding-tier bookkeeping."""
    n_per_section = max(1, n_slots // 8)
    rows = []
    for slot, u in enumerate(bracket):
        section = slot // n_per_section + 1
        if u in (BYE, TBD):
            rows.append({"slot": slot, "section": section, "player_id": u,
                        "name": u, "seed": None, "nation": None, "entry": None})
        else:
            rows.append({"slot": slot, "section": section, "player_id": u,
                        "name": names.get(u, u), "seed": seed_map.get(u),
                        "nation": None, "entry": None})
    return rows


def flatten_pairwise(matrices: dict[str, np.ndarray], field_uids: list[str],
                     tour: str) -> pd.DataFrame:
    """matrices[round] is an n x n antisymmetrised win-probability matrix over
    field_uids, diagonal NaN. Long format, same shape as tennis/pairwise.parquet
    (tour, round, player_id_a, player_id_b, p_a_beats_b), so it is a drop-in
    for any reader of that file, not just this one's future page."""
    n = len(field_uids)
    ia, ib = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    mask = ia != ib
    rows = []
    for rnd, M in matrices.items():
        rows.append(pd.DataFrame({
            "tour": tour, "round": rnd,
            "player_id_a": np.array(field_uids)[ia[mask]],
            "player_id_b": np.array(field_uids)[ib[mask]],
            "p_a_beats_b": M[mask],
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["tour", "round", "player_id_a", "player_id_b", "p_a_beats_b"])


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, default=None, help="WTA tournamentGroup id, e.g. 1020 = Beijing")
    ap.add_argument("--field-file", default=None,
                    help="Optional JSON entrants list for any ATP/WTA tour event (issue #43). "
                         "When set, --tournament-id, --tournament-name, --surface, --level, "
                         "--draw-size, and --start-date supply the event metadata instead of --group.")
    ap.add_argument("--tour", choices=("atp", "wta"), default="wta",
                    help="Tour for --field-file runs (default: wta)")
    ap.add_argument("--tournament-id", default=None, help="Tournament id for --field-file runs")
    ap.add_argument("--tournament-name", default=None, help="Display title for --field-file runs")
    ap.add_argument("--surface", default="Hard", help="Surface (Hard/Clay/Grass) for --field-file runs")
    ap.add_argument("--level", default="P", help="Level code (G/M/PM/P/A/I) for --field-file runs")
    ap.add_argument("--draw-size", type=int, default=None, help="Main-draw size for --field-file runs")
    ap.add_argument("--start-date", default=None, help="Event start date YYYY-MM-DD for --field-file runs")
    ap.add_argument("--best-of", type=int, default=None, choices=(3, 5),
                    help="Best-of sets override (default: 5 for ATP Grand Slams, else 3)")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--no-refetch", action="store_true",
                    help="use the entrants file on disk instead of pulling it fresh (default: always refetch, "
                         "so a stale local list can never feed a run)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="write even if the field is incomplete or unseeded (tagged provisional)")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--out-draw", default=str(OUT_DRAW_DEFAULT))
    ap.add_argument("--out-pairwise", default=str(OUT_PAIRWISE_DEFAULT))
    ap.add_argument("--no-merge", action="store_true", help="do not merge other events from the published table")
    ap.add_argument("--as-of", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    help="UTC date YYYY-MM-DD (default: today). Events that started before it are pruned "
                         "from the published tables on every write; if --group itself started before it, "
                         "nothing is forecast and only the pruning runs")
    args = ap.parse_args()

    if args.field_file is None and args.group is None:
        raise SystemExit("pass either --group <wta_group_id> or --field-file <entrants.json>")

    as_of = calendar_date(args.as_of)
    if args.field_file is not None:
        tour = args.tour.lower()
        entrants = json.loads(Path(args.field_file).read_text(encoding="utf-8"))
        if not args.tournament_id or not args.start_date:
            raise SystemExit("--field-file requires --tournament-id and --start-date")
        tournament_id = str(args.tournament_id)
        title = args.tournament_name or tournament_id
        date0 = calendar_date(args.start_date)
        if pd.isna(date0) or pd.isna(as_of):
            raise SystemExit(f"unparseable date: --start-date {args.start_date!r}, --as-of {args.as_of!r}")
        if date0 < as_of:
            log(f"{title} started {date0.date()}, before --as-of {as_of.date()}: not forecast; "
                f"pruning the published tables only")
            if not args.no_merge:
                prune_published(args, as_of)
            return
        surface = str(args.surface or "Hard").title()
        draw = int(args.draw_size or len(entrants))
        level = level_code(args.level, draw)
        seed_key = int(hashlib.sha256(f"{args.year}:{tournament_id}".encode("utf-8")).hexdigest()[:8], 16)
        year = int(args.year)
        meta = build_field(entrants, tour, resolve_missing=True)
    else:
        ev = calendar_row(args.group, args.year)
        tour = "wta"
        name = (ev.get("tournamentGroup") or {}).get("name", str(args.group)).title()
        title = ev.get("title") or name
        date0 = calendar_date(ev["startDate"])
        if pd.isna(date0) or pd.isna(as_of):
            raise SystemExit(f"unparseable date: startDate {ev['startDate']!r}, --as-of {args.as_of!r}")
        if date0 < as_of:
            log(f"{title} started {date0.date()}, before --as-of {as_of.date()}: not forecast; "
                f"pruning the published tables only")
            if not args.no_merge:
                prune_published(args, as_of)
            return
        surface = str(ev.get("surface") or "Hard").title()
        draw = int(ev.get("singlesDrawSize") or 0)
        level = level_code((ev.get("tournamentGroup") or {}).get("level", ""), draw)
        tournament_id = f"{args.year}-{args.group}"
        seed_key = int(f"{args.year}{args.group}") % (2**32)
        year = int(args.year)
        entrants = load_entrants(args.group, args.year, refetch=not args.no_refetch)
        meta = build_field(entrants, tour)

    best_of = args.best_of if args.best_of is not None else (5 if (tour == "atp" and level == "G") else 3)
    n_slots = 1 << (draw - 1).bit_length() if draw else 128
    n_byes = n_slots - draw
    log(f"=== {title} ({tour.upper()}): starts {date0.date()}, {surface}, draw {draw} -> "
        f"{n_slots} slots, {n_byes} byes, level {level}, bo{best_of} ===")

    field_uids = meta["field_uids"]
    names = meta["names"]
    seed_map = meta["seed_map"]
    official_ids = meta.get("official_ids") or {}
    n_seeds = len(seed_map)
    n_tbd = max(0, draw - len(field_uids))
    log(f"field: {len(field_uids)} entrants of {draw}, {n_seeds} seeded, {n_tbd} slots still to be filled, "
        f"{len(meta['synthetic'])} unrated (synthetic uid): {meta['synthetic'][:6]}")
    complete = n_tbd == 0 and n_seeds >= expected_seeds(draw)
    if not complete and not args.allow_partial:
        raise SystemExit("field is not complete and seeded yet; re-run nearer the event, or pass "
                         "--allow-partial for a provisional forecast")
    source = "locked" if complete else "provisional"

    log("model + inputs ...")
    models, cat_levels, playstyle_full = train_bagged_model()
    age_table = load_age_table()
    df, _ = hm.prepare(bridge.load_matches_with_bridge(hm))
    ratings_as_of = df["date"].max()
    # Archive spelling for anyone we can rate ("Aryna Sabalenka", not the API's
    # "ARYNA SABALENKA"), most recent appearance wins; API name for the rest.
    w = df[["date", "winner_uid", "winner_name"]].rename(columns={"winner_uid": "uid", "winner_name": "name"})
    l = df[["date", "loser_uid", "loser_name"]].rename(columns={"loser_uid": "uid", "loser_name": "name"})
    latest = pd.concat([w, l], ignore_index=True).sort_values("date").drop_duplicates("uid", keep="last")
    archive_names = dict(zip(latest["uid"], latest["name"]))
    names = {u: archive_names.get(u, n.title()) for u, n in names.items()}
    key = f"{tour}:{tournament_id}"
    snaps = stu.build_snapshots({key: {"date0": date0, "field_uids": field_uids}}, df=df,
                                cache_dir=_common.SCRATCH / "snapshot_cache")
    snap = snaps.get(key, {})
    h2h = build_h2h_dict(set(field_uids))
    ptab = build_player_table(field_uids, tour, date0, surface, snap, playstyle_full, age_table)
    # D-28: seeds 1..n_byes sit opposite a bye, matching the anchor at the
    # bottom of this file (a seeded player with a bye must hold p_r64 == 1),
    # so this reuses that rule rather than inventing a second one. Below
    # n_seeds >= n_byes (the --allow-partial path, exactly today's Beijing
    # field of 76/96 entrants and 0 seeds) random_bracket_with_byes hands the
    # leftover byes to random free slots and redraws them every simulation,
    # so no fixed uid->round mapping can describe the draw - model no byes
    # rather than naming recipients the bracket will not actually use.
    n_rounds = int(round(math.log2(n_slots))) if n_slots > 1 else 0
    start_idx = max(0, (len(STAGE_ORDER) - 1) - n_rounds)
    if n_byes and n_seeds >= n_byes:
        first_round = {u: (1 if seed_map.get(u, n_byes + 1) <= n_byes else 0)
                       for u in field_uids}
        log(f"  {sum(first_round.values())} of {len(field_uids)} entrants enter "
            f"in round two on a bye")
    else:
        first_round = None
        if n_byes:
            log(f"  {n_seeds} seeds for {n_byes} byes: leftover byes are drawn at random "
                f"per simulation, so fatigue is NOT modelled for them this run")
    event_rounds = STAGE_ORDER[start_idx:-1]
    matrices = build_round_pred_matrices(field_uids, ptab, tour, surface, best_of, level, h2h, date0,
                                         cat_levels, models, event_rounds,
                                         first_round=first_round)
    idx = {u: k for k, u in enumerate(field_uids)}
    # TBD plays like the weakest entrant: the row with the lowest mean win prob in the first round matrix
    first = matrices[event_rounds[0]]
    weakest = int(np.nanargmin(np.nanmean(first, axis=1)))
    log(f"TBD placeholders play like {names[field_uids[weakest]]} (weakest rated entrant)")

    rng = np.random.default_rng(seed_key)
    counts = {u: {s: 0 for s in STAGE_ORDER} for u in field_uids}
    tbd_wins = 0
    for _ in range(args.sims):
        bracket = random_bracket_with_byes(field_uids, seed_map, n_slots, n_byes, rng)
        reached = simulate_bracket(bracket, idx, matrices, weakest, rng)
        winner_is_entrant = False
        for u, stage in reached.items():
            counts[u][stage] += 1
            if stage == "W":
                winner_is_entrant = True
        if not winner_is_entrant:
            tbd_wins += 1
    probs = {}
    for u in field_uids:
        cum, run = {}, 0
        for s in reversed(STAGE_ORDER):
            run += counts[u][s]
            cum[s] = run / args.sims
        probs[u] = cum

    # anchors
    problems = []
    total = sum(probs[u]["W"] for u in field_uids)
    tbd_share = tbd_wins / args.sims
    if n_tbd == 0:
        if abs(total - 1.0) > 1e-6:
            problems.append(f"title probabilities sum to {total:.4f}")
    else:
        log(f"TBD placeholders ({n_tbd} slots) title share: {tbd_share:.2%} (entrants sum {total:.4f})")
        if abs((total + tbd_share) - 1.0) > 1e-6:
            problems.append(f"entrants + TBD title probabilities sum to {total + tbd_share:.4f}")
        if tbd_share > 0.25:
            problems.append(f"TBD placeholders hold {tbd_share:.1%} title probability (>25%)")
    bye_stage = STAGE_ORDER[min(start_idx + 1, len(STAGE_ORDER) - 1)]
    for u, s in seed_map.items():
        if s <= n_byes and probs[u][bye_stage] < 1.0 - 1e-9:
            problems.append(f"seed {s} ({names[u]}) has p_{bye_stage.lower()} {probs[u][bye_stage]:.3f}, expected 1 (bye)")
            break
    if seed_map:
        top = min(seed_map, key=seed_map.get)
        rank = sorted(field_uids, key=lambda u: -probs[u]["W"]).index(top) + 1
        if rank > 5:
            problems.append(f"top seed {names[top]} ranks {rank} by title probability")
    if any(np.isnan(v) for p in probs.values() for v in p.values()):
        problems.append("NaN in probabilities")
    log("anchors: " + ("PASS" if not problems else "FAIL " + str(problems)))
    if problems:
        raise SystemExit(f"anchors FAILED, refusing to write: {problems}")

    log(f"\n=== {title}: top 12 by P(title), {args.sims:,} sims, {source} ===")
    for i, u in enumerate(sorted(field_uids, key=lambda u: -probs[u]["W"])[:12], 1):
        sd = f"(#{seed_map[u]})" if u in seed_map else ""
        log(f"  {i:2d}. {names[u]:<26} {sd:<6} title {probs[u]['W']:6.1%}  final {probs[u]['F']:6.1%}  "
            f"QF {probs[u]['QF']:6.1%}")

    updated_at = datetime.now(timezone.utc).isoformat()
    rows = [{
        "tournament_id": tournament_id, "tournament_name": title, "year": year, "tour": tour,
        "surface": surface, "level": level, "draw_size": draw, "start_date": date0.strftime("%Y-%m-%d"),
        "player_id": u, "player_name": names[u], "official_id": official_ids.get(u),
        "seed": float(seed_map[u]) if u in seed_map else np.nan,
        "p_r64": round(probs[u]["R64"], 4), "p_r32": round(probs[u]["R32"], 4), "p_r16": round(probs[u]["R16"], 4),
        "p_qf": round(probs[u]["QF"], 4), "p_sf": round(probs[u]["SF"], 4), "p_f": round(probs[u]["F"], 4),
        "p_title": round(probs[u]["W"], 4),
        "field_status": f"{len(field_uids)}/{draw} entrants, {n_seeds} seeds, {n_tbd} tbd",
        "source": source, "ratings_as_of": ratings_as_of.strftime("%Y-%m-%d"), "updated_at": updated_at,
    } for u in field_uids]
    new = pd.DataFrame(rows).sort_values("p_title", ascending=False)

    out = Path(args.out)
    prev = None
    if not args.no_merge:
        # Fail closed: only "no table exists yet" falls back to this event
        # alone. A failed or malformed read raises before anything is written.
        prev = read_existing_parquet(out, PUBLIC_URL)
        if prev is None:
            log("no existing table to merge (not found); writing this event alone")
        else:
            log(f"merging with existing table: {len(prev):,} rows, events {sorted(prev['tournament_id'].unique())}")
    if prev is not None and len(prev):
        prev = prev[prev["tournament_id"] != tournament_id]
        new = pd.concat([prev, new], ignore_index=True)
    new, dropped = prune_started(new, as_of)
    if dropped:
        log(f"dropping started event(s) from the table: {dropped}")
    keep_ids = set(new["tournament_id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(out, index=False)
    log(f"wrote {out} ({len(new):,} rows, {new['tournament_id'].nunique()} event(s))")

    # Estimated draw: ONE representative bracket, from a seed fixed to this
    # event (not args.sims' rng, which the caller may vary) so republishing
    # the same field twice gives the same draw rather than a new random one
    # each time.
    draw_seed = (seed_key * 10 + 9) % (2**32) if args.field_file is not None else int(f"{args.year}{args.group}9") % (2**32)
    draw_rng = np.random.default_rng(draw_seed)
    draw_bracket = random_bracket_with_byes(field_uids, seed_map, n_slots, n_byes, draw_rng)
    draw_entry = {
        "tournament_id": tournament_id, "name": title, "year": year, "tour": tour,
        "generated_at": updated_at,
        "source": f"estimated - {source} field, seeding-consistent random bracket "
                  f"(not the real draw, which does not exist yet)",
        "slots": build_estimated_draw(draw_bracket, names, seed_map, n_slots),
    }
    draw_out = Path(args.out_draw)
    draw_payload = {"tournaments": [draw_entry]}
    if not args.no_merge:
        existing = read_existing_draw(draw_out, PUBLIC_DRAW_URL)
        if existing is None:
            log("no existing draw file to merge (not found); writing this event alone")
        else:
            # Fail closed on a malformed payload: a missing "tournaments" key
            # raises KeyError here (nothing catches it) rather than silently
            # becoming "zero other tournaments" and wiping every other
            # published draw on write.
            # Companions keep only events still in the pruned parquet, so an
            # event that has started leaves all three published files together.
            others = [t for t in existing["tournaments"]
                      if t.get("tournament_id") != tournament_id and t.get("tournament_id") in keep_ids]
            draw_payload = {"tournaments": others + [draw_entry]}
    draw_out.parent.mkdir(parents=True, exist_ok=True)
    draw_out.write_text(json.dumps(draw_payload, indent=1), encoding="utf-8")
    log(f"wrote {draw_out} ({len(draw_payload['tournaments'])} event(s))")

    pairwise_new = flatten_pairwise(matrices, field_uids, tour)
    pairwise_new.insert(0, "tournament_id", tournament_id)
    pw_out = Path(args.out_pairwise)
    pw_prev = None
    if not args.no_merge:
        pw_prev = read_existing_parquet(pw_out, PUBLIC_PAIRWISE_URL)
        if pw_prev is None:
            log("no existing pairwise table to merge (not found); writing this event alone")
    if pw_prev is not None and len(pw_prev):
        pw_prev = pw_prev[(pw_prev["tournament_id"] != tournament_id) & pw_prev["tournament_id"].isin(keep_ids)]
        pairwise_new = pd.concat([pw_prev, pairwise_new], ignore_index=True)
    pw_out.parent.mkdir(parents=True, exist_ok=True)
    pairwise_new.to_parquet(pw_out, index=False)
    log(f"wrote {pw_out} ({len(pairwise_new):,} rows, "
        f"{pairwise_new['tournament_id'].nunique()} event(s))")


if __name__ == "__main__":
    main()
