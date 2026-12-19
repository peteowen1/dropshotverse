"""Ticket 29 follow-up: dropshotverse's equivalent of every other verse's
build_blog_data.R + build-blog-data.yml (torp/panna/bouncer all follow this
exact shape - see torpdata/scripts/build_blog_data.R and
torpdata/.github/workflows/build-blog-data.yml, read directly before writing
this, not guessed at). Same conventions on purpose: rounded, curated,
site-shaped parquet outputs in a local blog/ folder, `source` tagging so the
site can distinguish genuinely walk-forward predictions from anything
retrodictive, flat R2-ready filenames.

ONE REAL DIFFERENCE FROM THE OTHER VERSES, DELIBERATE: those verses'
workflow downloads SOURCE parquets from GitHub Releases (piggyback) before
aggregating - dropshotverse has no GitHub remote yet (checked: neither
dropshotverse nor dropshotdata has one configured), so there's no release to
download from. This script reads directly from the local artifacts that
already exist in this repo (elo_raw_ratings_full.parquet, the xgb-BT
machinery, etc.) instead of a source/ download step. Once dropshotverse gets
a GitHub remote and a piggyback-equivalent publish step, that gap can be
closed without changing this script's OUTPUT shape - only where it reads
from.

Outputs (written to blog/, ready for an R2 upload step once Cloudflare
credentials exist for this verse - see the draft
.github/workflows/build-blog-data.yml.template alongside this script):
  - ratings.parquet: latest snapshot, one row per active player (match in
    the last 52 weeks), overall/surface Elo + xgb-BT rating.
  - predictions.parquet: per-player stage-reaching + title probabilities
    for the 2026 US Open (both tours) - extensible to future tournaments
    by re-running with a different DATE0/entrants pair.

Does NOT include hier-derived ratings (serve/return split) - Pete's call:
"hier needs lots of work so let's not put that on the site yet."
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import _common
import bridge_tennismylife as bridge
import event_tables as et
import hierarchical_model as hm
import train_best_model as tbm
from simulate_tournament import DD, STAGE_ORDER
import simulate_tournament_updating as stu
from xgb_bt_rating import (AGE_DEFAULT, age_is_defaulted, build_h2h_dict,
                           build_pairwise_features_base, build_player_table,
                           load_age_table, prep_X_d, train_bagged_model)

SCRATCH = DD / "tune_scratch"
BLOG_DIR = DD / "blog"
PREDICTIONS_JSON = SCRATCH / "us_open_2026_predictions.json"
# The published live projection (simulate_usopen_live.py). Optional input: it
# carries the field as the bracket actually stood, which the locked
# pre-tournament file above cannot (issue #45).
LIVE_PREDICTIONS_PARQUET = BLOG_DIR / "live_predictions.parquet"
# Published upcoming tour-event forecasts (simulate_wta_event.py). Optional:
# ensures every main-draw player at an upcoming tour event gets a ratings row
# and carries through official_id (issue #43).
UPCOMING_PREDICTIONS_PARQUET = BLOG_DIR / "upcoming_predictions.parquet"
ELO_RAW = SCRATCH / "elo_raw_ratings_full.parquet"
REFERENCE_SURFACE = "Hard"   # most common surface tour-wide - the ratings.parquet BT context
REFERENCE_ROUND = "R32"      # neutral round, same convention xgb_bt_rating.py's own BT extraction uses


def log(m: str) -> None:
    print(m, flush=True)


RATINGS_POOL_SIZE = 150   # top-N by elo within the active pool - matches real ATP/WTA rankings page depth,
                          # and keeps the O(n^2) BT round-robin tractable (checked: n=459/385 unfiltered
                          # reached rank 300+ journeymen most fans wouldn't recognize, not a real "ratings page")


def build_active_pool(bridged_df: pd.DataFrame, tour: str, as_of: pd.Timestamp,
                      elo_path: str, top_n: int = RATINGS_POOL_SIZE,
                      must_include: set[str] | None = None,
                      include_zero_history: bool = True) -> list[str]:
    """Active = at least one tour-level match in the 52 weeks before as_of,
    capped to the top_n by current Elo BEFORE the O(n^2) BT round-robin.

    `must_include` unions in every player in the active Slam/tour-event draws
    so the blog's draw simulator never falls back to field-median imputation.
    When `include_zero_history` is True (issue #43), draw players with no
    recent archive matches (debutants, qualifiers, wildcards, or `NEW_` uids)
    are STILL admitted and rated from the default state with `n_matches = 0`,
    matching how `simulate_wta_event.py` already rates them.
    """
    window_start = as_of - pd.Timedelta(weeks=52)
    in_window = bridged_df[(bridged_df["tour"] == tour) &
                           (bridged_df["date"] >= window_start) & (bridged_df["date"] < as_of)]
    recent = in_window[in_window["level_file"] == "tour"]
    active = sorted(set(recent["winner_uid"]) | set(recent["loser_uid"]))

    extra: list[str] = []
    if must_include:
        if include_zero_history:
            extra = sorted(set(must_include))
        else:
            any_level = set(in_window["winner_uid"]) | set(in_window["loser_uid"])
            extra = sorted(set(must_include) & any_level)

    if len(active) <= top_n:
        return sorted(set(active) | set(extra))

    elo = _common.read_parquet_pushdown(
        elo_path,
        columns=["date", "tour", "level_file", "winner_uid", "loser_uid", "ro_winner", "ro_loser"],
        filters=[("tour", "==", tour), ("level_file", "==", "tour"), ("date", "<", as_of)],
    )
    elo_t = elo[(elo["tour"] == tour) & (elo["level_file"] == "tour") & (elo["date"] < as_of)]
    long_w = elo_t[["date", "winner_uid", "ro_winner"]].rename(columns={"winner_uid": "uid", "ro_winner": "ro"})
    long_l = elo_t[["date", "loser_uid", "ro_loser"]].rename(columns={"loser_uid": "uid", "ro_loser": "ro"})
    long_ro = pd.concat([long_w, long_l], ignore_index=True)
    long_ro = long_ro[long_ro["uid"].isin(active)].sort_values("date")
    latest_ro = long_ro.drop_duplicates(subset="uid", keep="last").set_index("uid")["ro"]
    ranked = latest_ro.reindex(active).fillna(1500.0).sort_values(ascending=False)
    return sorted(set(ranked.index[:top_n]) | set(extra))


def build_name_lookup(bridged_df: pd.DataFrame) -> dict[str, str]:
    """uid -> most-recently-seen name, both tours - real archive names
    occasionally vary in spelling across a career (see the accent/hyphenation
    variants found in parse_us_open_draws.py's crosswalk); latest-wins is the
    same convention every other "current state" lookup in this pipeline uses."""
    w = bridged_df[["date", "winner_uid", "winner_name"]].rename(
        columns={"winner_uid": "uid", "winner_name": "name"})
    l = bridged_df[["date", "loser_uid", "loser_name"]].rename(columns={"loser_uid": "uid", "loser_name": "name"})
    long_all = pd.concat([w, l], ignore_index=True).sort_values("date")
    return long_all.drop_duplicates(subset="uid", keep="last").set_index("uid")["name"].to_dict()


def _canonicalize_ids_from_frame(
    df: pd.DataFrame,
    *,
    canonicalize: bool = True,
) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Extract `{tour: set(uid)}` and `{uid: player_name}` from a predictions table.

    When `canonicalize` is True, any synthetic (`9e8+` or `NEW_`) uid whose
    `player_name` resolves to a real archive id via `bridge.canonicalize_uid`
    is mapped to its canonical archive uid (issue #45).
    """
    by_tour: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    if df is None or df.empty or "tour" not in df.columns or "player_id" not in df.columns:
        return by_tour, names
    has_name = "player_name" in df.columns
    maps_cache: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    for row in df.itertuples(index=False):
        tour = str(getattr(row, "tour", "")).strip().lower()
        uid = str(getattr(row, "player_id", "")).strip()
        if not tour or not uid or uid.lower() == "nan":
            continue
        pname = getattr(row, "player_name", None) if has_name else None
        if pd.isna(pname):
            pname = None
        if canonicalize and pname and bridge.is_synthetic_uid(uid):
            if tour not in maps_cache:
                maps_cache[tour] = (bridge.build_name_to_id(tour), bridge.build_loose_name_to_id(tour))
            n2i, l2i = maps_cache[tour]
            uid = bridge.canonicalize_uid(uid, str(pname), tour, name_to_id=n2i, loose=l2i)
        by_tour.setdefault(tour, set()).add(uid)
        if pname:
            names.setdefault(uid, str(pname))
    return by_tour, names


def draw_uids_by_tour(
    live_path=None,
    upcoming_path=None,
    *,
    canonicalize: bool = True,
) -> dict[str, set[str]]:
    """Who is actually in the tournaments this ratings table will be joined against.

    Unions:
      1. Locked pre-tournament predictions JSON (`PREDICTIONS_JSON`),
      2. Published live projection (`live_predictions.parquet`, optional, issue #45),
      3. Published upcoming tour-event forecasts (`upcoming_predictions.parquet`,
         optional, issue #43).
    """
    out: dict[str, set[str]] = {}
    if Path(PREDICTIONS_JSON).exists():
        with open(PREDICTIONS_JSON, encoding="utf-8") as f:
            raw = json.load(f)
        for tour, data in raw.items():
            t = str(tour).lower()
            names_map = data.get("names") or {}
            t_set = out.setdefault(t, set())
            n2i = l2i = None
            for uid in data.get("probs", {}):
                u = str(uid)
                if canonicalize and bridge.is_synthetic_uid(u):
                    pname = names_map.get(u)
                    if pname:
                        if n2i is None:
                            n2i = bridge.build_name_to_id(t)
                            l2i = bridge.build_loose_name_to_id(t)
                        u = bridge.canonicalize_uid(u, pname, t, name_to_id=n2i, loose=l2i)
                t_set.add(u)

    live_path = LIVE_PREDICTIONS_PARQUET if live_path is None else live_path
    if Path(live_path).exists():
        live_df = pd.read_parquet(live_path)
        live_by_tour, _ = _canonicalize_ids_from_frame(live_df, canonicalize=canonicalize)
        for tour, ids in live_by_tour.items():
            new = ids - out.setdefault(tour, set())
            if new:
                log(f"  [{tour}] {len(new)} player(s) in the live draw but not the locked field "
                    f"added to the ratings field")
            out[tour] |= ids

    upcoming_path = UPCOMING_PREDICTIONS_PARQUET if upcoming_path is None else upcoming_path
    if Path(upcoming_path).exists():
        up_df = pd.read_parquet(upcoming_path)
        up_by_tour = et.field_by_tour(up_df)
        if canonicalize and not up_df.empty:
            up_by_tour, _ = _canonicalize_ids_from_frame(up_df, canonicalize=True)
        for tour, ids in up_by_tour.items():
            new = ids - out.setdefault(tour, set())
            if new:
                log(f"  [{tour}] {len(new)} player(s) in upcoming tour events added to the ratings field")
            out[tour] |= ids
    return out


def _draw_extra_metadata(
    live_path=None,
    upcoming_path=None,
    *,
    canonicalize: bool = True,
) -> tuple[dict[str, str], dict[str, str]]:
    """Fallback display names and official tour IDs from live/upcoming tables."""
    fallback_names: dict[str, str] = {}
    official_ids: dict[str, str] = {}
    for path in (
        LIVE_PREDICTIONS_PARQUET if live_path is None else live_path,
        UPCOMING_PREDICTIONS_PARQUET if upcoming_path is None else upcoming_path,
    ):
        p = Path(path)
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        _, names_map = _canonicalize_ids_from_frame(df, canonicalize=canonicalize)
        fallback_names.update(names_map)
        raw_oid = et.official_id_map(df)
        if canonicalize and raw_oid and "tour" in df.columns and "player_name" in df.columns:
            maps_cache: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
            for row in df.itertuples(index=False):
                pid = str(getattr(row, "player_id", "")).strip()
                oid = raw_oid.get(pid)
                if not oid:
                    continue
                tour = str(getattr(row, "tour", "")).strip().lower()
                pname = getattr(row, "player_name", None)
                if bridge.is_synthetic_uid(pid) and pname and not pd.isna(pname):
                    if tour not in maps_cache:
                        maps_cache[tour] = (bridge.build_name_to_id(tour), bridge.build_loose_name_to_id(tour))
                    n2i, l2i = maps_cache[tour]
                    pid = bridge.canonicalize_uid(pid, str(pname), tour, name_to_id=n2i, loose=l2i)
                official_ids[pid] = oid
        else:
            official_ids.update(raw_oid)
    return fallback_names, official_ids


def build_match_counts(bridged_df: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, int]:
    """Total archive+bridge matches strictly before `as_of` per player uid."""
    prior = bridged_df[bridged_df["date"] < as_of]
    if prior.empty:
        return {}
    counts = pd.concat([prior["winner_uid"], prior["loser_uid"]], ignore_index=True).value_counts()
    return {str(uid): int(cnt) for uid, cnt in counts.items()}


def build_ratings_table(models: list, cat_levels: dict, playstyle_full: pd.DataFrame, age_table: pd.DataFrame,
                        bridged_df: pd.DataFrame, as_of: pd.Timestamp,
                        live_path=None, upcoming_path=None) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    name_lookup = build_name_lookup(bridged_df)
    fallback_names, official_ids = _draw_extra_metadata(live_path=live_path, upcoming_path=upcoming_path)
    match_counts = build_match_counts(bridged_df, as_of)
    draws = draw_uids_by_tour(live_path=live_path, upcoming_path=upcoming_path)
    rows = []
    pools: dict[str, list[str]] = {}
    for tour in ("atp", "wta"):
        log(f"  [{tour}] building active player pool...")
        draw = draws.get(tour, set())
        field_uids = build_active_pool(bridged_df, tour, as_of, str(SCRATCH / "elo_raw_ratings_full.parquet"),
                                       must_include=draw, include_zero_history=True)
        covered = len(draw & set(field_uids))
        zero_hist = [u for u in draw if match_counts.get(u, 0) == 0]
        log(f"  [{tour}] {len(field_uids)} players (top {RATINGS_POOL_SIZE} by elo, "
            f"plus active/upcoming draws: {covered}/{len(draw)} covered, "
            f"{len(zero_hist)} rated from default state)")
        if zero_hist:
            log(f"  [{tour}] NOTE: {len(zero_hist)} draw player(s) have 0 archive matches before "
                f"{as_of.date()} and are rated from default state (n_matches=0): "
                f"{', '.join(name_lookup.get(u, fallback_names.get(u, u)) for u in sorted(zero_hist)[:10])}")
        if field_uids:
            pools[tour] = field_uids

    # ONE replay for both tours. build_snapshots is a single pass over the
    # whole archive (both tours) that snapshots every key's field when it
    # reaches that key's date0; both tours share date0 = as_of, so one call
    # gives the same states as one call per tour, and saves a full 1.19M-row
    # replay (~32 s of the daily refresh, measured on run 39591374575).
    # Likewise one h2h build over the union of both pools: uids carry their
    # tour prefix, so the per-tour lookups are unchanged, and it reads the
    # Elo parquet twice instead of four times.
    snaps = stu.build_snapshots({f"{tour}:ratings": {"date0": as_of, "field_uids": field_uids}
                                 for tour, field_uids in pools.items()}, df=bridged_df) if pools else {}
    h2h = build_h2h_dict(set().union(*pools.values())) if pools else {}

    for tour, field_uids in pools.items():
        snap = snaps.get(f"{tour}:ratings", {})
        ptab = build_player_table(field_uids, tour, as_of, REFERENCE_SURFACE, snap, playstyle_full, age_table)

        best_of = 5 if tour == "atp" else 3
        log(f"  [{tour}] building BT round-robin ({len(field_uids)*(len(field_uids)-1):,} pairs)...")
        base, pairs_i, pairs_j = build_pairwise_features_base(field_uids, ptab, tour, REFERENCE_SURFACE, best_of,
                                                               "A", h2h, as_of)
        base["round"] = REFERENCE_ROUND
        X = prep_X_d(base, cat_levels)
        dmat = xgb.DMatrix(X, enable_categorical=True)
        preds = np.clip(np.mean([m.predict(dmat) for m in models], axis=0), 1e-9, 1 - 1e-9)
        L = pd.DataFrame({"i": pairs_i, "j": pairs_j, "logit": np.log(preds / (1 - preds))})
        Lp = L.pivot(index="i", columns="j", values="logit").reindex(index=field_uids, columns=field_uids).to_numpy()
        d = (Lp - Lp.T) / 2.0
        np.fill_diagonal(d, 0.0)
        bt_rating = {uid: float(np.nanmean(d[k, :])) for k, uid in enumerate(field_uids)}

        known = set(age_table.loc[age_table["date"] < as_of, "uid"])
        defaulted = [u for u in field_uids if u not in known]
        if defaulted:
            log(f"  [{tour}] {len(defaulted)} player(s) have no age in the archive; "
                f"publishing age as null, model still sees {AGE_DEFAULT}: "
                f"{[name_lookup.get(u, fallback_names.get(u, u)) for u in defaulted][:8]}")
        defaulted_set = set(defaulted)
        for uid in field_uids:
            rows.append({
                "player_id": uid,
                "player_name": name_lookup.get(uid, fallback_names.get(uid, uid)),
                "tour": tour,
                "elo_overall": round(float(ptab.loc[uid, "ro"]), 1),
                "bt_rating": round(bt_rating[uid], 2),
                "age": None if uid in defaulted_set else round(float(ptab.loc[uid, "age"]), 1),
                "n_matches": int(match_counts.get(uid, 0)),
                "official_id": official_ids.get(uid),
            })
    return pd.DataFrame(rows), draws


def build_predictions_table() -> pd.DataFrame:
    """Reuses simulate_us_open_2026.py's already-saved predictions rather
    than re-simulating - that script is the source of truth for HOW these
    numbers are produced (model choice, bracket sim, n_sims); this just
    reshapes its output into the curated blog schema."""
    with open(PREDICTIONS_JSON, encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for tour, data in raw.items():
        names, probs, bt, seed_map = data["names"], data["probs"], data["bt"], data["seed_map"]
        for uid, stage_probs in probs.items():
            rows.append({
                "tournament_id": "2026-usopen", "tournament_name": "US Open", "year": 2026, "tour": tour,
                "player_id": uid, "player_name": names.get(uid, uid),
                "seed": int(seed_map[uid]) if seed_map.get(uid) else None,
                "p_r64": round(stage_probs["R64"], 3), "p_r32": round(stage_probs["R32"], 3),
                "p_r16": round(stage_probs["R16"], 3), "p_qf": round(stage_probs["QF"], 3),
                "p_sf": round(stage_probs["SF"], 3), "p_f": round(stage_probs["F"], 3),
                "p_title": round(stage_probs["W"], 3),
                "bt_rating": round(bt.get(uid, 0.0), 2),
                "source": "locked",   # genuinely walk-forward: only uses data available as of date0
            })
    return pd.DataFrame(rows).sort_values(["tour", "p_title"], ascending=[True, False])


def check_ratings_anchors(
    ratings: pd.DataFrame,
    as_of: pd.Timestamp,
    required_uids: dict[str, set[str]] | None = None,
) -> None:
    """Structural anchors, decided before looking at the numbers. A FAIL refuses
    the write: publishing a wrong ratings table is worse than keeping the last
    good one (same rule as the live sim's anchors, 2026-09-06)."""
    problems = []
    per_tour = ratings["tour"].value_counts().to_dict()
    for tour in ("atp", "wta"):
        if per_tour.get(tour, 0) < 100:
            problems.append(f"{tour}: only {per_tour.get(tour, 0)} rows (expected >= 100)")
    if ratings["bt_rating"].isna().any() or ratings["elo_overall"].isna().any():
        problems.append("NaN in bt_rating or elo_overall")
    if ratings["elo_overall"].max() < 2200:
        problems.append(f"max elo_overall {ratings['elo_overall'].max():.0f} < 2200: the table is not the top of the tour")
    if required_uids:
        for tour, req in required_uids.items():
            if not req:
                continue
            present = set(ratings.loc[ratings["tour"] == tour, "player_id"])
            missing_req = sorted(req - present)
            if missing_req:
                problems.append(f"{tour}: {len(missing_req)} draw player(s) missing from ratings: {missing_req[:5]}")
    # Staleness is a WARNING, not a gate: the tour-level bridge legitimately
    # brings nothing for five to seven weeks between the Finals and January,
    # and the structural anchors below catch a genuinely empty or broken run.
    age_days = (pd.Timestamp.now(tz="UTC").tz_localize(None) - as_of).days
    if age_days > 21:
        log(f"  WARN: ratings_as_of {as_of.date()} is {age_days} days old; off-season, or the bridge is stuck")
    # Elo and BT must broadly agree: the top-10 by one should mostly be top-25 by the other
    for tour in ("atp", "wta"):
        t = ratings[ratings["tour"] == tour]
        top_elo = set(t.nlargest(10, "elo_overall")["player_id"])
        top_bt = set(t.nlargest(25, "bt_rating")["player_id"])
        if len(top_elo & top_bt) < 7:
            problems.append(f"{tour}: only {len(top_elo & top_bt)}/10 of the Elo top-10 are in the BT top-25")
    log("  anchors: " + ("PASS" if not problems else "FAIL " + str(problems)))
    if problems:
        raise SystemExit(f"ratings anchors FAILED, refusing to write: {problems}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings-only", action="store_true",
                    help="build ratings.parquet only; leave the LOCKED predictions.parquet untouched "
                         "(the daily refresh job, 2026-09-06)")
    args = ap.parse_args()
    BLOG_DIR.mkdir(parents=True, exist_ok=True)
    updated_at = datetime.now(timezone.utc).isoformat()

    # Check the inputs BEFORE the expensive work. Both are gitignored build
    # artifacts, not committed data, so a fresh checkout has neither and the
    # first symptom used to be a bare FileNotFoundError thrown after the model
    # had already been trained and the whole archive loaded.
    missing = [(p, how) for p, how in
               ((PREDICTIONS_JSON, "python simulate_us_open_2026.py"),
                (ELO_RAW, "python elo_raw_ratings_for_xgb.py"))
               if not p.exists()]
    if missing:
        lines = [f"  {p}\n      produce it with:  {how}" for p, how in missing]
        raise SystemExit("required input(s) not found:\n" + "\n".join(lines) +
                         "\n\nThese are generated artifacts kept out of git by .gitignore, so a "
                         "fresh checkout will not have them and neither will CI. Run the "
                         "producer(s) above first, or publish them as release assets the way "
                         "every other verse does.")

    log("training/loading model...")
    models, cat_levels, playstyle_full = train_bagged_model()

    log("building bridged archive (real archive + tennismylife gap-fill)...")
    bridged_raw = bridge.load_matches_with_bridge(hm)
    bridged_df, _ = hm.prepare(bridged_raw)
    as_of = bridged_df["date"].max()
    # FABLE-redteam-2026-09-07 F3: `as_of` is the CUTOFF, and every lookup below
    # filters `date < as_of`, so the most recent tournament (Sackmann and the
    # bridge date every match with the tournament's start date) is excluded from
    # the ratings that used to be labelled with that very date. The cutoff is
    # deliberate and unchanged; only the published label moves, to the last date
    # whose matches are actually in the table.
    included_through = bridged_df.loc[bridged_df["date"] < as_of, "date"].max()
    log(f"  ratings cutoff: {as_of.date()} (exclusive); last match date included: "
        f"{included_through.date()}")

    log("loading age table...")
    age_table = load_age_table()

    log("\n=== building ratings.parquet ===")
    ratings, draws = build_ratings_table(models, cat_levels, playstyle_full, age_table, bridged_df, as_of)
    # The last match date actually included, not the exclusive cutoff (F3). The
    # page shows THIS, not R2's Last-Modified.
    ratings["ratings_as_of"] = included_through.strftime("%Y-%m-%d")
    ratings["updated_at"] = updated_at
    check_ratings_anchors(ratings, included_through, required_uids=draws)
    ratings_path = BLOG_DIR / "ratings.parquet"
    ratings.to_parquet(ratings_path, compression="snappy")
    log(f"wrote {ratings_path} ({len(ratings):,} rows, as of {as_of.date()})")
    if args.ratings_only:
        log("--ratings-only: predictions.parquet left untouched")
        return

    log("\n=== building predictions.parquet ===")
    predictions = build_predictions_table()
    predictions["updated_at"] = updated_at
    predictions_path = BLOG_DIR / "predictions.parquet"
    predictions.to_parquet(predictions_path, compression="snappy")
    log(f"wrote {predictions_path} ({len(predictions):,} rows)")

    log("\n=== validate outputs (torp convention: required files must exist and be non-trivial) ===")
    for f, min_rows in ((ratings_path, 50), (predictions_path, 200)):
        if not f.exists():
            raise SystemExit(f"REQUIRED output {f} was not produced")
        n = len(pd.read_parquet(f))
        if n < min_rows:
            raise SystemExit(f"REQUIRED output {f} suspiciously small ({n} rows, expected >={min_rows})")
        log(f"  {f.name}: {n:,} rows OK")


if __name__ == "__main__":
    main()
