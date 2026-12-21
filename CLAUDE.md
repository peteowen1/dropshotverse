# CLAUDE.md — dropshotverse

Tennis: pre-match win probability, draw simulation, live in-match win
probability, ATP and WTA. Read `docs/HOME.md` first; `docs/NEXT-STEPS.md` is
the queue and `docs/DECISIONS.md` the log. Update both at the end of any
session that changes state.

## Shape of the repo

- **One git repo.** `dropshotdata/` is a plain directory, not a sub-repo.
  Commit from the root.
- Python 3.13 at `C:\Python313\python.exe`. No R in the pipeline.
- The live-path scripts resolve `dropshotdata/` from their own location via
  `scripts/_common.py` (`DD`, `SCRATCH`, `BLOG`, `RAW`), so they run from any
  checkout, including the Linux Actions runner. About 20 research scripts
  under `scripts/` and most of `tune_scratch/` still hard-code
  `C:\dev\dropshotverse\...`; use `_common` in anything new.
- Data and models are not in git. Three GitHub Releases carry them:
  `sackmann-archive` (raw CSVs), `model-inputs-2026-09` (Elo replays and
  the shipped model) and `tennismylife-archive` (daily source snapshot).
  `dropshotdata/docs/README.md` says how to fetch them.

## What runs where

| What | Where | Cadence |
|---|---|---|
| Daily ratings refresh: rebuilds `ratings.parquet` and the v7 files (`v7_ratings.parquet`, `v7_tourney_cpi.parquet`) and uploads them to R2 `tennis/` | `.github/workflows/ratings-refresh.yml` | daily, cron `0 6 * * *` (06:00 UTC) |
| Snapshot of the current tennismylife season to the `tennismylife-archive` Release | `.github/workflows/archive-tennismylife.yml` | daily, cron `20 5 * * *` (05:20 UTC) |
| Freshness alarm on the public R2 copy | `.github/workflows/check-freshness.yml` | hourly, cron `17 * * * *` |
| WTA event forecast upserted to `tennis/upcoming_predictions.parquet` | `.github/workflows/event-forecast.yml` | on dispatch, by hand |
| Live US Open projection (no schedule trigger; the ITG Worker dispatched it) | `.github/workflows/live-projection.yml` | idle: the US Open ended 2026-09-13 and the Worker dispatch expired 2026-09-16 |

The two laptop US Open tasks (`DropshotverseUSOpenLiveSim`,
`DropshotverseUSOpenCapture`) were disabled 2026-09-15. See `docs/HOME.md`
"What is live" (D-13, D-14).

## Key scripts (`dropshotdata/scripts/`)

- `simulate_usopen_live.py` — re-simulate from the live bracket; refuses to
  write if an anchor fails, so the site keeps the last good projection.
- `train_best_model.py` — the shipped XGBoost, end to end. `xgb_bt_rating.py`
  caches the 5-seed bag under `tune_scratch/xgb_bagged_model_cache_v2_setgame/`.
- `hierarchical_model.py` — the point model. By default it integrates the match
  probability over posterior epistemic and form variance (2D Gauss-Hermite,
  `p_match_posterior()`); `DSV_HIER_POSTERIOR_GH=0` restores the legacy point
  plug-in. Not shipped standalone (issue #1).
- `fetch_wta_upcoming.py` — calendar and entry lists for upcoming WTA events.
- `build_point_table.py` — the US Open point table, with coverage gates.
- `check_blog_data_freshness.py` — `--url` checks the published copy.
- `publish_archive_release.py`, `publish_model_inputs_release.py` — the Releases.

## Rules that have bitten here

- A check that prints FAIL and continues is not a check. Anchors gate the write.
- Assert coverage per column after every union; the point table once filled
  missing columns with `""` silently.
- The 2024-25 holdout is burnt. Screen on the 2022-23 tune window; 2026 was
  the one clean forward test and has been spent (D-10).
- Research scripts go in `dropshotdata/tune_scratch/`, their findings in a
  ticket under `.scratch/dropshot-tennis-engine/issues/`, and a two-line row
  in DECISIONS. Not essays in the hubs.
