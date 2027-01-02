# dropshotverse - Decisions

> Work queue: [NEXT-STEPS.md](NEXT-STEPS.md) · Vault map: [HOME.md](HOME.md)
> Created 2026-09-05, back-filled from `.scratch/dropshot-tennis-engine/`.
> A row is the decision, the one fact that drove it, and a link to the evidence.

## Awaiting Pete

**D-4 - publish a "we match the market" claim?** Not yet, and this is a
recommendation rather than a question: the 0.00073 gap comes from a holdout
revealed a dozen times, and the 2026 forward test puts the honest gap at
0.0247 with the model right 38% of the time when it dissents
([issues/36](../.scratch/dropshot-tennis-engine/issues/36-forward-test-2026.md)).

## Made

**D-1 - canonical base archive.** Answered by D-11; issue #3 closed 2026-09-06.

**D-2 - the review gate.** Resolved 2026-09-06: PRs #8-#12 merged, each after
a Sonnet reviewer pass. `main` had received nothing since 2026-08-31.

**D-3 - machine memory.** Cleared 2026-09-06 without a reboot. The kills were
Claude Code's guard on tracked tasks, not the OS. Narrative in
[backlog/journal-2026-09-05.md](backlog/journal-2026-09-05.md).

**D-5 - 2026-08-27: the destination was revised on measured evidence, from
"beat the closing line" to "calibration parity with the market".** Ticket 10
measured the gap: surface-adjusted Elo trailed Pinnacle by 0.026 log-loss and,
where it disagreed with the market, was right only 40.5% of the time. Ingram's
published point-level model trailed FiveThirtyEight's Elo by 0.006, so a
point model of comparable quality would still have lost by a wide margin.

**D-6 - 2026-08-29: Pete reopened "beat the market" anyway,** explicitly, via
`/goal`. Eleven rounds of candidates followed; the gap closed from 0.0145 to
0.00073 on the holdout and WTA beat the market there (0.58779 vs 0.58852),
while ATP still trailed by 0.00214. Superseded by D-10 and the forward test.

**D-7 - 2026-08-31: the frozen Sackmann archive was published as a GitHub
Release.** Sackmann's repos went 404 on 2026-08-27 mid-project; the snapshot
existed as a single copy on one laptop until this.

**D-8 - 2026-08-31: WTA data may go on the ITG site.** Prompted by discovering
that `api.wtatennis.com` is open and unauthenticated, which overturned ticket
03's "WTA is walled" conclusion. ATP genuinely is walled (server-rendered
Sitecore, no client API); the asymmetry runs opposite to what the project
assumed for four days.

**D-9 - 2026-09-05: keep improving the model before running the 2026 forward
test.** Pete's call, a deliberate trade: more candidate rounds on a burnt
holdout with the unbiased measurement deferred. The forward test ran the next
day anyway once rounds 12-14 were exhausted.

**D-10 - 2026-09-05: the 2024-25 holdout is retired from candidate screening.**
Revealed at least a dozen times; 2026 was reserved as the final unbiased test
and has now been spent ([issues/36](../.scratch/dropshot-tennis-engine/issues/36-forward-test-2026.md)).

**D-11 - 2026-09-06: keep the frozen Sackmann archive as the historical base
and TML as the live bridge.** TML serves WTA only from 1990; the archive holds
61,840 tour-level WTA matches from 1968-1989, which the all-time GOAT list
needs. The crosswalk was never the gate. Detail:
[issues/39](../.scratch/dropshot-tennis-engine/issues/39-tml-depth-decides-issue-3.md),
[issues/38](../.scratch/dropshot-tennis-engine/issues/38-crosswalk-scoping.md).

**D-12 - 2026-09-06: issue #1's hier tail bug is not a live-pipeline problem;
`hier_logit_pwinner` stays.** On identical holdout rows the standalone model
gives the winner under 1% in 0.71% of matches, the shipped bag in 0.00%; and
dropping the feature costs +0.0092 log-loss on 5/5 paired folds. Tables on
[#1](https://github.com/peteowen1/dropshotverse/issues/1),
script `tune_scratch/screen_hier_contamination.py`.

**D-13 - 2026-09-06: the live projection publishes from GitHub Actions from
two Releases.** (Windows runner plus a junction at first; moved to Linux the
same evening once the live path resolved its own paths, PR #17: 2 min 45 s a
run at 1x billing against 5 min at 2x.) Windows because every script hard-codes
`C:\dev\dropshotverse\...` and a junction resolves it; the derived inputs
became the `model-inputs-2026-09` Release; the R2 token reused is the laptop's
(Pete's call over minting an R2-only one). Workflow header comments and
[#4](https://github.com/peteowen1/dropshotverse/issues/4) carry the detail.

**D-14 - 2026-09-06: the Actions producer is dispatched by the ITG Cloudflare
Worker when R2 goes stale, not by GitHub's cron.** GitHub fired the `*/30`
schedule once in two hours, and a Windows runner (billed 2x) every 30 minutes
is ~500 minutes a day against a 2,000-minute free month. The Worker's existing
`*/30` cron (all five free slots were taken, so it piggybacks) calls
`workflow_dispatch` only when `tennis/live_predictions.parquet` is >40 min
old and only until `TENNIS_LIVE_UNTIL`. Laptop stays primary through the
final. Needs a fine-grained PAT from Pete. inthegame-blog
`worker/src/index.js`, `maybeTriggerTennisProjection`.

**D-15 - 2026-09-07: bookmaker prices are a BENCHMARK ONLY and never a model
input. Pete's call, on product grounds, and it closes W1.** The measurement was
run first and is recorded in
[plans/validation-charter.md](plans/validation-charter.md): blending the price
in beats the model in 6 of 6 years and beats the market in 6 of 6, by 0.0049
and 0.0040, at a fitted weight of 0.52. It is a real gain and it is rejected
anyway, because at w=0.52 roughly half of every number the site published
would be the bookmaker's opinion carrying our name. Pete: "I don't want to use
bookmakers odds at all in our model."

Consequences to hold onto:

- `raw/odds/` stays exactly where it is and keeps doing the one job it has:
  the benchmark in the walk-forward scorecard. Nothing to delete.
- The project goal (D-5) is calibration parity with the market. The scorecard
  says the model is **0.0008** behind the bookmaker average across seven
  years, reached on its own features. That is the honest statement of parity,
  and it is a better story than a blend would have been.
- Do not reopen W1 as an accuracy question. It was not rejected for being too
  small; it was rejected for what it would make the published number mean.
  New evidence about its size does not bear on that.

## Standing corrections

- **`slot` in the entrants files is not draw position** (2/128 agreement with
  the real draw). Building a bracket on it produces a completely wrong result
  that still looks plausible.
- **Ticket 01's "TennisMyLife's manifest has 49 ATP challenger files and zero
  WTA" is wrong**, and shaped scope from 2026-08-27 to 2026-09-06. TML serves
  WTA for every year from 1990; `bridge_tennismylife.py` had been pulling
  `2026_wta.csv` the whole time. The real limitation is no WTA *before* 1990.
- Two more (the RESUME log is stale from round 11; the archive does not end at
  Roland Garros) live in [HOME.md](HOME.md), where a cold session reads them.
- **D-16 (2026-09-07)** - `p_set_from_state` decided a 6-6 set by playing a
  thirteenth game and then applying the tiebreak on top, an error up to 0.42.
  Fixed. It was invisible to the equal-players anchor (both halves give 0.5)
  and had been documented in the code as a convention difference rather than a
  bug; the recursion now agrees with `hm.p_match` at the opening boundary to
  machine precision. Nothing published was affected - the live path does not
  reach this module on `dev`. Evidence and re-measured arms:
  `docs/plans/validation-charter.md`.
- **D-17 (2026-09-07)** - The point tape's set-ending row carries the new set
  count AND the finished set's game score at once (match 1101 point 70: sets
  1-0, games 6-4). 1,410 points, 1.58% of the tape, sat on such a row and were
  being scored as a set in progress. Fixed in the screen; every in-match number
  measured before this is void. Arm C: log-loss 0.53106 -> 0.48286.
- **D-18 (2026-09-07)** - Ship arm C (seed the in-match recursion from the
  model's pre-match number), not arm D (temperature on top). Arm D clears the
  headline bar on the corrected tape but fails its own anchor D3: the men's and
  women's temperatures are 1.209 and 1.458, a spread of 0.248 against a 0.15
  bar, so a single temperature is not what the data contains. Late rounds
  independently still prefer C. Evidence:
  `docs/plans/validation-charter.md`.
- **D-19 (2026-09-07)** - The point tape's state columns are post-point while
  `PointServer` is pre-point; the screen was pairing them. Now scored from the
  state as each point began. Two consequences: the serve was wrong on every
  game-ending point, and anchor C3 was vacuous (a post-point final state is the
  finished match, so it returned 1.0 and reported 100% for any model). C3 now
  reads 99.1%. Headline numbers barely moved; all conclusions stand.
- **D-20 (2026-09-07, CLOSED same day)** - The in-match recursion worked at
  GAME granularity while the data was point level: 84.6% of points carried a
  within-game score the model never saw, and 40-0 up on serve read the same as
  0-40 down. Added `p_game_from_state` and `p_tiebreak_from_state`, threaded
  through as arguments defaulting to 0-0 so every existing caller is
  bit-identical. Aggregate barely moved (arm C log-loss 0.48467 -> 0.48310);
  the median per-point change went from 0.0000 to 0.0109, which is the actual
  point. Evidence: `docs/plans/validation-charter.md`.
- **D-21 (2026-09-07)** - In-match seeding merged to `main` (PR #31, 8 commits,
  +1434/-76). `--live-score` is OFF in both producers, so the code is live and
  inert; the three-item switch-on checklist is in NEXT-STEPS. Five review
  rounds each returned a finding; all six defects were pre-existing and none
  had ever published a wrong number, because the live path did not reach
  `ticket09_live_modes` until this branch wired it in.
- **D-22 (2026-09-07, CLOSED same day)** - This repo had NO CI. `gh pr checks` reports
  none, so the "verify CI conclusion" step of the review gate is vacuous here
  and #31 merged on local verification alone. A workflow running
  `dropshotdata/tune_scratch/test_inmatch_seeding.py` on pull requests now
  gives the gate something real to check: `.github/workflows/tests.yml`. The
  suite was made offline and deterministic first (a checked-in feed fixture
  instead of a live fetch), so a red run means the maths changed rather than
  that a tournament ended. A second job fails the build if either producer
  passes `--live-score`, since the working tree is production and turning it on
  by accident would publish within 30 minutes.
- **D-23 (2026-09-07)** - `fetch_wta_upcoming.calendar` requested one page of
  100 and stopped, so a full-year window returned 100 of 523 tournaments,
  ending on 2 March. Every event after early March was invisible, including
  Beijing. The entry-list fetch does not go through `calendar()`, which is why
  nothing looked wrong. Found by dry-running the forecast 16 days early rather
  than on the day. It now pages and refuses a calendar shorter than the
  endpoint's reported `totalElements`.
- **D-24 (2026-09-07)** - The truncation guard added in D-23 was dead code. It
  read `totalElements`, which this endpoint does not send: the response has two
  top-level keys, `pageInfo` and `content`, and the count is
  `pageInfo.numEntries`. So the comparison never ran while the docstring
  claimed silent truncation was impossible. Now reads the right field, raises
  when the count is absent as well as when it is short, and both paths are
  exercised rather than asserted. A check that cannot fail is worse than no
  check, because it stops anyone looking.
- **D-25 (2026-09-07)** - Pre-paging runs cached a whole window under one key
  holding only its first page, and `simulate_wta_event.py` globs that directory
  with `cal_*.json`, so a fixed fetch could still be undone by a stale file.
  The glob is now `cal_*_p*.json`, `calendar()` deletes a same-window
  single-page cache when it pages, and the two on disk were removed.
- **D-26 (2026-09-07)** - W3 sized and it is real. `build_player_table`
  computes `weeks_since_last` once from DATE0 and the simulator reuses it for
  every round, so the model is fed the pre-tournament layoff gap at the final.
  From round two on both players have just played, so the true
  `weeks_since_last_diff` is ~0. Zeroing it moves published probabilities by
  mean 0.023 (ATP) and 0.018 (WTA) over the whole field, p99 ~0.17, max 0.25.
  **Worth fixing, but not mid-event**: restricted to the 12 players still alive
  the effect falls to 0.012 (ATP) and 0.006 (WTA), because the extreme layoffs
  have been eliminated. The value is largest at the START of a draw, so the fix
  belongs before Beijing (2026-09-30), not during a US Open that is nearly
  over. Evidence: `tune_scratch/screen_w3_frozen_layoff.py`.
- **D-27 (2026-09-07)** - W3 and W5 interact, which neither ticket said.
  `weeks_since_last` defaults to **52.0** for a player with no Elo history, so
  a debutant is indistinguishable from someone a year injured and carries a
  ~50-week difference against every opponent. Three ATP and one WTA entrant hit
  this. Any W3 fix should decide the debutant case explicitly rather than
  inheriting 52.0.
- **D-28 (2026-09-07)** - `fatigue_diff` is hard-coded to 0.0 in
  `xgb_bt_rating.py:400` for every simulated match. For a 128 draw with no byes
  that is exactly right, since both players have played the same number of
  matches. It is NOT right for a draw with byes: Beijing is 96 into 128 slots
  with 32 byes, so in the round after the byes a seed meets someone who has
  played a match and the true difference is -1. Untested, and it reaches the
  WTA event forecaster rather than the US Open path.
- **D-36 (2026-09-07)** - Data-source survey, after Sackmann's repos died. What
  is free and current, probed rather than assumed (~25 endpoints, 5 providers):
  **ESPN** is live and has the US Open (239 matches a draw, scores and set
  lines) but NO serve statistics and NO point-by-point - its `plays` resource
  returns `count: 0`. **The WTA API** is live and real (18,787 tournaments,
  36,138 players, `/tournaments/{id}/{year}/matches` works) but is scores only.
  **atptour.com** is 403 behind Cloudflare. **Sofascore** is 403.
  **tennismylife** is the only tour-wide source with serve stats and lags 8-14
  days - it had no US Open at all on 2026-09-07, mid-tournament.
- **D-37 (2026-09-07)** - The slam feeds are the richest free tennis data
  available and we were using one fortnight of one of them. The US Open's
  `slamtracker/history` answers for **2022 through 2026**, Wimbledon for
  2025-2026, on the same path shape. Roland Garros has nothing on that shape;
  the Australian Open returns a 200 HTML page for every path, which is a soft
  404 and which I briefly mistook for a hit. The payload is richer than the
  match archive: serve speed, serve width and depth, return depth, kick height,
  rally count, distance run and shot type, per point. Backfilling the US Open
  2022-25 takes ~89k points to roughly 450k, which is what makes WTA
  calibration measurable at all - on one event 88% of the between-player spread
  was sampling noise (D-35).
- **D-38 (2026-09-07)** - tennismylife is archived daily to its own Release
  (`.github/workflows/archive-tennismylife.yml`). It was the only tour-wide
  source of serve statistics we have, fetched live on every run, with no copy
  kept anywhere - the identical exposure that made Sackmann's 404 a crisis in
  August. Latest plus dated copies, so a bad upstream day can be stepped back
  from. An empty or schema-changed response FAILS the job; mere staleness only
  warns, because 8-14 days behind is this source's normal.
- **D-39 (2026-09-07)** - The capturer takes `--slam` and handles Wimbledon,
  which serves the point tape but 403s `eventDays.json`, `seeds`, live scores,
  `insight` and `match_stats`. It cannot be enumerated the way the US Open is,
  so it falls back to the draw feeds: MS and LS give 254 decided singles
  matches. `enumerate_via` in SLAMS records which host does what, because it is
  a fact about each site rather than a preference.
- **D-40 (2026-09-09)** - Pete asked why Zverev had the 3rd-highest BT on the
  site yet was title favourite. BT is the row mean of the published pairwise
  matrix and matched it (2.23 vs 2.17), so the column was right; the model
  underneath was not. Walking ONE row (Shelton 92% vs Khachanov, Zverev 85%)
  found two broken inputs. (1) The point model's surface offset was half a
  form rating: `inflate()` gave kappa and mu the same weekly noise, so the
  Kalman split sent 50% of every match to the surface term, and nine August
  wins moved Shelton's hard-court serve+return 0.7 point-logits (94.5% vs
  Zverev; Elo said 62%). (2) `rs` was a residual against overall Elo, not a
  surface rating (Alcaraz 1609 on hard, Musetti 1160; corr with `ro` 0.26).
  Probes: `tune_scratch/probe_zverev_shelton.py`, `probe_hier_trace.py`.
- **D-41 (2026-09-09)** - Fix (1) shipped: `DSV_SURF_RW_SCALE`, default 0.0
  (surface offsets get no process noise; a surface tendency is a trait).
  Swept 1.0/0.3/0.1/0.0 on 2022-23 under the frozen v25 params: point-model
  log-loss 0.745 -> 0.698, ECE 0.140 -> 0.120, monotone. Through XGBoost the
  aggregate is unchanged (paired t -0.3, n=9,711) but the 43 rows it moves
  >10 pts go 0.650 -> 0.600. Anchors after: Shelton 75% vs Zverev (was 94.5%),
  Alcaraz 71% vs Shelton (was 42%), Djokovic 78% vs Khachanov (was 52%).
  Answers queue item 7's "would a fixed hier make a better feature": in the
  tail, yes; in aggregate, no. `tune_scratch/sweep_surf_rw_v25.log`,
  `compare_input_fixes.py`.
- **D-42 (2026-09-09)** - Fix (2) shipped ON PETE'S CALL against the tune
  window: `rs` now updates against its own expectation
  (`DSV_SURFACE_OWN_EXPECTATION`, default 1; corr with `ro` 0.91). Retrained
  XGBoost scores +0.0012 log-loss WORSE on 2022-23 (paired t +1.7), because
  the old column was signal as a surface RESIDUAL even though it was noise as
  a rating, and the corrected one is near-collinear with overall Elo. Closes
  queue item 6. If it is ever revisited, the candidate is both columns
  (rating and residual), not a choice between them. Legacy parquet kept as
  `elo_raw_ratings_full.LEGACY_SURFACE_RESIDUAL.parquet`, legacy bag as
  `xgb_bagged_model_cache_v2_setgame.LEGACY_2026-09-09`.
- **D-43 (2026-09-09)** - Cut over mid-tournament at 22:27 AEST, between two
  runs of the 30-minute task, in one pass: parquet, bag, default, and the
  snapshot-cache key now carries the knob (`_s0`) so a stale replay cannot be
  served. Live sim rerun by hand: anchors pass; Zverev title 38.2% -> 44.6%,
  Shelton 38.2% -> 34.4%; Zverev's BT rank 9th -> 3rd. Before/after:
  `tune_scratch/compare_bt_before_after.py`. The model-inputs Release
  (`model-inputs-2026-09`) was republished at 22:50 AEST with the fixed
  parquet and the retrained bag, so the Actions backup and the daily ratings
  refresh run the same vintage as the laptop. Feature importance of the new
  bag on 2022-23 (mean |SHAP| share): game Elo 21%, surface Elo 19%,
  point-model prob 13%, age 10%, overall Elo 3%. The corrected surface column
  has taken over overall Elo's role, as D-42 predicted.
  `tune_scratch/importance_new_bag.py`.
- **D-44 (2026-09-09)** - Why Fils and Jodar sit level with Zverev in BT when
  Elo has him 50-70 points clear: `age_diff`, worth -0.2 logits to Zverev
  against every 20-year-old (Fils +0.15, Jodar +0.22, Zverev -0.06, Djokovic
  -0.34 mean over the field). Ablated: dropping age costs +0.0006 log-loss on
  2022-23 (paired t +1.3, n=9,711). **Age stays.** BT is a forecast of the next
  match, not a ranking of who has been best; if the site wants the latter it is
  a different column. `tune_scratch/probe_zverev_fils.py`, `cmp_noage.log`.
- **D-45 (2026-09-09)** - Both surface columns (corrected rating + legacy
  residual, corr 0.48) tested: -0.0003 vs production (t -1.1), a quarter of
  what D-42's swap cost, inside noise. **Not shipped.** `cmp_resid.log`.
- **D-46 (2026-09-09)** - W3 sized on the real pre-tournament ATP field with
  the fix behind `DSV_W3_LAYOFF_FIX` (zero `weeks_since_last_diff` from round
  two on): pairwise odds move 0.03 mean / 0.25 max per round; Alcaraz's title
  odds 38.4% -> 60.4% because his 20-week gap was charged seven times. D-26's
  0.023 mean understated it because it was measured mid-event. **Flip before
  Beijing, not during the final.** Debutant 52.0 default (D-27) still
  unresolved, 2 players in the field. `tune_scratch/size_w3_layoff_fix.py`.
- **D-47 (2026-09-10)** - W3 flipped ON at 00:05 AEST, Pete's call: Alcaraz
  was out and the page is unannounced. Debutants now carry
  `weeks_since_last = NaN` into the model instead of 52.0, and the training
  table keeps debut rows (1,649 in 1995-2023; debutants win 20%) so XGBoost
  learns the missing-value direction rather than taking an unlearned default.
  On its own the debut change was a no-op: the rows were re-dropped by the
  playstyle merge. That led to D-48.
- **D-48 (2026-09-10)** - **29% of tour matches were never in the training
  table.** `hierarchical_model.py`'s eval export was gated on `has_points`
  because it was written to SCORE the point model, and `train_best_model.py`
  reads the same export to build XGBoost's features. Plus 6% more dropped for
  missing serve/return form. Pete had not been told; nobody had thought of it
  as a filter. With `DSV_KEEP_ALL=1` (now default) every tour row is exported
  and missing values stay NaN: 153,387 training rows instead of 102,351, and
  on the common 2022-23 rows the retrained model is -0.0013 log-loss (paired
  t -3.1, n=9,711), the largest real gain of the two sessions. The eval set
  is now the full 10,891 tour rows, not the 9,711 with stats.
- **D-49 (2026-09-10)** - Pete's rust feature: `recent_load_diff`, the
  difference in each player's sum over prior matches of exp(-days_ago/21),
  every level of event, decayed inside a draw by exp(-2k/21) at round k so
  only the pre-event gap survives. Alcaraz minus Zverev at this US Open:
  2.7, 2.5, 2.3, 2.1 over rounds one to four. Flat in aggregate (+0.4 t vs
  keep-all) and -0.003 on the 638 rows where one player had not played in
  two weeks (t -1.7). Shipped with D-48 as the same retrain, on the mechanism
  and the slice, not the aggregate. `tune_scratch/rust_feature_example.py`.
- **D-50 (2026-09-10)** - Second cutover at 00:05 AEST: bag retrained on
  164,278 rows with keep-all, debuts, rust, the surface fix and scale 0.0,
  swapped in under the canonical name (previous bag kept as
  `.LEGACY_2026-09-09b`). The 00:04 task run started inside the swap window
  and failed on the feature mismatch, published nothing, and was replaced by
  a hand run. Live odds for the six players left moved under a point, since
  all of them have played within two weeks.
- **D-51 (2026-09-15)** - The 2026-09-14 08:00 scheduled rescore failed before
  it could settle C vs D: the completed 688-match tape's serve-point win rate
  had drifted from the mid-tournament `SERVE_BASE` constant in
  `inmatch_seeding.py` by 0.0012 (ATP) and 0.0057 (WTA, worse but unreported -
  the check raises on the first tour it hits). Refreshed `SERVE_BASE` from the
  full 106,589-point final tape (atp 0.610918, wta 0.575873) and re-ran.
  Result reverses D-18: on the robustness split (T fit on 41,460 round 1-3
  points, scored on 5,971 round 4-7 points - up from the 7 matches D-18 was
  decided on), arm D now beats arm C on late rounds, ECE 0.0940 vs 0.1015 and
  log-loss 0.54332 vs 0.55129, same 0.694 accuracy. Arm D still fails its own
  anchor D3 in the cross-fit-by-tour form (ATP T=1.095, WTA T=1.365, spread
  0.270 against a 0.15 bar) - the two tours want different temperatures, so a
  single recalibration is not honest either way. **C vs D is open again, not
  settled**; `--live-score` stays off regardless, so nothing published is
  affected. `dropshotdata/raw/usopen/rescore.log`.
- **D-52 (2026-09-15)** - PR #34 was NOT merged; the NEXT-STEPS entry saying it
  was "unblocked, ready to merge" was wrong. Low-effort review caught it: the
  PR's base is `dev`, not `main`, and `dev` has diverged since the branch was
  cut 2026-09-07 - GitHub now reports it `CONFLICTING`. The W3 layoff half of
  the PR is also superseded: D-46/D-47 shipped `DSV_W3_LAYOFF_FIX` (env-var
  gated) directly to `dev` on 2026-09-10, a different mechanism than this
  PR's `round_aware`/`first_round`/`IN_EVENT_WEEKS`, none of which exist in
  current `dev`. The one thing PR #34 has that `dev` still lacks: the D-28
  fatigue/bye fix (`fatigue_diff` hardcoded 0.0 in `xgb_bt_rating.py:429`,
  wrong once Beijing's 96-into-128 draw with byes is simulated). That piece
  needs re-implementing against current `dev`; PR #34 itself should be closed,
  not rebased - too much of it targets code that no longer exists.
- **D-53 (2026-09-15)** - Re-implemented the D-28 fatigue/bye fix fresh against
  current `dev` (not rebased from PR #34's stale branch). `build_round_pred_matrices`
  takes an optional `first_round: dict[str, int] | None`, default `None`;
  when given, `fatigue_diff` becomes `max(k-fr_i,0) - max(k-fr_j,0)` per round
  instead of the flat 0.0 `build_pairwise_features_base` sets. Default `None`
  means every existing caller (including the locked `simulate_us_open_2026.py`
  and `simulate_usopen_live.py`, both 128 draws with no byes) is untouched by
  construction - no `round_aware` flag needed this time, unlike PR #34's
  approach. `simulate_wta_event.py` now computes `first_round` from
  `seed_map`/`n_byes` (seed <= n_byes has a bye) only when `n_seeds >= n_byes`,
  same guard as PR #34 had, for the same reason: below that (today's Beijing
  field, 76/96 entrants, 0 seeds) `random_bracket_with_byes` redraws the
  leftover byes every simulation, so no fixed uid->round map is honest.
  8 anchors in `tune_scratch/test_w3_fatigue_bye.py`, all passing; a bye is a
  permanent one-match deficit for the rest of the draw, not something that
  "catches up" (differs from my first draft of the test, which assumed the
  latter). Not committed; PR #34 still open, recommended to close.
- **D-54 (2026-09-15)** - Queue item 2 (verify per-year backfill coverage)
  found the 2022-23 US Open backfill is NOT usable by `build_point_table.py`'s
  current logic. Checked the raw feed directly rather than the parsed table:
  `history.*.json` for 2022 and 2023 genuinely has no `P1SetsWon`/`P2SetsWon`
  keys at all (confirmed on 1101 both years) - the tape schema itself changed,
  it is not a capture bug. `build_point_table.py`'s A1 replay check compares
  counted `SetWinner` rows against the running `P1SetsWon`/`P2SetsWon` total,
  which is always "0" (missing key -> filled empty -> 0) for these years, so
  almost every match fails A1: only 47/946 (2022) and 61/963 (2023) match
  directories even parse, versus 568/899 (2024) and 632/944 (2025). Of the
  handful that DO pass, it is only because they happen to have zero
  `SetWinner` rows too - coincidence, not validation. 2024 and 2025 have the
  field and pass cleanly (492 singles matches each, 100% column coverage).
  **Net: only 2024-2026 (3 years) are usable as they stand, not the 5 the
  shrink-factor work (D-42) wants.** Fixing 2022-23 would mean deriving sets
  won from a different field (`SetTrack`, unexplored) or from `GameWinner`
  transitions - the latter is the exact approach this file's own docstring
  says already failed once (99/597 matches wrong) for an unrelated reason.
  **Not attempted without Pete's steer** - this changes the validated A1
  anchor, which has bitten this repo before. `tune_scratch/check_backfill_year_coverage.py`.
- **D-55 (2026-09-15)** - Pete's call on D-54: build the fix. It is NOT the
  approach that already failed once (that derived SetWinner itself from
  GameWinner replay). SetWinner is already a tape-provided field, 100%
  populated in 2022-23 same as every other year - only the RUNNING TOTAL A1
  checks it against is missing. Replaced that check with an independent one
  using columns that ARE present: every point where SetWinner fires must show
  a legal completed-set game score (`P1GamesWon`/`P2GamesWon`, e.g. 6-4 or
  7-6), and the match's final tally must respect best-of (no player credited
  with a 3rd/2nd set once already beaten). Result: 733/946 (2022) and 754/963
  (2023) match directories now pass with ZERO anchor failures, 512 and 514
  singles matches recovered - comparable to 2024's 492 and 2025's 492, not
  the 47/61 the missing-field check left. A3 passes cleanly on both (60.3%,
  59.8%). Sanity-checked the derived set-tally distribution before trusting
  it: every value is a legal tennis outcome for a best-of-3 or best-of-5
  mix (2-0/2-1/0-2/1-2 for women's, 3-0/3-1/3-2 and reverses for men's, plus
  plausible retirement tallies like 1-0/0-0), no player ever shown beating
  their own win threshold twice. Wrote `usopen_2022_points.parquet` and
  `usopen_2023_points.parquet` (gitignored, regenerate via
  `tune_scratch/build_point_table_legacy_years.py`). **All 5 backfill years
  (2022-2026) are now usable; queue item 3 (shrink-factor re-estimate) is
  unblocked.**
- **D-56 (2026-09-15)** - Found while building a player-identity crosswalk for
  the shrink-factor comparison (D-55 follow-up), NOT specific to the backfill:
  the shared `event = match_id[0]` convention (`build_point_table.py` and
  every year built the same way) only reliably means "1=men's singles,
  2=women's singles" for 4-DIGIT (main-draw) match ids. 5-digit ids
  (qualifying rounds) do not follow it - confirmed concretely: ATP men (B.
  Nakashima, A. Michelsen, N. Basavareddy) appear under `event="2"` ids like
  `21109`, and WTA women (L. Noskova) appear under `event="1"` ids like
  `12113`. This affects the LIVE 2026 pipeline too, not just the backfill -
  the 2026 rescore log's own A1 failure list includes a 5-digit id (`12111`).
  Worked around here by excluding 5-digit ids from the crosswalk rather than
  fixing the convention. **Filed as its own NEXT-STEPS item, not folded into
  this one** - it is a production-path data-quality gap (could mean
  qualifying-round points are misattributed to the wrong tour wherever
  `event.isin(["1","2"])` is trusted) and deserves separate investigation.
- **D-57 (2026-09-15)** - While checking D-56 for real damage: the live 2026
  tape's tour_avg (used both for D-51's `SERVE_BASE` and its own drift check
  in `screen_inmatch_seeded.py`) was computed over ALL 688 matches, not the
  254 main-draw ones. 5-character match ids (qualifying/doubles/juniors,
  `rescore_after_final.py`'s `round_coverage()` already knew this) are real
  contamination, not just a weaker-player population: confirmed men's names
  under a "2" (women's) 5-char id and vice versa. Sized on the live tape:
  ATP main-draw-only serve rate is 0.627564 vs the blended 0.610918 D-51
  used - a real 0.017 shift, ATP was clean the day of; WTA barely moves
  (0.578741 vs 0.575873). Fixed both `SERVE_BASE` and the drift check to use
  main-draw-only (`match_id` length 4) points, consistently. **Re-ran the
  rescore: C vs D is UNCHANGED** (late rounds: C ECE 0.1014/LL 0.55213, D ECE
  0.0950/LL 0.54376, both within noise of D-51's numbers) - the seeding solve
  only uses `SERVE_BASE` as a symmetric centre, so a pairwise comparison is
  insensitive to it. D-51's conclusion (C vs D reopened, not settled) stands.
  The actual C/D scoring itself was never contaminated - it already only
  scores matches with a live-draw pre-match number, which qualifying/doubles
  never have. Only the drift-check constant was off. `docs/DECISIONS.md`
  entries reference the corrected constant from here on. **Audited every
  reader of `usopen_2026_points.parquet`** (D-56's open question): only one
  more had the same bug, `inmatch_wp_calibration.py` (ticket 09's original
  arm A/B comparison, superseded by the later arm C/D work and not on the
  active decision path, but still fixed the same way - it had no protective
  gate at all, unlike `screen_inmatch_seeded.py`, since it scores every
  match with a `MatchWinner` rather than only ones with a live-draw
  pre-match number). `screen_inmatch_recalibrated.py` reads
  `screen_inmatch_seeded.py`'s already-filtered output, so it was never at
  risk. `build_point_table.py` itself still writes qualifying/doubles rows
  into the tape undifferentiated - that is the root cause, not fixed, but
  every current consumer now filters around it consistently.
- **D-58 (2026-09-15)** - Root cause fixed. `build_point_table.py` and
  `tune_scratch/build_point_table_legacy_years.py` now filter to 4-character
  (main-draw) match ids before writing, so `usopen_<year>_points.parquet`
  ships pre-filtered and a future script doesn't need to know the D-56/D-57
  gotcha to avoid it. Regenerated all 5 years: 2022 46,678 pts/252 matches,
  2023 44,939/253, 2024 44,783/253, 2025 45,037/248, 2026 47,431/254 - each
  within 0-2 of the expected 254 (127+127), the small shortfall being
  ordinary retirement/no-real-points attrition already excluded upstream.
  Re-ran the full rescore end to end: numbers match the pre-fix run exactly
  (C late rounds ECE 0.1014/LL 0.55213, D 0.0950/0.54376) and
  `inmatch_wp_calibration.py` now reports "0 qualifying/doubles/junior
  matches excluded" - confirms this was a true no-op for every current
  consumer, purely closing the gap for whoever reads the file next.
- **D-59 (2026-09-15)** - Pete asked whether the crosswalk works for the top 20;
  it didn't - `resolve_usopen_player_names.py`'s archive-wide match had real
  collisions on top players, not just journeymen: Casper Ruud vs his father
  Christian Ruud (ATP, 1980s-90s), Tommy Paul vs an unrelated Todd Paul, Ben
  Shelton vs his father Bryan Shelton (also a former pro) - a name-only match
  across 50+ years of archive can't tell them apart. Fixed in
  `resolve_usopen_player_names_v2.py` by restricting candidates to players who
  actually appear in THAT year's US Open (from the archive's own match rows) -
  the retired namesakes were never in the 2022-2025 draws, so the ambiguity
  disappears. Also normalized hyphens to spaces (tape "F. Auger-Aliassime" vs
  archive "Felix Auger Aliassime"). Result: collisions 27+56 -> 0 across both
  tours; overall main-draw resolution ~85% -> 92-99%; **all 159 top-20 seeds
  across both tours, all 4 years, resolve cleanly (159/159)**. Remaining
  misses are all outside the top 20 (Etcheverry, Galan, O'Connell,
  Ramos-Vinolas, Schmiedlova, Ruse - hyphen/apostrophe/compound-name variants
  not yet worth chasing further).
- **D-60 (2026-10-25)** - Issue #44: `event-forecast.yml` stays manual dispatch, no cron; each write drops started events from all three tables (China Open, started 2026-09-30, was still published).
  Asking for a started event does no model work and only prunes, so the files can end empty. Pure rules in `event_tables.py`, tested in CI via `test_elo_freshness.py`; wiring in `test_wta_event_prune.py` (needs xgboost).
- **D-61 (2026-11-17)** - Issue #2: `api.wtatennis.com/tennis/matches/global` serves `Serve` and `PointA`/`PointB` for a live (`P`) match, seen on a WTA 125 (Colina, event 2076) over ~3 min; Pete approved site use on 2026-08-31.
  Feed is not monotonic (a correction lowered the point score), so take the newest `LastUpdated`. Tiebreak points and the other states are unobserved. No code built. Evidence: [issues/32](../.scratch/dropshot-tennis-engine/issues/32-wta-public-api-live-scores.md).
- **D-62 (2026-11-29)** - Issue #42: ball-tracking shot metrics (speed/spin/net clearance/depth) are licensed-only (TDI, TennisViz, Courtside Advantage, Hawk-Eye); nothing public or open; MCP has none. Park, no build.
  Only lead in our own data: IBM Hawk-Eye serve fields (`ServeDepth` etc.), empty on doubles, singles unchecked; `tune_scratch/check_hawkeye_fields.py` answers it. Evidence: [issues/41](../.scratch/dropshot-tennis-engine/issues/41-ball-tracking-shot-metrics.md).
- **D-63 (2026-12-03)** - Issue #1 root cause: `p_winner_hier` is a plug-in of `d1_mean`/`d2_mean` and drops `d1_var`/`d2_var`; integrating over the model's own variance takes 2024-25 log-loss 0.7145 -> 0.6388 and winners <1% 0.79% -> 0.04%, accuracy unchanged. Point logit also over-dispersed (serve-point slope 0.60 ATP / 0.54 WTA). No model code changed (the column feeds shipped XGBoost). Evidence: [issues/31](../.scratch/dropshot-tennis-engine/issues/31-hier-tail-calibration-bug.md), `tune_scratch/diagnose_hier_tail.py`.
- **D-64 (2026-12-10)** - Independent audit corrections (`C:\dev\AGY-REVIEW-2026-12-10.md`):
  1. **v7 physics-offset head (`R1_v7_Lean`) did not clear the charter bar.** Its delta over `M1_v6_Round1_Ens` is `-0.00013` log-loss (95% CI spans zero), well short of the 0.002 mean-gain bar in `docs/plans/validation-charter.md`, and it is worse than Base on 2026 Betfair (`n = 983`). Its features were picked from a Pinnacle residual regression on the scored sample. Do not promote it as a charter-passing improvement.
  2. **Verified full-sample closing benchmarks:** Pinnacle 2020-26 (`n = 23,584`, mostly 2020-25 with 148 rows in 2026): model `0.58838` vs Pinnacle `0.58322`, gap `+0.0052` (95% CI `[+0.0035, +0.0069]`); Betfair 2023-26 (`n = 5,008`): model `0.58956` vs Betfair `0.58225`, gap `+0.0073` (95% CI `[+0.0039, +0.0109]`); Betfair 2026 full sample (`n = 983`, 5pp lean, 332 bets): ROI `-2.81%` (95% CI `[-15.67%, +10.53%]`), replacing the stale `n = 346` `+2.05%` figure in `v7_physics_offset.py`.
  3. **Withdrawn unreproducible claims:** Both the Kalman/ITF `-0.0299` claim (whose baseline was the same filter without ITF data, not a market) and the set-betting `-0.01985` claim are explicitly **withdrawn** until their producing scripts are committed and reproducible from git. Also note `inplay_setbreak_gh.py` `prior_strength=150` was tuned and scored on the same 1,240 US Open matches.
  4. **Experiment log restored & future holdout locked:** Restored `docs/research-experiments-log.md` from commit `c981a2a` (102 lines) and merged post-`c981a2a` entries cleanly without losing any rejected experiments. Set `frozen_holdout: "2027 ATP/WTA season (post-2026-12-10)"` in `model-card.json` (2026 is spent per D-10). Good news kept: no as-of leakage was found in the feature, Ridge, or walk-forward code.
- **D-65 (2026-12-11)** - Pre-AO 2027 Tennis Upgrade (`exp_ao27_wta_itf_and_fatigue_oos.py`, `exp_ao27_setbetting_gh_physics_oos.py`):
  1. **Shipped WTA Main ITF+Kalman blend (`w = 0.08`):** Strictly OOS untouched holdout (`>= 2025-07-01`) cut WTA Main vs Betfair Balanced Open by `-0.00124` LL (`p = 0.0448`, `n = 672`), Betfair Close by `-0.00095` LL (`p = 0.099`, `n = 768`), neutral vs Pinnacle (`+0.00002`, `n = 820`, ROI5 `+11.81%`). WTA 197k ITF archive + v4 cuts WTA 125+Quali Close LL `-0.05095` (`0.64923 -> 0.59828`, Open ROI5 `+7.80%`, WTA 125K Open ROI5 `+11.27%`).
  2. **Gated Challenger fatigue strictly to ATP Challengers + decayed retirement (`tau = 30d`) + `prev_match_3set`:** ATP Challengers holdout (`n = 3,530/3,001`) gained `-0.00183` Close (`p = 0.011`) / `-0.00166` Open (`p = 0.035`, ROI5 `+9.32%`) on v4 and `-0.00227` (`p = 0.041`) on live Kalman. Fixed bug where WTA 125K (`tourney_level == 'C'`) previously received ATP Challenger betas despite regressing `+0.00136`..`+0.00248` OOS. Main Tour orthogonal fatigue/layoff/retirement remained null (`p = 0.33..0.99`) and stays off.
  3. **Kept 2D-GH Set Betting `v7.2` unchanged (`ep_var = 0.04`, `sigma_form = 0.22`, `rho_form = 0.85`, `w_sr_atp = 0.85`, `w_sr_wta = 0.0`):** Direct non-i.i.d. hold/break + tiebreak skew inside `_set_dist_vec` was null (`+0.00001..+0.00005`), and a 31,517-match 2019-2025 cross-check proved `sigma_form = 0.22, rho_form = 0.85` monotonically dominates lower `sigma_form` on both ATP and WTA. Current `v7.2` already beats Betfair ATP Open (`-0.01024`, `p = 0.016`) and sits within `+0.00237` (`p = 0.29`) of Betfair Close.
- **D-66 (2026-12-12)** - Strict OOS WTA ITF Lower-Tier Live Pricing, `days_since_last` Fabrication Fix, and Bo3/Bo5 2D-GH Audit (`exp_wta_itf_tier_and_lower_pricing_oos.py`, `exp_setbetting_bo5_and_env_2dgh_oos.py`):
  1. **Fixed live `days_since_last = 21.0` fabrication bug (`export_v7_live_ratings.py`):** `_compute_causal_fatigue_states` previously scanned 400 days while `build_v7_ratings_table` exported 545-day active players and fell back to `21.0`, fabricating `days_since_last = 21.0` for 1,440 inactive players (1,027 WTA, 413 ATP). Extended lookback to 600 days, compute from `last_match_date` when absent (capped at 365.0), and added hard anchor (`stale_fab == 0`) + regression test.
  2. **Wired WTA 197k ITF Kalman into WTA Lower-Tier (`tourney_level in {'C','Q'}`) and Fallback (`ridge_bt_v71`) Pricing:** On untouched holdout (`>= 2025-07-01`, `n = 1,013` Close / `n = 837` Open, 0 settlement mismatches), Tune-fitted `WTA_FALLBACK_KALMAN_BLEND_WEIGHT = 0.93` cuts WTA 125K+Quali fallback LL by `-0.02349` Close (`0.62966 -> 0.60617`, `p = 0.000381`) and `-0.01639` Open (`0.63604 -> 0.61965`, `p = 0.0240`; WTA 125K ONLY `n = 592` beats BF Open `-0.00124`, ROI5 `+10.04%`). Wired `WTA_LOWER_KALMAN_BLEND_WEIGHT = 0.70` (Tune opt `0.709`, Holdout `-0.00125` on `n = 523`) for `r1_l2_lean` on WTA `C`/`Q` while keeping WTA Main Tour at `0.08` and Kalman ITF weight at `1.0` (`w_itf = 0.85` was null `+0.00031`, `p = 0.564`). Kept `ridge_tennis_ratings.py` `tier_w = 0.30` unchanged to preserve frozen `R1_L2_Offset_Lean` train/serve parity.
  3. **Verified ATP Bo5 Grand Slam 6-way 2D-GH Set Betting (`n = 88` total / `n = 47` Holdout Wimb+USO, 0 mismatches) and logged honest nulls on extensions:** Shipped `v7.2` already improves over surface scalar on ATP Bo5 Holdout (`-0.00511` Close `p = 0.114`, `-0.00620` Open `p = 0.0575`) and sits within noise ahead of Betfair (`-0.02228` Close `p = 0.273`, ROI2 `+36.82%`; `-0.01825` Open `p = 0.371`), and beats Betfair Open on ATP Main Bo3 (`-0.01026`, `p = 0.0163`, `n = 288`). All further extensions were null on untouched holdout and NOT shipped: Hold/Break + TB residual (`+0.00004` ATP Bo3 `p = 0.76`, `+0.00045` ATP Bo5 `p = 0.18`, `-0.00009` WTA Bo3 `p = 0.47`), altitude carry residual when CPI absent (`+0.00000`, `p = 0.32..0.40`, already absorbed by `v7_tourney_cpi.parquet`), 10-pt Bo5 deciding tiebreak (`+0.00017` Holdout `p = 0.63`, `-0.00008` on `n = 1,740` 2022-25 Bo5 `p = 0.13`), and WTA CPI-off (`-0.00020`, `p = 0.23`).
- **D-67 (2026-12-27)** - Dual-Track In-Match Win Probability (`wp_neutral` + `wpa_neutral` alongside player-aware `wp_full`): added clean exported `dropshotdata/scripts/wp_neutral.py` (and re-exported from `inmatch_seeding.py`) implementing exact scoreboard-only Markov/DP win probability `wp_neutral()` using surface/tour average serve-point win probabilities (`SURFACE_SERVE_AVG` / `TOUR_SERVE_AVG`) with zero player-identity inputs, plus exact single-point zero-sum `wpa_neutral()` and `wpa_neutral_sequence()` for fair clutch/WPA attribution across favourites and underdogs. Supports Bo3/Bo5, within-game points/deuce/advantage, and 7-pt / 10-pt Grand Slam deciding tiebreaks (`deciding_tb_10`). Verified by 87 pytest unit tests (`tests/test_wp_neutral.py`, 0 FAIL: exact `0.500` opening symmetry, player-swap antisymmetry `< 1e-10`, monotonicity, Bo3/Bo5 closed-form identities, 10-pt Slam TB, exact zero-sum + martingale `E[wpa] == 0`) and on the 2026 US Open main-draw tape (`47,431` pts, `254` matches: C1 `0.500000`, C2 `100.0%` final-point accuracy, C3 `-0.0068` mean calibration diff, `max|wpa_p1 + wpa_p2| = 0.00e+00`, LL `0.57940`, Brier `0.18329`).
- **D-68 (2026-12-27)** - Dual-Track Terminal Point-Win (`p_point_geo` vs `p_point_full`, Playbook Sec. 11 Layer 1) **SHIPPED** (`dropshotdata/scripts/point_win_dual_track.py`, `tests/test_point_win_dual_track.py`), plus Task 2 Pre-Match Walk-Forward Ablation (`prematch_causal_features.py`, `eval_task2_pinnacle_betfair.py`, `tests/test_prematch_causal_features.py`, `2027` holdout untouched):
  1. **Task 1 (`SHIPPED`):** On strictly held-out `2025-2026` MCP (`245,559` pts, `1,683` ATP/WTA matches across Hard/Clay/Grass; trained `<= 2024` on `1,035,405` pts), player-blind Track A `p_point_geo` cuts LL `0.66600 -> 0.66352` (`-0.00248`, 95% CI `[-0.00280, -0.00216]`, `p < 1e-4`, BreakPoints `-0.00404`) and strictly causal Track B `p_point_full` (zero-intercept offset on `logit(p_point_geo)`) cuts LL further to `0.66079` (`-0.00273` vs Track A, `[-0.00296, -0.00251]`; `-0.00521` vs `TourSurfaceAvg`, wins 11/11 cuts). Independently validated on `2025-2026` US Open main-draw tapes (`92,468` pts, `502` matches: Track A `-0.00182`, `[-0.00239, -0.00125]`). Exact zero-sum POAE (`0.00e+00`), exact neutral identity (`0.00e+00`), and odd-even reliability (`+0.3978/+0.4252` Track A vs `+0.1271/+0.1282` Track B resid) confirm fair skill attribution without absorption.
  2. **Task 2 (`NO-SHIP` for new tour-only pre-match offsets; `B5` all-tier lift verified across full 7-yr PS & 4-yr BF):** First full expanding walk-forward verification of existing 64-feature all-tier `B5` (`base_layer_model.py`) closes `R1_v7_Lean`'s Pinnacle Close gap (`n = 23,584`, `2020-26`) from `+0.00516 -> +0.00463` (`-0.00053`, `p = 0.058`) and Betfair Close gap (`n = 4,428`, `2023-26`) from `+0.00691 -> +0.00563` (`-0.00128`, 95% CI `[-0.00247, -0.00013]`, `p = 0.035`, ROI3 `-1.19% -> +2.14%`). All 3 new tour-only candidate families (`SlamLookAhead`, `FatigueTravel`, `DualTrackSR` pre-match offset) were strictly null on full 7-yr Pinnacle (`-0.00003..+0.00003`, `p = 0.65..0.76`) and incremental `B5` (`+0.00001..+0.00002`, `p = 0.74..0.93`) and were **not** wired into production pre-match heads.
- **D-69 (2026-12-30)** - ATP `sr_shift` CPI Environment Centering (`C1_CPI_Ctr`, `export_v7_live_ratings.py`): subtracted strictly pre-holdout (`< 2025-07-01`) ATP Main Tour `sr_shift` means (`clay=0.0211`, `grass=0.0370`, `hard=0.0435`, `hard_indoor=0.0684`) inside `compute_matchup_base_spw()` whenever `tourney_cpi_spw` is present, eliminating the `+2.0pp` to `+4.2pp` serve-hold double-count on Indoor/Hard ATP courts. Locked `2025-07..2026-06` Betfair Close (`6.0%` AU comm): ATP Main Total Games jumps `+1.32%` (`-1.06%` exB) -> **`+9.75%` (`+7.57%` exB, `dLL -0.00029`)**, Indoor Hard Totals `-28.2%` -> **`+7.6%`**, Bo5 Grand Slam Totals `+24.2%` -> **`+28.3%` (`+24.6%` exB)**, and Outdoor ATP Main Handicap improves to **`+17.7%` (`+14.7%` exB, `dLL -0.00423`)**.
- **D-70 (2026-12-31)** - ATP 126k ITF Kalman Live Lower-Tier/Fallback Wiring + Set Betting / Number-of-Sets / Slam Outrights Causal Audit (`export_v7_live_ratings.py`, `derivative_markets_gh.py`):
  1. **Wired ATP 126k ITF Futures + Challenger Online Kalman (`kal_mu`) into `price_v7_matchup()` (exact mirror of D-66 WTA):** `export_v7_live_ratings.py` already computed ATP 126k ITF `kal_mu` for 100% of ATP players (`3,060/3,060`), yet `price_v7_matchup()` only blended WTA! Strictly causal Tune (`< 2025-07-01`) -> Locked Holdout (`>= 2025-07-01`):
     - **ATP Fallback (`engine == 'ridge_bt_v71'`, `ATP_FALLBACK_KALMAN_BLEND_WEIGHT = 0.75`, Tune opt `0.745` on `n = 6,976`):** Holdout Close (`n = 3,530` ALL Chall+Quali) **`0.64063 -> 0.61611` (`-0.02452` LL, `p = 1.51e-14`)**; Pure Challengers (`n = 3,255`) **`-0.02512` (`p = 7.08e-14`)**; Balanced Open (`n = 3,001`) **`0.64343 -> 0.62072` (`-0.02271`, `p = 2.58e-11`)**.
     - **ATP Lower-Tier Rich (`engine == 'r1_l2_lean'`, `tourney_level in {'C','Q'}`, `ATP_LOWER_KALMAN_BLEND_WEIGHT = 0.70`, Tune opt `0.685` vs Elo+Ridge / `0.727` vs Elo on `n = 6,771`):** Holdout Close (`n = 2,615` has_elo) **`-0.01028` LL (`p = 0.000393`)** vs Elo+Ridge (`-0.01466`, `p = 4.42e-5` vs Elo); Balanced Open (`n = 2,227`) **`-0.00990` (`p = 0.00105`)**, cutting Open gap `+0.02561 -> +0.01571` and improving `ROI3 -4.44% -> -3.00%` / `ROI5 -4.87% -> -2.48%` across 96.7% of live 2026 ATP Challenger volume.
     - **ATP Main Tour (`ATP_MAIN_KALMAN_BLEND_WEIGHT = 0.0`):** Cleanly null on Holdout (`n = 1,960`, `dLL = +0.00001`, `p = 0.926`); left untouched.
  2. **Exposed coherent Number-of-Sets (`p_2_sets..p_5_sets`), Win-a-Set (`p_p1_wins_set`, `p_p2_wins_set`), and optional `(sigma_sum_override, sigma_diff_override)` in `derivative_markets_gh.py` (`price_tennis_derivatives` / `price_set_betting_from_match_prob`) & `price_v7_matchup()`:** Diagnosed why Dec 28 Betfair `NUMBER_OF_SETS` (`-5.8% / -12.0% exB`) and `PLAYER_WIN_A_SET` (`-1.9% / -7.7% exB`) failed — both were priced from standalone `wf_v7` Match Odds instead of Market-Anchored 2D-GH. On `betfair_tennis_sets_2026.parquet`:
     - **`NUMBER_OF_SETS` (`n = 78` Bo3)** is even (`f(p) = f(1-p)`) in `p_match` and decoupled from Match Odds winner direction; **Market-Anchored to non-leaky `MO_Open`** with Wave 4 `H4` (`sd = 0.180`) beats Betfair Close by **`-119.9 bps (p = 0.040)`**, **`2% qK +34.5% (exB +32.5%)`**, **`6% AU qK +34.3% (exB +30.8%)`** (`W3 sd=0.154`: `-102.7 bps p = 0.044`, `6% AU +26.3% / exB +6.0%`).
     - **`PLAYER_WIN_A_SET` (`n = 83` Bo3)** is 90% coupled to Match Odds direction (`MO_Open`-anchored gives `+155..+173 bps`, `qK -11%..-16% / exB -31%..-36%`; apparent `-50 bps` from `MO_Close` is stale-LTP lag on 2-update books). **Permanent DISCARD verdict.**
  3. **Cleanly falsified (NOT shipped):** (a) AR(1) within-match set-to-set momentum (`phi < 1` monotonically worsened 4w/6w Set Betting mLL across Bo3 & Bo5 despite empirical `S3(L1W2) - S3(W1L2) = +4..+8pp`); (b) Student-t match-day form (`df = 5, 7`, null `< 0.8 bps` Bo3 / worse Bo5); (c) lowering Bo5 `sigma_diff` (`0.150 -> 0.130`: helped Pinnacle-anchored Bo5 NSet/SB `-17..-22 bps`, but hurt Locked 2025-26 Bo5 TG CRPS `5.1579 -> 5.1771` and Betfair 2026 Bo5 Slams `n = 32` `-133 -> -97 bps`, exB `+4.3% -> -3.3%` — keep Wave 4 `H4` intact); (d) tour-specific `B5` heads (`+5.0..+7.6 bps` worse on Locked 2025-26); (e) 6 new orthogonal Main-Tour offsets on `B5` (`Bo5_Temp`, `Surf_Temp`, `Handedness`, `WithinTournDom`, `TailQuad`, `Combined` — all null or worse on `n = 17,326` Tune); (f) blending `RidgeBT_Fast` into Slam/Tour Outrights (`price_2027_slam_futures.py`: beat `A0_Prod_Elo5050_sig50` on `<= 2023` Tune `-15.3 bps`, but reversed strongly on Locked `2024-2026` `n = 74`: `+44.9 bps p = 0.001` ALL, `+16.3 bps` Slams — even on 100%-coverage `2024-25` `+46.7 bps` vs `A0 +10.0 bps` — while current `A0` already sits at `+4.9 bps p = 0.792`, `6% AU qK +40.8% / exB +16.8%`).
- **D-71 (2026-12-31)** - Post-`D-69` Indoor Hard Handicap/Totals Audit, Wave 4 `H4` Total Games/Handicap Overrides, Same-Week CPI Shock Helper & Round-Flushed Challenger/Set-1 Verification (`derivative_markets_gh.py`, `export_v7_live_ratings.py`):
  1. **Post-`D-69` Indoor Hard verdict (Auto-Slate stays BLOCKED):** Evaluated strictly with canonical `eval_betfair_kelly.py` (`2%` & `6%` AU comm, `betfair_tennis_totals_hc_2024_2026.parquet`, 0 mismatches). `ATP Main Indoor Hard HANDICAP` remains broken post-`D-69` (`TUNE n=41`: `dLL=+0.01289`, `6%qK=-59.81%`; `LOCKED n=81`: `dLL=+0.00671`, `6%qK=-48.41% exB=-72.39%`, `slope=-1.11`), and `ATP Main Indoor Hard TOTALS` remains negative/noisy (`TUNE n=24`: `dLL=+0.03226 p=0.993`, `6%qK=-96.65%`; `LOCKED n=60`: `dLL=+0.01257 p=0.949`, `2%qK=-15.14%`, `6%qK=+7.62% exB=-5.44%`). Keep Indoor Hard blocked for both Handicap & Totals (also note `Chall+125 HANDICAP` `LOCKED n=146`: `dLL=+0.00984`, `6%qK=-22.77% exB=-36.50%`).
  2. **Shipped Wave 4 `H4` `(sigma_sum_override, sigma_diff_override)` in `price_tennis_games_and_handicaps()` + `compute_same_week_cpi_shock()` / `same_week_cpi_logit_shift=0.0` in `compute_matchup_base_spw()`:** Both default to no-op for zero legacy drift. Wave 4 `H4` overrides cut Locked ATP Main (`n=2,158`) TG CRPS `3.6179 -> 3.6044` (`-0.0135`, `p=0.0107`) and improve Locked Betfair `HANDICAP` ALL (`n=1,310`) `dLL -0.00012 -> -0.00133`, `6% AU qK +2.70% -> +6.39% (exB +0.63% -> +4.97%, 400b)` (`ATP Main Totals -0.00029 -> -0.00140`, `Indoor Totals +0.01257 -> -0.00352`). Same-week court-speed shock (`darts#60` transfer: `r=+0.2146` on 14,081 ATP Main, `r=+0.2206` on 40,606 Chall; Tune `b_wk=+0.637`) cuts Locked ATP Main TG CRPS further to `3.6022` (`-0.0157` vs legacy, `p<1e-4`), `MRG_CRPS 2.6306 -> 2.6284`, Indoor SPW RMSE `0.04690 -> 0.04617`.
  3. **Verified & queued (not yet added to `v7_ratings.parquet` schema) / cleanly discarded:** On 100% **round-flushed** 291k ATP matches (`Q/C/F` `97.3-99.8%` `svpt`+`bp`+`score` coverage): (a) Pure Challengers `C` (`n=3,285` Close / `2,789` Open) `RF_WT_GM_SRGM` (`sr_lgt_gh - gm_kal_lgt` + within-tourn `wt_gm_diff`) cuts Close `-22.5 bps (p=0.016)` & Open `-18.5 bps (p=0.048, 2%qK -0.88% -> +0.29%)` (`+TB/BP DeLuck`: Close `-30.2 bps p=0.004`, Open `-21.7 bps p=0.060`); (b) Main Tour `B5` (`n=1,963` ALL / `842` PS / `742` BF) `RF_WT_Ace_RPW` (`darts#60` within-tourn ace+return surprise, `M1->M2+ ace r=+0.1539 Main / +0.2065 Chall`) cuts ALL `-5.4 bps (p=0.045)` & PS `-8.8 bps (p=0.064)` (`RF_WT_GM` null on `B5`). Queue schema/export PR when RAM allows full `export_v7_live_ratings.py` dry run. (c) **`tennis_first_set_winner` confirmed DISCARD** for Auto-Slate: `23,575` Pinnacle-anchored matches (`2020-26`) prove shipped `tennis_set1_tb_v1` crushes `i.i.d.` (`Bo3 -10.2 bps`, `Bo5 -19.9 bps`), rejecting Betfair `n=104` Bo3 `i.i.d.` upset luck (`5/5` wins at `3.80-6.60`); `MO_Close`-anchored `s1_v1` on `n=122` (`med_upd=3`, lag `r=+0.399`) is non-significant (`-20.0 bps p=0.297`, `6%qK +5.95% exB +2.98%`), and cold-start (`Match #1 vs #2+`) controlled for `p_match` is null (`+0.0050 Main / -0.0007 Chall`).
- **D-72 (2027-01-01)** - Native 2-Level Hierarchical Set Dispersion (`sigma_diff_set_override`) & Break-Point Hold Clutch (`hold_shift_override`) in `derivative_markets_gh.py` (`tests/test_2level_set_dispersion.py`):
  1. **Mechanism:** Stationary 2D-GH put 100% of `sigma_diff` at the match level, over-predicting straight sets on clay (`64.8%` actual vs `72.7%` 2D-GH for `p_fav > 0.90` at Roland Garros, `corr(S1_mrg, S2_mrg) = -0.1326` on clay vs `-0.0846` on hard). Added exact 3-node inner Gauss-Hermite set-level relative form integration (`sigma_diff_set_override`) + optional service-game hold logit shift (`hold_shift_override`) across `_price_tennis_p_match_only`, `price_tennis_derivatives`, `price_set_betting_from_match_prob`, and `price_tennis_games_and_handicaps` (`0.00e+00` drift when `0.0`/`None`; `< 1e-12` P1<->P2 swap symmetry when `> 0`).
  2. **Locked Holdout (`>= 2025-07-01`, `2,405` Betfair markets, `6.0%` AU comm, `1/3` Kelly, `50/50` shrunk):** Strictly Pareto-dominant to enable 2-level set dispersion on **ATP Clay only** (`ATP_Clay_Bo3: [0.20, 0.140, 0.060]`, `ATP_Clay_Bo5: [0.140, 0.130, 0.080]`) and keep Hard/Grass/Indoor/WTA at `sigma_diff_set = 0.0` (applying `sigma_diff_set > 0` globally hurt `LIVE_ELIGIBLE Totals` `+16.79% -> +6.12%`, `p = 0.993`). On ATP Clay, 2-level dispersion lifts **ATP Clay Game Handicap (`n=160`) `+39.85% -> +48.43%` (`+31.97% -> +39.15%` exB, `-2%` spread `+44.58% -> +56.42%`, Roland Garros Bo5 `+37.46% -> +63.12%`)** and cuts **Roland Garros Bo5 Totals by `-119 bps`** (`+220.6 -> +101.5 bps`; all ATP Clay Totals `-18.1 bps`, bias `-2.13pp -> -0.40pp`; ATP Clay Totals stays live-blocked until match-day wet-clay/weather feed is wired).
- **D-73 (2027-01-02)** - Migrated `dropshotdata/scripts/sportweather_bridge.py` onto native Python `sportweather v0.2.0` (`import sportweather as sw`), removing duplicated 15-venue hardcoded table and physics formulas so dropshotverse inherits all 31 canonical tennis venues, shared R+Python Parquet cache, and exact `<=3.3e-11` R/Python physics parity (`test_sportweather_bridge.py` 3/3 PASS).
- **D-74 (2027-01-02)** - Cleanly rejected recency-decayed H2H (`180d–1825d` half-lives), serve/return-decomposed H2H residuals, and on-court tilt/code-violation live WP adjustments on the clean `2022–2023` tune window (`2024–25`, `2026`, `2027` untouched): all strictly antisymmetric H2H variants were null/slightly negative vs `wf_v6` (`r = -0.006..-0.013`, `p = 0.39..0.66`, `n = 4,640–4,973`), `Elo+Hier`, and `Pinnacle Close` (`r = -0.006..-0.020`, `p = 0.17..0.65`), and symmetric H2H serve-sum residuals were null vs `obs_avg_spw - hier_avg_spw` (`r = +0.0081, p = 0.58`). Do not add recency/decomposed H2H or tilt adjustments; if ever pruning `v7.2`, dropping `h2h_diff` (`0.32–1.17%` gain share, already absent from `B5`) is the cleaner test.
- **D-75 (2027-01-02)** - Pipeline Memory Optimization + Reproducible D-71 ATP Challenger `RF_WT_GM_SRGM_DeL` Schema & Live Wiring (`export_v7_live_ratings.py`, `base_layer_model.py`, `hierarchical_model.py`, `bridge_tennismylife.py`, `exp_d71_round_flushed_oos.py`):
  1. **Memory optimization (`3.84x` loader/prepare PeakRSS cut; full end-to-end `< 890 MB` PeakRSS):** Added `usecols` + `float32` + optional `min_year=2018` in `hierarchical_model.load_matches()` / `bridge_tennismylife.load_matches_with_bridge()`, compact `_prepare_v7_matches()` (avoiding 14M fragmented Python string objects), integer-keyed active-player-filtered ranking lookups in `base_layer_model._load_live_ranking_lookup()`, streaming per-file CPI aggregation, and stage ordering + `gc.collect()` in `export_v7_live_ratings.py`. Loader+prepare PeakRSS fell **`1,954.5 MB -> 509.1 MB`** (`PeakCommit 3,726.7 -> 2,085.8 MB`), and the full `export_v7_live_ratings.py` run (all-tier Base Layer + ATP Round-Flushed + Ridge BT/SR + Kalman + Rich Elo + CPI + JSONs) completed in **`75.8s`** at **`887.2 MB` PeakRSS / `336.7 MB` EndRSS** (`5,685` rows, `130` cols, 0 anchor failures).
  2. **Shipped ATP-Challenger-only D-71 `RF_WT_GM_SRGM_DeL` (`compute_atp_challenger_rf_logit_shift`, 9 `rf_*` schema cols):** Committed reproducible `exp_d71_round_flushed_oos.py` (`290,570` ATP matches, strictly `Tune < 2025-07-01` -> `Locked Holdout >= 2025-07-01`, `2027` untouched). Locked Holdout pure ATP Challengers (`C`): **ALL (`n=13,152`) `-16.84 bps (p < 1e-4)`**, **Betfair Close (`n=3,688`) `-21.59 bps (p = 0.0059)`**, **Betfair Balanced Open (`n=3,131`) `-21.54 bps (p = 0.0111, 2%qK +2.95% / 6%qK +2.42%)`**; every component adds monotonically (`wt_gm=+1.05709`, `srgm=-0.07626`, `deluck=-1.66458`). Strictly gated to `tour == 'atp'` & `tourney_level in CHALLENGER_TOURNEY_LEVELS` with `<=10d` same-event expiry and `< 1e-12` swap antisymmetry.
  3. **Honest NO-SHIP on Main Tour `RF_WT_Ace_RPW`:** Despite real `M1->M2+` Ace persistence (`r=+0.0865, p=5e-33`), standardized Ridge on top of TRUE `B5` failed Locked Holdout replication (`n=1,015` ALL `+1.42 bps p=0.77`, Pinnacle `n=795` `+3.18 bps p=0.59`, Betfair `n=311` `+9.77 bps p=0.22`) and was NOT wired.
  4. **AO 2027 launch check:** Priced `2027` Slam & Year-End #1 futures from fresh `2026-12-19` `v7_ratings.parquet` (`8.66s`, `N=20,000`: AO ATP Sinner `57.7%` / Alcaraz `31.8%`; WTA Rybakina `21.6%` / Sabalenka `13.8%` / Gauff `12.6%`); WTA API confirms Brisbane (`800`, starts `2027-01-03`) has `38/38` entrants (`0` seeded), while AO (`901`, starts `2027-01-17`) `/players` is not published yet (`404`).
- **D-76 (2027-01-02)** - ATP Challengers `v5` Full Mechanistic Model (`exp_d76_challengers_v5_oos.py`, `export_v7_live_ratings.py`, `tests/test_v7_r1_lean_pricer.py`):
  1. **Forensic root cause of `+196–294 bps` Challenger gap:** 12/12 worst single-match disasters on Locked Holdout (`>= 2025-07-01`) were cold-start teenage prodigies / Junior Slam champs / NCAA stars initialized at `-0.95` with sluggish Kalman `Q` and zero DOB age or ATP ranking points; shipped `D-75` also left `gm_lgt_cal` and `sr_lgt_gh` uncalibrated as standalone ratings and lacked surface specialization share (`log1p(n_surf)` vs `log1p(n_prior)`), slow ceiling Kalman, and posterior-variance attenuation.
  2. **Shipped `compute_atp_challenger_v5_logit()` + 17 compact `ch5_*` schema cols in `v7_ratings.parquet` (`max_asym = 2.22e-16`):** Reuses `_compute_atp_round_flushed_states()` in the exact same single round-flushed pass (`290,570` ATP matches + `atp_players.csv` DOB + causal `atp_rankings_*.csv`), strictly gated to `tour == 'atp'` & `tourney_level in CHALLENGER_TOURNEY_LEVELS` with graceful `D-75` fallback on legacy snapshots. Fit strictly on `Tune < 2025-07-01` (`n = 41,868`), scored ONCE on `Locked Holdout >= 2025-07-01` (`2027` untouched, zero bookmaker odds inputs per D-15):
     - **ALL pure Challengers (`n = 13,214`):** `0.62659 -> 0.61244` (**`-141.52 bps`**, `t = -9.82`, `p < 1e-21`).
     - **Betfair Locked Close (`n = 3,688`):** `0.63296 -> 0.61911` (**`-138.5 bps`**, `p = 5.97e-7`).
     - **Betfair Locked Balanced Open (`n = 3,131`):** `0.63182 -> 0.61592` (**`-159.0 bps`**, within **`+50.2 bps`** of BF Open), **`2% qK` `+2.66% -> +11.02%` (`2,541b`)**, **`6% qK` `+1.52% -> +12.47%` (`1,928b`)**.
     - **Paranoid 14-day ranking lag audit (`n = 3,688 / 3,131`):** still **`-107.7 bps` Close (`p = 1.08e-5`)**, **`-123.8 bps` Open**, **`6% qK +10.22%`**, green in **4/4 consecutive years (`2023–2026`, pure OOS 2026 `-0.12% -> +5.82%`)**.
  3. **Main Tour `B5` forensic audit (`2020–2026` Pinnacle `n = 23,584`, `2023–2026` Betfair `n = 4,251`):** Confirmed WTA Main Tour already beats Betfair Open by **`-25.9 bps`** (`+59.0 bps` Open→Close steam) and sits within **`+9.4 bps`** of Pinnacle Close on Locked `>= 2025-07-01` (`n = 820`); ATP Main Tour (`+50.2 bps` PS / `+116.9 bps` BF = `+68.3 bps` vs Open + `+48.6 bps` steam) is concentrated in `Rising <50m (+253 bps)`, `Prev-Match RET (+94/+186 bps)`, `Q4 Oct–Dec (+81/+121 bps)`, `Grass (+94 bps)`, and `R128/R64 (+83 bps)`. Re-weighting, tour-splitting, interactions, and XGBoost on `B5`'s existing 64 features were null (`+0.2..+4.6 bps`), and cross-tier `v5` injection (`-3.58 bps p = 0.017` full 2020–26) reversed slightly on Locked `>= 2025-07-01` (`+3.80 bps`, `n = 842`) and was NOT shipped on Main Tour.
- **D-77 (2027-01-02)** - Surface-Aware `Hard Bo5` & `Market-Anchored` Derivative Dispersion (`deriv_dispersion_model.py`, `v7_deriv_dispersion_model.json`, `tests/test_deriv_dispersion_production.py`):
  1. **Two compounding physics causes of Hard Bo5 `FAV 3-0` over-pricing (`+143..+174 bps` vs Betfair Close):** (a) Pooling universal Hard Slams (AO/USO) with specialist Clay/Grass Slams (RG/Wimbledon) into one `atp_bo5` `sigma_diff = 0.1497` over-priced Hard Bo5 `FAV 3-0` by **`+4.2 pp`** across `n = 2,964` `2019–2025` Slams (`AO 37.12%` / `USO 36.10%` actual vs `41.54% / 40.01%` H4, while RG `42.54%` & Wimbledon `40.06%` were spot-on); (b) **Epistemic double-counting:** `sigma_diff^2 = sigma_true_matchday^2 + sigma_anchor_epistemic^2`, so plugging `B5`-fit `sigma_diff` into a *Market-Anchored* derivative pricer double-counts rating error on both ATP Bo5 and ATP Bo3.
  2. **Shipped backward-compatible `surface` & `market_anchored` parameters in `predict_deriv_sigmas()` + `surface_groups` & `market_anchored_groups` in `v7_deriv_dispersion_model.json`:** Fit strictly on `<= 2024` (`n = 2,534` Bo5 / `20,863` Bo3), evaluated on Locked `2025–2026` & Betfair `2023–2025` (`n = 265`):
     - **Market-Anchored ATP Bo5:** `Hard = 0.1219` vs `Clay/Grass = 0.1479` (Locked `2025–26` Hard Bo5 **`-54.0 bps`**, Clay/Grass `-0.4 bps`; Betfair `2023–25` Hard Bo5 **`-58.8 bps`** `+173.6 -> +114.8 bps`, `FAV 3-0` `37.26% -> 34.62%` vs BF `34.15%`, All 4 Slams Back ROI **`-0.7% -> +7.7%`**, Wimbledon Grass preserved at `-172.6 bps`).
     - **Market-Anchored ATP Bo3:** `sigma_diff = 0.1660` vs B5-fit `0.1814` (Locked `2025–26` `n = 1,733` **`-6.5 bps`** across all 3 surfaces; `FAV 2-0` `46.1% -> 45.3%` vs Actual `44.6%`). **WTA Bo3** stays unchanged at `0.1772` (`+0.1 bps` null).
     - **B5-Anchored ATP Bo5:** `Hard = 0.1336` vs `Clay/Grass = 0.1585` (Locked `2025–26` Hard Bo5 `sb_mll -21.2 bps`, Joint `-10.7 bps`). Zero legacy drift when `surface=""` and `market_anchored=False`. Cross-sport note logged for `darts` (`simulate_match.R` currently assumes i.i.d. legs/sets with `sigma_diff = 0`) & `betting`.
- **D-78 (2027-01-02)** - Full 8-Track Losing-Market Audit & Derivative Production Upgrades (`deriv_dispersion_model.py`, `sportweather_bridge.py`, `v7_deriv_dispersion_model.json`, `tests/test_d78_d79_market_fixes.py`):
  1. **Challenger & Lower-Tier Derivative Dispersion & `base_spw` (Track #4 — `SHIPPED`):** On `n = 42,601` (`<= 2024`) + `n = 17,490` Locked `2025–2026` ATP Challenger scorelines (and `n = 11,886` WTA lower-tier), lower-tier SPW is **`-1.6 to -2.4 pp` lower than Main Tour** (`ATP Chall hard 0.6243 vs 0.6420`, `clay 0.5941 vs 0.6180`, `grass 0.6528 vs 0.6690`; `WTA lower hard 0.5586`, `clay 0.5378`, `grass 0.5754`) with wider `sigma_diff = 0.2284` / tighter `sigma_sum = 0.1654`. Wired `tier_groups["atp_challenger_bo3"]` and `base_spw_challenger` into `deriv_dispersion_model.py` (`tier="challenger"` kwarg, 100% backward compatible): cuts Locked `2025–2026` Challenger Joint Loss **`-26.0 bps (t = -12.11)`**, TG CRPS **`3.3668 -> 3.3077`**, O/U 22.5 **`-27.0 bps`**, HC `-2.5` **`-5.4..-6.3 bps (t = -3.86)`**.
  2. **ATP Main Indoor Hard Handicap & Totals (Track #3 — `PARTIAL / STAYS BLOCKED IN AUTO-SLATE`):** Wired `atp_bo3_indoor_hard` MA dispersion (`0.2280 / 0.2104`) + `indoor_hard_venue_spw` (cuts Locked 2025–26 SPW RMSE `0.05251 -> 0.05077 -> 0.04992` w/ same-week shock). **Audit correction (`betting` tick-aligned `MO_Simul(t <= t_deriv)` check):** Initial `-153.3..-166.9 bps` Indoor Hard HC result was a **24-minute median stale-LTP lookahead** between `MO_Close` and when thin HC books last traded! Tick-aligned `MO_Simul(t <= t_deriv)` puts Locked `2025–26` (`n = 98`) at **`+84.6 bps, -36.35% / -49.77% exB`** (Full `2023–26 n = 183`: `+1.3 bps, -10.03% / -17.35% exB`; Q1–Q3 `-46.6%` vs Q4 Euro Indoor `+23.7% / +12.8% exB`). **Keep Indoor Hard HC & Totals BLOCKED in Auto-Slate.**
  3. **Live `sportweather` Clay `base_spw` & Clay Totals (Track #5 — `PHYSICS SHIPPED / CLAY TOTALS STAYS BLOCKED`):** Verified genuine within-venue day-to-day Clay physics (`<= 2024`, `n = 2,271` ATP / `1,788` WTA): `carry_index` (`r = +0.0806, p = 1.20e-4`), `temp_mean_c` (`r = +0.0711, p = 6.92e-4`), and `wind_max_kmh` (`r = -0.0577 ATP / -0.0584 WTA`), lowering Locked `2025–2026` SPW RMSE on both tours (`ATP 0.04884 -> 0.04630 venue -> 0.04615 +wx`; `WTA 0.04884 -> 0.04800 -> 0.04777`) and monotonically improving Betfair ATP Clay Totals LL (`+90.6 -> +85.4 -> +81.1 bps` on `n = 301`). Wired `predict_clay_weather_spw_delta()` in `sportweather_bridge.py` + `clay_venue_spw` & `clay_weather_spw_weights` in `deriv_dispersion_model.py` / `v7_deriv_dispersion_model.json`. **Audit correction (`betting` tick-aligned `MO_Simul` check):** Initial `-96.5..-228.1 bps` Betfair ROI had `MO_Close` stale-LTP lookahead; tick-aligned Locked `2025–26` (`n = 179`) still trails **`+63.2 bps, -3.53% / -19.10% exB`** (active books `n = 135`: `-23.88% / -35.82% exB`, persistent `-3.3..-4.5pp` Under-bias). **Keep ATP Clay Totals BLOCKED in Auto-Slate.**
  4. **Bo5 Match-Specific Player `base_spw` & `PLAYER_WIN_A_SET` (Tracks #6 & #8 — `Bo5 BACK ↑ / WAS PERMANENTLY BLOCKED`):** Zero-param match-specific player `base_spw` (already in `compute_matchup_base_spw()`) lifts Betfair `2020–2025` Slam Set Betting (`m = 430`) mLL **`-10.8 bps`** ALL / **`-23.5 bps`** Locked `2024–25`, **BACK ROI `+5.8% (exB -0.9%) -> +13.5% (exB +6.2%)`**, **RG BACK `+0.2% -> +6.3%`**, **Wimbledon BACK `+49.7% -> +61.0%` & LAY `+4.1% -> +9.6% (exB +8.5%)`**; noisy fitted `sigma_diff(X)` & 2-level `sigma_diff_set` on `n = 162` overfitted OOS and were NOT shipped (keep Hard/Clay LAY fenced). **Audit correction on `PLAYER_WIN_A_SET` (`betting` tick-aligned check):** `40.2%` (`37/92`) of `PLAYER_WIN_A_SET` markets never trade after open (`close == open`), so the initial `-30.8 bps` `MO_Close` flip was stale-LTP steam lookahead (`corr = +0.35`)! Simultaneous `MO_Open` vs `WAS_Open` (`n = 77`) is **`+144.8 bps (p = 0.9785), -78.42% / -87.01% exB`** (clean low-steam `MO_Close` `n = 41`: `-7.35% / -49.13% exB`). **Keep `PLAYER_WIN_A_SET` PERMANENTLY BLOCKED.**
  5. **Honest Scientific Nulls (Tracks #1, #2a, #7 — `NO-SHIP`):** (a) Four genuinely new causal Main Tour signal families (`Q4 Race-to-Turin/Riyadh`, `RET Severity`, `Quali Q1–Q3 Dominance`, `Grass Fast-Court Serve Transfer`) joined at `99.8%` on `B5` (`n = 23,584`: `12,268` ATP + `11,316` WTA) were all strictly null OOS (`-0.85..+1.30 bps`, `|t| < 1.6`, Locked `+0.37..+6.57 bps`) — confirming the remaining `+42–50 bps` gap to Pinnacle Close is live off-court news (injury/doubles pullouts) not in match CSVs. (b) First-Set Winner fast-starter skill (`37,534` Bo3 matches) is real (`odd/even r = +0.1913 p = 0.0085` ATP; `+0.1653 p = 0.0184` WTA) but too small OOS (`-11.7 bps t = -1.18` ATP / `-1.3 bps t = -0.24` WTA) to clear `6%` commission + illiquid spread (`med_upd = 3`).
- **D-79 (2027-01-02)** - WTA `v5` Full Mechanistic Lower-Tier Model (`WTA 125K + Qualifiers`, `export_v7_live_ratings.py`, `tests/test_d78_d79_market_fixes.py`):
  - Exact WTA mirror of D-76 (`wta_players.csv` DOB + causal `wta_rankings_10s/20s/current.csv` + `2.3x` `<20yo` Age-Adaptive `Q` + Slow Ceiling Kalman + Games-Share/WT-GM + Surface Share + posterior-variance attenuation), reusing the exact existing 17 `ch5_*` + 9 `rf_*` columns in `v7_ratings.parquet` (**zero column bloat**!) via generalized `_compute_tour_round_flushed_states(tour="wta")` and `compute_wta_lower_v5_logit()` (`< 1e-12` P1↔P2 swap antisymmetry, strictly gated to `tour == 'wta'` & `tourney_level in WTA_LOWER_PRICING_LEVELS`).
  - Strictly OOS (`Tune < 2025-07-01 n = 149,194` -> `Locked Holdout >= 2025-07-01`, `2027` untouched, zero market inputs): ALL WTA 125K/Quali/ITF Locked (`n = 14,962`) **`0.56644 -> 0.55316` (`-132.9 bps`, `t = -7.42`, `p = 1.17e-13`)**; Betfair `2023–26` ALL (`Close n = 8,208` / `Open n = 7,058`) **`-89.6 bps` Close (`p = 2.72e-5`)**, **`-96.9 bps` Open**, **`2% qK +0.98% -> +2.56%`**, **`6% AU qK -0.48% -> +1.58%` (`4,344b`)**; Betfair Locked (`Close n = 2,400` / `Open n = 2,025`) **`-61.0 bps` Close**, **`-92.7 bps` Open**, **`2% qK +0.28% -> +1.52%`**, **`6% AU qK -1.18% -> +0.30%`**. WTA Main Tour `B5 + WTA v5` injection was null (`+1.00 bps p = 0.28`) and intentionally NOT wired on Main Tour.



