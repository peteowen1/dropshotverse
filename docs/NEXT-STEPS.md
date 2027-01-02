# dropshotverse - Next Steps

> Living queue. Sessions update this when they finish work (rule in `C:\dev\CLAUDE.md`).
> Decision log: [DECISIONS.md](DECISIONS.md) · Vault map: [HOME.md](HOME.md) ·
> Rolled-off narrative: [backlog/](backlog/)
> Last updated: **2027-01-02.**
>
> **Session update (2027-01-02, D-78 & D-79 — Full 8-Track Losing-Market Audit & Fixes):**
> - **Shipped D-79 WTA `v5` Lower-Tier Model (`WTA 125K + Qualifiers`, `export_v7_live_ratings.py`, `tests/test_d78_d79_market_fixes.py`):** Exact WTA mirror of D-76 reusing the exact 17 `ch5_*` + 9 `rf_*` schema cols (zero schema bloat, `<1e-12` swap antisymmetry). Strictly OOS Locked Holdout (`>= 2025-07-01`, `2027` untouched): ALL (`n=14,962`) **`-132.9 bps (t=-7.42, p=1.17e-13)`**; Betfair `2023–26` ALL (`n=8,208` Close / `7,058` Open) **`-89.6 bps` Close (`p=2.72e-5`)**, **`-96.9 bps` Open**, **`6% AU qK -0.48% -> +1.58%` (`2% qK +2.56%`)**; Locked Betfair `6% AU qK -1.18% -> +0.30%`.
> - **Shipped D-78 Derivative Upgrades (`deriv_dispersion_model.py`, `sportweather_bridge.py`, `v7_deriv_dispersion_model.json`, synced `<1e-12` in `betting`):** (1) **Challenger/Lower-tier `base_spw` (`-1.6..-2.4 pp`) & dispersion (`0.1654 / 0.2284`)** (`tier="challenger"`): cuts Locked `2025–2026` Challenger (`n=17,490`) Joint Loss **`-26.0 bps (t=-12.11)`**, TG CRPS **`3.3668 -> 3.3077`**, HC `-2.5` **`-5.4..-6.3 bps (t=-3.86)`**; (2) **Live `sportweather` Clay `base_spw` (`predict_clay_weather_spw_delta` + `clay_venue_spw`) & Indoor Hard `atp_bo3_indoor_hard` / `indoor_hard_venue_spw`**: verified genuine within-venue physics (`carry_index r=+0.0806 p=1.2e-4`, `temp p=6.9e-4`, `wind r=-0.058`, Locked SPW RMSE down on Clay & Indoor Hard; Betfair Clay Totals LL improved monotonically `+90.6 -> +85.4 -> +81.1 bps` on `n=301`); (3) **Bo5 Match-Specific Player `base_spw`** lifts 430-market Betfair Bo5 BACK ROI `+5.8% -> +13.5% (exB +6.2%)`. **Critical zero-lookahead `MO_Simul(t <= t_deriv)` audit (`betting`):** Raw `MO_Close` vs thin derivative `close_ltp` carries a **24-min median stale-LTP lookahead** (`40.2%` of `PLAYER_WIN_A_SET` never trade after open). Tick-aligned `MO_Simul` confirms **Indoor Hard HC** (Locked `n=98`: `+84.6 bps, -36.35% / -49.77% exB`), **ATP Clay Totals** (Locked `n=179`: `+63.2 bps, -3.53% / -19.10% exB`, persistent `-3.3..-4.5pp` Under-bias), and **`PLAYER_WIN_A_SET`** (`MO_Open` vs `WAS_Open` `n=77`: `+144.8 bps, -78.42% / -87.01% exB`) **ALL stay BLOCKED in Auto-Slate**!
> - **Honest Nulls (NOT shipped):** Main Tour `B5` 4 new causal signal families (`Q4 Race`, `RET Severity`, `Quali Dominance`, `Grass Serve Transfer`, `n=23,584`, `99.8%` join) were all null (`-0.85..+1.30 bps`, `|t|<1.6`) — closing Main Tour Pinnacle Close requires live off-court injury/doubles-pullout feeds. First-Set fast-starter skill (`r=+0.19/+0.17` across `37.5k` Bo3) is real but too small OOS (`-11.7/-1.3 bps`, non-sig) to beat `6%` comm + thin spread.
>
> **Session update (2027-01-02, D-76 & D-77):**
> - **Shipped D-76 ATP Challengers `v5` Full Mechanistic Model (`exp_d76_challengers_v5_oos.py`, `export_v7_live_ratings.py`, `tests/test_v7_r1_lean_pricer.py`):** Root-caused `+196–294 bps` Challenger gap (12/12 worst Locked misses were cold-start `<21yo` prodigies/Junior Slam champs initialized at `-0.95` with sluggish `Q` and zero DOB age or ATP ranking points). Wired 17 compact `ch5_*` cols (`Age-Adaptive Q 2.3x`, causal ATP rankings, DOB age, slow ceiling Kalman, surface specialization share `log1p(n_surf)` vs `log1p(n_prior)`, posterior-variance attenuation) in the same single round-flushed pass + `compute_atp_challenger_v5_logit()` (`<1e-12` swap antisymmetry, strictly ATP Challengers only). Strictly OOS Locked Holdout (`>= 2025-07-01`, `2027` untouched): ALL (`n=13,214`) **`-141.52 bps (t=-9.82)`**, Betfair Close (`n=3,688`) **`-138.5 bps (p=5.97e-7)`**, Betfair Balanced Open (`n=3,131`) **`-159.0 bps` (`+50.2 bps` vs BF Open, `2% qK +11.02%`, `6% qK +12.47%`; 4/4 consecutive years `2023–2026` green even under paranoid 14-day rank lag!)**.
> - **Shipped D-77 Surface-Aware `Hard Bo5` & `Market-Anchored` Derivative Dispersion (`deriv_dispersion_model.py`, `v7_deriv_dispersion_model.json`, `tests/test_deriv_dispersion_production.py`):** Fixed both Hard Bo5 `FAV 3-0` over-pricing (`+4.2 pp` from pooling universal Hard with specialist Clay/Grass) and Market-Anchored epistemic double-counting (`sigma_diff^2 = sigma_matchday^2 + sigma_epistemic^2`). Backward-compatible `predict_deriv_sigmas(..., surface=..., market_anchored=...)`: Market-Anchored `atp_bo5_hard = 0.1219` vs `atp_bo5_nonhard = 0.1479` (**`-54.0 bps`** Locked Pinnacle Hard Bo5, **`-58.8 bps`** Betfair Hard Bo5, All-4-Slam Back ROI **`-0.7% -> +7.7%`**); Market-Anchored `atp_bo3 = 0.1660` (**`-6.5 bps`** Locked `n=1,733`); WTA Bo3 unchanged (`0.1772`). Notified `C:\dev\betting` session & flagged cross-sport Darts (`simulate_match.R` i.i.d. set/leg assumption) in `MODELING-PLAYBOOK.md`.
> - **Main Tour `B5` forensic audit (`n=23,584` PS / `4,251` BF):** WTA Main Tour already beats Betfair Open (`-25.9 bps`, `+9.4 bps` vs PS Close on Locked); ATP Main Tour deficits concentrate in Rising `<50m` (`+253 bps`), Prev-Match RET (`+94/+186 bps`), Q4 Oct–Dec (`+81/+121 bps`), Grass (`+94 bps`), and R128/R64 (`+83 bps`). Re-weighting/XGBoosting existing 64 features was null (`+0.2..+4.6 bps`); cross-tier `v5` injection (`-3.58 bps p=0.017` full 2020–26) was `+3.80 bps` noisy on Locked `n=842` and kept off Main Tour. Next Main Tour alpha requires genuinely new external data (injury/doubles-withdrawal feed, Race-to-Finals clinch status, serve-speed/point telemetry).
>
> **Session update (2027-01-02, D-75):**
> - **Memory-optimized `export_v7_live_ratings.py` + `base_layer_model.py` + `hierarchical_model.py` + `bridge_tennismylife.py`:** Loader+prepare PeakRSS cut **`1,954.5 MB -> 509.1 MB`** (`3.84x` lower; `PeakCommit 3,726.7 -> 2,085.8 MB`), and full end-to-end `export_v7_live_ratings.py` now finishes in **`75.8s`** at **`887.2 MB` PeakRSS / `336.7 MB` EndRSS** (`5,685` rows, `130` cols, 0 anchor failures).
> - **Reproduced & shipped D-71 ATP Challenger `RF_WT_GM_SRGM_DeL` (`exp_d71_round_flushed_oos.py`, `export_v7_live_ratings.py`, `tests/test_v7_r1_lean_pricer.py`):** Locked Holdout (`>= 2025-07-01`, `2027` untouched) pure ATP Challengers (`C`): ALL (`n=13,152`) **`-16.84 bps (p < 1e-4)`**, Betfair Close (`n=3,688`) **`-21.59 bps (p = 0.0059)`**, Betfair Balanced Open (`n=3,131`) **`-21.54 bps (p = 0.0111, 2%qK +2.95% / 6%qK +2.42%)`**. Wired 9 `rf_*` columns into `v7_ratings.parquet` + `compute_atp_challenger_rf_logit_shift()` strictly for ATP Challengers with `<=10d` same-event expiry & `<1e-12` swap antisymmetry. Main Tour `RF_WT_Ace_RPW` failed OOS replication on TRUE `B5` (`+1.42..+9.77 bps`) and was honestly **NOT shipped**.
> - **AO 2027 launch readiness:** Re-priced 2027 Slam & Year-End #1 futures from fresh `2026-12-19` `v7_ratings.parquet` (`tennis_2027_slam_futures.json`, `8.66s`, `N=20,000`: AO ATP Sinner `57.7%` / Alcaraz `31.8%`; WTA Rybakina `21.6%` / Sabalenka `13.8%` / Gauff `12.6%`). Live WTA API shows Brisbane (`800`, `2027-01-03`) has `38/38` entrants (`0` seeded); AO (`901`, `2027-01-17`) `/players` returns `404` until draw week (~Jan 10–14) — dispatch `event-forecast.yml --group 901` once published.
>
> **Session update (2027-01-02, D-74):**
> - **Audited H2H recency decay (`180d–1825d`), serve/return-decomposed H2H residuals, and tilt/code-violation negative control on clean `2022–2023` tune window (`2024–27` untouched):** All strictly antisymmetric H2H variants were null/slightly negative vs `wf_v6`, `Elo+Hier`, and `Pinnacle Close` (`r = -0.006..-0.020, p = 0.17..0.66`), and symmetric serve-sum residuals were null vs `obs_avg_spw - hier_avg_spw` (`r = +0.0081, p = 0.58`). Logged as `D-74` and row `#10` in `docs/research-experiments-log.md`; skipped `tune_scratch/` retrain.
> - **Verified live state & test health across `dropshotverse` + `C:\dev\betting`:** PR #114 (`f65f8af`, D-73 `sportweather v0.2.0`) is already merged to `main`; `C:\dev\betting` D-66 WTA ITF freshness gate (`tennis_rating_fresh()` in `build_value_sheets.py` & `price_tennis_multibookie.py`) and D-70 Market-Anchored `NUMBER_OF_SETS` (`price_tennis_derivatives.py` & `betfair_auto_slate.py`, with Indoor Hard & `PLAYER_WIN_A_SET` blocked) are already live and passing (`108` dropshotverse / `60` betting tennis tests PASS). D-71 `v7_ratings.parquet` schema PR (`RF_WT_GM_SRGM_DeL`, `RF_WT_Ace_RPW`) remains queued until free RAM (`1.16 GB` during this check) allows a full `export_v7_live_ratings.py` dry run and Tune (`< 2025-07-01`) betas are committed in a reproducible script.
>
> **Session update (2027-01-02, D-73):**
> - **Migrated `dropshotdata/scripts/sportweather_bridge.py` onto native Python `sportweather v0.2.0` (`import sportweather as sw`):** Removed duplicated 15-venue dict and hand-ported physics formulas (`test_sportweather_bridge.py` 3/3 PASS); now inherits all 31 tennis venues and shared R+Python Parquet cache.
>
> **Session update (2027-01-01, D-72):**
> - **Shipped Native 2-Level Hierarchical Set Dispersion (`sigma_diff_set_override`) & Hold Clutch (`hold_shift_override`) in `derivative_markets_gh.py` (`tests/test_2level_set_dispersion.py`):** Exact 3-node inner set Gauss-Hermite integration (`0.00e+00` drift when `0.0`/`None`; `< 1e-12` P1<->P2 swap symmetry when `> 0`). Strictly Pareto-dominant to enable on **ATP Clay only** (`ATP_Clay_Bo3: [0.20, 0.140, 0.060]`, `ATP_Clay_Bo5: [0.140, 0.130, 0.080]`): lifts Locked Betfair **ATP Clay Game Handicap (`n=160`) `+39.85% -> +48.43%` (`-2%` spread `+44.58% -> +56.42%`, Roland Garros Bo5 `+37.46% -> +63.12%`)** and cuts **Roland Garros Bo5 Totals by `-119 bps`**, while keeping Hard/Grass/Indoor/WTA at `sigma_diff_set = 0.0` (preserving `LIVE_ELIGIBLE Totals` at `+16.79%`). Wired live alongside same-week `wk_shock` in `C:\dev\betting`.
>
> **Session update (2026-12-31, D-71):**
> - **Post-`D-69` Indoor Hard Handicap & Totals audit (`betfair_tennis_totals_hc_2024_2026.parquet`, `eval_betfair_kelly.py` `2%`/`6%` AU):** Keep Indoor Hard **BLOCKED** in `C:\dev\betting` Auto-Slate for BOTH Handicap (`LOCKED n=81`: `dLL=+0.00671`, `6%qK=-48.41% exB=-72.39%`; `TUNE n=41`: `-59.81%`) and Totals (`LOCKED n=60`: `dLL=+0.01257 p=0.949`, `2%qK=-15.14%`, `6%qK=+7.62% exB=-5.44%`; `TUNE n=24`: `-96.65%`). Also flag `Chall+125 HANDICAP` (`LOCKED n=146`: `6%qK=-22.77% exB=-36.50%`). Outdoor Hard (`+18.6%` Totals / `+9.5%` HC) & Bo5 Slams (`+28.3%` Totals / `+27.0%` HC) stay strong at `6%` AU.
> - **Shipped Wave 4 `H4` `(sigma_sum_override, sigma_diff_override)` in `derivative_markets_gh.price_tennis_games_and_handicaps()` + `compute_same_week_cpi_shock()` / `same_week_cpi_logit_shift=0.0` in `export_v7_live_ratings.compute_matchup_base_spw()`:** Zero legacy drift (`None`/`0.0` defaults). Cuts Locked ATP Main (`n=2,158`) TG CRPS `3.6179 -> 3.6044` (`H4`, `p=0.0107`) -> `3.6022` (`+wk_cpi`, `p<1e-4`), and improves Locked Betfair `HANDICAP` ALL (`n=1,310`) `6%qK +2.70% -> +6.39% (exB +0.63% -> +4.97%)`.
> - ~~**Follow-up PRs (queued, NOT yet in `v7_ratings.parquet` schema):** (1) Wire round-flushed ATP Challenger `RF_WT_GM_SRGM_DeL` (`Pure C n=3,285`: Close `-30.2 bps p=0.004`, Open `-21.7 bps p=0.060`) and Main Tour `B5` `RF_WT_Ace_RPW` (`ALL n=1,963`: `-5.4 bps p=0.045`, `PS n=842`: `-8.8 bps p=0.064`, `M1->M2+ ace r=+0.1539/+0.2065`) once RAM allows full `export_v7_live_ratings.py` dry run;~~ **DONE (2027-01-02, D-75):** memory-optimized `export_v7_live_ratings.py` (`887 MB` PeakRSS full run), reproduced & wired ATP Challenger `RF_WT_GM_SRGM_DeL` (`-21.59 bps p=0.0059` Close / `-21.54 bps p=0.0111` Open) into `v7_ratings.parquet` (130 cols) + `price_v7_matchup()`, and rejected Main Tour `RF_WT_Ace_RPW` (`+1.42..+9.77 bps` on `B5`). (2) In `C:\dev\betting`, keep Indoor Hard blocked & pass Wave 4 `H4` sigmas (`v7_deriv_dispersion_model.json`) into `price_tennis_games_and_handicaps()`, and keep `tennis_first_set_winner` discarded (23.6k Pinnacle check confirmed `s1_v1` beats `i.i.d.` `-10.2/-19.9 bps`; Betfair `n=122` `s1_v1` non-sig `-20.0 bps p=0.297`, cold-start null).
>
> **Session update (2026-12-31, D-70):**
> - **Wired ATP 126k ITF Futures + Challenger Online Kalman (`kal_mu`) into live `price_v7_matchup()` (`export_v7_live_ratings.py`):** Mirrors D-66 WTA (`ATP_LOWER_KALMAN_BLEND_WEIGHT = 0.70` for `r1_l2_lean` on `C`/`Q`, `ATP_FALLBACK_KALMAN_BLEND_WEIGHT = 0.75` for `ridge_bt_v71`, `ATP_MAIN_KALMAN_BLEND_WEIGHT = 0.0` proven null `+0.00001 p=0.926`). Strictly causal Locked Holdout (`>= 2025-07-01`): Fallback cuts Close LL **`-245.2 bps` (`p = 1.51e-14`, `n = 3,530`)** and Balanced Open **`-227.1 bps` (`p = 2.58e-11`, `n = 3,001`)**; Lower-Tier Rich cuts Close LL **`-102.8 bps` (`p = 0.000393`, `n = 2,615`)** and Open **`-99.0 bps` (`p = 0.00105`, `n = 2,227`)** across 96.7% of live 2026 ATP Challenger volume.
> - **Exposed coherent Number-of-Sets (`p_2_sets..p_5_sets`), Win-a-Set (`p_p1_wins_set`, `p_p2_wins_set`), & `(sigma_sum_override, sigma_diff_override)` in `derivative_markets_gh.py` / `price_v7_matchup()`:** Root-caused Dec 28 Betfair `NUMBER_OF_SETS` / `PLAYER_WIN_A_SET` losses to standalone `wf_v7` Match Odds seeding. Market-Anchored `MO_Open` + Wave 4 `H4` beats Betfair Close on `NUMBER_OF_SETS` (`n = 78` Bo3: **`-119.9 bps p = 0.040`**, `6% AU qK +34.3% / exB +30.8%`), while `PLAYER_WIN_A_SET` (`n = 83`, `+155..+173 bps` on `MO_Open`) stays permanent DISCARD.
> - **Cleanly falsified (NOT shipped, logged in `DECISIONS.md` D-70 & `research-experiments-log.md`):** AR(1) set-to-set form, Student-t form, Bo5 `sigma_diff=0.130` override (hurts CRPS + BF Bo5 Slams), tour-specific `B5` heads, 6 new orthogonal Main-Tour offsets on `B5`, and `RidgeBT_Fast` Slam Outrights (reverses `+44.9 bps p=0.001` on Locked `2024-26`; keep shipped `A0_Prod_Elo5050_sig50`).
> - ~~**Optional follow-up in `C:\dev\betting`:** wire Market-Anchored `NUMBER_OF_SETS` via `price_set_betting_from_match_prob(..., sigma_sum_override=..., sigma_diff_override=...)` in `price_tennis_derivatives.py` and keep `PLAYER_WIN_A_SET` excluded.~~ **DONE (verified 2027-01-02):** live in `price_tennis_derivatives.py` (`predict_number_of_sets`, `price_betfair_number_of_sets_markets`) & `betfair_auto_slate.py` (`tennis_number_of_sets_2dgh`), with Indoor Hard & `PLAYER_WIN_A_SET` blocked (`60` betting tennis tests PASS).
>
> **Session update (2026-12-27, D-68):**
> - **Shipped Dual-Track Terminal Point-Win & Serve/Return Quality (`p_point_geo` vs `p_point_full`):** added `dropshotdata/scripts/point_win_dual_track.py` and `tests/test_point_win_dual_track.py` (Playbook Sec. 11 Layer 1 companion to `wp_neutral.py`). Strictly OOS on held-out `2025-2026` MCP (`245,559` pts, `1,683` ATP/WTA matches, Hard/Clay/Grass; `2027` untouched): Track A `p_point_geo` cuts LL `0.66600 -> 0.66352` (`-0.00248`, 95% CI `[-0.00280, -0.00216]`, BreakPoints `-0.00404`) and causal Track B `p_point_full` cuts LL further to `0.66079` (`-0.00273` vs Track A, `-0.00521` vs `TourSurfaceAvg`, wins 11/11 cuts). Independently validated on `2025-2026` US Open (`92,468` pts, `502` matches: Track A `-0.00182`). Exact zero-sum POAE (`0.00e+00`), exact neutral identity (`0.00e+00`), and odd-even skill reliability (`+0.3978/+0.4252` vs `+0.1271/+0.1282`).
> - **Task 2 Pre-Match Walk-Forward Ablation (`prematch_causal_features.py`, `eval_task2_pinnacle_betfair.py`):** verified existing 64-feature all-tier `B5` (`base_layer_model.py`) across full expanding `2020-26` Pinnacle (`n = 23,584`, `0.58838 -> 0.58785`, `-0.00053`, `p = 0.058`, gap `+0.00516 -> +0.00463`) and `2023-26` Betfair Close (`n = 4,428`, `0.59405 -> 0.59276`, `-0.00128`, `p = 0.035`, gap `+0.00691 -> +0.00563`, ROI3 `-1.19% -> +2.14%`). Honestly **rejected (NO-SHIP)** all 3 new tour-only candidate offset families (`SlamLookAhead`, `FatigueTravel`, `DualTrackSR` pre-match offset) after strict walk-forward showed null 7-yr Pinnacle LL (`-0.00003..+0.00003`, `p = 0.65..0.76`) and logged all results in `docs/research-experiments-log.md`.
>
> **Session update (2026-12-27, D-67):**
> - **Shipped Dual-Track In-Match Win Probability (`wp_neutral` + `wpa_neutral` alongside `wp_full`):** added `dropshotdata/scripts/wp_neutral.py` (re-exported via `inmatch_seeding.py`) and `tests/test_wp_neutral.py` (87/87 PASS, 0 FAIL). Scoreboard-only exact Markov/DP `wp_neutral` uses tour/surface average `p_srv_avg` with zero player-identity inputs (exact `0.500` at 0-0, Bo3/Bo5, 10-pt Slam deciding TB, exact zero-sum + martingale `wpa_neutral`) for fair clutch/WPA player credit across favourites and underdogs. Verified on 2026 US Open main draw (`47,431` pts, `254` matches: C1 `0.500000`, C2 `100.0%`, C3 `-0.0068`, LL `0.57940`, Brier `0.18329`).
>
> **Session update (2026-12-12, D-66):**
> - **Fixed `days_since_last = 21.0` fabrication bug** in `export_v7_live_ratings.py` (1,440 inactive players across 401-545d lookback gap now carry true `days_since_last` capped at 365.0; hard `stale_fab == 0` anchor added).
> - **Wired WTA 197k ITF Kalman into WTA Lower-Tier (`tourney_level in {'C','Q'}` at `w = 0.70`) and Fallback (`ridge_bt_v71` at `w = 0.93`)** inside `price_v7_matchup()`: untouched holdout (`n = 1,013` Close / `n = 837` Open, 0 mismatches) cuts fallback LL `-0.02349` Close (`p = 0.000381`) and `-0.01639` Open (`p = 0.0240`).
> - **Completed ATP Bo5 (`n = 88`, Holdout `n = 47`), ATP Bo3 (`n = 305`), and WTA Bo3 (`n = 281`) 2D-GH Set Betting audit:** shipped `v7.2` stands; Hold/Break + TB skew, altitude residual beyond CPI, and 10-pt Bo5 deciding tiebreak were all null on untouched holdout and not shipped.
> - ~~**Pending 1-line hook in `C:\dev\betting` (`build_value_sheets.py` / `price_tennis_multibookie.py`):** allow `kal_var <= 0.55` & `dsl <= 150` in `tennis_rating_fresh()` so rising WTA ITF/125K players (currently 11.8% of H2 2026 WTA 125K/Quali matches dropped by `eff_matches < 6` / `n_prior < 10`) flow into Tab 2 cleanly.~~ **DONE (verified 2027-01-02):** live in both `build_value_sheets.py` (`_tennis_rating_fresh`) and `price_tennis_multibookie.py` (`tennis_rating_fresh`).
>
> **Audit update (2026-12-10, D-64):**
> - **v7 physics-offset head (`R1_v7_Lean`) did NOT clear the 0.002 charter bar:** delta over v6 is `-0.00013` LL (95% CI spans zero) and trails Base on 2026 Betfair (`n = 983`). Verified full-sample gaps (model minus close): Pinnacle `+0.0052` (`n = 23,584`, CI `[+0.0035, +0.0069]`), Betfair 2023-26 `+0.0073` (`n = 5,008`, CI `[+0.0039, +0.0109]`), Betfair 2026 5pp ROI `-2.81%` (`n = 983`, CI `[-15.67%, +10.53%]`).
> - **Withdrawn claims (do not cite):** Kalman/ITF `-0.0299` and set-betting `-0.01985` are withdrawn until producing scripts are committed in git.
> - **Frozen holdout:** `model-card.json` now locks `"2027 ATP/WTA season (post-2026-12-10)"` untouched. Re-score `inplay_setbreak_gh` (`prior_strength=150`) and any new candidates on 2027 once only, with per-match predictions saved alongside closing prices.
> - **Experiment log restored:** `docs/research-experiments-log.md` restored from `c981a2a` with all post-`c981a2a` entries merged; never trim it.
>
> **2022-23 backfill FIXED (D-55).** All 5 years (2022-2026) are now usable -
> the shrink-factor re-estimate (queue item 3) is unblocked.
>
> **NEW DIRECTION (2026-09-15 evening): forecast every upcoming ATP/WTA
> event, published on ITG, emulating the US Open sim page** (pre-match
> bracket forecasts only, NOT the live in-match work - that's Slam-only
> infrastructure and out of scope). **Live now**: Beijing WTA is published
> and rendering at inthegame.blog/tennis/upcoming (provisional - field still
> 76/96, 0 seeds). Two real production bugs found and fixed live during
> dispatch (a NaN-uid crash, and qualifying-tournament entrants inflating
> the main-draw count past its slot limit). A generic multi-event ITG page
> shipped (`inthegame-blog` PR #694) - a new event needs no new page, just
> another `tournament_id` in the data files this reads.
>
> **China Open (Beijing, started 2026-09-30) is still the last published forecast
> as far as this repo knows.** Last known state is 2026-09-15 (published). The
> worker did not read R2, so this is not checked since. Issue #44's prune
> drops it on the next write, and nothing writes until then.
> Clearing it is Awaiting Pete item 7.
>
> **ATP is still blocked on a per-tournament field/entry list** - the
> calendar (61 events, full season) and a validated deep ranking source
> (150 ranks, `tennisexplorer.com`) are both solved, but nothing found
> gives who actually entered a SPECIFIC tournament (Wikipedia only
> sometimes has 8 seeds; the official site is Cloudflare-blocked; a
> third-party "entry list" site failed a plausibility check). **Next real
> step is the entry-rules reference** (plan item 3) - not started. Full
> detail, every source tried and why it failed:
> [plans/all-events-forecast.md](plans/all-events-forecast.md) - read that
> before picking this up, it is a multi-session project, not a queue item.
>
> **Read first if you are cold:**
> - The market question is CLOSED (D-5, D-6, D-10). Fourteen rounds, a clean
>   2026 forward test, no exploitable edge. Do not reopen it without new data -
>   [issues/36](../.scratch/dropshot-tennis-engine/issues/36-forward-test-2026.md).
> - The US Open is OVER (final 2026-09-13). The laptop capture/live-sim tasks
>   are DISABLED (2026-09-15) - the event no longer needs them. The Cloudflare
>   Worker's GitHub Actions backup self-expires 2026-09-16T02:00Z.
> - C vs D is OPEN again, not settled (D-51 reverses D-18) - see queue item 2
>   under "Queued, ranked" above it in this file. Nothing published is
>   affected either way; `--live-score` stays off.
> - PR #34 is CLOSED, not merged (D-52) - superseded by code already on `dev`.
>   Its surviving fatigue/bye piece was re-implemented fresh (D-53).
> - `main` tracks `dev` via PR through #37; local `main` needs a `git fetch`
>   if it looks stale (it is not behind on GitHub, just unfetched locally).

## Session handover - 2026-09-07

**Shipped to `main`** (five PRs, each reviewed before the PR existed):

| PR | what |
|---|---|
| #31 | in-match seeding at POINT-level resolution, behind `--live-score`, off by default |
| #32 | CI - the in-match suite plus a guard that fails the build if a producer passes `--live-score` |
| #33 | WTA calendar paging fix, and `rescore_after_final.py` |
| #35 | daily tennismylife archive, and Wimbledon capture |

**Running when this session ended.** A four-year US Open backfill, detached and
already orphaned from the session that started it, so it survives a close.
Roughly 6.5 hours total, ~1.3 GB, about 944 matches a year.

- progress: `ls dropshotdata/raw/usopen/<year>/matches | measure` (expect ~944)
- log: `%TEMP%\claude\C--dev-dropshotverse\...\scratchpad\backfill.log`
- **resumable**: `backfill_done.json` per year, saved every 25 matches. If it
  dies, re-run `capture_usopen.py backfill --year <y>` and it skips what is done.
- nothing alarms if it fails. Nobody is watching it.

**Dated, needs nothing from anyone:**

- **2026-09-13** - US Open men's final.
- **2026-09-14 08:00** - scheduled task `DropshotverseRescoreAfterFinal` runs
  `rescore_after_final.cmd`, settling arm C against arm D on real late rounds.
  Log: `dropshotdata/raw/usopen/rescore.log`.
- **2026-09-16 12:00** - the 5-minute capture and 30-minute live sim tasks stop.
- ~~**~2026-09-23** - dispatch `event-forecast.yml` group `1020` for Beijing
  once the field shows 96 entrants and 32 seeds.~~ **SUPERSEDED 2026-09-15**:
  Pete's call was to dispatch provisional NOW rather than wait - done, and
  it's live and rendering on ITG (see the top banner). The field is still
  76/96, 0 seeds at time of dispatch; re-dispatch nearer 09-30 once it
  completes to move `source` from `provisional` to `locked`. **Dispatch with
  `--ref` matching where the code lives**; `gh workflow run` defaults to the
  default branch, which cost two confusing failures. Related and worth
  knowing generally: a `schedule:` trigger only ever fires from the DEFAULT
  branch, so a cron
  workflow sitting on `dev` does nothing at all - that is why the tennismylife
  archive had to reach `main` to work, not merely to be tidy.

**Queued, ranked:**

1. **PR #34 is STALE, not mergeable - do not merge as-is (D-52).** Base is
   `dev` (not `main`), and `dev` has diverged since 2026-09-07: it now shows
   `CONFLICTING`. Worse, the D-46/D-47 `DSV_W3_LAYOFF_FIX` env-var mechanism
   (shipped 2026-09-10, superseding this branch) already solves the layoff
   half of what PR #34 does, by a different, incompatible mechanism - PR #34's
   `round_aware`/`first_round`/`IN_EVENT_WEEKS` symbols don't exist in current
   `dev` at all. What PR #34 still has that `dev` does NOT: the D-28
   fatigue/bye fix (`fatigue_diff` is still hardcoded to 0.0 in
   `xgb_bt_rating.py:429`, wrong for Beijing's 96-into-128 draw with byes).
   ~~**Next action: re-implement just the fatigue/bye piece against current
   `dev`.**~~ **DONE 2026-09-15 (D-53)**: `first_round` param on
   `build_round_pred_matrices`, default `None` (every existing caller
   untouched by construction, no `round_aware` flag needed this time), wired
   through `simulate_wta_event.py` behind the same `n_seeds >= n_byes` guard
   PR #34 had. 8 anchors pass in `tune_scratch/test_w3_fatigue_bye.py`.
   Committed and merged to `main` (PR #38). **PR #34 closed without
   merging** the same session.
2. ~~**Verify per-year field coverage** on the backfilled 2022-24 tapes.~~
   **DONE (D-54): found 2022-23 unusable as captured** (no `P1SetsWon`/
   `P2SetsWon` field). ~~Pete's call: build the fix.~~ **DONE 2026-09-15
   (D-55).** Not the approach that failed once before (SetWinner is a
   tape-provided field here, not derived from GameWinner replay) - checked
   it against `P1GamesWon`/`P2GamesWon` instead of the missing running total.
   733/946 (2022) and 754/963 (2023) directories now pass with zero anchor
   failures, 512/514 singles matches recovered. `usopen_2022_points.parquet`
   / `usopen_2023_points.parquet` written (gitignored; regenerate via
   `tune_scratch/build_point_table_legacy_years.py`).
3. **Shrink factors / hier vs serve-return Elo: DEPARTED, Pete's call
   2026-09-15 - not important right now.** Real progress made first: a
   player-identity crosswalk for the 2022-25 tapes (D-55/D-56/D-59, now
   100% clean on all 159 top-20 seeds across both tours and 4 years) and a
   first real hier-vs-actual comparison (`tune_scratch/hier_vs_actual_serve_examples.py`,
   712 matches) that flipped the direction of the question - hier reads
   UNDER-dispersed (ratio 0.831) on this sample, not over-dispersed the way
   D-40/41/42 assumed, though still inside the same wide, unstable range
   those gave (0.78-2.40). Pick up fresh when this becomes a priority again;
   don't restart the crosswalk work, it's done and committed.
4. **`event = match_id[0]` mistags qualifying-round (5-digit) matches by
   tour (D-56).** Confirmed on real players - ATP men under `event="2"` ids
   (`21109`), WTA women under `event="1"` ids (`12113`). 4-digit main-draw
   ids are fine. ~~Needs its own investigation: does anything downstream
   trust `event.isin(["1","2"])` for a 5-digit id today.~~ **DONE (D-57):
   yes, real damage found and fixed.** `SERVE_BASE`'s drift check
   (`screen_inmatch_seeded.py`) computed tour_avg over all 688 matches
   instead of the 254 main-draw ones - moved the ATP figure 0.611 -> 0.628,
   a real 0.017 shift. Fixed both `SERVE_BASE` and the drift check to
   main-draw-only. Re-ran the rescore: **C vs D is unchanged** (the seeding
   solve only uses `SERVE_BASE` as a symmetric centre), so D-51's
   conclusion stands. The C/D scoring itself was never contaminated - it
   already skips matches with no live-draw pre-match number. ~~Still open:
   audit every reader of `usopen_2026_points.parquet`.~~ **DONE.** One more
   had it - `inmatch_wp_calibration.py` (ticket 09's original arm A/B work,
   not on the active decision path, and with no protective gate at all) -
   fixed the same way (254 main-draw matches, 434 excluded).
   `screen_inmatch_recalibrated.py` was never at risk (reads
   `screen_inmatch_seeded.py`'s already-filtered output. ~~Root cause still
   open: `build_point_table.py` doesn't distinguish main-draw from
   qualifying/doubles when writing the tape.~~ **DONE (D-58): fixed at the
   source.** `build_point_table.py` and
   `tune_scratch/build_point_table_legacy_years.py` now filter to
   4-character match ids before writing; all 5 years regenerated (2022
   46,678 pts/252 matches, 2023 44,939/253, 2024 44,783/253, 2025 45,037/248,
   2026 47,431/254). Re-ran the full rescore end to end - numbers match the
   pre-fix run exactly, confirming this was a true no-op for every current
   consumer. **D-56 is fully closed**, nothing left queued on it.
5. **C vs D reopened (D-51).** The 09-15 re-score reverses D-18 on more late-
   round evidence (5,971 points vs the original 7 matches): arm D now beats
   arm C. Not urgent - `--live-score` is off and nothing published is
   affected - but do not cite D-18 as settled until this is re-run on a full
   season rather than one event's late rounds.

**Undecided, and why - the serve/return rating.** Branch
`feat/serve-return-ratings`, NOT merged, research-grade.

- The hierarchical model has always carried a per-player serve and return skill.
  `ratings.parquet` ships only `elo_overall`, `bt_rating`, `age`.
- A paired serve/return Elo was built (D-33) at both point and game level.
- **hier is ahead on ordering** on the only test with no absorption in it: the
  2026 tape, ratings frozen before the event. hier +0.478, best Elo +0.444.
- **The K sweep was invalid** (D-40). It scored each K by aggregating pre-match
  ratings across 2022-23 and correlating with performance over that same
  window, so a fast-adapting rating absorbed the outcomes it was judged on.
  Correlation rose monotonically with K and never turned over - the tell. On
  the tape the ordering reverses.
- **The shrink is free** (D-41), confirmed out of sample by a hash split:
  correlation identical to three decimals, calibration recoverable without
  spending a model parameter.
- **But the shrink factor cannot be estimated from one tournament** (D-42), and
  this undercuts every dispersion figure quoted this session. hier reads **1.38
  on one random half of the tape and 2.40 on the other**. 1.96, 0.95 and 0.78
  are point estimates with error bars wide enough to contain each other.

**Deliberately not done:**

- **Nothing published to ITG.** Publishing a serve rating whose spread is not
  yet estimable would be the plausible-looking wrong number this repo keeps
  getting bitten by.
- **`--live-score` left off.** Measured and better, but the switch-on checklist
  is unfinished, and one item needs a match actually in progress.
- **Roland Garros and the Australian Open not added** to the capturer. RG
  serves nothing on this path shape; ausopen.com returns 200 HTML for every
  path, a soft 404 that briefly looked like a hit (D-37).

## Awaiting Pete

1. ~~**Mint the GitHub token for the ITG Worker**~~ - **DONE 2026-09-06 13:41
   UTC** (the gh CLI token, Pete's call). The backup producer is armed: the
   Worker dispatches `live-projection.yml` when R2 is >40 min stale, until
   `TENNIS_LIVE_UNTIL` (2026-09-16T02:00Z). Verified by an API dispatch: green
   in 2 min 43 s. #4 closed. Laptop stays primary through the final by choice;
   per event, bump `TENNIS_LIVE_UNTIL` and `INPUTS_TAG` if the vintage changed.
2. **Do not publish a "we match the market" claim** (D-4, a recommendation):
   the 0.00073 gap is from a burnt holdout, and the 2026 forward test puts the
   honest gap at 0.0247 with 38% accuracy when dissenting.
3. ~~**Republish the model-inputs Release and commit the 2026-09-09 cutover
   (D-40 to D-43).**~~ - DONE: Release republished, PR #36 merged 23:02 AEST.
4. ~~**Flip `DSV_W3_LAYOFF_FIX` before Beijing (D-46).**~~ - **DONE 2026-09-10
   00:05 (D-47)**, with the debutant case (NaN, learned) and the second
   retrain (D-48 keep-all, D-49 rust, D-50). Republish the model-inputs
   Release and PR are in the same session.
5. ~~**Watch the first scheduled runs on the new bag**~~ - EXPIRED (monday
   sweep 2026-10-29): those runs were 2026-09-10, seven weeks ago.
6. **Rust refinements, only if the comeback slice keeps rewarding it**: weight
   a match by sets or games played, and by whether it was won. D-49.
7. EXPIRED (monday sweep 2026-11-23): issue #44 was closed 2026-10-27. Text kept for the Validate-step note.
   **Issue #44: take the China Open off the published forecast.** Nothing
   writes until a run happens. Dispatch `event-forecast.yml` with group `1020`:
   a started event is not forecast, the three files are pruned to empty, and the
   run ends 0 with no model work. Two things stand in the way: the Validate step
   reads `ev.iloc[0]` and fails on an empty table (the exact edit is in the
   issue #44 summary; `.github/` was off limits to the worker), and the worker
   cannot write R2. Alternatively run `simulate_wta_event.py --group 1020`
   locally and upload the three files with wrangler. Schedule decision: manual
   dispatch stays, no cron (D-60). Say so if you want a cron.

## Open queue

1. **[#5](https://github.com/peteowen1/dropshotverse/issues/5)** - publish
   match-pairing/fixture data so the blog can build a real bracket. No blog
   consumer exists yet.
2. **Between events: a ratings-led page** (option A). dropshotverse side DONE
   2026-09-07: `ratings-refresh.yml` daily 06:00 UTC (3 min 50 s), hard
   anchors, `ratings_as_of` column, warn-level alarm; first real run
   published. Blog side: date label fixed on inthegame-blog dev; the
   finished-event hero is **inthegame-blog#660** (ITG session). Then option B,
   a Beijing forecast (field seeds ~2026-09-23).
   **Option B built 2026-09-07**: `simulate_wta_event.py` + `event-forecast.yml`
   publish any WTA event's pre-draw forecast to `upcoming_predictions.parquet`;
   the blog page for it goes with #660.
   Plan: [plans/between-events-ratings.md](plans/between-events-ratings.md).
3. ~~**Live sim: five measured fixes**~~ - **DONE 2026-09-06**: 270 s to 68 s
   steady state (127 s on a cold snapshot cache), every function verified
   identical on the live inputs and the seeded end-to-end output compared.
   Left on the table: the prepare-cache bypass (~20 s) and `hm.p_match` in
   the pairwise loop. [issues/40](../.scratch/dropshot-tennis-engine/issues/40-live-sim-profile-and-redundancy.md).
4. ~~**Cull `scripts/`**~~ - **DONE 2026-09-06**: 32 superseded scripts to
   `scripts/archive/` (77 to 45 files), 26 unreferenced artefacts deleted
   (55 MB). `_common.py` deferred to the paths-relative change. Ticket 40.
5. ~~**Make the scripts' paths relative**~~ - **DONE for the live path
   2026-09-06**: `scripts/_common.py` carries `DD`/`SCRATCH`/`BLOG`/`RAW`
   resolved from the file's location; 14 live-path modules use it; the
   workflow runs on `ubuntu-latest` with no junction. Still hard-coded: ~20
   research scripts in `scripts/` and most of `tune_scratch/`. Convert them
   when touched, not as a project.
6. ~~**The surface rating is not a self-correcting rating.**~~ - **TESTED AND
   SHIPPED 2026-09-09 (D-42)**: `p_s` is now the default. On the 2022-23 tune
   window the retrained XGBoost is +0.0012 log-loss WORSE (paired t +1.7): the
   old column was a surface residual and that was signal. Pete chose the
   correct rating anyway. Revisit only as "both columns", never as a swap back.
7. ~~**[#1](https://github.com/peteowen1/dropshotverse/issues/1) - hier tail
   bug, downgraded (D-12).**~~ - **ANSWERED 2026-09-09 (D-41)**: the surface
   offset was absorbing half of every match's form; fixed with
   `DSV_SURF_RW_SCALE=0.0`. Standalone point model 0.745 -> 0.698; through
   XGBoost, aggregate unchanged, tail rows better. Issue #1 can close on this.
8. ~~**[#2](https://github.com/peteowen1/dropshotverse/issues/2)** - the WTA
   public live-scores API. Its in-play fields have never been observed
   populating.~~ - **ANSWERED 2026-11-17 (D-61)**: `Serve`, `PointA`/`PointB`
   populate for a `P` match; the feed can roll back, so pick the newest
   `LastUpdated`. Tiebreak points and non-`P` states still unseen. Nothing is
   built on it yet.
9. ~~**`DropshotverseUSOpenCapture` exits 1 intermittently.**~~ - **FIXED
   2026-09-06**: a `ConnectionResetError` mid-read escaped `fetch()`'s retry
   (it is an `OSError`, not a `URLError`) and killed the sweep. Now retried.

10. **[#45](https://github.com/peteowen1/dropshotverse/issues/45)** - same
    player, different ids across the published files. Root cause was the TML
    bridge minting a synthetic id on any name spelling difference; fixed in
    `bridge_tennismylife.py` (looser keys, ambiguous ones dropped), which the
    daily ratings refresh and the live projection both use, so the next runs
    carry the real ids. (b) is now fixed: `build_blog_data.draw_uids_by_tour`
    also unions in `blog/live_predictions.parquet` (the ratings-refresh workflow
    fetches it from R2, optional), so late entrants such as Bu get a ratings row;
    checked against the real archive (Bu `atp:207352` and Knutson `wta:213873`
    both land in the pool; test `tune_scratch/test_draw_uids_union.py`). Takes
    effect on the next ratings-refresh run. **Still open:** (a)
    `tennis/draw.json`'s producer is not in this repo (`us_open_2026_drawonly.json`
    here is the only local copy, dated 2026-08-31 and still carrying
    `wta:NEW_Gabriela_Knutson`), so its `NEW_` ids need fixing where it is built
    (the blog repo's tennis draw workflow); the live projection's own ids heal
    on its next run with the bridge fix.

## Live deadlines (absolute dates)

> EXPIRED (monday sweep 2026-11-23): the two 2026-09-13 US Open items below are ten weeks past. Whether the
> post-final rebuild of `usopen_2026_points.parquet` was run was not checked; if arm D still matters, re-date it.

- **2026-09-13, after the final** - rebuild `usopen_2026_points.parquet`
  (`python build_point_table.py`) and re-run `screen_inmatch_seeded.py` then
  `screen_inmatch_recalibrated.py`. That is the late-round validation arm D
  needs before it ships, and it cannot be done earlier because the matches
  have not been played.
- **2026-09-13** - US Open men's final. `live-projection.yml` has no expiry.
  The laptop tasks run to **2026-09-16 12:00 local** (2026-09-15 22:00 New
  York); the point capture still depends on the laptop.
- ~~**2026-09-23** - dispatch `event-forecast.yml` with group `1020` for the
  China Open (Beijing, starts 2026-09-30) once the field shows 96 entrants
  and 32 seeds. On 09-07 it was 76 of 96 and 0 seeded, and the pipeline
  correctly refuses a partial field without `allow_partial`.
  **A dry run on 09-07 found it could not have run at all**: the calendar
  fetch took one page of 100, so a full-year window ended on 2 March and
  Beijing (30 September) did not exist as far as the simulator was concerned.
  Fixed - it pages now, 523 tournaments over 6 pages, and refuses a calendar
  shorter than the endpoint's own `totalElements`. Re-verified end to end on
  `dev`: Beijing resolves, 76/76 entrants at 100%, and it stops at the field
  guard as intended. **Dispatch with `--ref` matching where the fix lives**;
  `gh workflow run` defaults to the default branch, which cost one confusing
  failure here.~~ *Moot 2026-10-25: the China Open started 2026-09-30; see
  Awaiting Pete 7.*
- **2026-09-14 08:00** - scheduled task `DropshotverseRescoreAfterFinal` runs
  `rescore_after_final.cmd` once: rebuild the point table, re-run both in-match
  arms, print the late-round comparison beside the numbers on record. Log at
  `dropshotdata/raw/usopen/rescore.log`. Run early it reports that the later
  rounds are missing and stops. This is what settles C versus D on more than
  7 matches.
- **After the final** - `event_status = complete` lets the site render a
  result; the freshness alarm downgrades stale-while-complete to a note.

## Recently landed (2026-09-06)

- **Evening batch (PRs #15-#18):** live sim 276 s to 68 s with outputs
  identical (ticket 40); `scripts/` culled 77 to 45 files and 55 MB of dead
  artefacts removed; the live path resolves its own paths via `_common.py`
  and the Actions runner moved to Linux (2 min 45 s a run); the capture
  task's exit 1 traced to an uncaught connection reset and fixed.
- **Live projection can run from GitHub Actions** (D-13): `live-projection.yml`
  from the `sackmann-archive` and `model-inputs-2026-09` Releases, proven end
  to end. Its cron was removed the same day (D-14): GitHub fired it once in
  two hours and a Windows runner every 30 min would exhaust the free minutes
  in four days. `check-freshness.yml` stays hourly (ubuntu, seconds per run).
- **Five PRs merged** (#8-#12). Review findings fixed before merge: the live
  sim and the point-table build printed anchor FAILs and published anyway;
  both now refuse the write. Per-column coverage gate on the point table.
- **Point capture was blind every other hour.** The hourly backfill took ~60
  min and the task ignores new instances, so live sweeps were dropped. Now
  incremental via `reference/backfill_done.json`, ~50 s a pass.
- **Issue #1 answered** (D-12): the hier tail bug does not reach the shipped
  model; dropping the feature costs +0.0092 on 5/5 folds.
- **Issue #3 decided and closed** (D-11): keep Sackmann as base, TML as bridge.
- **The market question closed**: the 2026 forward test (2,654 untouched
  matches) put the model at 0.59638 vs the market's 0.57168, 38.0% right when
  dissenting (CI [32.3, 43.8]). Round 14's K change was the cautionary tale:
  5/5 folds in tune, +0.000029 out of sample.
- **WTA upcoming forecasting works**; **in-match WP has its first calibrated
  result** (ticket 37, Mode A, ECE 0.0471); **`usopen_2026_points.parquet`**
  (80,690 points, all 27 columns populated).

Earlier detail: [backlog/journal-2026-09-05.md](backlog/journal-2026-09-05.md).

## Red-team and methodology reviews (2026-09-07)

Another Fable session left two reviews in [reviews/](reviews/) and fixed the
two live defects itself (commit `05f9232`): the laptop uploader was clobbering
the daily ratings table every 30 minutes (F1), and the name crosswalk missed
two real players who were then published as unrated 1500 debutants, one of
them given 0.9% in a match he won (F2). Verified independently here.

Still open from those reviews, in the order they are worth doing:

1. ~~**F4 - head-to-head trained on all levels, served tour-level only.**~~
   **SIZED AND FIXED 2026-09-07.** The mismatch was real and confirmed in the
   shipped trainer (`train_best_model.py:153` counts from the unfiltered
   parquet, 70.3% of whose rows are non-tour). Its effect on what gets
   published is not: on the real US Open field, 18-19% of ordered pairs get a
   different `h2h_diff` (up to 5 meetings), and the probability moves a mean
   of **0.0017**, a p99 of 0.022 and a max of 0.041, with no player's mean win
   probability moving more than **0.002**. Serve now matches training; treat
   it as a correctness fix and do not expect it in any metric.
   Measurement: `tune_scratch/screen_h2h_train_serve_skew.py`.
2. ~~**F5 - published players carrying the default age 24.0.**~~ **FIXED
   2026-09-07, and the count was wrong.** Only **8** of the 12 rows sitting at
   exactly 24.0 were the default; the other 4 (Cazaux, Samuel, Parry,
   Fernandez) were real ages of 23.7 to 23.96 carried forward and rounded to
   one decimal. The published value cannot tell them apart, so the check is now
   the absence of an age row, not the value. `age` publishes as null when the
   archive has no row; the model still receives 24.0, because training never
   saw a missing age and serving NaN would be the same train/serve mismatch as
   F4. The age table is still frozen-archive only (max 2026-05-25); carrying
   age from the bridge is the fuller fix and is not done.
3. ~~**W2 - no repeatable out-of-time measurement left.**~~ **BUILT
   2026-09-07.** `docs/plans/validation-charter.md` (locked before running) and
   `tune_scratch/walk_forward_yearly.py`: expanding walk-forward, train
   1995..Y-1, score Y, for Y in 2019-2025, on market-joined rows, with the
   bookmaker average, Elo and a constant as baselines. A candidate ships only
   on 5 of 7 years plus a mean gain of 0.002. **First result: the shipped
   config is 0.0008 behind the bookmaker average on the mean and behind in 5
   of 7 years, while beating Elo alone by 0.026 every year.** Caveat that
   matters: 2022-2025 were used to select this config, so only 2019-2021 are
   clean for it. Run a candidate with
   `python walk_forward_yearly.py --label X --drop feature`.
4. ~~**W1 - condition on the bookmaker price.**~~ **MEASURED AND REJECTED
   2026-09-07 (D-15).** Pete: no bookmaker odds in the model at all. Prices
   stay a benchmark only. Do not reopen on size; size was not the objection.
   The measurement is kept and is worth knowing: blending
   the bookmaker price in beats the model in 6 of 6 years AND beats the market
   in 6 of 6, by 0.0049 and 0.0040, at a fitted weight of 0.52. It passes the
   charter's rule and fails the critique's own W1 rule, whose 0.015 bar was
   calibrated on a market gap of 0.0247 that the scorecard measured at 0.0008
   - the bar was unreachable because its premise was wrong. It also cannot
   serve the draw simulation: at most 0.79% of the 8,128 pairs can carry a
   price. So it is a real, small, single-match-only gain that would make
   roughly half of every published number the bookmaker's opinion. That is an
   editorial call. Detail and the table:
   [plans/validation-charter.md](plans/validation-charter.md).
   Script: `tune_scratch/screen_market_blend.py`.
5. **W4 MEASURED 2026-09-07: NO-GO on the pre-registered bar, and the reason
   is worth knowing.** Seeding the in-match recursion with the model's own
   pre-match skill (arm C) cuts per-point log-loss from 0.572 to 0.532 and
   lifts accuracy from 0.720 to 0.779 over 40,260 points, but ECE worsens from
   0.034 to 0.051 against a 0.03 bar. It is sharper and overconfident. The
   The recalibrated follow-up (arm D) was then run as its own candidate:
   **ECE 0.0346, log-loss 0.49358, accuracy 0.779** - the same calibration as
   the incumbent arm A, 0.078 better log-loss, 5.9 more accuracy points. Still
   NO-GO on the letter of the 0.03 bar, which is itself below arm A's own
   0.0342. **But arm A was never live.** What the site does with an in-progress
   match is publish the pre-match number and ignore the score
   (`simulate_usopen_live.py:88-91`), which scores ECE **0.1058**, log-loss
   0.60332. So against the real incumbent arm D is three times better
   calibrated and 0.110 better on log-loss. **Round 4 then arrived** (the point
   table was a stale snapshot; rebuilding it added 8 finished R16 matches) and
   split the answer. Conditioning on the live score is settled - both seeded
   arms beat today's published number in every round. Whether to RECALIBRATE
   is not: on round 4 the plain seeded arm C beats the recalibrated arm D on
   both calibration (0.128 vs 0.175) and log-loss (0.224 vs 0.272), on 7
   matches. **Ship the seeding, not the recalibration**, and settle C vs D
   after the final with the same rebuild-and-re-score.

   **Shipped to `main` 2026-09-07 via PR #31**, behind `--live-score`,
   OFF by default because the scheduled task runs this working tree. The solve
   lives once in `dropshotdata/scripts/inmatch_seeding.py`; the screen imports
   the same code and was re-run through it to confirm the measurement holds.
   Switch-on checklist, all three needed:
   1. the 2026-09-13 final, then rebuild the point table and re-score C vs D;
   2. decide whether `live_predictions.parquet` should say which model made it
      (the `source` column is hard coded to `"live"` today, so a seeded and an
      unseeded projection are indistinguishable to the site);
   3. one live run with the flag on while a match is actually in progress -
      nothing was under way on 2026-09-07, so that path has been tested on
      synthetic states only.

   Review of the branch found and fixed TWO real defects underneath all of
   this: 6-6 sets decided twice (error up to 0.42, D-16) and the point tape's
   set-ending row read as a set in progress (1.58% of points, D-17). Every arm
   was re-measured twice. **C over D is now settled (D-18)** - arm D clears the
   headline bar on the corrected tape but fails its own anchor D3, the two
   tours' temperatures being 1.209 and 1.458 against a 0.15 spread bar. The
   2026-09-13 final is now a confirmation of the late-round result on more than
   7 matches, not the decider it was. `tune_scratch/screen_inmatch_seeded.py`,
   `screen_inmatch_recalibrated.py`;
   [plans/validation-charter.md](plans/validation-charter.md).
6. **W3 MEASURED 2026-09-07 (D-26): real, worth fixing, not mid-event.**
   Zeroing the stale layoff difference from round two on moves published
   probabilities by mean 0.023 (ATP) / 0.018 (WTA) across the field, p99 ~0.17.
   Restricted to the 12 players still alive it is 0.012 / 0.006 - the extreme
   layoffs are already out. The effect is largest at the START of a draw, so
   **do it before Beijing (2026-09-30)**, not during a US Open that is nearly
   over. Two things surfaced alongside it: `weeks_since_last` defaults to
   **52.0** for a player with no Elo history, so a debutant looks a year
   injured (D-27, and this is W5's real shape); and `fatigue_diff` is hard
   coded to 0.0, correct for a 128 draw with no byes and wrong for Beijing's
   96-into-128 with 32 byes (D-28). Sizing script:
   `tune_scratch/screen_w3_frozen_layoff.py`.
   **FIXED and open as [PR #34](https://github.com/peteowen1/dropshotverse/pull/34),
   deliberately NOT merged.** All three share one cause - the simulator had no
   notion of how many matches a player had already played - so they are one
   change. CI green, 8 anchors. **Merge on 2026-09-14, after the final and
   after `DropshotverseRescoreAfterFinal` has run**, so the late-round re-score
   scores the model that produced the published numbers rather than a changed
   one. Review caught two things worth knowing: the LOCKED pre-tournament
   forecast would have been silently rewritten (now opts out via
   `round_aware=False`), and the bye mapping was wrong for exactly Beijing's
   current state, where 0 seeds means the leftover byes are drawn at random
   every simulation.

## Known and NOT chased

- **Config D forward test** - would turn the +0.0247 upper bound into the
  shipped model's exact gap. Skipped: three measurements agree, and a model
  right 38% of the time when it dissents has no edge worth sizing.
- **Published-copy fallback in the WTA event merge** - with no local table file,
  `simulate_wta_event.py` merges into the copy on R2. A read that fails with
  anything but a 404 raises, so a flaky read fails the dispatch red and writes
  nothing. A 404 counts as "no table yet" (`_is_missing`), so a missing public
  copy starts the merge from empty, and the next upload holds only the new event.
  Not chased: retrying the read, or reading from another source.
- **Seed threshold for smaller draws** - `expected_seeds` asks for 8 seeds in a
  draw of 32 or fewer, 16 up to 64, and 32 above; `complete` needs no TBD slots
  and at least that many seeds. Not chased: whether those numbers match each
  tour's seeding rules for draws under 65 entrants. No check of that was made.
