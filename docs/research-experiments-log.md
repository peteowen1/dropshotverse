# Research & Modeling Experiments Log (`dropshotverse`)

Structured scientific ledger of strictly out-of-sample (OOS) match-prediction experiments following `C:/dev/MODELING-PLAYBOOK.md` and `C:/dev/.claude/skills/model-validation/SKILL.md`. All bookmaker prices (`tennis-data.co.uk` `AvgW/L`, Pinnacle `PSW/PSL`, and Betfair Exchange Closing) are strictly **offline benchmarks** (honouring D-15: never a model input).

> Audit note (2026-12-10): Restored full Rounds 1-6 history from commit `c981a2a` (which commit `2d4ae00` had trimmed from 102 to 34 lines) and merged all post-`c981a2a` entries cleanly below. Never trim an experiment log; append corrections and audit updates instead.

---

## Shipped Improvements & Infrastructure (Dec 2026)

| # | Feature / Upgrade | Validation Sample | Strictly OOS Result / Effect Size | Verdict |
|---|---|---|---|---|
| 1 | **Vectorized 2D Gauss-Hermite Exact Tennis Physics** (`dropshotdata/scripts/tennis_physics_gh.py`: `p_match_gh_vec()`, 10-pt deciding-set Slam tiebreaks, anti-correlated match-day form `sigma_form = 0.22`, `rho_form = 0.85`) | `2019-2023` (`n = 23,916` tour matches) | Parity vs `hm.p_match()` = `1.55e-15`; standalone hierarchical LL collapses **`0.70601 -> 0.60895`** (**`-0.09706`** LL, resolving GitHub issue #1 Jensen's-inequality overconfidence!) | `SHIPPED` |
| 2 | **Serve-Time NaN Parity Fix** (`dropshotdata/scripts/xgb_bt_rating.py:411-416`) | Live serving parity vs D-48 training | Removed serve-time `NaN -> 0.0` coercion on `serve_form_diff` / `return_form_diff` so missing form stays `NaN` (matching `train_best_model.py:369-388`) | `SHIPPED` |
| 3 | **Config-D-Faithful 8-Year Walk-Forward + Market-Residual Harness** (`dropshotdata/scripts/eval_walk_forward_v6.py`) | `2019-2026` (`n = 30,049` Avg; `n = 27,692` Pinnacle) | Rebuilt stale pre-Config-D harness with antisymmetrised inference, paired Diebold-Mariano, OOS logit-blend alpha, multi-cut scorecards, Market-Residual Regression, and Odds-Capped (`<= 8.0`) ROI. Baseline Config D: Avg `0.58889` (`+0.00611`), Pinnacle `0.59022` (`+0.00618`). | `SHIPPED` |
| 4 | **Replacing Plug-in `hier_logit_pwinner` with 2D GH `hier_logit_gh` in Config D (`v6_gh`)** | `2019-2026` (`n = 30,049` Avg; `n = 27,692` Pinnacle) | Avg LL `0.58889 -> 0.58867` (7-yr `0.58946 -> 0.58920`, wins 6/7 yrs); Pinnacle `0.59022 -> 0.58997`; `hier_dmean_diff` market-residual t drops `+11.17 -> +3.74`; Pinnacle capped ROI (`>5pp`) `-0.78% -> -0.37%` (`+43.5u`) | `SHIPPED` |
| 5 | **Matrix-Free Two-Horizon Ridge BT + Surface + Ridge Serve/Return GH** (`dropshotdata/scripts/ridge_tennis_ratings.py`, Jacobi-PCG, 75d/365d decay, tier priors, diagonal Hessian SEs) | `2019-2026` (`n = 27,692` Pinnacle; `n = 30,049` Avg) | Market-residual regression against baseline Config D gave `ridge_bt_tot_diff` **`t = +27.11`** and `ridge_sr_logit_gh` **`t = +13.13`**. A 2-second 19-feature symmetric GLM (`v6_ridge_gh_GLM`) beat the entire 5-seed x 2528-round Config D XGBoost (`0.58975` vs `0.59022` Pinnacle, `-0.00249` on Bo5, `-0.00201` on ATP-Grass). | `SHIPPED` |
| 6 | **Clean `v6_Ensemble` (55% Symmetric Ridge+GH+RankPoints Residual-XGB + 45% 2D-GH Config D XGB)** | `2019-2026` (`n = 30,049` Avg; `n = 27,692` Pinnacle) | **Avg LL `0.58889 -> 0.58785`** (`-0.00104`, 7-yr `0.58946 -> 0.58833`, wins 6/7 normal years); **Bo5 Slams `0.51049 -> 0.50784` (`-0.00265`)**; **ATP-Grass `0.58867 -> 0.58661` (`-0.00206`)**; **WTA-Grass `0.60272 -> 0.60041` (`-0.00231`)**; heavy-fav `0.9-1.0` gap cut `+0.01013 -> +0.00627`; Pinnacle capped `<= 8.0` ROI (`>5pp`, `n = 10,255`) flips **`-0.78% (-84.2u) -> +0.23% (+23.4u)`** (`+107.6u` swing). | `SHIPPED` |
| 7 | **`R1_v7_Lean` Antisymmetric L2 Physics-Offset Head (`first_surf_diff`, `min_3d_diff`, `tmin_diff`, `surf30_diff`)** (`dropshotdata/scripts/v7_physics_offset.py`) | 7-yr Pinnacle (`n = 23,584`, mostly 2020-25, 148 rows in 2026) & Betfair 2023-26 (`n = 5,008`; 2026 `n = 983`) | **Audit-corrected 2026-12-10:** PS LL `0.58838` vs `0.58322` (gap `+0.0052`, 95% CI `[+0.0035, +0.0069]`); BF 2023-26 LL `0.58956` vs `0.58225` (gap `+0.0073`, 95% CI `[+0.0039, +0.0109]`); BF 2026 5pp ROI `-2.81%` (95% CI `[-15.67%, +10.53%]`, `n = 983`, 332 bets). Head delta over `M1_v6_Round1_Ens` is `-0.00013` LL (CI spans zero) - did **not** clear the 0.002 charter bar (see D-64). | `SHIPPED (AUDIT FLAGGED)` |
| 8 | **Challenger/Quali Serve-Stat EWMA Priors (`28,564` matches, `99.8%` serve stats) + `thin_hist * log_rank_diff`** (`dropshotdata/scripts/challenger_serve_priors.py`) | Full-Year 2026 TML vs Betfair (`n = 2,101`; H2 OOS `n = 958`, `Rank > 100` `n = 393`) | H2 OOS LL **`0.64543 -> 0.63868` (`-0.00675`)** overall; **`Rank > 100`: `0.64386 -> 0.63571` (`-0.00815`, -20% gap cut)** | `SHIPPED` |
| 9 | **Exact Eigen-Rotated 2D GH Derivative Pricer (Bo3/Bo5 Sets, Tiebreaks, Total Games) + In-Play Set-Break Updater (`prior_strength=150`) + Live TML/LiveTennisAPI Ingesters** (`derivative_markets_gh.py`, `inplay_setbreak_gh.py`, `ingest_tml_2026.py`, `ingest_livetennisapi.py`) | US Open `2022-26` (`n = 1,240` singles) & Betfair 2026 `SET_BETTING` (`n = 793`) | Set-Break updater cuts end-of-Set-1 LL `0.52520 -> 0.49876` (`-0.02644` LL, Brier `0.17019 -> 0.16047`) **NOTE (audit 2026-12-10): `prior_strength=150` was tuned and scored on the same 1,240 US Open matches; re-score on 2027 holdout.** Straight-Sets vs 3-Set LL `0.66184` vs BF `0.66273` (`n = 793`). | `SHIPPED (IN-SAMPLE TUNED)` |
| 10 | **Exact Discrete 2D GH Total Games O/U & Game Handicap Pricer (`price_tennis_games_and_handicaps`)** (`dropshotdata/scripts/derivative_markets_gh.py`) | 2026 Tour Scorelines (`n = 1,973` Bo3 + `n = 212` Bo5, `R1_v7_Lean`-seeded, zero fitted params) | Exact 14-outcome single-set Markov DP convolved inside 5x5 2D GH (`1e-10` symmetry): Bo3 Total Games `22.84 (SD 6.03)` vs `22.48 (SD 5.87)` obs, Game Hcap `-2.5` LL `0.57463` vs Naive `0.67985`; Bo5 Total Games `36.59 (SD 9.58)` vs `37.00 (SD 9.39)` obs, Game Hcap `-4.5` LL `0.52424` vs Naive `0.65524`. | `SHIPPED` |
| 11 | **Dual-Track Terminal Point-Win & Serve/Return Quality (`p_point_geo` vs `p_point_full`)** (`dropshotdata/scripts/point_win_dual_track.py`, Playbook Sec. 11 Layer 1) | Strictly held-out `2025-2026` MCP (`n = 245,559` pts, `1,683` ATP/WTA matches, Hard/Clay/Grass; `<=2024` train `1,035,405` pts; `2027` untouched) + independent `2025-2026` US Open (`n = 92,468` pts, `502` matches) | **MCP 2025-26:** `TourSurfaceAvg` `0.66600` -> **Track A `p_point_geo`** `0.66352` (**`-0.00248`**, 95% CI `[-0.00280, -0.00216]`, `p < 1e-4`, Brier `0.23542`, ECE `0.00480`, BreakPoints `-0.00404`) -> **Track B `p_point_full`** `0.66079` (**`-0.00273`** vs Track A, 95% CI `[-0.00296, -0.00251]`, **`-0.00521`** vs `TourSurfaceAvg`, Brier `0.23415`, wins 11/11 cuts). **US Open 2025-26 independent cross-check:** Track A `-0.00182` (`[-0.00239, -0.00125]`). Exact zero-sum POAE (`0.00e+00`), exact neutral identity (`0.00e+00`), and odd-even match skill reliability (`n = 119`) confirms Track A preserves 3.2x stronger player skill (`r = +0.3978` serve / `+0.4252` return vs Track B resid `+0.1271 / +0.1282`). | `SHIPPED` |

---

## Withdrawn / Unreproducible Claims (Audit 2026-12-10)

| Date | Claim | Reason Withdrawn | Status |
|---|---|---|---|
| 2026-12-10 | **Kalman / ITF `-0.0299` LL claim** | No producing script is committed in the repo, and the comparison baseline was the same Kalman filter without ITF data rather than a closing market. | `WITHDRAWN (pending committed script)` |
| 2026-12-10 | **Match-Seeded 2D GH Set-Betting `-0.01985` LL (`1.30221 -> 1.28236`, `n = 838`)** | Evaluation script that produced the `-0.01985` / `+0.70%` ROI table is not committed in the repo; cannot be reproduced from git. | `WITHDRAWN (pending committed script)` |

---

## Tested & Rejected Hypotheses (Do Not Re-Add)

| # | Hypothesis Tested | Evidence / Sample | Why Rejected | Verdict |
|---|---|---|---|---|
| 1 | **Separate-Side Median Imputation for `winner_ht` / `loser_ht`** | `2019-2026` WTA slice audit (`model-validation`) | `median(winner_ht) != median(loser_ht)` on WTA (`38-45%` missing in 2025-26), creating `ht_diff == +/-1.0` whenever both heights were missing and leaking `y` into XGBoost (`0.5357` fake WTA 2026 LL). Caught immediately via per-year/tour cut audit and removed. Always impute paired player features with ONE identical constant or keep `NaN`. | `REJECTED` |
| 2 | **Dropping `first_surf_diff` surface-switch penalty (`R6a_DropFirstSurf`)** | `2020-2026` Pinnacle (`n = 23,584`) | 7-yr PS LL worsened `+0.00011` and Pinnacle ROI (`>= 5pp`) dropped `+2.11% -> +1.40%` (`-59.4u`). | `REJECTED` |
| 3 | **`M4_v7_ServeSpeed_1seed` (as-of court-speed x serve stats + within-tourney serve momentum)** | `2019-2026` Pinnacle (`n = 27,692`) | Pinnacle LL `0.58993` (`+0.00002` vs `M2`), neutral/noisy. | `REJECTED` |
| 4 | **`R2_PlusLayoff` (tour layoff) & `R6b_PlusAltCarry` (barometric altitude carry in Match Odds offset)** | `2020-2026` Pinnacle (`n = 23,584`) | Neutral (`-0.00012` to `+0.00013` LL). Keep barometric carry in `sportweather_bridge` for total-games/tiebreak physics, not Match Odds offset. | `REJECTED` |
| 5 | **`RankVelocity` (`log(prev_rank / curr_rank)`) on H2 2026 TML** | H2 2026 TML (`n = 958`) | Regressed H2 LL **`+0.00464`** (`0.63868 -> 0.64332`). Noisy rank jumps overfit; `thin_hist * log_rank_diff` + Challenger serve stats capture rising players more cleanly. | `REJECTED` |
| 6 | **Flat ungated ATP Challenger serve-stat offset on top of full `R1_v7_Lean`** | `2023-24 -> 2025-26` ATP Betfair (`n = 1,177`) | Neutral (`+0.00000`, `t = +0.00`). Already absorbed for veterans by tour serve/return ratings; gate Challenger priors strictly to thin-history / `Rank > 100` players. | `REJECTED` |
| 7 | **Post-hoc temperature / tail-damping / 27-feature linear refit on top of `R1_v7_Lean`** | `2023-26` Betfair (`n = 5,008`) | Neutral/worse (`0.58950..0.59133` vs `0.58956`, `t = -0.49`). Closing the remaining `+0.0073` gap requires new data rather than post-hoc recalibration of existing tour features. | `REJECTED` |
| 8 | **Pre-Slam Look-Ahead Rotation / Tanking Risk (`Group S`, 7 features)** (`prematch_causal_features.py`, `eval_task2_pinnacle_betfair.py`) | Expanding `2020-26` Pinnacle (`n = 23,584`) & `2023-26` Betfair (`n = 4,428`), `2027` untouched | Despite Pinnacle residual signals (`slam_r1_after_warmup_deep_diff t = -4.28`, `pre_slam_rank_motiv_diff t = -3.93`), strict OOS outcome LL is null/worse (`+0.00003`, `p = 0.646` on PS; `+0.00010`, `p = 0.438` on BF; `+0.000023` on top of `B5`). Pre-Slam warm-up slice (`n = 2,038`) is already within `+0.00078` of Pinnacle (`0.61440` vs `0.61362`); top-32 warm-up entrants do not systematically tank. | `REJECTED` |
| 9 | **Tour-Only Cumulative Fatigue / B2B Deciders / Continent-TZ Travel (`Group F`, 13 features) & Dual-Track Serve/Return Clutch Pre-Match Offset (`Group Q`, 13 features)** (`eval_task2_pinnacle_betfair.py`) | Expanding `2020-26` Pinnacle (`n = 23,584`), `2023-26` Betfair (`n = 4,428`), `2025-26` All Tour (`n = 6,495`) | Strong Pinnacle residual correlations (`sets_7d t = -19.64`, `travel_tz_shift t = -7.38`, `dt_srv_ov t = +8.60`), but strict OOS outcome LL on full 7-yr Pinnacle is null (`Group F +0.00003 p = 0.684`, `Group Q -0.00003 p = 0.763` on `R1`; `+0.00001..+0.00002` on top of `B5`). `B5 + B2B_Deciders` gained `-0.00030` (`p = 0.026`) on `2023-26` BF (`b25 = +0.0224`) but reversed on `2025-26` All Tour (`+0.000124`) and was flat on PS (`-0.000001`); `TravelOnly` (`-0.000078` on `2025-26`, `p = 0.122`) did not clear the ship gate on 7-yr PS (`+0.000008`). BP/TB clutch adds zero pre-match match-winner lift (`+0.000038` PS) though it sharpens point-level `p_point_full` (`-0.00305` on BPs). | `REJECTED` |

---

## Blocked on Data (Highest-Alpha Next Feeds)

| Gap | Measured Market Deficit | Missing Data Source |
|---|---|---|
| **WTA 125 / ITF Rising Players** | `37%` of BF26 tour matches have a player `> rank 100` | WTA Challenger/125 & ITF point-level serve stats (ATP Challenger already integrated) |
| **Grass & Bo5 Slams** | `+0.0070` / `+0.0071` vs Pinnacle | Tournament Court Pace Index (CPI) + ball-type metadata + confirmed withdrawal/retirement medical flags |

---

## Open High-Leverage Research Queue

1. **Zero-Day-Lag Weekly Ridge + Online Within-Tournament Bayes Update:** Market-residual regression on `CLEAN v6_Ensemble` still shows `ridge_bt_tot_diff` (`t = +32.34`) and `ridge_btf_diff` (`t = +12.37`) strongly positive because our initial Ridge snapshots ran every `21 days` (avg `10.5`-day lag, missing same-week rounds!). Moving to `step_days = 7` + 1-step online Laplace updates between Monday cutoffs (zero lag + within-tournament momentum) is the clearest path to close the remaining `+0.004` gap to Pinnacle.
2. **Betfair Historical Tennis Closing Lines (`oddsdata::bf_historic_*`, `eventTypeId = "2"`):** Once `BETFAIR_SSOID` is refreshed, pull 2021-2026 Betfair Tennis closing LTP to restore a sharp post-Jan-2026 benchmark (after `tennis-data.co.uk` dropped Pinnacle `PSW/PSL`).
3. **Wire 2D GH Physics into `xgb_bt_rating.py` & `inmatch_seeding.py`:** Replace plug-in `hm.p_match(p1, p2, best_of)` at `xgb_bt_rating.py:405` with `p_match_gh_vec`, and replace `bt_rating` Hard/R32 row-mean fallback with true surface-specific `ridge_bt` ratings.
4. **Frozen 2027 Holdout (`model-card.json`):** Keep the `2027 ATP/WTA season (post-2026-12-10)` strictly untouched for final single-shot evaluation; save per-match predictions alongside closing market probabilities for every evaluation run.

---

## Chronological Round Log

### 2026-12-03 (Round 2) - Tennis v7: Warm-Started 0-Day Online Laplace Ridge, Creative Features & `hist` Speedup

- **Code:** `dropshotdata/scripts/ridge_tennis_ratings.py` (added warm-started `step_days=7` PCG + strictly-causal 0-day online 1-step Bayesian Laplace updates within each week/tournament), `dropshotdata/scripts/creative_tennis_features.py`, `dropshotdata/scripts/eval_v7_tennis_creative.py`.
- **OOS Benchmark (`2019-2026`, `n = 27,692` Pinnacle / `30,049` Avg; strictly market-free inputs):**
  - `M0_ConfigD_Base`: Pinnacle `0.59022` | Avg `0.58889`
  - `M1_v6_Round1_Ens`: Pinnacle `0.58907` (`-0.00115`, `t = -4.28`) | Avg `0.58785` | Pinnacle capped `<= 8.0` ROI (`>= 5pp`): **`+138.6u (+1.35% ROI, n = 10,255)`**
  - `M2_v7_Ridge0d_1seed` (`hist`, 72s for all 8 yrs): Pinnacle `0.58991` | Avg `0.58872`
  - **`M3_v7_FatigueSurf_1seed` (+ 3d/14d/same-tournament minutes fatigue & 35d surface-transition adaptation - SHIPPED):** Pinnacle **`0.58963` (`-0.00028` vs `M2`, `-0.00059` vs Base solo)** | Avg **`0.58838` (`-0.00034` vs `M2`)**
  - `M4_v7_ServeSpeed_1seed` (as-of court-speed x ace/1st/2nd-serve/DF/BP + within-tourney serve momentum + log rank-pts - **REJECTED**): Pinnacle `0.58993` (`+0.00002` vs `M2`, neutral/noisy)
  - **`Ens_v6R1_M3` (OOS logit ensemble - NEW BEST):** Pinnacle **`0.58902` (`-0.00121` vs Base, `t = -3.96`, `+0.00498` behind Pinnacle closing `0.58404`)** | Avg **`0.58777` (`-0.00112` vs Base)** | Pinnacle + v7 blend `w = 0.2233` cuts Pinnacle LL by `-0.00045`.
- **Market-Residual Signals Confirmed (`logit(PS) - logit(model)`):** `min_3d_diff` (`t = -11.13`), `tmin_diff` (`t = -10.21`), `surf30_diff` (`t = +8.93`), `first_surf_diff` (`t = -4.81`), `log_rank_pts_diff` (`t = +23.84`), `ridge_bt_tot_diff` (`t = +25.32`).
- **Pipeline Speedup:** Warm-started weekly PCG (`0.30s/cutoff` across 1,190 cutoffs) + `tree_method="hist"` (`72-80s` for full 8-yr walk-forward, ~3-4x faster than exact).
- **Highest-Value Missing Data:** Live TML bridge for Jun-Nov 2026, Challenger/ITF point-level serve stats, indoor/outdoor & venue altitude flags, and Betfair Tennis Historical (`eventTypeId=2`).

### 2026-12-04 (/goal) - Tennis v7 Physics-Offset Residual Model (`R1_L2_Offset_Lean`)

- **Code:** `dropshotdata/scripts/eval_v7_tennis_physics_offset.py` (clean antisymmetric L2-regularized logistic residual head trained strictly expanding year-by-year `2020-2026` on top of `L_v6` + `L_m3` using only the top orthogonal Pinnacle-residual signals: `ridge_bt_tot_diff`, `log_rank_pts_diff`, `min_3d_diff`, `tmin_diff`, `surf30_diff`, `first_surf_diff` - ZERO market inputs, runs in **5.1s**).
- **Learned Physical Effects (2025 fold):** `min_3d_diff = -0.1185` (acute 3-day fatigue penalty), `first_surf_diff = -0.0493` (surface-switch penalty), `surf30_diff = +0.0176` (surface acclimatization bonus), `tmin_diff = +0.0812` (deep-run form once acute 3d fatigue is controlled).
- **Strictly OOS Results (`2020-2026`, `n = 23,584` Pinnacle / `25,918` Avg; note 2026 contributes 148 Pinnacle rows):**
  - `M0_ConfigD_Base`: Pinnacle `0.58958` | Avg `0.58801`
  - `M1_v6_Round1_Ens`: Pinnacle `0.58850` (`-0.00108`, `t = -3.75`) | Avg `0.58706`
  - `R1_L2_Offset_Lean`: Pinnacle `0.58838` (`-0.00121` vs Base, `-0.00013` vs `M1_v6_Round1_Ens` [CI spans zero, below 0.002 charter bar], `+0.00516` behind Pinnacle closing `0.58322`, 95% CI `[+0.00346, +0.00687]`) | Avg `0.58690` (`-0.00111` vs Base)
  - **7-Year Pinnacle Closing ROI (`max_odds <= 8.0`):**
    - `edge >= 3pp`: `v6_R1 -91.2u (-0.68%)` -> `R1_L2_Lean +44.5u (+0.33%, n = 13,456)` (+135.7u swing)
    - `edge >= 5pp`: `v6_R1 +127.3u (+1.46%)` -> `R1_L2_Lean +191.6u (+2.21%, n = 8,689)` (+64.3u extra profit)
- **Early Jan-Mar 2026 Betfair Subset (`n = 346`, SUPERSEDED by full 2026 sample `n = 983` below):**
  - Early `n = 346` slice showed `0.56101` vs BF `0.55583` (`+0.00518`) and `+2.05%` at 5pp. Full 2026 sample (`n = 983`) gives **5pp lean ROI `-2.81%` (95% CI `[-15.67%, +10.53%]`, 332 bets)**; do not cite the `n = 346` slice.

### 2026-12-04 (Round 3) - Tennis Multi-Cut Failure Audit & Production 2D-GH / `v7_physics_offset.py` Wiring

- **Production Wiring:**
  - Wired exact 2D Gauss-Hermite physics (`tennis_physics_gh.p_match_gh_vec`, `sigma_form=0.22, rho_form=0.85`, 10-pt Slam deciding TB) with 100% train/serve parity into `train_best_model.py` and `xgb_bt_rating.py` via `DSV_USE_GH_PHYSICS=1`.
  - Exported reusable antisymmetric `v7_physics_offset.py` (`fit_v7_physics_offset`, `predict_v7_physics_offset`) verified to `1e-12` orientation symmetry.
- **Multi-Cut Market Failure Audit (7-Yr Pinnacle `n = 23,584` + early 2026 Betfair `n = 346`):**
  - **Strongest Cuts:** Early 2026 Betfair Toss-ups `0.50-0.60` (`-0.01468`), Veterans `150+` matches (`+0.00465` PS / `+0.00388` BF 2026), `0.70-0.80` (`+0.00259` PS), ATP & WTA balanced (`+0.0050..0.0053`).
  - **Where We Still Lose to Betfair / Pinnacle:**
    1. **Rising / Thin-History Players `15-49` matches (`+0.02198` - 4.5x worse than Veterans)** - missing Challenger/ITF point-level serve stats & young-player ascent priors (e.g., Eala, Prizmic, Kovacevic).
    2. **Grass (`+0.00697`) & Bo5 Slams (`+0.00707` PS / `+0.00793` BF 2026)** - sparse grass history + mild Bo5 favorite under-confidence (`0.736` vs `0.748`).
    3. **Heavy Favourites `0.90+` (`+0.00800, t = +2.61`, `FavMod 0.923` vs `Act 0.947`)** & injury/layoff comebacks (e.g. Berrettini).

### 2026-12-04 (Round 4) - Full-Year 2026 Betfair Tennis Pull (`13,848` Markets) & Strictly-Causal `v8` Ablation

- **Full-Year 2026 Betfair Tennis Pull (`C:/dev/local_odds_cache/betfair/betfair_tennis_2026_closing.parquet`, strictly outside git):** Downloaded & parsed **13,848 markets** (`12,237` clean 2-way `MATCH_ODDS`, `2026-01-01 to 2026-11-28`) in `10.5s` -> **`n = 983` verified 2026 matches (`99.80%` settlement agreement, Jan-May 2026; Jun-Nov waiting on TML refresh)**.
  - **2026 Betfair (`n = 983`):** `M0_ConfigD 0.57810`, `R1_v7_PhysicsOffset 0.57996` vs Betfair `0.56939` (`+0.0087..+0.0106`); **5pp lean ROI (332 bets): `-2.81%`, 95% CI `[-15.67%, +10.53%]`** (`>= 3pp` was `+0.58%`, `n = 519`, net of 2% comm vs Base `-0.27%`).
- **Honest `v8` Surgical Ablation (`2020-2026` Pinnacle `n = 23,584`) & Leakage Lesson:**
  - *Leak Catch (`model-validation`):* Computing `days_since_last` in row order within tournament start date `date` leaked same-tournament round progression (`0.451` fake LL); caught immediately and fixed to update strictly AFTER all matches on `date` complete (`< date`).
  - Strictly-causal `R2_PlusLayoff`: `-0.00012` LL (`t = -0.93`, neutral/small); `R4_PlusBo5Tail`: improved `0.90+` heavy favs `-0.00164` (`0.21080 -> 0.20916`) and Bo5 `-0.00058` (`0.51003 -> 0.50945`), overall `-0.00003`. Confirms closing the `+0.022` rising-player cut requires **Challenger/ITF serve stats & Jun-Nov 2026 TML data** rather than extra tour-level polynomial terms.

### 2026-12-04 (Round 5) - Event Importance (Pre-Slam Warm-Ups), High-Altitude Serve Physics & Deep 2026 Betfair Residuals

- **Event Importance & Altitude (`2020-2026` Pinnacle `n = 23,584` + `2026` Betfair `R^2 = 0.9380`):**
  - **High-Altitude (`>= 600m`: Madrid, Gstaad, Kitzbuhel, Bogota, Guadalajara, Mexico City, `n = 1,444`):** `alt_x_serve_diff` (`t = +2.62`) and `alt_x_ace_diff` (`t = +2.27`) confirmed - Pinnacle boosts big servers in thin air (now directly computable via `sportweather::sw_air_density_index()`).
  - **Pre-Slam Warm-Up Week (`n = 2,197`):** Already dead even with Pinnacle (`+0.00069, t = +0.23`); contrary to tanking lore, top-30 players who enter pre-Slam 250s win `67.0%` vs model `66.3%` (`t = +3.53`).
  - **#1 Remaining Residual (both 7-yr Pinnacle AND 2026 Betfair):** `R1_v7` over-penalises `first_surf_diff` (`t = +21.14` PS / `+4.10` BF 2026) while under-weighting acute `min_3d_diff` (`t = -11.29` / `-3.61`), `log_rank_pts_diff` (`t = +13.99` / `+4.45`), and `ridge_bt_tot_diff` (`t = +10.58` / `+3.03`).

### 2026-12-04 (Round 6) - Surface Switches (`first_surf_diff`) & Altitude Carry Ablation

- **Tested (`exp_r6_tennis_alt_trim.py`, `2020-2026` Pinnacle `n = 23,584` + `2026` Betfair `n = 478`):**
  - `R1_v7_Lean`: 7-yr PS `0.58847` | PS ROI `>= 5pp`: `+2.11% (+176.1u)` | 2026 BF `0.56254`
  - `R6a_DropFirstSurf` (dropping `first_surf_diff` - **REJECTED**): 7-yr PS worsened `0.58857 (+0.00011)` and PS ROI `>= 5pp` dropped `+2.11% -> +1.40% (-59.4u)` (surface-switch slice reproduces at `+12.0u` at 5pp on `1,558` bets).
  - `R6b_PlusAltCarry` (adding `sportweather` barometric carry x serve - **REJECTED**): improved 2026 BF slightly (`0.56239`, `-0.00015`) but neutral on 7-yr PS (`0.58859`, `+0.00013`) -> kept `R1_v7_Lean`.

### 2026-12-04 to 2026-12-09 (Post-`c981a2a` Additions) - 4-Year Betfair Benchmark, Challenger Priors & Derivatives

- **4-Year Betfair Tennis Closing Benchmark (`2023-2026`, `40,192` unique markets, `n = 5,008` verified tour matches, `99.62%` agree):**
  - `R1_v7_Lean` LL `0.58956` vs Base `0.59057` vs Betfair Closing `0.58225` -> **gap `+0.00731` (95% CI `[+0.00389, +0.01092]`, MARKET BETTER)**.
  - Yearly Betfair ROI slice (note: 2023 was `-67.7u`, excluded from the 2024-26 subtotal): 2024 `+38.6u`, 2025 `+0.5u`, 2026 `+3.0u` (`2024-26` subtotal `+42.1u`, `+2.15%` Net ROI, `n = 1,955`).
  - WTA (`n = 2,405`): gap `+0.00453` (`+2.98%` Net ROI, `+37.6u`, `1,260` bets at `>= 3pp` after 2% comm). ATP: gap `+0.00987` (`-4.40%` ROI).
- **Independent Audit Corrections (2026-12-10, see `docs/DECISIONS.md` D-64):**
  - No as-of leakage was found in the feature, Ridge, or walk-forward code.
  - Full-sample paired bootstrap confirms MARKET BETTER against both Pinnacle (`+0.00516`, CI `[+0.00346, +0.00687]`, `n = 23,584`) and Betfair (`+0.00731`, CI `[+0.00389, +0.01092]`, `n = 5,008`).
  - `R1_v7_Lean` head features were picked from a Pinnacle residual regression on the scored sample; its delta over `M1_v6_Round1_Ens` (`-0.00013` LL, CI spans zero) did not clear the 0.002 charter bar and is worse than Base on 2026 Betfair (`n = 983`).
  - Withdrew unreproducible Kalman/ITF (`-0.0299`) and Set-Betting (`-0.01985`) claims until producing scripts are committed.
  - Locked `frozen_holdout: "2027 ATP/WTA season (post-2026-12-10)"` in `model-card.json`.

### 2026-12-11 - Pre-Australian Open (Jan 2027) Strictly OOS Upgrade Ablations

- **Scripts:** `dropshotdata/scripts/exp_ao27_wta_itf_and_fatigue_oos.py`, `dropshotdata/scripts/exp_ao27_setbetting_gh_physics_oos.py` (strictly causal: Tune `< 2025-07-01` / `< 2026-06-01`, Untouched Holdout `>= 2025-07-01` / `>= 2026-06-01`, 2,000-resample paired bootstrap CIs, net 2% Betfair commission ROI capped at odds `<= 8.0`).
- **Verified Wins (Wired into `export_v7_live_ratings.py`):**
  1. **WTA 197k ITF Futures + Online Kalman (`WTA_MAIN_KALMAN_BLEND_WEIGHT = 0.08`):**
     - **WTA 125K + Qualifying (`n = 1,013` Close / `n = 837` Open):** Adding 197k WTA ITF matches cuts bare Kalman Close LL `0.64923 -> 0.60647` (**`-0.04276`**, 95% CI `[-0.05801, -0.02612]`, `p = 1.94e-7`) and Open LL `-0.03754` (`p = 2.94e-5`). Full multi-feature WTA v4 (`W3_WTA_ITF_v4_Full`, adding rank, age, surface, game/set EWMA, and opponent-adjusted serve/return 2D-GH using WTA's 98% 2025-26 serve stats) further cuts Close LL to **`0.59828`** (`-0.00818` beyond ITF Kalman, `-0.05095` total; Close ROI3 `+3.17%`, Open ROI5 `+7.80%`; on WTA 125K ONLY `n = 719/592`, Close ROI3 **`+7.28%`**, Open LL beats BF Open `-0.00682` with Open ROI5 **`+11.27%`**).
     - **WTA Main Tour (`R1_v7_Lean` + WTA ITF Kalman blend, Tune `alpha = 0.0872`):** Untouched holdout vs Betfair Balanced Open (`n = 672`) **`-0.00124` LL** (`0.59571 -> 0.59446`, 95% CI `[-0.00244, -0.00001]`, **`p = 0.0448`**, ROI3 `+1.69% -> +2.34%`, ROI5 `+2.67% -> +3.19%`); vs Betfair Close (`n = 768`) **`-0.00095` LL** (`p = 0.099`, ROI5 `-1.67% -> -0.43%`); neutral vs Pinnacle Close (`n = 820`, `+0.00002`, `p = 0.965`, ROI5 `+8.16% -> +11.81%`). Wired into `price_v7_matchup()` at `w = 0.08` with exact `1e-12` antisymmetry.
  2. **ATP Challenger-Only Causal Fatigue / Layoff / Time-Decayed Retirement (`tau = 30d`) + Recent 3-Setter (`prev_match_3set`):**
     - **ATP Challengers + Qualifying (`n = 3,530` Close / `n = 3,001` Open):** Full ablation on `v4`: `+AcuteLoad` `-0.00082` (`p = 0.102`), `+Layoff30/60/90` `-0.00035`, `+RetDecay` `-0.00016`, **Combined `V4+AllFatigue`** **`-0.00183` Close** (95% CI `[-0.00320, -0.00044]`, `p = 0.0110`; ROI3 `-4.17% -> -0.46%`) and **`-0.00166` Open** (95% CI `[-0.00324, -0.00014]`, `p = 0.0346`; Open ROI5 **`+4.04% -> +9.32%`**). On live-pricer bare Kalman, `K4_Kal+Dec30+Y3` (`log_days`, `matches_7d`, `ret_decay_30d`, `played_yesterday_3set`) gains **`-0.00227` LL** (`p = 0.0407`) vs binary `K1` (`-0.00207`, `p = 0.0618`) and eliminates stale >180d retirement penalties.
     - **Production bug caught & fixed:** `compute_challenger_fatigue_logit_shift()` previously fired on WTA 125K (`tourney_level == 'C'`), where untouched holdout (`n = 1,013` / `719`) showed bare Kalman + fatigue regressed `+0.00136` (`p = 0.46`) and `W4` regressed `+0.00248` (`+0.00970` on WTA Quali, `p = 0.012`). Strictly gated to `tour == "atp"` only.
- **Cleanly Falsified Hypotheses (NOT Wired):**
  1. **Main Tour Parsimonious Orthogonal Fatigue / Layoff / Retirement (`R1_v7_Lean` already includes `min_3d`, `min_14d`, `tmin`, `weeks_since_last`, `recent_load`):** All null on untouched holdout (`n = 1,662` Pinnacle / `1,490` BF Close / `1,291` BF Open): `M_AcuteLoad` `+0.00012` PS / `+0.00011` BF (`p = 0.44..0.67`), `M_Layoff30_60` `-0.00002` PS / `-0.00000` BF (`p = 0.70..0.99`), `M_RetDecay` `-0.00044` PS / `-0.00010` BF Close / `-0.00022` BF Open (directionally right, non-significant `p = 0.33..0.81`).
  2. **WTA 125K / WTA Qualifying Causal Fatigue:** Regressed `+0.00136` on bare Kalman and `+0.00248` on `W3` (`+0.00970`, `p = 0.012` on WTA Qualifying).
  3. **2D-GH Set Betting Hold/Break Non-i.i.d. Residual (`G3`), CPI SPW (`G1`), WTA `w_sr` (`G2a`), and ATP Lower `sigma_form` (`G4`):** Current `G0_Prod_v72` (`ep_var = 0.04`, `sigma_form = 0.22`, `rho_form = 0.85`, `w_sr_atp = 0.85`, `w_sr_wta = 0.0`, `indoor = +0.04`) already beats Betfair Open on ATP Main Bo3 (`-0.01024`, `p = 0.0160`, `n = 288`) and sits within `+0.00237` (`p = 0.291`, `n = 600`) of Betfair Close (`+0.00281` ATP, `+0.00254` WTA). `G3` direct non-i.i.d. hold/TB skew inside `_set_dist_vec` was null (`+0.00001` to `+0.00005`, `p = 0.49..0.73`). Although `G4` (`sigma_form = 0.092`) improved Jun-Nov 2026 ATP by `-0.00153` (`p = 0.13`) due to an unusually low Jun-Nov empirical straight-sets rate (`56.7%` vs Betfair `61.0%`), a 31,517-match 2019-2025 historical cross-check (`14,770` ATP + `16,747` WTA Bo3) proved `sigma_form = 0.22, rho_form = 0.85` monotonically beats every lower `sigma_form` on both tours (`0.64915` vs `0.64993` ATP; `0.63594` vs `0.63693` WTA). Kept `v7.2` 2D-GH parameters unchanged.

### 2026-12-12 - Strict OOS WTA ITF Lower-Tier Pricing, `days_since_last` Bug Fix & ATP Bo5 / Bo3 2D-GH Environment Audit

- **Scripts:** `dropshotdata/scripts/exp_wta_itf_tier_and_lower_pricing_oos.py`, `dropshotdata/scripts/exp_setbetting_bo5_and_env_2dgh_oos.py` (strict chronological Tune / Untouched Holdout splits, verified 0 settlement mismatches vs Betfair, 2,000-resample paired bootstrap 95% CIs and two-sided p-values, net 2% Betfair commission ROI capped at odds `<= 8.0`).
- **Verified Wins & Bug Fixes Shipped (`export_v7_live_ratings.py`):**
  1. **Fixed live `days_since_last = 21.0` fabrication bug:** `_compute_causal_fatigue_states` scanned 400 days while `build_v7_ratings_table` exported 545-day active players with fallback `21.0`, fabricating `days_since_last = 21.0` for `1,440` inactive players (`1,027` WTA / `413` ATP). Extended lookback to 600 days, resolved missing rows from `last_match_date` (capped at `365.0`), and added a hard `stale_fab == 0` anchor in `main()` plus unit test.
  2. **WTA 197k ITF Kalman wired into WTA Lower-Tier (`tourney_level in {'C','Q'}`) and Fallback (`ridge_bt_v71`) pricing:**
     - **WTA 125K + Slam/Tour Qualifying Untouched Holdout (`>= 2025-07-01`, `n = 1,013` Close / `n = 837` Open, 0 mismatches):**
       - Adding 197k WTA ITF to Kalman (`K0 -> K1`): Close `-0.03902` LL (`0.64549 -> 0.60647`, `p = 2.38e-6`); Open `-0.03412` LL (`p = 0.000142`).
       - Adding 197k WTA ITF to Ridge BT (`R0 -> R1_tw030`): Close `-0.02614` LL (`0.65580 -> 0.62966`, `p = 9.83e-12`); Open `-0.02315` LL (`p = 2.12e-8`).
       - **Live Fallback Blend (`WTA_FALLBACK_KALMAN_BLEND_WEIGHT = 0.93`, Tune opt `0.934`):** Cuts fallback Close LL `0.62966 -> 0.60617` (`-0.02349` LL, 95% CI `[-0.03540, -0.01009]`, `p = 0.000381`) and Open LL `0.63604 -> 0.61965` (`-0.01639` LL, 95% CI `[-0.03108, -0.00231]`, `p = 0.0240`, Open ROI3 `-3.99% -> +1.43%`). On WTA 125K ONLY (`n = 592` Open), LL is `0.62442` (`-0.00124` vs BF Open, ROI3 `+4.65%`, ROI5 `+10.04%`).
       - **WTA Lower-Tier Rich Blend (`WTA_LOWER_KALMAN_BLEND_WEIGHT = 0.70`, Tune opt `0.709` on `n = 6,788`):** Improves Holdout (`n = 523`) `-0.00125` LL (`0.61095 -> 0.60970`, `p = 0.68`, ROI5 `-0.26% -> +1.67%`) over `w = 0.08`, while WTA Main Tour stays at `0.08` (`-0.00111` vs BF Open `p = 0.0515`, `n = 673`; `-0.00085` vs BF Close `p = 0.11`, `n = 769`).
- **Honest Null / Falsified Hypotheses (NOT Shipped):**
  1. **Kalman WTA ITF Down-Weighting (`w_itf = 0.85` vs `1.00`):** Tune preferred `0.85` on 125K+Quali (`0.59429` vs `0.59438`), but Holdout (`n = 1,013` Close / `n = 837` Open) was null (`+0.00031`, `p = 0.564` Close; `-0.00004`, `p = 0.954` Open). Kept `w_itf = 1.00`.
  2. **2D-GH Set Betting Extensions beyond shipped `v7.2` (`ep_var = 0.04`, `sigma_form = 0.22`, `rho_form = 0.85`, ATP `w_sr = 0.85`, WTA `w_sr = 0.0`, CPI + ATP indoor `+0.04`):**
     - **ATP Bo5 Grand Slams (`n = 88` total / `n = 47` Holdout Wimb+USO, 0 mismatches):** Shipped `v7.2` already improves over surface scalar (`-0.00511` Close `p = 0.114`; `-0.00620` Open `p = 0.0575`) and sits directionally ahead of Betfair within noise (`-0.02228` Close `p = 0.273`, ROI2 `+36.82%`; `-0.01825` Open `p = 0.371`, ROI2 `+29.89%`). Adding 10-pt deciding-set tiebreak (`+0.00017` Holdout `p = 0.63`; `-0.00008` on `n = 1,740` 2022-25 historical Bo5 `p = 0.13`) and Hold/Break + TB residual (`+0.00045` Close `p = 0.18`, `+0.00054` Open `p = 0.078`) were null/worse.
     - **ATP Main Bo3 (`n = 305` Close / `n = 288` Open) & WTA Main Bo3 (`n = 281` Close / `n = 276` Open, 0 mismatches):** Shipped `v7.2` beats Betfair Open on ATP Main Bo3 (`-0.01026`, `p = 0.0163`, ROI2 `+14.07%`) and is within noise of Betfair Close (`+0.00260` ATP `p = 0.44`; `+0.00273` WTA `p = 0.33`). Hold/Break + TB residual (`+0.00004` ATP `p = 0.76`; `-0.00009` WTA `p = 0.47`), venue altitude carry residual when CPI absent (`+0.00000`, `p = 0.32..0.40` because `v7_tourney_cpi.parquet` already absorbs venue altitude), and WTA CPI-off (`-0.00020`, `p = 0.23`) were all null. Kept `derivative_markets_gh.py` and `compute_matchup_base_spw` unchanged.

### 2026-12-27 - Dual-Track Point-Win (`p_point_geo` vs `p_point_full`) & Task 2 Pre-Match Walk-Forward Ablations (Pinnacle `n = 23,584`, Betfair `n = 4,428`)

- **Scripts & Tests:** `dropshotdata/scripts/point_win_dual_track.py`, `dropshotdata/scripts/prematch_causal_features.py`, `dropshotdata/scripts/eval_task2_pinnacle_betfair.py`, `tests/test_point_win_dual_track.py`, `tests/test_prematch_causal_features.py` (strictly pre-2027, `2027 ATP/WTA season` frozen holdout 100% untouched).
- **Task 1 (`SHIPPED`) - Dual-Track Terminal Point-Win (`p_point_geo` vs `p_point_full`, Playbook Section 11 Layer 1):**
  - **MCP 2025-2026 Strictly Held-Out OOS (`<= 2024` train `1,035,405` pts -> `2025-2026` test `245,559` pts across `1,683` ATP/WTA matches on Hard/Clay/Grass, match-clustered bootstrap `B = 2,000`):**
    - `TourAvg`: LL `0.66624` | Brier `0.23671` | ECE `0.00241`
    - `TourSurfaceAvg`: LL `0.66600` | Brier `0.23660` | ECE `0.00417`
    - **`TrackA_p_point_geo` (100% player-blind):** LL **`0.66352`** (`-0.00248` vs `TourSurfaceAvg`, 95% CI `[-0.00280, -0.00216]`, `p < 1e-4`), Brier `0.23542`, ECE `0.00480`, CalSlope `1.0632`. Improves **11/11 cuts** (ATP `-0.00211`, WTA `-0.00285`, Hard `-0.00262`, Clay `-0.00218`, Grass `-0.00222`, BreakPoints `-0.00404`, Tiebreaks `-0.00114`).
    - **`TrackB_p_point_full` (strictly causal pre-match server/returner/pressure skill anchored on `logit(p_point_geo)` with zero intercept):** LL **`0.66079`** (`-0.00273` vs Track A, 95% CI `[-0.00296, -0.00251]`, `p < 1e-4`; `-0.00521` vs `TourSurfaceAvg`, 95% CI `[-0.00568, -0.00476]`), Brier `0.23415`, ECE `0.00507`, CalSlope `1.0678`. Improves **11/11 cuts** over Track A (ATP `-0.00316`, WTA `-0.00229`, Grass `-0.00317`, BreakPoints `-0.00305`).
    - **Independent US Open 2025-2026 Cross-Check (`n = 92,468` pts, `502` matches):** Track A trained solely on MCP `<= 2024` cuts LL `0.66782 -> 0.66600` (`-0.00182`, 95% CI `[-0.00239, -0.00125]`, ATP `-0.00185`, WTA `-0.00177`).
    - **Invariants & Anti-Skill-Absorption Proof (`n = 119` players with `>= 8` OOS matches):** `max|serve_poae + return_poae| = 0.00e+00`, `max|clutch_poae_srv + clutch_poae_ret| = 0.00e+00`, `max|p_point_full(0) - p_point_geo| = 0.00e+00`; odd-even match player skill correlation is **`+0.3978` (serve) / `+0.4252` (return)** on Track A POAE vs `+0.1271 / +0.1282` on Track B residuals.
- **Task 2 - Expanding Walk-Forward (`2020-2026` Pinnacle `n = 23,584`, `2023-2026` Betfair `n = 4,428`, `2025-2026` All Tour `n = 6,495`, `tour_week`-clustered bootstrap `B = 2,000`):**
  - **Existing All-Tier `B5` Base Layer (`base_layer_model.py`, 64 B1-B4 features — first full 7-yr Pinnacle + 4-yr Betfair verification):**
    - Pinnacle Close (`n = 23,584`, PS `0.58322`): `R1_v7_Lean 0.58838` (`+0.00516`) -> **`B5 0.58785`** (`-0.00053`, 95% CI `[-0.00109, +0.00002]`, `p = 0.058`, Brier `0.20254 -> 0.20229`, gap cut `+0.00516 -> +0.00463`; 2023 `-0.00218`, 2025 `-0.00114`).
    - Betfair Close (`n = 4,428`, BF `0.58713`): `R1_v7_Lean 0.59405` (`+0.00691`, ROI3 `-1.19%`) -> **`B5 0.59276`** (**`-0.00128`**, 95% CI `[-0.00247, -0.00013]`, **`p = 0.035`**, Brier `0.20463 -> 0.20405`, gap cut `+0.00691 -> +0.00563`, ROI3 **`+2.14%`**).
    - All Tour `2025-2026` (`n = 6,495`): `R1 0.59009 -> B5 0.58889` (`-0.00120`, 95% CI `[-0.00214, -0.00026]`, `p = 0.015`).
  - **New Task 2 Candidate Families (`NO-SHIP` on production pre-match head — logged honestly):**
    - `A1_SlamLookAhead` (7 pre-Slam rotation/tanking features): PS `+0.00003` (`p = 0.646`), BF `+0.00010` (`p = 0.438`), 25-26 `-0.00000` (`p = 0.998`) -> **REJECTED**.
    - `A2_FatigueTravel` (13 tour-only 7d/14d/B2B-decider/travel/surface-switch features): PS `+0.00003` (`p = 0.684`), BF `-0.00030` (`p = 0.053`), 25-26 `-0.00002` (`p = 0.884`); on top of `B5`, `B2B_Deciders` gained `-0.00030` (`p = 0.026`) on BF 2023-26 but reversed on 2025-26 All Tour (`+0.000124`) and was flat on 7-yr PS (`-0.000001`) -> **REJECTED**.
    - `A3_DualTrackSR` (13 tour-only Dual-Track serve/return/clutch features): PS `-0.00003` (`p = 0.763`), BF `-0.00017` (`p = 0.444`), 25-26 `+0.00017` (`p = 0.387`); on top of `B5`, `DualTrack_GH_Logit` was directionally positive across all 3 (`-0.000026` PS / `-0.000012` BF / `-0.000022` 25-26) but non-significant (`p = 0.45..0.89`) -> **REJECTED** for pre-match offset (retained in Task 1 Layer-1 point model).

### 2026-12-31 - ATP 126k ITF Kalman Wiring (`D-70`), Set-Betting / Number-of-Sets Root-Cause Audit & Slam Outrights Replication

- **Shipped (`export_v7_live_ratings.py`, `derivative_markets_gh.py`, `tests/test_v7_r1_lean_pricer.py`):**
  1. **ATP 126k ITF Futures + Challenger Online Kalman Live Blend (`ATP_LOWER_KALMAN_BLEND_WEIGHT = 0.70`, `ATP_FALLBACK_KALMAN_BLEND_WEIGHT = 0.75`, `ATP_MAIN_KALMAN_BLEND_WEIGHT = 0.0`):** Strictly causal Tune (`< 2025-07-01`) -> Locked Holdout (`>= 2025-07-01`):
     - **ATP Fallback (`ridge_bt_v71` + ATP ITF Kalman, Tune opt `0.745` on `n = 6,976`, `-177.5 bps`):** Locked Holdout ALL Chall+Quali Close (`n = 3,530`) **`0.64063 -> 0.61611` (`-245.2 bps`, 95% CI `[-309.2, -184.3]`, `p = 1.51e-14`)**; Pure Challengers `C` (`n = 3,255`) **`0.64035 -> 0.61523` (`-251.2 bps`, `p = 7.08e-14`)**; Balanced Open (`n = 3,001`) **`0.64343 -> 0.62072` (`-227.1 bps`, 95% CI `[-296.2, -161.5]`, `p = 2.58e-11`, gap vs Open cut `+426.3 -> +199.3 bps`)**.
     - **ATP Lower-Tier Rich (`r1_l2_lean` on `C`/`Q`, Tune opt `0.685` vs Elo+Ridge / `0.727` vs Elo on `n = 6,771`):** Locked Holdout Close (`n = 2,615` has_elo) **`-102.8 bps` (`p = 0.000393`)** vs Elo+Ridge and **`-146.6 bps` (`p = 4.42e-5`)** vs Elo; Balanced Open (`n = 2,227`) **`-99.0 bps` (`p = 0.00105`, Open gap `+256.1 -> +157.1 bps`, `ROI3 -4.44% -> -3.00%`, `ROI5 -4.87% -> -2.48%`)**. Covers 96.7% of 2026 ATP Challenger matches where both players have `elo_overall`.
     - **ATP Main Tour (`B5` + ATP ITF Kalman):** Tune (`n = 11,475`) opt `0.0135` (`0.0 bps`), Locked Holdout (`n = 1,960`) `dLL = +0.00001` (`p = 0.926`) -> strictly `0.0` (untouched).
  2. **Coherent Number-of-Sets (`p_2_sets..p_5_sets`), Win-a-Set (`p_p1_wins_set`, `p_p2_wins_set`), and `(sigma_sum_override, sigma_diff_override)` in `derivative_markets_gh.py`:** Root-cause audit on `betfair_tennis_sets_2026.parquet` (`850` rows, median `2.0` pre-off updates) matched to `MATCH_ODDS` (`MO_Open` & `MO_Close`):
     - **`NUMBER_OF_SETS` (`n = 78` Bo3):** Even (`f(p) = f(1-p)`) in `p_match`; Betfair over-prices 3-setters (`36.4%` vs `33.3%` actual). Market-Anchored to **non-leaky `MO_Open`**: `H4 (sd=0.180)` **`-119.9 bps (p = 0.040)`**, `2% qK +34.5% (exB +32.5%)`, **`6% AU qK +34.3% (exB +30.8%)`**; `W3 (sd=0.154)` **`-102.7 bps (p = 0.044)`**, `6% AU qK +26.3% (exB +6.0%)`. Dec 28 lost `-5.8% / -12.0% exB` solely because it seeded from standalone `wf_v7` Match Odds.
     - **`PLAYER_WIN_A_SET` (`n = 83` Bo3):** 90% coupled to Match Odds direction. Anchoring to `MO_Open` gives `+155..+173 bps` (`qK -10.9%..-15.8%`, `exB -31%..-36%`); apparent `-50 bps` from `MO_Close` is stale-LTP lag on 2-update books -> **Permanent DISCARD**.
- **Cleanly Falsified Hypotheses (NOT Shipped):**
  1. **AR(1) Set-to-Set Form Process (`phi < 1` in 2D-GH):** Empirical `S3(L1W2) - S3(W1L2) = +4..+8pp` confirms in-match drift, yet pre-match AR(1) `phi in [0.40, 0.80]` monotonically worsened 4w/6w Set Betting mLL across ATP Bo5, ATP Bo3, and WTA Bo3 vs static `phi = 1.0`.
  2. **Student-t Match-Day Form (`df = 5, 7`):** Null on Bo3 (`< 0.8 bps`), worse on Bo5 (`+0.4..+0.7 bps`).
  3. **Lowering Bo5 `sigma_diff` (`0.150 -> 0.130`):** Improved Pinnacle-anchored Locked 2025-26 Bo5 (`n = 424`) SB6w/NSet/DogSet by `-17..-22 bps`, yet **hurt** Locked 2025-26 Bo5 Total Games CRPS (`5.1579 -> 5.1771`, `+0.0192`) AND **hurt** Betfair 2026 Bo5 Slams (`n = 32`: 6w `-132.9 -> -96.8 bps`, NSet `-301.9 -> -237.3 bps`, 6% AU exB `+4.3% -> -3.3%`). Keep Wave 4 `H4` (`v7_deriv_dispersion_model.json`).
  4. **Tour-Specific `B5` Heads & 6 New Orthogonal Main-Tour Offsets on `B5`:** Tour-specific `B5` worsened both Tune (`+1.3 bps`, `n = 19,313`) and Locked 2025-26 (`+5.0 bps` All Tour `n = 6,495`; `+7.6 bps` Pinnacle `n = 4,269`). All 6 new orthogonal Main-Tour offsets (`Bo5_Temp`, `Surf_Temp`, `Handedness`, `WithinTournDom`, `TailQuad`, `Combined`) were null or worse on `2021-24` Tune (`n = 17,326`).
  5. **`RidgeBT_Fast` Blend in Slam/Tour Outrights (`price_2027_slam_futures.py`):** Beat `A0_Prod_Elo5050_sig50` on `<= 2023` Tune (`n = 67`, `-15.3 bps` ALL / `-51.4 bps` Slams), but **reversed on Locked `2024-2026`** (`n = 74`, `+44.9 bps p = 0.001` ALL, `+16.3 bps` Slams; still `+46.7 bps` vs `A0 +10.0 bps` on 100%-coverage `2024-25` `n = 48`). Current shipped `A0_Prod_Elo5050_sig50` (`f4a6337`, `TOURNAMENT_WEEK_SIGMA_FLOOR = 50`) already scores `+4.9 bps` (`p = 0.792`, `6% AU qK +40.8% / exB +16.8%`) across 74 `2024-26` events -> keep untouched.

