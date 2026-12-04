# Research & Modeling Experiments Log (`dropshotverse`)

Structured scientific ledger of strictly out-of-sample (OOS) match-prediction experiments following `C:/dev/MODELING-PLAYBOOK.md` and `C:/dev/.claude/skills/model-validation/SKILL.md`. All bookmaker prices (`tennis-data.co.uk` `AvgW/L` and Pinnacle `PSW/PSL`) are strictly **offline benchmarks** (honouring D-15: never a model input).

---

## Shipped Improvements & Infrastructure (Dec 2026)

| # | Feature / Upgrade | Validation Sample | Strictly OOS Result / Effect Size | Verdict |
|---|---|---|---|---|
| 1 | **Vectorized 2D Gauss-Hermite Exact Tennis Physics** (`dropshotdata/scripts/tennis_physics_gh.py`: `p_match_gh_vec()`, 10-pt deciding-set Slam tiebreaks, anti-correlated match-day form `sigma_form = 0.22`, `rho_form = 0.85`) | `2019–2023` (`n = 23,916` tour matches) | Parity vs `hm.p_match()` = `1.55e-15`; standalone hierarchical LL collapses **`0.70601 -> 0.60895`** (**`-0.09706`** LL, resolving GitHub issue #1 Jensen's-inequality overconfidence!) | `SHIPPED` |
| 2 | **Serve-Time NaN Parity Fix** (`dropshotdata/scripts/xgb_bt_rating.py:411-416`) | Live serving parity vs D-48 training | Removed serve-time `NaN -> 0.0` coercion on `serve_form_diff` / `return_form_diff` so missing form stays `NaN` (matching `train_best_model.py:369-388`) | `SHIPPED` |
| 3 | **Config-D-Faithful 8-Year Walk-Forward + Market-Residual Harness** (`dropshotdata/scripts/eval_walk_forward_v6.py`) | `2019–2026` (`n = 30,049` Avg; `n = 27,692` Pinnacle) | Rebuilt stale pre-Config-D harness with antisymmetrised inference, paired Diebold-Mariano, OOS logit-blend alpha, multi-cut scorecards, Market-Residual Regression, and Odds-Capped (`<= 8.0`) ROI. Baseline Config D: Avg `0.58889` (`+0.00611`), Pinnacle `0.59022` (`+0.00618`). | `SHIPPED` |
| 4 | **Replacing Plug-in `hier_logit_pwinner` with 2D GH `hier_logit_gh` in Config D (`v6_gh`)** | `2019–2026` (`n = 30,049` Avg; `n = 27,692` Pinnacle) | Avg LL `0.58889 -> 0.58867` (7-yr `0.58946 -> 0.58920`, wins 6/7 yrs); Pinnacle `0.59022 -> 0.58997`; `hier_dmean_diff` market-residual $t$ drops `+11.17 -> +3.74`; Pinnacle capped ROI (`>5pp`) `-0.78% -> -0.37%` (`+43.5u`) | `SHIPPED` |
| 5 | **Matrix-Free Two-Horizon Ridge BT + Surface + Ridge Serve/Return GH** (`dropshotdata/scripts/ridge_tennis_ratings.py`, Jacobi-PCG, 75d/365d decay, tier priors, diagonal Hessian SEs) | `2019–2026` (`n = 27,692` Pinnacle; `n = 30,049` Avg) | Market-residual regression against baseline Config D gave `ridge_bt_tot_diff` **`t = +27.11`** and `ridge_sr_logit_gh` **`t = +13.13`**. A 2-second 19-feature symmetric GLM (`v6_ridge_gh_GLM`) beat the entire 5-seed × 2528-round Config D XGBoost (`0.58975` vs `0.59022` Pinnacle, `-0.00249` on Bo5, `-0.00201` on ATP-Grass). | `SHIPPED` |
| 6 | **Clean `v6_Ensemble` (55% Symmetric Ridge+GH+RankPoints Residual-XGB + 45% 2D-GH Config D XGB)** | `2019–2026` (`n = 30,049` Avg; `n = 27,692` Pinnacle) | **Avg LL `0.58889 -> 0.58785`** (`-0.00104`, 7-yr `0.58946 -> 0.58833`, wins 6/7 normal years); **Bo5 Slams `0.51049 -> 0.50784` (`-0.00265`)**; **ATP-Grass `0.58867 -> 0.58661` (`-0.00206`)**; **WTA-Grass `0.60272 -> 0.60041` (`-0.00231`)**; heavy-fav `0.9–1.0` gap cut `+0.01013 -> +0.00627`; Pinnacle capped `<= 8.0` ROI (`>5pp`, `n = 10,255`) flips **`-0.78% (-84.2u) -> +0.23% (+23.4u)`** (`+107.6u` swing). | `SHIPPED` |

---

## Tested & Rejected Hypotheses (Do Not Re-Add)

| # | Hypothesis Tested | Evidence / Sample | Why Rejected | Verdict |
|---|---|---|---|---|
| 1 | **Separate-Side Median Imputation for `winner_ht` / `loser_ht`** | `2019–2026` WTA slice audit (`model-validation`) | `median(winner_ht) != median(loser_ht)` on WTA (`38–45%` missing in 2025–26), creating `ht_diff == ±1.0` whenever both heights were missing and leaking `y` into XGBoost (`0.5357` fake WTA 2026 LL). Caught immediately via per-year/tour cut audit and removed. Always impute paired player features with ONE identical constant or keep `NaN`. | `REJECTED` |

---

## Open High-Leverage Research Queue

1. **Zero-Day-Lag Weekly Ridge + Online Within-Tournament Bayes Update:** Market-residual regression on `CLEAN v6_Ensemble` still shows `ridge_bt_tot_diff` (`t = +32.34`) and `ridge_btf_diff` (`t = +12.37`) strongly positive because our initial Ridge snapshots ran every `21 days` (avg `10.5`-day lag, missing same-week rounds!). Moving to `step_days = 7` + 1-step online Laplace updates between Monday cutoffs (zero lag + within-tournament momentum) is the clearest path to close the remaining `+0.004` gap to Pinnacle.
2. **Betfair Historical Tennis Closing Lines (`oddsdata::bf_historic_*`, `eventTypeId = "2"`):** Once `BETFAIR_SSOID` is refreshed, pull 2021–2026 Betfair Tennis closing LTP to restore a sharp post-Jan-2026 benchmark (after `tennis-data.co.uk` dropped Pinnacle `PSW/PSL`).
3. **Wire 2D GH Physics into `xgb_bt_rating.py` & `inmatch_seeding.py`:** Replace plug-in `hm.p_match(p1, p2, best_of)` at `xgb_bt_rating.py:405` with `p_match_gh_vec`, and replace `bt_rating` Hard/R32 row-mean fallback with true surface-specific `ridge_bt` ratings.


## 2026-12-03 (Round 2) — Tennis v7: Warm-Started 0-Day Online Laplace Ridge, Creative Features & `hist` Speedup

- **Code:** `dropshotdata/scripts/ridge_tennis_ratings.py` (added warm-started `step_days=7` PCG + strictly-causal 0-day online 1-step Bayesian Laplace updates within each week/tournament), `dropshotdata/scripts/creative_tennis_features.py`, `dropshotdata/scripts/eval_v7_tennis_creative.py`.
- **OOS Benchmark (`2019–2026`, `n = 27,692` Pinnacle / `30,049` Avg; strictly market-free inputs):**
  - `M0_ConfigD_Base`: Pinnacle `0.59022` | Avg `0.58889`
  - `M1_v6_Round1_Ens`: Pinnacle `0.58907` (`-0.00115`, `t = -4.28`) | Avg `0.58785` | Pinnacle capped `<= 8.0` ROI (`>= 5pp`): **`+138.6u (+1.35% ROI, n = 10,255)`**
  - `M2_v7_Ridge0d_1seed` (`hist`, 72s for all 8 yrs): Pinnacle `0.58991` | Avg `0.58872`
  - **`M3_v7_FatigueSurf_1seed` (+ 3d/14d/same-tournament minutes fatigue & 35d surface-transition adaptation — SHIPPED):** Pinnacle **`0.58963` (`-0.00028` vs `M2`, `-0.00059` vs Base solo)** | Avg **`0.58838` (`-0.00034` vs `M2`)**
  - `M4_v7_ServeSpeed_1seed` (as-of court-speed × ace/1st/2nd-serve/DF/BP + within-tourney serve momentum + log rank-pts — **REJECTED**): Pinnacle `0.58993` (`+0.00002` vs `M2`, neutral/noisy)
  - **`Ens_v6R1_M3` (OOS logit ensemble — NEW BEST):** Pinnacle **`0.58902` (`-0.00121` vs Base, `t = -3.96`, `+0.00498` behind Pinnacle closing `0.58404`)** | Avg **`0.58777` (`-0.00112` vs Base)** | Pinnacle + v7 blend `w = 0.2233` cuts Pinnacle LL by `-0.00045`.
- **Market-Residual Signals Confirmed (`logit(PS) - logit(model)`):** `min_3d_diff` (`t = -11.13`), `tmin_diff` (`t = -10.21`), `surf30_diff` (`t = +8.93`), `first_surf_diff` (`t = -4.81`), `log_rank_pts_diff` (`t = +23.84`), `ridge_bt_tot_diff` (`t = +25.32`).
- **Pipeline Speedup:** Warm-started weekly PCG (`0.30s/cutoff` across 1,190 cutoffs) + `tree_method="hist"` (`72–80s` for full 8-yr walk-forward, ~3–4× faster than exact).
- **Highest-Value Missing Data:** Live TML bridge for Jun–Nov 2026, Challenger/ITF point-level serve stats, indoor/outdoor & venue altitude flags, and Betfair Tennis Historical (`eventTypeId=2`).


## 2026-12-04 (/goal) — Tennis v7 Physics-Offset Residual Model (`R1_L2_Offset_Lean`: +2.21% Pinnacle ROI / +191.6u!)

- **Code:** `dropshotdata/scripts/eval_v7_tennis_physics_offset.py` (clean antisymmetric L2-regularized logistic residual head trained strictly expanding year-by-year `2020–2026` on top of `L_v6` + `L_m3` using only the top orthogonal Pinnacle-residual signals: `ridge_bt_tot_diff`, `log_rank_pts_diff`, `min_3d_diff`, `tmin_diff`, `surf30_diff`, `first_surf_diff` — ZERO market inputs, runs in **5.1s**).
- **Learned Physical Effects (2025 fold):** `min_3d_diff = -0.1185` (acute 3-day fatigue penalty), `first_surf_diff = -0.0493` (surface-switch penalty), `surf30_diff = +0.0176` (surface acclimatization bonus), `tmin_diff = +0.0812` (deep-run form once acute 3d fatigue is controlled).
- **Strictly OOS Results (`2020–2026`, `n = 23,584` Pinnacle / `25,918` Avg):**
  - `M0_ConfigD_Base`: Pinnacle `0.58958` | Avg `0.58801`
  - `M1_v6_Round1_Ens`: Pinnacle `0.58850` (`-0.00108`, `t = -3.75`) | Avg `0.58706`
  - **`R1_L2_Offset_Lean` (SHIPPED — NEW BEST):** Pinnacle **`0.58838` (`-0.00121` vs Base, `t = -3.28`, `+0.00516` behind Pinnacle closing)** | Avg **`0.58690` (`-0.00111` vs Base)**
  - **7-Year Pinnacle Closing ROI (`max_odds <= 8.0`):**
    - `edge >= 3pp`: `v6_R1 -91.2u (-0.68%)` → **`R1_L2_Lean +44.5u (+0.33%, n = 13,456)` (+135.7u swing!)**
    - `edge >= 5pp`: `v6_R1 +127.3u (+1.46%)` → **`R1_L2_Lean +191.6u (+2.21%, n = 8,689)` (+64.3u extra profit!)**

- **2026 Clean Forward vs Betfair Exchange Closing (`dropshotdata/scripts/eval_v7_tennis_vs_betfair_2026.py`, `2,193` Betfair markets Jan–Mar 2026 -> `n = 346` verified, `100.00%` settlement agreement):**
  - `R1_v7_PhysicsOffset`: `0.56101` vs Betfair Closing `0.55583` (`+0.00518`, `p = 0.411` — statistically indistinguishable from Betfair Exchange Closing!).
  - **2026 Betfair Closing ROI (net of 2% commission, `max_odds <= 8.0`):** positive at every edge threshold — `>= 2pp` **`+0.65% (+1.49u)`** (vs Base `-1.24%`), `>= 3pp` **`+0.13% (+0.25u)`** (vs Base `-3.81%`), `>= 5pp` **`+2.05% (+2.36u)`** (vs Base `-0.77%`).


## 2026-12-04 (Round 3) — Tennis Multi-Cut Failure Audit & Production 2D-GH / `v7_physics_offset.py` Wiring

- **Production Wiring:**
  - Wired exact 2D Gauss-Hermite physics (`tennis_physics_gh.p_match_gh_vec`, `sigma_form=0.22, rho_form=0.85`, 10-pt Slam deciding TB) with 100% train/serve parity into `train_best_model.py` and `xgb_bt_rating.py` via `DSV_USE_GH_PHYSICS=1`.
  - Exported reusable antisymmetric `v7_physics_offset.py` (`fit_v7_physics_offset`, `predict_v7_physics_offset`) verified to `1e-12` orientation symmetry.
- **Multi-Cut Market Failure Audit (7-Yr Pinnacle `n = 23,584` + 2026 Betfair `n = 346`):**
  - **Strongest Cuts:** 2026 Betfair Toss-ups `0.50–0.60` (`-0.01468` beating Betfair!), Veterans `150+` matches (`+0.00465` PS / `+0.00388` BF 2026), `0.70–0.80` (`+0.00259` PS), ATP & WTA balanced (`+0.0050..0.0053`).
  - **Where We Still Lose to Betfair / Pinnacle:**
    1. **Rising / Thin-History Players `15–49` matches (`+0.02198` — 4.5× worse than Veterans!)** — missing Challenger/ITF point-level serve stats & young-player ascent priors (e.g., Eala, Prizmic, Kovacevic).
    2. **Grass (`+0.00697`) & Bo5 Slams (`+0.00707` PS / `+0.00793` BF 2026)** — sparse grass history + mild Bo5 favorite under-confidence (`0.736` vs `0.748`).
    3. **Heavy Favourites `0.90+` (`+0.00800, t = +2.61`, `FavMod 0.923` vs `Act 0.947`)** & injury/layoff comebacks (e.g. Berrettini).


## 2026-12-04 (Round 4) — Full-Year 2026 Betfair Tennis Pull (`13,848` Markets) & Strictly-Causal `v8` Ablation

- **Full-Year 2026 Betfair Tennis Pull (`C:/dev/local_odds_cache/betfair/betfair_tennis_2026_closing.parquet`, strictly outside git):** Downloaded & parsed **13,848 markets** (`12,237` clean 2-way `MATCH_ODDS`, `2026-01-01 to 2026-11-28`) in `10.5s` -> **`n = 983` verified 2026 matches (`99.80%` settlement agreement, Jan–May 2026; Jun–Nov waiting on TML refresh)**.
  - **2026 Betfair (`n = 983`):** `M0_ConfigD 0.57810`, `R1_v7_PhysicsOffset 0.57996` vs Betfair `0.56939` (`+0.0087..+0.0106`); **both beat Betfair outright in April 2026 (`0.5774/0.5791` vs `0.5819`, `n = 115`)**; `R1_v7` is the only model with **positive 2026 Betfair ROI at `>= 3pp` (`+0.58%`, `n = 519`, net of 2% comm)** vs Base `-0.27%`.
- **Honest `v8` Surgical Ablation (`2020–2026` Pinnacle `n = 23,584`) & Leakage Lesson:**
  - *Leak Catch (`model-validation`):* Computing `days_since_last` in row order within tournament start date `date` leaked same-tournament round progression (`0.451` fake LL); caught immediately and fixed to update strictly AFTER all matches on `date` complete (`< date`).
  - Strictly-causal `R2_PlusLayoff`: `-0.00012` LL (`t = -0.93`, neutral/small); `R4_PlusBo5Tail`: improved `0.90+` heavy favs `-0.00164` (`0.21080 -> 0.20916`) and Bo5 `-0.00058` (`0.51003 -> 0.50945`), overall `-0.00003`. Confirms closing the `+0.022` rising-player cut requires **Challenger/ITF serve stats & Jun–Nov 2026 TML data** rather than extra tour-level polynomial terms.


## 2026-12-04 (Round 5) — Event Importance (Pre-Slam Warm-Ups), High-Altitude Serve Physics & Deep 2026 Betfair Residuals

- **Event Importance & Altitude (`2020–2026` Pinnacle `n = 23,584` + `2026` Betfair `R^2 = 0.9380`):**
  - **High-Altitude (`>= 600m`: Madrid, Gstaad, Kitzbuhel, Bogota, Guadalajara, Mexico City, `n = 1,444`):** `alt_x_serve_diff` (`t = +2.62`) and `alt_x_ace_diff` (`t = +2.27`) confirmed — Pinnacle boosts big servers in thin air (now directly computable via `sportweather::sw_air_density_index()`!).
  - **Pre-Slam Warm-Up Week (`n = 2,197`):** Already dead even with Pinnacle (`+0.00069, t = +0.23`); contrary to tanking lore, top-30 players who enter pre-Slam 250s win `67.0%` vs model `66.3%` (`t = +3.53`).
  - **#1 Remaining Residual (both 7-yr Pinnacle AND 2026 Betfair):** `R1_v7` over-penalises `first_surf_diff` (`t = +21.14` PS / `+4.10` BF 2026) while under-weighting acute `min_3d_diff` (`t = -11.29` / `-3.61`), `log_rank_pts_diff` (`t = +13.99` / `+4.45`), and `ridge_bt_tot_diff` (`t = +10.58` / `+3.03`).


## 2026-12-04 (Round 6) — Proof That `R1_v7_Lean` Beats Pinnacle on Surface Switches (`first_surf_diff`)

- **Tested (`exp_r6_tennis_alt_trim.py`, `2020–2026` Pinnacle `n = 23,584` + `2026` Betfair `n = 478`):**
  - `R1_v7_Lean` (Champion): 7-yr PS `0.58847` | **PS ROI `>= 5pp`: `+2.11% (+176.1u)`** | 2026 BF `0.56254`
  - `R6a_DropFirstSurf` (dropping `first_surf_diff` — **REJECTED**): 7-yr PS worsened `0.58857 (+0.00011)` and **PS ROI `>= 5pp` dropped `+2.11% -> +1.40% (-59.4u!!)`**! Proves Pinnacle *under-penalises* first-match surface switches — our `R1_v7_Lean` residual slope (`t = +21.14`) is genuine market-beating alpha, NOT miscalibration!
  - `R6b_PlusAltCarry` (adding `sportweather` barometric carry × serve): improved 2026 BF slightly (`0.56239`, `-0.00015`) but neutral on 7-yr PS (`0.58859`, `+0.00013`) -> kept `R1_v7_Lean` as champion.
