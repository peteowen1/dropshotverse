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
