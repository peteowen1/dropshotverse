# Dropshotverse Research & Experiments Log

> Standardised 3-section cross-verse experiment ledger. Read this first before testing new features so we never re-test dead hypotheses.

## Shipped (Verified OOS Improvements)

| Date | Feature / Change | Primary OOS Benchmark | Verified Delta | Production File |
|---|---|---|---|---|
| 2026-12 | **Exact 2D Gauss-Hermite Point-to-Match Physics (`sigma_form=0.22, rho=0.85`)** | 7-yr Pinnacle (`n = 23,584`) | Standalone LL **`0.70601 -> 0.60895`** (eliminates Jensen's inequality plug-in defect) | `dropshotdata/scripts/tennis_physics_gh.py` |
| 2026-12 | **Weekly Warm-Started Online-Laplace Ridge BT (`75d`/`365d` + 0-day online)** | 7-yr Pinnacle (`n = 23,584`) | Captures in-tournament hot streaks without leakage | `dropshotdata/scripts/ridge_tennis_ratings.py` |
| 2026-12 | **`R1_v7_Lean` Antisymmetric L2 Physics-Offset Head (`first_surf_diff`, `min_3d_diff`, `tmin_diff`, `surf30_diff`)** | 7-yr PS (`n = 23,584`) & BF26 (`n = 983`) | PS **`0.58838`** (`-0.00121`, `t = -3.28`), **`+2.21%` capped ROI (`+191.6u`)**; BF26 **`+0.58%` Net ROI** (`>=3pp`) | `dropshotdata/scripts/v7_physics_offset.py` |
| 2026-12 | **Challenger/Quali Serve-Stat EWMA Priors (`28,564` matches, `99.8%` serve stats) + `thin_hist * log_rank_diff`** | Full-Year 2026 TML vs Betfair (`n = 2,101`; H2 OOS `n = 958`, `Rank > 100` `n = 393`) | H2 OOS LL **`0.64543 -> 0.63868` (`-0.00675`)** overall; **`Rank > 100`: `0.64386 -> 0.63571` (`-0.00815`, -20% gap cut!)** | `dropshotdata/scripts/challenger_serve_priors.py` |
| 2026-12 | **Exact Eigen-Rotated 2D GH Derivative Pricer (Bo3/Bo5 Sets, Tiebreaks, Total Games) + Calibrated In-Play Set-Break Updater (`prior_strength=150`) + Live TML/LiveTennisAPI Ingesters** | US Open `2022–26` (`n = 1,240` singles) & Betfair 2026 `SET_BETTING` (`n = 793`) | Set-Break updater cuts end-of-Set-1 LL **`0.52520 -> 0.49876` (`-0.02644` LL, Brier `0.17019 -> 0.16047`)**; 2D GH **beats Betfair outright on Straight-Sets vs 3-Set LL (`0.66184` vs `0.66273`, `61.62%` vs `61.29%` obs vs BF `62.52%`)** | `derivative_markets_gh.py`, `inplay_setbreak_gh.py`, `ingest_tml_2026.py`, `ingest_livetennisapi.py` |
| 2026-12 | **Match-Seeded 2D GH Set-Betting Pricer (`price_set_betting_from_match_prob`)** | Betfair 2026 Bo3 `SET_BETTING` (`n = 838`, 2025-trained `M2` model, market-free) | Cuts 4-way Set-Betting LL **`1.30221 -> 1.28236` (`-0.01985` LL, -36% gap cut vs BF `1.25388`)**; Straight-Sets cal **`61.48%` vs `61.22%` obs** (BF `62.61%`); capped (`<=8.0`) Net ROI at `>=5pp` swings **`-11.41% (-55.2u) -> +0.70% (+2.5u, n=354)`** after 2% comm | `dropshotdata/scripts/derivative_markets_gh.py` |
| 2026-12 | **4-Year Betfair Tennis Closing Benchmark (`2023–2026`, `40,192` unique markets)** | `R1_v7_Lean` vs Betfair Closing (`n = 5,008` verified tour matches, `99.62%` agree) | Best model across all 4 yrs (`0.58956` vs Base `0.59057`, BF `0.58225`, gap `+0.00731`); **WTA (`n=2,405`) earns `+2.98%` Net ROI (`+37.6u`, `1,260` bets at `>=3pp` after 2% comm, gap `+0.00453`)**; **3 straight profitable years `2024–2026` (`+42.1u`, `+2.15%` Net ROI)**; ATP (`-4.40%`, gap `+0.00987`) confirms Challenger serve priors + grass/Bo5 as `#1` remaining ATP lever | `dropshotdata/scripts/v7_physics_offset.py` |
| 2026-12 | **Exact Discrete 2D GH Total Games O/U & Game Handicap Pricer (`price_tennis_games_and_handicaps`)** | 2026 Tour Scorelines (`n = 1,973` Bo3 + `n = 212` Bo5, `R1_v7_Lean`-seeded, zero fitted params!) | Exact 14-outcome single-set Markov DP convolved inside 5×5 2D GH (`1e-10` symmetry): **Bo3 Total Games `22.84 (SD 6.03)` vs `22.48 (SD 5.87)` obs**, **Game Hcap `-2.5` LL `0.57463` vs Naive `0.67985` (`40.72%` vs `41.87%` obs)**; **Bo5 Total Games `36.59 (SD 9.58)` vs `37.00 (SD 9.39)` obs**, **Game Hcap `-4.5` LL `0.52424` vs Naive `0.65524`**; `R1_v7` Set-Betting 4-way gap cut to `+0.00808` (`1.22154` vs BF `1.21345`, `n=154`) | `dropshotdata/scripts/derivative_markets_gh.py` |

## Rejected (Tested & Proven Negative/Neutral — Do Not Re-Test)

| Date | Hypothesis Tested | OOS Result | Why It Failed |
|---|---|---|---|
| 2026-12 | Separate-side median height imputation | Leaked WTA target `y` | Caught by `model-validation` — always impute pooled/orientation-symmetrically |
| 2026-12 | Dropping `first_surf_diff` surface-switch penalty | Lost `-59.4u` Pinnacle ROI | Proven genuine market-beating alpha |
| 2026-12 | `RankVelocity` (`log(prev_rank / curr_rank)`) on H2 2026 TML | Regressed H2 LL **`+0.00464`** (`0.63868 -> 0.64332`) | Noisy rank jumps overfit; `thin_hist * log_rank_diff` + Challenger serve stats capture rising players cleanly |
| 2026-12 | Court-speed × serve stats (`M4`), tour layoff (`R2`), barometric altitude carry in 7-yr PS (`R6b`) | Neutral (`-0.00012` to `+0.00013`) | Keep barometric carry in `sportweather_bridge` for total-games/tiebreak physics, not Match Odds offset |
| 2026-12 | Flat ungated ATP Challenger serve-stat offset on top of full `R1_v7_Lean` (`2023–24 -> 2025–26` ATP Betfair, `n = 1,177`) | Neutral (`+0.00000`, `t = +0.00`) | Already absorbed for veterans by tour serve/return ratings; gate Challenger priors strictly to thin-history / `Rank > 100` players (where `-0.00815` LL was verified!) |
| 2026-12 | Post-hoc temperature / tail-damping / 27-feature linear refit on top of `R1_v7_Lean` (`2023–26` BF `n = 5,008`) | Neutral/worse (`0.58950..0.59133` vs `0.58956`, `t = -0.49`) | `R1_v7_Lean` is already optimal for the existing tour feature set; closing the remaining `+0.00731` gap requires new data (`LiveTennisAPI` withdrawals/injuries, CPI court speed, full-year 2026 TML retraining) |

## Blocked on Data (Highest-Alpha Next Feeds)

| Gap | Measured Market Deficit | Missing Data Source |
|---|---|---|
| **WTA 125 / ITF Rising Players** | `37%` of BF26 tour matches have a player `> rank 100` | WTA Challenger/125 & ITF point-level serve stats (ATP Challenger already integrated!) |
| **Grass & Bo5 Slams** | `+0.0070` / `+0.0071` vs Pinnacle | Tournament Court Pace Index (CPI) + ball-type metadata + confirmed withdrawal/retirement medical flags |
