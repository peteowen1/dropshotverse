# DROPSHOTVERSE Derivatives (Set Betting & Total Games) Autoresearch Protocol

Locked OOS autoresearch protocol for Tennis Set Betting (`2-0`/`2-1`/`1-2`/`0-2` Bo3; `3-0`..`0-3` Bo5) and Total Games (continuous distribution CRPS/MAE + `O/U 22.5` binary LL), powered by the 64-feature B1-B4 strictly causal base layer.

## 1. Locked Evaluation Contract

- **Branch**: `dev` ONLY (never commit directly to `main`).
- **Editable file**: `scripts/autoresearch_derivatives/candidate.py` ONLY (`fit_candidate(train_df)` and `predict_candidate(model, test_x)`).
- **Locked harness**: `scripts/autoresearch_derivatives/eval_oos.py` (DO NOT EDIT during search).
- **Training / Tuning Split**: `2019-2024` ATP + WTA completed matches (`year <= 2024`, `n = 23,537`; retirements, walkovers, and incomplete scores cleanly excluded).
- **Locked Holdout**: `2025-2026` ATP + WTA completed matches (`year in {2025, 2026}`, `n = 6,495`, `5,844` Bo3 + `651` Bo5, `99` `tour_week` clusters).
- **Strictly Frozen Future**: `2027+` season (never loaded).
- **Side Orientation Safety**: Every player feature is strictly re-oriented to randomized Side A vs Side B; ZERO `winner_*` / `loser_*` / `*_w` / `*_l` / odds columns exist in `train_df` or `test_x`.
- **Exact Primary Joint Metric (strictly proper, additive per match)**:
  ```text
  joint_loss_i = 0.50 * set_betting_mll_i
               + 0.25 * (total_games_crps_i / 5.0)
               + 0.25 * ou_22_5_ll_i
  ```
  - `set_betting_mll_i`: multiclass log-loss over active terminal set scorelines (4-way Bo3, 6-way Bo5).
  - `total_games_crps_i`: exact closed-form Gaussian CRPS from `(exp_total_games_i, sd_total_games_i)` against actual `total_games_i` (dividing by `5.0` places CRPS `~0.68` on the exact same nats-equivalent scale as binary LL `~0.65` while rewarding full continuous Total Games accuracy across both Bo3 and Bo5).
  - `ou_22_5_ll_i`: binary log-loss on `total_games > 22.5`.
- **Cluster Bootstrap**: 4,000 deterministic resamples clustered by `tour_week` (`99` clusters, seed `20261216`) paired against BOTH locked `baseline_v0` AND the running champion.
- **Strict Running-Champion Acceptance Gate**: `gate_pass == TRUE` ONLY IF:
  1. All 5 leakage/contract checks pass (`temporal`, `no_targets`, `no_odds_wl`, `slice_inv`, `valid_out`).
  2. Strictly beats locked `baseline_v0` (`delta_joint_vs_base < -1e-6`, `p_vs_base < 0.05`).
  3. Strictly beats the running champion (`delta_joint_vs_champ < -1e-6`, `p_vs_champ < 0.05`).
  4. All hyperparameter / shrinkage tuning occurs strictly inside `fit_candidate(train_df)` via `2019-2024` leave-one-year-out CV, with ZERO peeking at `2025-2026`.

## 2. Exact Run Commands

Initialize locked baseline champion:
```powershell
python C:/dev/dropshotverse/scripts/autoresearch_derivatives/eval_oos.py --tag baseline_v0 --status BASELINE --reset-champion --log "Current 2D-GH Set Betting + Total Games baseline (R1_v7_Lean + tour x surface base_spw)"
```

Run and log a candidate hypothesis:
```powershell
python C:/dev/dropshotverse/scripts/autoresearch_derivatives/eval_oos.py --tag <exp_tag> --log "<concise hypothesis>"
```

## 3. High-ROI B1-B4 Derivative Research Hypotheses Queue

1. **`h1_b5_base_layer_win_anchor` (B5 Base-Layer Win-Probability Anchor)**: Anchor 2D-GH match probability to the OOS-proven 64-feature `v7.2_base_layer_b5_all64` win probability (`0.588879` vs `0.590036` legacy `R1_v7_Lean`). Sharper match-level probability immediately improves Set Betting directional probabilities and expected sets.
2. **`h2_b3_coupled_serve_return_hold` (B3 Coupled Serve/Return Hold Physics)**: Feed causal B3 coupled serve/return Kalman (`bl_kal_s`, `bl_kal_r`, `b3_spw_mean`) and EWM serve components (`bl_ewm_s1_won`, `bl_ewm_s2_won`, `bl_ewm_ace_rate`, `bl_ewm_df_rate`, `bl_ewm_s1_in`) into matchup `base_spw` (driving per-player `p_hold_1`, `p_hold_2`, tiebreak rate, straight-sets vs 3-setter balance, and Total Games).
3. **`h3_b4_venue_speed_indoor_alt_games` (B4 Venue Speed / Altitude / Indoor x Serve-Dominance)**: Feed B4 venue environment (`b4_tourney_cpi`, `b4_prior_cpi_spw`, `b4_is_indoor`, `b4_elevation_km`, `b4_carry_index`, `b4_ht_mean_c`) and serve-dominance x environment interactions into matchup `base_spw` and tiebreak/total-games elevation.
4. **`h4_b1_b2_fatigue_layoff_dispersion` (B1/B2 Fatigue & Layoff Form-Shock Dispersion + Bo3/Bo5 Sigma)**: Feed B1 layoff/retirement (`b1_ret_decay_21d_sum`, `b1_layoff_60d_sum`, `b1_log_days_off_sum`) and B2 fatigue/hangover (`b2_fatigue_min_3d_sum`, `b2_fatigue_sets_3d_sum`, `b2_prior_5set_tb_sum`, `b2_prev_wk_deep_sum`, `b3_kal_unc_sum`) into 2D-GH match-level form-shock dispersion (`sigma_diff`, `sigma_sum`) plus separate Bo3/Bo5 and ATP/WTA sigma calibration.
5. **`h5_compound_best_mirrored_ridge_games` (Compound Winning Physics + Symmetric Ridge Total-Games & Set-Margin Residual)**: Compound all winning H1-H4 physics upgrades with an exact symmetric L2 Ridge calibration head for Total Games mean/SD, O/U 22.5 logit residual, and Set-Betting straight-set / deciding-set temperature, tuned strictly on 2019-2024 LOYO CV.
6. **`h6_servebot_asymmetry_heteroscedasticity`**: Model asymmetric server vs returner matchups (`b3_kal_s_abs_diff`, `b3_ace_rate_abs_diff`) via separate `sigma_diff` vs `sigma_sum` adjustments (big servers compress break frequency and push variance toward 7-6 / 6-4 sets).
7. **`h7_surface_specific_sigma_calibration`**: Calibrate `(sigma_sum, sigma_diff)` separately on Clay (higher break volatility, more momentum swings) vs Grass/Indoor Hard (serve-dominated, tighter tiebreak sets).
8. **`h8_exact_pmf_calibrated_ou_mapping`**: Combine exact 2D-GH discrete PMF tail probability `logit(p_over_22_5_gh)` with calibrated mean/SD shift `(mu_cal - 22.5) / sd_cal` and cubic skewness correction for crisp O/U 22.5 probability calibration.
9. **`h9_deciding_set_bo5_10pt_tb_adjustment`**: Model Grand Slam Bo5 10-point deciding tiebreak and 4-set vs 5-set conditional set-betting sharpness using tour-level and B2 fatigue interactions.
