# DROPSHOTVERSE (Tennis) Autoresearch Protocol

Autonomous overnight model-improvement protocol for `dropshotverse` (ATP + WTA Tennis), modeled on Karpathy's `autoresearch` loop.

## 1. Locked Evaluation Contract

- **Branch**: `dev` ONLY (never commit to `main`).
- **Editable file**: `scripts/autoresearch/candidate.py` ONLY (`fit_candidate(train_df)` and `predict_candidate(model, test_x)`).
- **Locked harness**: `scripts/autoresearch/eval_oos.py` (DO NOT EDIT during search).
- **Training / Tuning Split**: `2019-2024` ATP + WTA matches (`year <= 2024`).
- **Locked Holdout**: `2025-2026` ATP + WTA matches (`year in {2025, 2026}`).
- **Strictly Frozen Future**: `2027+` ATP/WTA season (never loaded).
- **Side Orientation Safety**: Every player feature is strictly re-oriented to randomized Side A vs Side B (`y = 1` iff Side A won); ZERO `winner_*` / `loser_*` / `*_w` / `*_l` columns exist in `train_df` or `test_x`.
- **Primary Metric**: Holdout binary win-probability `log_loss`, paired against locked champion `R1_v7_Lean` baseline (`baseline_v0`).
- **Secondary Metrics**: `brier`, probability `margin_mae` / `rmse`, `delta_ll_vs_market` vs Betfair Tennis 2025-2026 Closing MATCH_ODDS (primary), and `pinnacle_delta_ll` vs Pinnacle 2025-2026 Closing (secondary).
- **Cluster Bootstrap Unit**: `tour_week` (tour x ISO calendar week = tournament week; 4,000 deterministic cluster resamples, seed `20261215`).
- **Strict Acceptance Gate**: `gate_pass == true` ONLY IF:
  1. All 5 leakage checks pass (`temporal`, `no_targets`, `no_odds_wl`, `slice_inv`, `valid_out`).
  2. `delta_ll_vs_baseline < 0` (strictly lower holdout log loss than `baseline_v0`).
  3. `cluster_bootstrap_p_value < 0.05`.
  4. Market-free Principle 0 holds: ZERO market odds inputs are ever used in training or prediction.
  5. All hyperparameter / shrinkage tuning occurs strictly inside `fit_candidate(train_df)` via year-blocked CV (`2019-2024`), with zero peeking at `2025-2026`.

## 2. Exact Run Commands

Run a quick check without logging:
```powershell
python C:/dev/dropshotverse/scripts/autoresearch/eval_oos.py
```

Run and log a candidate experiment to `scripts/autoresearch/experiments.tsv`:
```powershell
python C:/dev/dropshotverse/scripts/autoresearch/eval_oos.py --tag <exp_tag> --log "<concise hypothesis>"
```

## 3. Keep / Revert Loop

For each hypothesis in the queue:
1. Formulate a crisp, market-free hypothesis targeting a known weakness in `model-card.json` (Grass, Bo5 Slams, WTA rising players outside top 100, serve-vs-return speed interactions, fatigue decay).
2. Edit `scripts/autoresearch/candidate.py` (keep all CV / regularization tuning strictly inside `fit_candidate(train_df)`).
3. Run `python scripts/autoresearch/eval_oos.py --tag <exp_tag> --log "<hypothesis>"`.
4. Parse the `AUTORESEARCH_RESULT: {...}` JSON line:
   - If `gate_pass == true` AND `delta_ll_vs_market` improves (or stays strictly non-regressive):
     - Stage explicitly: `git add scripts/autoresearch/candidate.py scripts/autoresearch/experiments.tsv`
     - Commit on `dev` with the exact `delta_ll_vs_baseline`, `delta_ll_vs_market`, and `cluster_bootstrap_p_value`.
   - Else (`gate_pass == false`):
     - Revert immediately: `git checkout -- scripts/autoresearch/candidate.py`
     - Keep the logged `DISCARD` row in `scripts/autoresearch/experiments.tsv`.
5. Never modify production models, `dropshotdata/blog/*`, or `eval_oos.py`.

## 4. High-ROI Tennis Research Hypotheses Queue

1. **Best-of-5 Slam Scaling & Grass Calibration**: `model-card.json` identifies Bo5 Slams (`+0.0071`) and Grass (`+0.0070`) as the two biggest market gaps. Fit strictly antisymmetric interaction slopes `(L_v6 * is_bo5)`, `(L_v6 * is_grass)`, and `(ridge_sr_gh_logit * is_bo5)` with strong L2 shrinkage tuned on `2019-2024` CV.
2. **Tour-Specific (ATP vs WTA) Blend & Temperature Calibration**: ATP serve dominance and WTA break frequency produce distinct probability dispersion and Bo3/Bo5 variance profiles. Fit separate strongly-shrunk `(L_v6, L_m3, ridge_bt_tot_diff)` slopes for `is_wta == 1` vs `0` via year-blocked `2019-2024` CV.
3. **WTA / Rising Outside-Top-100 Uncertainty Shrinkage**: `model-card.json` highlights rising players ranked `> 100` (especially WTA) where Elo/Ridge variance is high. Shrink logit magnitude by `1 / sqrt(1 + c * has_outside_top100 * is_wta)` and weight `log_rank_pts_diff` / `log_rank_diff` higher when `n_all_sum` or `n_surf_sum` is small.
4. **Court-Speed x Servebot Style-Clash Interaction**: On fast courts (`court_speed_z > 0`, `court_ace_idx` high), serve dominance (`ace_diff`, `s1_diff`, `s2_diff`, `ridge_sr_gh_logit`) carries extra leverage over baseline rally ratings. Test `court_speed_z * ace_diff` and `court_speed_z * s1_diff` with L2 shrinkage.
5. **Non-Linear Cumulative Fatigue Decay (`min_3d_diff`, `min_14d_diff`, `tmin_diff`)**: Short-window fatigue (`min_3d_diff`, `tmin_diff`) is non-linear (200+ minutes in 3 days hurts far more than 60 minutes) and compounds in Bo5 Slams. Test `tanh(min_3d_diff / scale)` and `min_3d_diff * is_bo5` interactions.
6. **Surface-Specific Experience & Cold-Start Clay/Grass Transition (`surf30_diff`, `first_surf_diff`, `n_surf_diff`)**: Early clay/grass swings penalize players making their first match on the surface (`first_surf_diff`) and players with sparse career surface samples (`log1p(n_surf)` diff). Test interaction with `is_clay` and `is_grass`.
7. **2D Gauss-Hermite Serve-Return Physics (`ridge_sr_gh_logit`) + Fast-Form (`ridge_btf_diff`) Regularization Sweep**: `R1_v7_Lean` excluded `ridge_sr_gh_logit`, `ridge_btf_diff`, and `s2_diff` using a single fixed `lam=40`. Sweep feature-group-specific L2 penalties (`lam_base`, `lam_physics`, `lam_fatigue`) strictly on `2019-2024` expanding CV.
8. **Mirrored Shallow GBDT Residual Head (`max_depth=2`, `base_margin = L_r1_lean`)**: Train a strictly antisymmetric (mirrored `X` and `-X`) depth-2 LightGBM/XGBoost residual on top of the L2 linear offset to capture non-linear `court_speed_z x serve`, `is_grass x fatigue`, and `is_wta x rank_gap` interactions.
9. **Heavy-Tail Logistic / Asymmetric Huber Link Function**: Test whether a Student-t / power-scaled logit link `sign(eta) * |eta|^gamma` (with `gamma` tuned strictly on `2019-2024` CV) fixes extreme-favorite overconfidence on mismatch early rounds.
