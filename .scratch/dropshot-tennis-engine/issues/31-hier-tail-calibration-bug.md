Type: bug, parked
Status: diagnosed, not fixed

## Finding

`v25_postfix_holdout_preds.parquet`'s standalone `p_winner_hier` scores
**worse than random** on the 2024-25 tour-level holdout: log-loss 0.72388
vs random's 0.69315 (-ln(0.5)). Pete caught this immediately ("isnt .69
random") - correct catch, this needed real investigation, not acceptance.

Diagnosed, not a ranking failure: mean(p_winner_hier)=0.615, accuracy=65.2%
(both well above random) - the model discriminates fine on most matches.
It's a severe TAIL-calibration bug: 6.0% of matches get the eventual
winner assigned <10% chance, 0.78% get <1%. Worst cases are real tennis
upsets the model treats as near-impossible instead of unlikely-but-
plausible: Tabilo beat Djokovic (p=0.016%), Van de Zandschulp beat Alcaraz
(p=0.07%), Muller beat Zverev (p=0.12%). Just the top 50 worst predictions
(0.5% of n=10,680) account for 4.2% of TOTAL log-loss - log-loss punishes
confident-wrong answers so harshly that a tiny overconfident tail drags the
average past the random-guessing line even though the model is right most
of the time.

Likely the same class of bug as the documented "ticket 18" kappa/surface-
variance-floor issue from earlier project history (Djokovic vs a qualifier
scoring 70.3% when it should have been ~97%+) - possibly not fully fixed,
or reintroduced, in whatever version of hierarchical_model.py produced this
specific file.

## Explicitly rejected fix, and why

Pete: "5% floor not sane floor for peak djokovic playing a rank 200 player
(99.5% maybe) - should fix the actual issue not just hack caps and cups."
Correct - a flat probability floor would cap genuinely lopsided real
matchups (which SHOULD be ~99%+) at the same ceiling as genuine coin-flips,
trading one miscalibration for another. The real fix has to be in the
variance/uncertainty mechanism that's producing overconfident tail
predictions for upset-prone matchups specifically, not a blanket clip.

## Not fixed here - parked per Pete: "log this as GH issue and move on"

No root-cause trace attempted beyond the diagnosis above. Next step
whenever picked up: find which specific matches are in the worst-50 list,
check what's unusual about their kappa/surface-variance state at prediction
time (thin history? recent surface-var-floor interaction? something else
ticket 18's fix didn't cover?), same investigative pattern that found
ticket 18's original bug.

## 2026-09-04: one hypothesis ELIMINATED, and the 0.724 baseline was wrong

`p_set` had been resolving 6-6 by playing a 13th game and then multiplying
by the tiebreak probability, so the mass reaching (7,6) was
`P(6,6) * [pa*tb + (1-pa)*(1-tb)]` instead of `P(6,6) * tb` - and the second
term credited A with B's share of the tiebreak. Measured against the closed
forms already written down in `05-point-model-literature.md` sections 1a-1c:

* `p_set` off by up to **5.7pp**, always compressing toward 0.5
* `p_set` varied by up to **5.1pp with who served first**, violating the
  Newton & Keller section 3.3 result that set-win probability is independent
  of serve order. `p_match`'s `q = 0.5*(q1+q2)` was averaging that violation
  away rather than symmetrising a genuine asymmetry.
* separately, `p_tiebreak` approximated the 6-6 tail by running to a 24-point
  cap and splitting the remainder 50/50 ("serve probabilities roughly cancel"
  - they do not; the tail favours the stronger server), worth up to 8.0e-4.

Both fixed. Verified against the literature closed forms and, for the
tiebreak tail, against a 400k-trial simulation independent of both
implementations. `stress_test_safety.py` now checks p_game/p_tiebreak/p_set
against those closed forms plus the serve-order identity; suite is 49/0.

**Why this made the reported number worse, and why that is the point.**
Re-scored on the frozen v25 posterior state, same 10,680-match holdout
(reconstruction validated to 4.4e-16 against the stored `p_winner_hier`):

| | log-loss | Brier | acc | mean p | p<10% | p<1% |
|---|---|---|---|---|---|---|
| stored v25 | 0.72388 | 0.23613 | 65.19% | 0.6149 | 6.02% | 0.777% |
| fixed math | **0.77070** | 0.24265 | **65.19%** | 0.6175 | 8.02% | 1.292% |

Accuracy is identical to two decimals - the fix reorders nothing, it only
sharpens. By bucket it IMPROVES the confident-and-right region (p>=0.65:
-0.027, -0.008) and worsens the confident-and-wrong region (p<0.35: +0.147,
+0.443, +0.966).

So the 6-6 defect was an **undiagnosed shrinkage of up to 5.7pp applied to
every match**, partially masking this ticket's overconfidence. That is a
worse version of the flat probability floor Pete explicitly rejected here -
same effect, applied blindly, including to the genuinely lopsided matchups a
floor would have wrecked, and with nobody aware of it. Tabilo over Djokovic
goes 0.016% -> 0.003%.

**Consequences for this ticket:**

1. The 0.72388 baseline was flattered by a bug. The honest v25 number on this
   holdout is 0.77070. Any comparison built on 0.724 inherits the error.
2. The tiebreak math is ELIMINATED as a cause. The overconfidence is in the
   variance/uncertainty mechanism, exactly where this ticket said it was.
   One hypothesis down, the original next step unchanged.
3. A refit would change NOTHING. Traced after first writing the opposite here:
   the state-update path calls `adf_update` on point counts (`w_svpt`/
   `w_won`), never `p_set_full`. The only caller that would is
   `adf_update_full_dp`, gated behind `DSV_REGIME_B_FULL_DP`, which defaults
   to `"0"` and is set nowhere in the repo. So `p_set`/`p_match` are called
   in exactly one place, line 1061, to produce `p_winner_hier`. The +0.047 is
   the whole and final effect, not an upper bound pending a refit.

## What this fix does and does not reach

`p_winner_hier` is the ONLY output affected, and nothing consumes it - it is
the retired standalone predictor this ticket is about.

XGBoost consumes three hier-derived features (`hier_dmean_diff`,
`hier_dvar_diff`, `hier_dvar_sum`), all built from the posterior state
`d1_mean`/`d1_var`/`d2_mean`/`d2_var`. That state comes from the `adf_update`
path, which this fix does not touch. So the live model is unaffected now AND
after any feature rebuild - not merely "unaffected until a rebuild", which is
what this note claimed before the call graph was checked.

The fix becomes load-bearing the moment anyone sets
`DSV_REGIME_B_FULL_DP=1`, since that path scores observed set scorelines
through `set_outcome_dist_for_d` -> `p_set_full`. Turning that on with the
old maths would have fed a systematically compressed likelihood into every
state update.

## 2026-12-03: root cause found, it is in the OUTPUT stage, not the state

Replayed `hierarchical_model.py` on the Sackmann archive (`sackmann-archive`
release) with the CURRENT defaults (SURF_RW_SCALE=0.0 included), eval years
2022-23 (tune) and 2024-25 (holdout, read once). Scripts and logs:
`tune_scratch/diagnose_hier_tail.py`, `diagnose_hier_tail_slope.py`, `*.log`.

**1. The tail is still there after D-41.** Holdout (11,078 rows, 2024-25):
log-loss 0.7145, winner < 1% in 0.79%, < 10% in 6.0%. Frozen-v25
params + SURF_RW_SCALE=1.0 reproduce the 0.7707 "honest v25" number (0.7719 on
this replay's 11,078 rows).

**2. `p_winner_hier` ignores the posterior variance it already computes.**
`run()` writes `d1_var`/`d2_var` next to `d1_mean`/`d2_mean` and then scores
`p_match(sigmoid(d1_mean), sigmoid(d2_mean))`: a plug-in. The match recursion
is steeply convex in the point probabilities, so a point-logit uncertainty of
sd ~0.2 is worth tens of points of match probability. The worst 50 holdout
rows have mean `d_var` 0.20 against a median of 0.046 overall (thin or
layoff-inflated state) and a mean |d1-d2| of 0.96 against 0.32: the plug-in is
most wrong exactly where the state is least certain. 30 of the 50 are WTA.

Integrating `p_match` over `d1~N(d1_mean,d1_var)`, `d2~N(d2_mean,d2_var)`
(9x9 Gauss-Hermite, no fitted parameter; the state keeps d1 and d2 independent):

| | log-loss | Brier | winner <10% | winner <1% | lowest p given to a winner |
|---|---|---|---|---|---|
| plug-in (as written) | 0.7145 | 0.2327 | 6.0% | 0.79% | 3.3e-06 |
| posterior, var x1.0 | **0.6388** | 0.2202 | 2.0% | 0.04% | 3.4e-03 |
| posterior, var x4.0 | 0.6177 | 0.2148 | 0.14% | 0.00% | 4.1e-02 |

Accuracy is identical (65.59%): nothing is reordered. On the 2022-23 tune window
the same ladder is 0.700 / 0.627 / 0.610, so it is not a holdout quirk. x4.0 won
the tune window but sits at the edge of the grid (0.25..4.0), so it is NOT a
tuned optimum and not recommended: x1.0 is the one with no free parameter.

It is not a floor. The 0.99+ bucket survives (101 mirrored rows, mean p 0.995,
actual 0.960) where the plug-in had 786 rows at mean p 0.997 and actual 0.888.

**3. The point-level state is also over-dispersed, and the variance is too
small to say so.** Regressing observed serve points won (regime-A matches, state
before the match) on `d`: slope **0.60 ATP / 0.54 WTA**, fitted on 2022-23 and
re-estimated on 2024-25 at 0.602 / 0.537. A calibrated `d` would have slope 1.
Using the 2022-23 (a, b) per tour to recalibrate `d` and keeping the plug-in:
holdout log-loss 0.7145 -> 0.6228, winner <1% 0.79% -> 0.03%, and the slope on
2024-25 comes out 1.006 / 1.001. So the posterior variance, even used, is still
too small (x4 beats x1), consistent with the filter over-reacting.

**Hypothesis NOT supported:** that games-as-points in regime B inflate the
scale. `DSV_REGIME_B_N` 0.02 / 1.0 / 0.5 (2022-23) changed the state (max |d1|
shift 0.48) but not the slope (0.596 / 0.599 / 0.598 ATP). The cause of the 0.6
slope is open.

## What changes and what does not

Nothing in `hierarchical_model.py` was changed. `p_winner_hier` (and the
`hier_logit_pwinner` feature built from it) is what the shipped XGBoost reads,
so changing it in `run()` would change shipped features on the next rebuild.
That is a call for Pete. `d1_mean`..`d2_var` and the three
`hier_d*` features are untouched by anything here.

Candidate fix, smallest first: (a) add `p_winner_hier_pp` (posterior-predictive,
var x1.0) as a NEW column, via the table in `diagnose_hier_tail.py`, leave the
old one alone; (b) then screen it as a feature on 2022-23 against
`hier_logit_pwinner`; (c) only then think about x>1 variance or the (a, b)
recalibration, which need a reason beyond "it scored better".
