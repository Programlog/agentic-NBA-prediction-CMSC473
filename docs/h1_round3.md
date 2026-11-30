# H1 round 3: tuned XGBoost, measurement quality, shot-type splits (fixed before running)

Written and committed before any of the runs below. Exploratory: the H1 test split was scored once
(`h1_test_protocol.md`), so whatever is found here cannot confirm H1 on it. The frozen H1 result
(D0, `h1_results.md`) is not changed by this round.

## Why

XGBoost + boxes has beaten plain XGBoost in every evaluation so far (development -0.0009, frozen
test -0.0007, experiment 10 -0.0019 Brier), but only the development interval excludes zero.
Rounds 1, 2 and the box-error round tried to measure the boxes better and found nothing
(`h1_experiments.md` §20-21, `h1_box_error_round.md`). This round tries three things not yet tried:

1. **T, tuning.** D0's settings (depth 2, 50 shots per leaf, 200 trees) were chosen by hand after
   seeing overfitting and never searched.
2. **Q, measurement quality.** Many low releases are probably detection errors (§25). Give the model
   signals of how trustworthy each shot's boxes are, instead of blanking them (G3 blanked; not
   robust).
3. **I, shot-type splits.** Let release height and defender distance act differently on 2s and 3s
   (§14 and §25: the low-release effect differs by shot value), which a depth-2 tree struggles to
   learn alongside everything else.

## Data and starting point

- Cohort: `data/processed/basketevent_cohort_rebuild` (the cohort the H1 test run used), unblocked
  jump shots, train and validation games only: 7,726 shots in 184 games. The test split is not read
  until the final, single scoring step below.
- Tabular features: D0's (`configs/basketevent_h1_final.json`), unchanged.
- **P0 = D0 with the 7 pre-release box features.** `ball_rise_bhps` and `defender_in_front` use
  frames after the release (experiment 10), so this round leaves them out everywhere. D0 with all
  nine is reported for reference only. (The release frame itself is still found from the following
  0.28 s of ball motion, as in every earlier round.)

## Steps, applied cumulatively

**T, tuning (both models).** Plain XGBoost and XGBoost + boxes are tuned by the same procedure, so a
widened gap cannot come from tuning only one of them. Grid, fixed here (27 settings): `max_depth`
{2, 3, 4} × `min_child_weight` {10, 50, 100} × `n_estimators` {100, 200, 400}; learning rate 0.05,
subsample 0.8, column sample 0.8, L2 5, as in D0. Selection is nested so the estimate is not
optimistic: for each of the 5 outer date-blocked folds, every setting is scored by 4-fold
date-blocked cross-validation inside the other 4 folds (seed 42), the setting with the lowest pooled
Brier is refit on those 4 folds, and it predicts the held-out fold. Ties go to the earlier setting
in the grid order above (smaller, more constrained models first).

**Q, quality features** (added to the box features; all from frames at or before the release
frame r, no outcomes):
- `q_ball_frames`: share of the 8 frames r-7..r with a ball box.
- `q_shooter_frames`: share of the 21 frames r-20..r with a glitch-free shooter box.
- `q_unit_ratio`: the standing height used as the unit, over the median shooter box height in all
  frames before r (the G3 signal, as a number instead of a filter).
- `q_shooter_px`: the standing height in pixels (small = far from the camera, coarser boxes).

**I, shot-type splits** (added): `release_height_bh` and `defender_distance_bh` each copied into a
2-point and a 3-point version (blank for the other shot value). The originals stay.

Design T = P0 tuned; Q = last kept + quality features; I = last kept + splits. If T is not kept, Q
and I use D0's fixed settings; if it is kept, every design is tuned by the nested procedure above.

## Decision rule

Learned from the box-error round, where one seed's gain did not survive other seeds: every design
is cross-validated with 6 XGBoost seeds (42, 1-5; the nested selection always uses seed 42, the
refits use each seed), and each shot's probability is averaged over the seeds.

A step is kept only if **both**:
- its seed-averaged box model beats the last kept box model by more than one bootstrap standard
  error (paired game bootstrap, 1,000 resamples, 95% interval width / 3.92), and
- the gain is positive for at least 5 of the 6 seeds.

For T, "last kept" is P0 untuned. Every step's H1 comparison (box model vs the plain XGBoost of the
same tuning procedure) is reported, kept or not.

## Final scoring (once)

The last kept design is frozen. Its settings are chosen by the same 5-fold date-blocked search over
all 184 development games (for tuned designs), both models are fit on the training games only, six
seeds, as in the H1 test run, and the test split (1,546 shots, 34 games) is scored once. Reported:
the box model minus plain XGBoost, with the game bootstrap, next to the frozen D0 result
(-0.00067, -0.00237 to +0.00096). This is exploratory: the test games were used for H1 and
experiments 08-10, and the design was chosen after those results were known. If no step is kept,
P0 is scored instead, so the pre-release-only design gets its own test number.

## What would not count

- Gains that appear only for some seeds, or only when the plain model is left untuned.
- Anything chosen by looking at test-split predictions; the test split is scored exactly once,
  after this file's results section records the frozen design.

## Results

(Filled in after the runs.)
