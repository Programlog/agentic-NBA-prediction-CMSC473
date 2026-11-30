# Clip-position audit of the frozen H1 box features (fixed before running)

Written before running. It is an audit of an existing result: no feature or setting is chosen
here, nothing is newly scored on the test split, and the frozen H1 numbers are not changed.

## Why

The tracking study (`h1_tracking_features.md`) found that BasketEvent cuts clips differently for
makes and misses: made shots release at a median frame of 143, misses at 125, and shots released in
a clip's first 75 frames are made 9.9% of the time against 29.5% otherwise. Any feature whose value
or missingness depends on how close the release is to the clip's start or end can therefore carry
the outcome. Several frozen H1 box features have such a dependence:

- `jump_bh`, `defender_hand_up`: need the stance window r-20..r-9 (missing near the start).
- The unit h: falls back to frames before r when the stance window is empty.
- `shooter_speed_bhps`, `defender_closing_bhps`: need frame r-5.
- `ball_rise_bhps`, `defender_in_front`: need frame r+4 (missing near the end).

## Checks (development unblocked jump shots, 7,726, unless stated)

1. **Exposure.** Make rate by release position (r < 20, 20-74, >= 75) and by frames after release
   (< 5, >= 5); each frozen feature's missing rate by outcome.
2. **Development effect without clip-position exposure.** Forward-only CV (round 4's loop, six
   seeds, D0), B vs the frozen nine features (C9) and vs the seven pre-release features (C7):
   (a) all shots; (b) refit and scored only on shots with r >= 75 **and** at least 5 frames after
   release, where no frozen feature can reach either clip edge.
3. **Frozen test result, restricted.** The frozen H1 test predictions
   (`reports/basketevent_h1_test/test_predictions_seed_mean.csv`, already scored once) re-compared
   on the test shots that meet the condition in 2(b). Descriptive only: no model is refit, and the
   test split is not scored again.

**Reading rule (fixed now):** the frozen H1 effect is called "not explained by clip position" if
the restricted estimates in 2(b) and 3 point the same way with a similar size (at least half the
unrestricted estimate). It is called "possibly driven by clip position" if they shrink below half
or change sign.

Script: `scripts/h1_clip_position_audit.py`. Output: `reports/basketevent_h1_clip_position/`.
