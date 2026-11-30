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


## Results

`python -m scripts.h1_clip_position_audit`. Output: `reports/basketevent_h1_clip_position/`
(`comparisons.csv`, `summary.json`). The frozen test predictions were read, not refit.

**Exposure.**
- Make rate by release position: r < 20, 10.3% (39 shots); r 20-74, 9.9% (767); r >= 75, 29.5%
  (6,920).
- Fewer than 5 frames after release: 8.7% (23 shots), against 27.5% otherwise.
- The clip-safe subset (r >= 75 and >= 5 frames after release) has 6,897 development shots. On
  test, 1,376 of 1,546 shots are clip-safe, made 31.8% against 9.4% for the rest.
- Missing rates are below 2% for every frozen feature and differ between makes and misses by at
  most 0.4 points (`defender_hand_up`: 0.75% for misses, 0.38% for makes).

**Effect with and without clip-position exposure** (Brier difference, B = plain XGBoost):

| Where | Comparison | All shots | Clip-safe shots | Safe / all |
|---|---|---|---|---|
| Development, forward-only (refit) | C9 - B | -0.00026 (-0.00128 to +0.00069) | -0.00029 (-0.00154 to +0.00085) | 1.10 |
| Development, forward-only (refit) | C7 - B | -0.00042 (-0.00140 to +0.00049) | -0.00058 (-0.00179 to +0.00057) | 1.40 |
| Frozen H1 test (no refit) | C9 - B | -0.00067 (-0.00237 to +0.00096) | -0.00060 (-0.00255 to +0.00123) | 0.90 |

**Verdict (by the rule fixed above): not explained by clip position.** Every restricted estimate
keeps its direction and at least 90% of its size. The frozen features barely depend on the clip
edges (missingness under 2%, nearly outcome-neutral), so the outcome-related clip cut does not
reach them in a way that matters. The audit does not make the frozen effect any more certain: every
interval still includes zero.

**What the cut does affect.** Release position itself is strongly outcome-related: shots released
in a clip's first 3 s are made a third as often. This affects features that can see the clip start
(the tracking study's `touch_truncated`), and any rule that keeps or drops shots by release
position.
