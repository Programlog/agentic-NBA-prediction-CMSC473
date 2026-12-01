# H1 pose round: elbow and wrist features from video (fixed before running)

We wrote and committed this plan before extracting keypoints or fitting models. It is an
exploratory check of the shooting-motion features named in our proposal.

## Why

The proposal named release mechanics such as elbow angle and wrist position. The H1 model uses
only BasketEvent's player and ball boxes. YOLO pose found the shooter at the release frame for most
video shots in the measurement check (`h1_measurement_check.md`), but only summary numbers were kept
there, not the keypoints. This round extracts the keypoints and asks whether pose features improve
XGBoost.

## What can and cannot be tested

- Only BasketEvent clips with video can have pose: **911 unblocked jump shots in 22 games, all in
  the training split** (dates 2025-10-22 to 2025-11-07). No validation or test shot has video, so
  **nothing here can be scored on the test split**; the result is cross-validated only.
- A 22-game bootstrap is wide. The box features' whole effect is about 0.001 Brier on 7,726 shots;
  on 911 shots its interval would be several times wider. A null result here is expected even if
  pose helps, and is not evidence that pose does not help.

## Pose extraction (no outcomes)

`yolo11x-pose.pt` on the full-resolution release frame r (the cohort's box release frame), CPU, as
in the measurement check: the shooter is the detected person whose box has the highest IoU with
BasketEvent's shooter box, kept if IoU >= 0.5; a keypoint counts when its confidence is >= 0.5.
All 17 keypoints and confidences are stored. Clips are downloaded one at a time and deleted.
Download errors are retried; any other failure is kept and counted.

## Pose features (frame r only, image coordinates, y down)

Torso length = shoulder midpoint to hip midpoint. The shooting arm is the arm with the higher
visible wrist. A feature is blank when a keypoint it needs is missing.

1. `pose_elbow_angle`: angle shoulder-elbow-wrist of the shooting arm, degrees (180 = straight).
2. `pose_wrist_above_shoulder`: (shoulder y - wrist y) / torso, shooting arm.
3. `pose_elbow_above_shoulder`: (shoulder y - elbow y) / torso, shooting arm.
4. `pose_release_height`: (mean ankle y - wrist y) / torso (the measurement check's value).
5. `pose_knee_angle`: mean over visible legs of the angle hip-knee-ankle, degrees.

Shots where pose fails keep blank pose features (never dropped). Reported before modelling: pose
coverage, and the make rate by pose status, since missingness can leak the outcome (H1 log §2).

## Models and cross-validation

Each video shot is predicted by models that never saw its game. The 22 video games are split into
5 folds of contiguous dates (`models.date_folds` over the video shots). For each fold, models are
fit on every other development shot (all 6,815 non-video train and validation shots, which have
blank pose features, plus the video shots of the other 4 folds) and predict that fold's video
shots. D0's tabular features and settings, 6 seeds (42, 1-5) averaged per shot.

- **A** plain XGBoost
- **B** A + the 7 pre-release box features (P0 of round 3)
- **C** A + the 5 pose features
- **D** A + boxes + pose

## Comparisons (paired game bootstrap over the 22 games, 1,000 resamples)

Primary, two:
1. **C - A:** do pose features improve plain XGBoost?
2. **D - B:** do pose features add to the box features?

Reported for context: B - A (the boxes on these shots), D - A, and per-seed values. A comparison
counts as an improvement only if its 95% interval is below zero; with two primaries, also reported
at the Bonferroni level (97.5%). No setting, feature or design is changed after seeing these
results. If pose coverage among the 911 shots is under 60%, the comparisons are still run and the
coverage is the headline limitation.

## Results

Script: `scripts/h1_pose_round.py`. Output: `reports/basketevent_h1_pose_round/` (summary, per-shot
pose features, seed-averaged predictions). Keypoints: `artifacts/h1_pose_round/pose.jsonl` (local).

**Extraction.** All 911 clips were measured. The first pass lost 617 downloads to a Hugging Face
storage error (HTTP 401 from the Xet transfer service, as in the measurement check); they were
retried with `HF_HUB_DISABLE_XET=1` (plain HTTP download of the same files and revision), and the
last 7 on a second retry. One retry was stopped partway by the computer running low on memory and
resumed. No shot was dropped.

**Coverage and missingness.** Pose matched the shooter on 788 of 911 shots (86.5%); each feature is
measured on 84-86%. Make rate: 30.8% with pose, 30.1% without (123 shots), so pose missingness
does not track the outcome.

**Feature ranges** (median, 5th-95th percentile): elbow angle 155 degrees (89-177), wrist above
shoulder 0.92 torso (-0.47 to 1.19), elbow above shoulder 0.42 (-0.38 to 0.61), release height
3.54 (2.02-3.98), knee angle 170 degrees (142-178). Mostly extended arms and nearly straight legs,
as expected at release; the low tail is likely early release frames or wrong-arm choices.

**Comparisons** (911 shots, 22 games, 6 seeds averaged; negative = candidate better):

| Comparison | Brier difference | 95% interval | 97.5% (Bonferroni) | Seeds better |
|---|---|---|---|---|
| **C - A: pose vs plain** | +0.00080 | -0.00058 to +0.00246 | -0.00069 to +0.00272 | 0 of 6 |
| **D - B: pose added to boxes** | +0.00048 | -0.00052 to +0.00176 | -0.00069 to +0.00194 | 0 of 6 |
| B - A: boxes vs plain (context) | -0.00033 | -0.00319 to +0.00249 | | 5 of 6 |
| D - A: boxes + pose vs plain (context) | +0.00015 | -0.00280 to +0.00318 | | 2 of 6 |

Brier: A 0.21003, B 0.20970, C 0.21083, D 0.21018.

**Reading.** Pose features did not improve XGBoost: both primary comparisons point the wrong way,
for every seed, though both intervals include zero. With about 730 training shots carrying pose
per fold, five noisy 2D angles from a single frame mostly add variance. This does not show that
release mechanics are irrelevant, only that single-frame 2D pose on 911 broadcast shots carries no
detectable signal beyond the tabular features, and adds nothing to the boxes. Nothing here was
scored on the test split, which has no video.
