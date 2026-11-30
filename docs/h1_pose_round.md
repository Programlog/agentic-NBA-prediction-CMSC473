# H1 pose round: elbow and wrist features from video (fixed before running)

Written and committed before any keypoints are extracted or any model is fit. Exploratory.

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

(Filled in after the runs.)
