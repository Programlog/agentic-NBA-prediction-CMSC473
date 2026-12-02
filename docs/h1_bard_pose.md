# BARD (2024-25) held-out pose study: plan (fixed before any outcome is read)

Exploratory, time-boxed subset, and separate from the frozen H1 result. Question: do release-time
pose features from broadcast video improve shot-make probability over shot-chart features on
**held-out games**, which BasketEvent's video could never reach (H1 log sections 18 and 30)?
Follows the BARD feasibility check (`h1_bard_feasibility.md`) and the NSVA pilot
(`h1_nsva_pose.md`). Source confirmed by the project owner: the authors' Hugging Face dataset
`GabrieleGiudici/BARD`, pinned revision `d98a075d42c46518cf5b3c7255cb4c6d207adeef`. The NBA.com
cookie scraper is not used.

Scripts: `scripts/h1_bard_pose.py` (stage 1 cohort; stage 3 analysis, to be added),
`scripts/h1_bard_pose_colab.py` (stage 2 extraction). Committed outputs:
`reports/h1_bard_pose/` (`order.csv`, `link_table.csv`, `cohort_summary.json`; features at
stage 3). Videos stay in `data/bard/` or Colab scratch (gitignored) and are never committed.

## Stage 2: how to run on Colab

Runtime > Change runtime type > **T4 GPU** (any CUDA GPU works). Run these cells in order. If
Colab disconnects, run all cells again: finished shots are skipped and the time budget carries
over in the Drive folder.

```python
# 1. GPU check
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

```python
# 2. Google Drive (features and the time log live here; no video is written to Drive)
from google.colab import drive
drive.mount('/content/drive')
```

```python
# 3. Code and the frozen shot list (branch experiment/h1-bard-pose)
!rm -rf /content/repo
!git clone --depth 1 --branch experiment/h1-bard-pose \
    https://github.com/Programlog/agentic-NBA-prediction-CMSC473.git /content/repo
# Private repo? Use https://<token>@github.com/... with a read-only token from Colab secrets.
```

```python
# 4. Installs (Colab already has torch, opencv, pandas, numpy)
!pip install -q ultralytics==8.4.184 "huggingface_hub>=0.30"
```

```python
# 5. Run (resumable; stops itself at 5.5 h of total processing time)
!cd /content/repo && python scripts/h1_bard_pose_colab.py \
    --order reports/h1_bard_pose/order.csv \
    --out /content/drive/MyDrive/bard_pose \
    --scratch /content/scratch
```

```python
# 6. Progress (safe to run any time)
import json, pathlib
out = pathlib.Path('/content/drive/MyDrive/bard_pose')
shots = [json.loads(p.read_text()) for p in sorted((out / 'shots').glob('*.json'))]
load = sum(json.loads(s)['t_load_s'] for s in (out / 'sessions.jsonl').read_text().splitlines() if s)
spent = sum(s['t_s'] for s in shots) + load
from collections import Counter
print(len(shots), 'shots;', f'{spent / 3600:.2f} h of 5.5 h;', Counter(s['status'] for s in shots))
```

When cell 5 prints `budget reached`, extraction is over. Share the Drive folder `bard_pose/`
(only `shots/*.json` and `sessions.jsonl`; there is no video in it) and say "features are in".
Do not edit or delete files in it; do not rerun with a different `--budget-hours`.

## Data and linking (stage 1, done; no outcome read)

**Candidates.** Every FGA in the 2024-25 regular-season shot chart (`shotchartdetail`, whole
league, fetched month by month because one call caps at about 100k rows: 219,527 FGA, 1,230
games) for BARD's 59 regular-season games: **10,541 FGA**. The NBA Cup final (`0062400001`) is
excluded. Outcome columns (`SHOT_MADE_FLAG`, `EVENT_TYPE`) are split into `data/bard/sealed/` on
arrival. Play-by-play (`playbyplayv3`) keeps only `actionId`, `actionNumber`, `period`, `clock`,
`teamId`, `personId`, `isFieldGoal`; everything else (description, actionType, shotResult,
scores) is sealed. Every one of the 10,541 chart FGAs is a field-goal row in the play-by-play.

**BARD side.** From `dataset.csv` / `dataset_paths.csv` only the URL's `GameID` and `GameEventID`
and the HF path are parsed. The `actions` labels (action, result, player, colour) and the URL's
`title` text (play-by-play text, an outcome source) are never parsed, printed or used.

**Link rule (one rule, every shot, regardless of outcome).** A shot links to the BARD clip whose
`GameEventID` equals the shot's event ID (`direct`); otherwise to the clip anchored on the first
play-by-play event after the shot in the same period that has a clip, if it is within 3 events
(`next_event`; events = distinct `actionNumber`s in `actionId` order). Otherwise unlinked.

| | Shots |
|---|---|
| Direct | 5,120 |
| Next event (1 / 2 / 3 steps) | 5,202 (3,869 / 995 / 338) |
| Unlinked | 219 |
| **Link rate** | **97.9%** (10,322 of 10,541) |

The link rate by outcome is a stage 3 leak check (below).

**Exclusions (shot chart and play-by-play only; never labels).**
1. *The clip covers another FGA.* A linked shot is excluded when any other FGA by either team in
   the same period lies within **12 s of game clock** of the shot or of the clip's anchor event,
   or between the shot and the anchor in event order, or when two shots link to the same clip.
   12 s is the longest BARD clip (12.5 s), so any FGA that could be in the clip is caught. This
   excludes **6,725** linked shots (1,871 of them share a clip with another shot). Eligible:
   **3,597**.
2. *Jump shots* (primary): `ACTION_TYPE` contains `Jump Shot|Fadeaway|Pullup|Step Back` (the NSVA
   script's rule). **2,419** eligible jump shots, 25-57 per game (median 40). All shots
   (secondary): 3,597.

Blocked shots are **not** excluded (D0 did exclude them), because a block is an outcome (every
blocked shot is a miss).

**Known selection from rule 1.** A miss is often followed within 12 s by a putback or a fast
break shot; a make is rarely followed that fast. So rule 1 drops misses more than makes, and the
cohort is "isolated" shots with a higher make rate than the league. Both models see the same shots
and nothing after the release enters any feature, so the comparison stays fair; but results
describe isolated shots only. The exclusion rate by outcome is reported at stage 3.

**Subset and processing order.** Eligible jump shots, sorted by shot ID, permuted with
`numpy.random.default_rng(42)`; each game keeps its first 70 in that order (the cap never binds:
the largest game has 57). Then the eligible non-jump shots (1,178), shuffled and capped the same
way, are appended for the secondary all-shot analysis. `reports/h1_bard_pose/order.csv`
(3,597 rows: `seq`, shot ID, game, date, split, jump flag, HF clip path, link route) is the
processing order.

**Stopping rule (pre-registered).** Extraction stops at **5.5 hours of total processing time**,
summed across Colab sessions. Processing time = the per-shot time stored in each shot file
(download, decode, both passes, feature computation, file write) plus model loading in each
session. Time spent waiting on network retries is excluded (a network error is retried on the
same clip and never counted as a data failure); work lost to a disconnect mid-shot is not
counted, and that shot is redone. **The cohort is every shot fully processed within the budget**,
which by construction is a prefix of `order.csv`. A shot that finishes past 5.5 h is stored with
`in_budget = false` and is not in the cohort. Shots whose release is not found stay in the
cohort with missing pose features (never dropped).

**Split.** By game date, a date never split. The target was the earliest 70% of the 59 games
(41.3). BARD's games cluster on a few dates (2025-03-02 alone has 9), so the date boundary
closest to 70% is used: **44 train games** (2024-12-15 to 2025-03-02) and **15 test games**
(2025-03-03 to 2025-03-12). The next boundary down would have been 35/24. In the order list:
1,826 train and 593 test jump shots.

## Pose pipeline per clip (stage 2; times in seconds, clips are 60 fps)

Code: `scripts/h1_bard_pose_colab.py`. The clip is downloaded from the pinned HF revision,
checked against the NBA.com placeholder fingerprint, decoded **forward only** and deleted after
the shot.

- **Pass 1** (locator): `yolo11s`, 640 px, every 4th frame (15 fps), person and ball boxes. A
  candidate is a frame where a person's box held the ball centre within the previous 3 coarse
  frames and the ball centre is now in or above the top fifth of that box.
- **Pass 2** (release): `yolo11m-pose` and `yolo11m` (ball class) at 1280 px, every 2nd frame
  (30 fps), from candidate - 1.0 s, stopping at the first confirmed release and at most at
  candidate + 0.5 s. Then pass 1 resumes after the window. At most 6 candidates per clip.
- **Release** = section 18's wrist rule plus the NSVA additions, first qualifying frame: the
  holder (a wrist within one ball width of the ball centre) held the ball within the previous 3
  frames, and the ball centre is above the holder's shoulders and more than one ball width from
  both wrists; confirmed if in each of the next 2 frames (30 fps) the ball stays separated and does
  not drop. The shooter is the holder (box IoU >= 0.3). Processing stops at confirmation, so no
  frame later than release + 2 frames is ever decoded by pass 2.
- **One caveat, recorded per shot.** Pass 1 may have looked at coarse frames past release + 2
  (when its candidate frame c comes after the fine release r). Those frames only chose where
  pass 2 looked; no feature uses them. Each shot file stores `pass1_candidate_frame` and
  `release_frame`; stage 3 reports how often c > r + 4 source frames and repeats the primary
  comparison without those shots.
- Statuses kept visible: `ok`, `no_candidate`, `no_release`, `release_no_shooter`,
  `placeholder`, `decode_failed`.

**Features (frame r only, image coordinates, y down).** The 5 pose-round features, unchanged
(`pose_elbow_angle`, `pose_wrist_above_shoulder`, `pose_elbow_above_shoulder`,
`pose_release_height`, `pose_knee_angle`; torso = shoulder midpoint to hip midpoint), plus 3
defender features in shooter torso lengths:
- *Defenders* = other detected people at least half the shooter's box height whose median torso
  colour (OpenCV 8-bit Lab, shoulder-hip box) differs from the shooter's by more than 40.
  Positions: hip midpoint, else box centre.
- `def_nearest_torso`: distance to the nearest defender (missing when no defender is found).
- `def_within_1_torso`: number of defenders within 1.0 torso length.
- `def_hand_above_shoulder`: 1 if a defender within 2.0 torso lengths has a visible wrist above
  the shooter's higher shoulder, else 0.

All are missing when the shooter's torso is not measured. Each shot file also stores the raw
detections at r (shooter and other people: box, 17 keypoints, torso colour; ball box), so the
features can be recomputed and checked at stage 3. Any variant computed from them is exploratory.

## Models (stage 3)

Population: cohort shots (in-budget prefix). Primary population: jump shots. Secondary: all
shots. Shots with failed pose stay in, with missing pose features.

Shot-chart features are D0's (`configs/basketevent_h1_final.json`): shot distance, game clock,
period, shot value, x/y, home/away, action type, shot zone and area, plus player prior attempts
and make rate from strictly earlier 2024-25 dates over the **full league** shot chart
(`data.add_player_history`, Beta(1,1) prior). D0's XGBoost settings (depth 2, min child weight
50, 200 trees), 6 seeds (42, 1-5) averaged per shot. Missing numeric values: median imputation
with missing indicators, as in `models.make_pipeline`.

**Primary.**
- **B** = D0 XGBoost on the shot-chart features, trained on the cohort's train-game shots.
- **BP** = B + the 8 pose and defender features, same training shots.
- Comparison: BP - B on the test-game cohort shots.

**Secondary (small-sample design).**
- **B_full** = the same D0 XGBoost trained on every 2024-25 FGA in the population (jump rule for
  the jump analysis; all FGA for the all-shot one) dated before 2025-03-03, whole league, no pose.
- **BP_small** = logistic regression on [logit(B_full), the 8 features] trained on the cohort's
  train-game shots (standardised, median-imputed with indicators).
- Comparison: BP_small - B_full on the test-game cohort shots.
- Added control, reported next to it: **B_cal** = logistic regression on [logit(B_full)] alone,
  same training shots. Because the cohort is isolated shots (rule 1) with its own base rate,
  recalibrating B_full can lower Brier without any pose. BP_small - B_cal isolates the pose part;
  if BP_small beats B_full but not B_cal, the gain is recalibration, not pose.

**Metric and reading (fixed now).** Brier difference (candidate - baseline) on the test shots,
95% interval from a paired game bootstrap (1,000 resamples, seed 42,
`evaluation.paired_comparison`). Also reported: log loss, AUC, accuracy at 0.5 for every model.
**Reading: an interval entirely below 0 means pose helped; anything else means no detectable
effect.** The primary comparison is BP - B on jump shots; the rest are secondary. No feature,
setting or rule is changed after the outcomes are unsealed; any later idea is labelled
exploratory.

**Expected size and power.** If the whole jump list is processed, the test set has 593 jump
shots in 15 games (about 25% of whatever prefix is processed). The pose round's comparison (911
shots, 22 games) had a standard error of about 0.0008 Brier; scaled to about 600 shots the
standard error is about 0.001. So the smallest effect detectable with 80% power is about
**0.0028 Brier**, and the power to detect 0.001 (the size of the box features' whole effect in
H1) is about **17%**. A null result is therefore the expected outcome even if pose helps a little,
and must not be read as evidence that pose does not help. (The brief expected about 1,000 test
shots; the 12 s coverage rule and the 44/15 date split give fewer.)

## Leak checks (stage 3, after unsealing)

Each check compares makes and misses. A check **fails** when the difference is both
statistically clear (two-sided p < 0.05: chi-square for rates, Mann-Whitney for times) and
practically large (rates differ by more than 5 percentage points; median times by more than
0.25 s). A failure is flagged, and the primary comparison is repeated on the named clean subset.

| Check | Population | Clean subset if it fails |
|---|---|---|
| 1. Link rate by outcome | all 10,541 FGAs, and jump shots | direct links only |
| 2. Release found (`ok`) rate by outcome | cohort | shots with a release found (B and BP on the same shots) |
| 3. Release time from clip start, and to clip end, by outcome | cohort shots with a release | release between the pooled 10th and 90th percentiles of each |
| 4. Make rate by release position in the clip (fifths of clip length) | cohort shots with a release | as check 3 |

Reported for context, not pass/fail: the coverage exclusion rate by outcome (expected to differ,
see "Known selection"), the pass 1 / pass 2 frame gap above, and the cohort make rate vs the
league.

## Stage 1 checks

- Unit tests: `tests/test_h1_bard_pose.py` (pose features identical to the pose round's; release
  rule fires on the first frame the ball leaves the hand and never needs more than 2 frames of
  lookahead; a waist-height pass does not fire; defender features; seeded order and cap; link
  and coverage rules).
- Local CPU run of the Colab script on the first 3 shots of `order.csv`: see below.

**Local test (2026-12-03, i5-8250U CPU): the pipeline runs end to end but finds no release.**
The first 3 shots of `order.csv` (seq 0-2, all train jump shots, all `next_event` links) each
downloaded from the pinned revision (no network errors, no placeholder), decoded as 60 fps
(8.6-11.6 s), wrote a shot file (about 380 bytes) and deleted the video. All three ended
`no_candidate`: pass 1 never saw the ball inside a person's box. Time per shot on CPU was 23-44 s
for pass 1 alone over the whole clip. The resume, budget and file logic worked.

**Why (diagnosed on clips that are not in the cohort, and on detection counts only).** In BARD's
wide broadcast view, players are about 100 px tall and the ball about 12 px at 1280x720. The
COCO "sports ball" class is unreliable at that size. On `cle-vs-bkn-0022401224/149` (counts
only, every 16th frame), `yolo11s` at 640 px reports a ball above 0.25 confidence in 0 of 42
frames, `yolo11s` at 1280 px in 13, and `yolo11m` at 1280 px in 5. On the non-cohort clip
`cle-vs-bkn-0022401224/219`, a contact sheet of detections shows mostly false positives (red
sneakers, logo marks); `yolo11m` found the real ball only in flight near the rim. So both the
pass 1 locator and the NSVA wrist rule (wrist within one ball width, about 12 px) rarely fire.
The same sheet shows why post-release frames must stay out: the scorebug changes after the
basket and the clip ends on a close-up.

**Status: not ready for Colab.** The ball-detection step must be replaced or validated before
stage 2. That is a change to this plan, which is allowed because no outcome has been read. The
options are in the stage 1 report.

## Results

To be added at stage 3.
