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

> **DO NOT RUN these cells (added 2026-12-03).** They are the main extraction with the tiled-YOLO
> ball detector, which **failed** release validation (section "Release validation"). They were
> run once by mistake; see "Unplanned run" below. They will be replaced only if WASB passes its
> validation. The cells to run now are under "WASB validation > How to run on Colab (stage V2)".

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

drive.mount("/content/drive")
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

out = pathlib.Path("/content/drive/MyDrive/bard_pose")
shots = [json.loads(p.read_text()) for p in sorted((out / "shots").glob("*.json"))]
load = sum(
    json.loads(s)["t_load_s"] for s in (out / "sessions.jsonl").read_text().splitlines() if s
)
spent = sum(s["t_s"] for s in shots) + load
from collections import Counter

print(len(shots), "shots;", f"{spent / 3600:.2f} h of 5.5 h;", Counter(s["status"] for s in shots))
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
1. *An earlier FGA can be in the clip* (owner's decision, 2026-12-03, replacing a first draft
   that also excluded later FGAs). A linked shot is excluded when another FGA by either team in
   the same period comes **before** it in play-by-play order and at most **12.5 s of game clock**
   earlier (12.5 s is the longest BARD clip). FGAs after the target shot do not exclude it.
   Features use only frames up to the release, and the release rule takes the first qualifying
   candidate from the clip start, so only an earlier shot can be mistaken for the target. This
   excludes **3,900** linked shots. Eligible: **6,422**.
2. *Jump shots* (primary): `ACTION_TYPE` contains `Jump Shot|Fadeaway|Pullup|Step Back` (the NSVA
   script's rule). **4,353** eligible jump shots, 49-92 per game (median 74). All shots
   (secondary): 6,422.

Blocked shots are **not** excluded, because a block is an outcome (every blocked shot is a miss).
**This differs from frozen H1**, whose D0 configuration excludes blocked shots.

**Remaining risk from rule 1.** A later FGA can still be in the clip (for example a putback
after a miss, which exists only for misses). If the target's release is missed and the putback's
is found, the outcome would leak through the choice of frame. Leak checks 2-4 below (release found,
release time and position in the clip, by outcome) are designed to catch this.

**Subset and processing order.** Eligible jump shots, sorted by shot ID, permuted with
`numpy.random.default_rng(42)`; each game keeps its first 70 in that order (the cap binds in most
games: 4,015 of 4,353 kept). Then the eligible non-jump shots (2,069 after the same shuffle and
cap) are appended for the secondary all-shot analysis. `reports/h1_bard_pose/order.csv` (6,084
rows: `seq`, shot ID, game, date, split, jump flag, HF clip path, link route) is the processing
order.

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
(2025-03-03 to 2025-03-12). The next boundary down would have been 35/24. Accepted by the owner.
In the order list: 2,989 train and 1,026 test jump shots (25.6% test).

## Pose pipeline per clip (stage 2; times in seconds, clips are 60 fps)

Code: `scripts/h1_bard_pose_colab.py`. The clip is downloaded from the pinned HF revision,
checked against the NBA.com placeholder fingerprint, decoded **forward only** and deleted after
the shot.

- **Pass 1** (locator; owner's option A): `yolo11s`, **ball class only**, every 6th frame
  (10 fps), on **2x2 tiles** of the frame (each half-frame plus 64 px overlap, upscaled 2x with
  bilinear interpolation, about 1408x792). The ball is the most confident detection over the 4
  tiles at confidence >= 0.20. A candidate is a coarse frame where the ball, also seen in the
  previous coarse frame, is at least one ball width higher than there and has moved at most four
  ball widths (so it is the same object). The first draft (person + ball boxes, 640 px, 15 fps)
  found no candidate in any of 3 clips; see "Stage 1 checks".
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
  `release_frame`; stage 3 reports how often c > r + 4 source frames (pass 1 looked past
  release + 2 frames at 30 fps) and, as accepted by the owner, repeats the primary comparison
  without those shots as a sensitivity analysis. If WASB is frozen (see "WASB validation"), a
  second sensitivity rerun excludes shots whose release search decoded past release + 2 frames
  (`search_past_r2`).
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
  same training shots (kept at the owner's request). The cohort is a selected subset (linked,
  no earlier FGA within 12.5 s, BARD games) with its own base rate, so recalibrating B_full can
  lower Brier without any pose. BP_small - B_cal isolates the pose part;
  if BP_small beats B_full but not B_cal, the gain is recalibration, not pose.

**Metric and reading (fixed now).** Brier difference (candidate - baseline) on the test shots,
95% interval from a paired game bootstrap (1,000 resamples, seed 42,
`evaluation.paired_comparison`). Also reported: log loss, AUC, accuracy at 0.5 for every model.
**Reading: an interval entirely below 0 means pose helped; anything else means no detectable
effect.** The primary comparison is BP - B on jump shots; the rest are secondary. No feature,
setting or rule is changed after the outcomes are unsealed; any later idea is labelled
exploratory.

**Expected size and power.** The cohort is the in-budget prefix of `order.csv`, so its test
share is about 25.6% of the jump shots processed. If the whole jump list is processed, the test
set is 1,026 jump shots in 15 games. The expected size under the 5.5 h budget depends on the GPU
time per shot, measured after validation (section "Stage 1 checks"); it is given there before
the run. Power, scaling the pose round's standard error (0.00078 Brier on 911 shots, 22 games) by
the square root of the shot count:

| Test jump shots | SE (Brier) | Smallest effect with 80% power | Power for a 0.001 effect |
|---|---|---|---|
| 500 | 0.00105 | 0.0030 | 16% |
| 750 | 0.00086 | 0.0024 | 21% |
| 1,026 | 0.00074 | 0.0021 | 27% |

0.001 is the size of the box features' whole effect in H1. A null result is the expected outcome
even if pose helps a little, and must not be read as evidence that pose does not help. The
15-game bootstrap may be wider than this shot-count scaling suggests.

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

Reported for context, not pass/fail: the earlier-FGA exclusion rate by outcome, the pass 1 /
pass 2 frame gap above, and the cohort make rate vs the league.

## Release validation (fixed before running; owner's protocol of 2026-12-03)

Nothing in the pipeline is tuned on cohort clips. Before freezing, the pipeline runs unchanged on
**25 clips from the NBA Cup final** (`0062400001`), the only BARD game outside the cohort, chosen
by the cohort's own rules: link rule, no earlier FGA within 12.5 s, jump rule (from the
play-by-play `subType`, since the regular-season shot chart does not cover the Cup final; all
other play-by-play columns sealed), then `numpy.random.default_rng(42)` over the sorted shot IDs
of the 73 eligible jump shots. The list is `reports/h1_bard_pose/validation_clips.csv`.

For each clip with a detected release, the script (`--strips`, refused for any non-Cup-final
list) saves a strip: the full frame at the detected release r with the chosen shooter boxed, and
crops around the shooter for frames r-9 to r+9 at 30 fps, labelled by offset. The owner marks by
hand, for each strip, the true release offset (or "outside" if it is not within +/-9) and whether
the boxed shooter is correct.

**Pass thresholds (all three needed):**
1. Release found on **>= 80%** of the 25 clips (at least 20).
2. Detected release within **3 frames (30 fps)** of the hand-marked release on **>= 70%** of the
   clips where one was found.
3. Correct shooter on **>= 85%** of the clips where a release was found.

If validation fails: stop and report; no tuning on cohort clips. If it passes: freeze this plan,
rerun the 3-clip test, measure the GPU-equivalent time per shot, state the expected cohort and
test size under 5.5 h, then hand over the Colab instructions.

**Validation result (2026-12-03, CPU): FAIL on criterion 1. Stopped; nothing frozen.**
The run processed clips 0-8 of the 25 and was then stopped by the host because the computer ran
low on memory (not a script error); it was not restarted. **Release found on 0 of 9 clips** (6
`no_release`, 3 `no_candidate`; no network errors, no placeholder). Even if all 16 remaining
clips found a release, the total could reach at most 16 of 25, below the required 20, so
criterion 1 fails regardless, and criteria 2-3 cannot be assessed (no strips were produced).

| | Clips 0-8 |
|---|---|
| Pass 1 frames with a tiled ball detection (conf >= 0.20) | 11-28% per clip (185 of 958 overall) |
| Pass 1 candidates | 0 on 3 clips, 1 on 5, 2 on 1 |
| Pass 2 windows (23-94 frames at 30 fps each) | none confirmed a release |
| CPU time per clip (i5-8250U) | 235-516 s |

Reading: tiling raises pass 1 ball detection but it is still sparse (a ball in fewer than 1 in
3 coarse frames), so a "rising ball in two consecutive coarse frames" rarely occurs. When pass 1
does fire, pass 2's untiled `yolo11m` ball detector at 1280 px is too weak at this scale for the
wrist rule (ball within one ~12 px ball width of a wrist) to see the hold and the separation. By
the protocol, the study stops here: no tuning was done on cohort clips, no plan is frozen, no
Colab run, and no outcome was read.

## WASB validation (owner's protocol of 2026-12-03; fixed before running)

The owner approved one more attempt, with a basketball-specific ball detector replacing YOLO's
COCO "sports ball" class, validated on **fresh clips outside the cohort**. Nothing else in the
release rule changes. No outcome, BARD label or BARD title text is read.

**Source.** WASB-SBDT (Tarashima et al., BMVC 2023), `https://github.com/nttcom/WASB-SBDT`,
pinned at commit `923462cacdeb3353b84ddebdedb3f4b7a8553b0f`. **License: MIT** (code and the
released weights are in the same MIT-licensed repo), so research use is allowed. Weights: the
repo's `MODEL_ZOO.md` entry "WASB (Ours) / Basketball", Google Drive file
`1nfECuSyJvPUmz3njZCdFERSQQbERt8FU`, saved as `wasb_basketball_best.pth.tar`, 6,102,633 bytes,
**SHA-256 `8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948`** (the script
refuses any other file; loaded with `torch.load(weights_only=True)`, a plain state dict). They
were trained on the WASB authors' ball annotations of the NBA broadcast dataset of Yan et al.
(ECCV 2020; mostly 1920x1080; frame rate not reported). No other third-party weights are added;
the pose model stays `yolo11m-pose`. Local copies: `data/bard/wasb/` (clone) and
`data/bard/wasb_weights/` (gitignored).

**Settings (fixed now, from the paper and repo defaults and the smoke test; no change after
validation output is seen).** Code: `scripts/h1_bard_wasb_validate_colab.py`.

| Setting | Value | Source |
|---|---|---|
| Model | HRNet, `configs/model/wasb.yaml`, 3 frames in, 3 heatmaps out | repo |
| Input | whole frame warped to 512x288 (repo affine: centre, scale = max(w, h)), RGB, ImageNet normalisation | repo / paper 5.2 |
| Tiling | **none** (see below) | paper + smoke test |
| Frames per input | 3 consecutive frames of the **30 fps grid** (every 2nd frame of BARD's 60 fps) | paper 5.5 (validated at 25-30 fps); = pass 2's grid |
| Step | 3 (non-overlapping triplets, from the clip start, in order) | repo default ("Step=3") |
| Detection | sigmoid heatmap > 0.5, connected components, position = heatmap-weighted centre, score = heatmap sum | repo defaults (`score_threshold 0.5`, `concomp`, `use_hm_weight`) |
| Tracking | repo online tracker: candidates within 300 px of the previous frame's ball (when it had one), highest score | `configs/tracker/online.yaml` |
| Ball width for the rule | 12 px at 720 px frame height (scaled by height) | stage 1 measurement above; confirmed on the smoke clip |

*Why no tiling.* Training frames are mostly 1920x1080 resized to 512 wide (factor 3.75); BARD is
1280x720 (confirmed: both smoke clips are 1280x720, 60 fps) resized by 2.5. A ball of about 12 px
at 720p (about 18 px at 1080p in the same wide broadcast view) is therefore about 4.8 px at the
network input in both cases: BARD's ball is already at the trained scale. Tiling would enlarge
it away from that scale.

*What changes in the frozen pipeline (both passes).* The ball now comes from WASB instead of
`yolo11s` tiles (pass 1) and `yolo11m` at 1280 px (pass 2); the YOLO confidence thresholds (0.20,
0.10) are replaced by WASB's own detection rule above. WASB returns a point, so the ball is a
fixed-width box (12 px at 720p) centred on it, and every "ball width" in the rule uses that
width. Pass 1 still reads one frame per 0.1 s (the first frame of each triplet) and fires on the
same rising-ball rule; pass 2 still runs from candidate - 1.0 s to candidate + 0.5 s at 30 fps
with `yolo11m-pose` at 1280 px, the same wrist rule, the 3-frame hold, ball above the shoulders,
the first confirmed release and 2 frames of lookahead. Because a triplet's heatmaps use all 3 of
its frames, the ball at frame g can use frames up to g + 2, so the release search now decodes at
most up to **release + 4 frames (30 fps)** instead of release + 2. Features still use frame r
only.

**Validation clips (rule fixed and list committed before any run, commit `acffcc0`).**
`python scripts/h1_bard_pose.py wasb_validation` writes
`reports/h1_bard_pose/wasb_validation_clips.csv`.
- Pool A: regular-season shot-chart jump shots (NSVA `ACTION_TYPE` rule) whose linked clip was
  excluded by the earlier-FGA coverage rule (2,245).
- Pool B: linked Cup final jump shots (play-by-play `subType`) not among the 25 earlier
  validation picks (86).
- A clip is removed from both pools when it is linked to any of the 6,422 eligible cohort shots,
  to any of the 25 earlier Cup final validation shots, or to two or more FGAs (ambiguous target).
  Pool after this: 1,834 (1,759 A, 75 B).
- `numpy.random.default_rng(7).choice` of 25 over the sorted shot IDs; at least 8 games
  required. Result: **25 clips, all from pool A, 23 games.** The run script refuses any cohort
  shot or clip and any of the earlier 25 (the 9 already processed are allowed only with
  `--smoke`).

**Change of target (owner's decision, 2026-12-03, recorded before any validation output
existed; the list itself is unchanged).** *Reason:* every listed clip was excluded because it
contains an earlier FGA, and the release rule takes the **first** qualifying release in the
clip, so marking the listed (later, excluded) shot would test a case the real cohort never has
(cohort clips have no earlier FGA). *Change:* each clip's **validation target is the first FGA
in the clip**: among the FGAs that made the coverage rule exclude the listed shot (same period,
earlier in play-by-play order, at most 12.5 s of game clock before it, either team), the
earliest in play-by-play order. Its shooter, team, period and clock come from the blind shot
chart (no outcome columns). `python scripts/h1_bard_pose.py wasb_targets` writes
`reports/h1_bard_pose/wasb_validation_targets.csv`; the run script requires it
(`--targets`), prints the target on each strip ("TARGET: name (team), Q period clock") and adds
`target_*` columns to the marking template; `shooter_correct` refers to this target. Result: 24
clips have one earlier FGA, 1 (seq 10) has two (the earliest is used). **10 of the 25 targets
are not jump shots** by the NSVA `ACTION_TYPE` rule (`Jump Shot|Fadeaway|Pullup|Step Back`):
layups, a hook, a finger roll. They stay in, since the target is defined by position in the
clip, not by shot type. (Correction, 2026-12-03, before the run: an earlier version of this
paragraph said 11, a hand count that wrongly put seq 21's "Driving Floating Jump Shot" among
the non-jump shots; the rule counts it as a jump shot. 15 jump, 10 non-jump.)

**Descriptive secondary (owner's request, 2026-12-03, registered before the run).** The three
criteria are also reported separately for the **15 jump-shot targets** and the **10 non-jump
targets** (split by the rule above on `target_action_type`): release found (of 15 / of 10),
within 3 frames and correct shooter (each of the clips with a release in that group). These are
descriptive only, with no pass/fail; **the pass/fail decision stays on all 25** as planned. The
owner's request said 14 / 11, following the miscount above; the frozen rule's split is used.
Computed by the same `score` command.

**Accepted by the owner (2026-12-03, same message):** the marking rule below (applied to the
redefined target), the fixed 12 px ball width, and the release search decoding up to release + 4
frames (30 fps). Because of the last, **stage 3 adds a sensitivity rerun**: the primary
comparison (BP - B, jump shots) is repeated excluding shots whose release search decoded any
frame later than release + 2 (30 fps). Each shot file records this as `search_past_r2` (true
when WASB's last decoded 30 fps frame is beyond r + 2 or the decoder went past r + 2 frames).
This is in addition to the existing pass 1 / pass 2 gap sensitivity analysis.

**Pass thresholds (unchanged).** Release found on **>= 20 of 25**; detected release within **3
frames (30 fps)** of the hand mark on **>= 70%** of the clips with a release ("not in strip"
counts as more than 3 frames off); **correct shooter on >= 85%** of the clips with a release.
All three needed. Computed by `python scripts/h1_bard_wasb_validate_colab.py score <CSV>`. If any
fails: stop and report; no other settings are tried.

**Smoke test (2026-12-03, i5-8250U CPU, earlier Cup final clips seq 0 and 1 only; not
validation, not marked).** Runs end to end (download, WASB, pose, release search, strip,
per-clip JSON, marking template, resume).

| Clip | Status | WASB ball found (frames processed) | Pass 1 coarse frames with a ball | Candidates | CPU time |
|---|---|---|---|---|---|
| seq 0 (`mil-vs-okc-0062400001/79`) | release found (30 fps frame 279) | 25.5% of 282 | 19 of 84 | 3 | 230 s |
| seq 1 (`mil-vs-okc-0062400001/85`) | `no_release` | 60.3% of 234 | 32 of 48 | 6 (the cap) | 391 s |

The ball-found rate is over the frames WASB processed (from the clip start to where the search
stopped), not the whole clip. On seq 0 the last frame WASB decoded was release + 2. The strip
shows the ball at about 12 px wide on the 1280x720 frame, matching the rule's fixed width. Strip
layout was changed once for legibility (crop = 2x the shooter's box height, 480 px tiles); no
detector or rule setting was changed after the smoke test.

### How to run on Colab (stage V2)

Runtime > Change runtime type > **T4 GPU**. Run in order; if Colab disconnects, run all cells
again (finished clips are skipped).

```python
# 1. GPU check
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

```python
# 2. Google Drive (per-clip JSON, strips and the marking template go here; no video)
from google.colab import drive

drive.mount("/content/drive")
```

```python
# 3. Project code and the validation list (branch experiment/h1-bard-pose)
!rm -rf /content/repo
!git clone --depth 1 --branch experiment/h1-bard-pose \
    https://github.com/Programlog/agentic-NBA-prediction-CMSC473.git /content/repo
# Private repo? Use https://<token>@github.com/... with a read-only token from Colab secrets.
```

```python
# 4. WASB at the pinned commit, its basketball weights (hash checked by the script), installs
!rm -rf /content/WASB-SBDT
!git clone https://github.com/nttcom/WASB-SBDT.git /content/WASB-SBDT
!git -C /content/WASB-SBDT checkout -q 923462cacdeb3353b84ddebdedb3f4b7a8553b0f
!git -C /content/WASB-SBDT rev-parse HEAD
!pip install -q ultralytics==8.4.184 "huggingface_hub>=0.30" gdown
!gdown 1nfECuSyJvPUmz3njZCdFERSQQbERt8FU -O /content/wasb_basketball_best.pth.tar
!sha256sum /content/wasb_basketball_best.pth.tar
# expected 8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948
```

```python
# 5. Run the 25 validation clips (resumable)
!cd /content/repo && python scripts/h1_bard_wasb_validate_colab.py run \
    --clips reports/h1_bard_pose/wasb_validation_clips.csv \
    --targets reports/h1_bard_pose/wasb_validation_targets.csv \
    --wasb-src /content/WASB-SBDT/src \
    --wasb-weights /content/wasb_basketball_best.pth.tar \
    --out /content/drive/MyDrive/bard_wasb_val \
    --scratch /content/scratch
```

```python
# 6. Summary (safe any time)
import pandas as pd

t = pd.read_csv("/content/drive/MyDrive/bard_wasb_val/marking_template.csv")
print(len(t), "clips;", (t.release_found == "yes").sum(), "with a release")
print(
    t[
        [
            "seq",
            "clip_id",
            "status",
            "detected_release_frame_30fps",
            "wasb_ball_rate",
            "target_shooter",
            "target_clock",
        ]
    ]
)
```

Outputs in Drive `bard_wasb_val/`: `clips/*.json` (one per clip: status, frames, ball-found
rate, release frame, timing), `strips/*.png` (one per clip with a release), `sessions.jsonl`
(device, load time, WASB commit and weight hash) and `marking_template.csv`.

### How to mark (stage V2)

Open `marking_template.csv` and, for each row with `release_found = yes`, the PNG named in
`strip`. The strip's top panel is the full frame at the detected release (green box = chosen
shooter, cyan box = the area shown below); the tiles below show that area for 30 fps frames r-5
to r+5, each labelled with its 30 fps frame number (the detected frame says "(detected)").
The target shot is the **first FGA in the clip**: the one by `target_shooter` (`target_team`)
at `target_period` / `target_clock` (game clock on the scorebug), also printed on the strip as
"TARGET: ...". `listed_shot_id` is the later shot that put the clip on the list; ignore it when
marking.
- `my_release_frame`: the label of the **first tile in which the ball has left the target
  shooter's hand(s)** (no longer touching either hand). If that moment is not in the strip,
  or the strip shows a different shot or a pass/dribble rather than the target shot's release,
  write `not in strip`.
- `shooter_correct`: `yes` if the green box is on the player who takes the target shot,
  else `no`.
- `notes`: anything useful (e.g. "earlier shot detected", "pass", "camera cut").
- Rows with `release_found = no`: leave the marking columns blank.

Do not edit the other columns. Save it as `reports/h1_bard_pose/wasb_validation_marks.csv` and
say "marks are in".

## Unplanned run of the main extraction (2026-12-03; unvalidated detector; features not usable)

**What happened.** Meaning to run the WASB validation, the owner ran cells 1-5 of "Stage 2: how
to run on Colab" above. Those cells run **`scripts/h1_bard_pose_colab.py`** (unchanged since commit
`2ee4ea3`) on **`reports/h1_bard_pose/order.csv`**, the frozen cohort order, writing to
`/content/drive/MyDrive/bard_pose`. Its ball detector is **tiled YOLO**: pass 1 is `yolo11s`
COCO "sports ball" on 2x2 tiles upscaled 2x at 10 fps, and pass 2 is untiled `yolo11m` at 1280 px
with `yolo11m-pose` at 30 fps. **WASB was not used**; that code lives only in
`scripts/h1_bard_wasb_validate_colab.py`. This is the pipeline that failed release validation
(0 of 9 Cup final clips). The cells were still at the top of this plan without a warning, which
made the mistake easy. That was a documentation error, not the owner's.

**Counts (as reported by the owner; the raw log and Drive files were not available here).** The
session ended at **3.83 h** of processing (before the 5.5 h budget) after **382 shots**, the first
382 of `order.csv` (seq 0-381: all jump shots, 277 train and 105 test, from 59 games):

| Status | Shots |
|---|---|
| `ok` (release found) | 53 (**14%**) |
| `no_release` (pass 1 candidate, pass 2 confirmed none) | 211 |
| `no_candidate` (pass 1 found no candidate) | 118 |

That is about 36 s of GPU time per shot. No shot outcome, BARD label or title was read, no strip
was written (the main script writes strips only for Cup final clips) or looked at, and nothing
was scored.

**Status: an unplanned run with a detector that failed validation. Its features must not be used**
in any model, comparison, check or table of this study, kept or not. That holds whatever WASB
validation finds, and it holds for the test shots among them. It is kept on record, not deleted.
To keep it out of any later run:
- Rename the Drive folder to `bard_pose_UNPLANNED_tiled_yolo_DO_NOT_USE`, or move it to a folder
  with that name, and do not edit its files.
  - If it stays at `bard_pose/`, a later main extraction with that `--out` would **skip** these 382
    shots as finished and charge their 3.83 h to the budget.
  - Any later extraction must write to a new, empty folder.
- The 14% found rate is consistent with the failed validation (0 of 9, with pass-1 balls in only
  11-28% of coarse frames). It says nothing about WASB, whose settings were frozen in commits
  `b866aae`-`3224951` before this run. It is not used to change any WASB setting.

**Budget implication (no outcome involved).** If a frozen pipeline also took about 36 s per shot,
5.5 h would process about 550 shots of the order. About 25.6% of those, roughly 140, would be test
jump shots. Scaling as in "Expected size and power" gives a standard error of about 0.0020 Brier.
The smallest effect with 80% power would then be about 0.0056, more than five times the 0.001 of
H1's box features.

The WASB detector and its hit rate change both the time per shot and the share of shots with
features. So the expected size must be measured from the WASB validation run's GPU times and stated
before any main run (as stage V3 already requires). A smaller expected test set is reported as
such; it is not met by raising the budget after seeing outcomes.

## Stage 1 checks

- Unit tests: `tests/test_h1_bard_pose.py` (pose features identical to the pose round's; release
  rule fires on the first frame the ball leaves the hand and never needs more than 2 frames of
  lookahead; a waist-height pass does not fire; pass 1 fires on a rising ball only; defender
  features; seeded order and cap; link rule; earlier-FGA-only coverage).

**First local test (2026-12-03, i5-8250U CPU, first draft of pass 1): no release found.**
The first 3 shots of `order.csv` (seq 0-2, all train jump shots, all `next_event` links) each
downloaded from the pinned revision (no network errors, no placeholder), decoded as 60 fps
(8.6-11.6 s), wrote a shot file (about 380 bytes) and deleted the video. All three ended
`no_candidate`: pass 1 never saw the ball inside a person's box. Time per shot on CPU was 23-44 s
for pass 1 alone over the whole clip. The resume, budget and file logic worked.

**Why.** In BARD's
wide broadcast view, players are about 100 px tall and the ball about 12 px at 1280x720. The
COCO "sports ball" class is unreliable at that size. On `cle-vs-bkn-0022401224/149` (a cohort
clip, so only per-frame maximum ball confidences were printed, every 16th frame; no frame was
viewed), `yolo11s` at 640 px reports a ball above 0.25 confidence in 0 of 42
frames, `yolo11s` at 1280 px in 13, and `yolo11m` at 1280 px in 5. On the non-cohort clip
`cle-vs-bkn-0022401224/219`, a contact sheet of detections shows mostly false positives (red
sneakers, logo marks); `yolo11m` found the real ball only in flight near the rim. So both the
pass 1 locator and the NSVA wrist rule (wrist within one ball width, about 12 px) rarely fire.
The same sheet shows why post-release frames must stay out: the scorebug changes after the
basket and the clip ends on a close-up.

The first draft of pass 1 was replaced by option A (tiled ball-only pass 1).

## Results

To be added at stage 3.
