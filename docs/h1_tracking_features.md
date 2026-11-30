# H1 tracking-style box features (fixed before running)

Exploratory, development games only; the test split is not read. This was written and committed
before any of these features was computed. The frozen H1 result and rounds 1-4 are unchanged.

## Why

XGBoost + boxes beats plain XGBoost by about 0.0004-0.0009 Brier in development, and under
leak-free forward-only CV the gap is not detectable (`h1_round4.md`). The box features so far
describe a single frame at release. Public NBA tracking analyses find that the strongest
jump-shot context beyond location is **how the shot came about**:

- catch-and-shoot vs pull-up
- touch time
- dribbles before the shot
- how close the defence was over the moments before the shot

The NBA tracking columns for these (`dribbles`, `touch_time`, `defender_distance`) are always
empty for 2025-26 (`CLAUDE.md`), so neither model has them. The boxes can reconstruct them.

## Features (T), all from frames <= the release frame r

The release r is the cohort's frozen release frame (current detector). Units: shooter standing
box height (bh), as in `basketevent.py`. Player boxes are filtered with the causal `steady()`
from round 4.

**Possession.** At frame t the shooter has the ball if the ball centre is horizontally within half
a box width of the shooter box, and vertically between a quarter box height above the top and a
tenth below the feet (this covers dribbles). Possession is walked back from r, bridging gaps of up
to 3 frames.

| Feature | Definition |
|---|---|
| `touch_s` | Length of that possession, in seconds (frames / 25). |
| `touch_truncated` | 1 if possession reaches the first frame of the clip (`touch_s` is then a lower bound). |
| `dribbles` | Number of times during the possession the ball centre drops from above the shooter's mid-height (y + 0.6h) to below it, then back above. |
| `catch_and_shoot` | 1 if `touch_s` <= 1.0, `dribbles` == 0 and not truncated. |
| `def_min_1s_bh` | Minimum nearest-opponent court distance (round-1 metric) over frames r-25..r. |
| `def_mean_1s_bh` | Mean of that distance over frames r-25..r. |
| `second_def_bh` | Second-nearest opponent's distance at r. |
| `shooter_move_1s_bh` | Shooter's camera-corrected feet displacement from r-25 to r (other players' median motion subtracted). |

## Models and evaluation

The cohort is round 3's development pool (7,726 unblocked jump shots, 184 games), with D0 settings
and six seeds averaged. Evaluation uses round 4's **forward-only** date-blocked CV: blocks 1-4
scored, each block fit on earlier blocks only.

| ID | Model |
|---|---|
| B | Plain XGBoost |
| C7 | B + the seven pre-release box features (current pipeline) |
| BT | B + T |
| C7T | C7 + T |

**Main comparison:** C7T - B. **Secondary:** BT - B, and C7T - C7 (T's own effect). Kept by round
3's rule: the gain exceeds one bootstrap SE and is positive for at least 5 of 6 seeds.

## Leak checks (decided now; a gain that fails them does not count)

Round 4 showed that the release choice can leak the outcome when it lands on a post-shot climb.
The main comparison's predictions are therefore also scored, without refitting, on two subsets
defined without outcomes:
- **Agree:** shots where the K2 and K7 causal releases are the same frame.
- **Single:** shots with at most one candidate episode.

The main gain counts only if C7T - B is negative on both subsets. If it is positive on either, the
gain is reported as not robust.

## Optional stage (only if T is kept): a vision-language pilot via OpenRouter

Video exists only for training-game clips, so a vision pilot cannot reach validation or test
shots. It would be a separate, written-down pilot with a hard $5 cap in code. It is not part of
this plan's comparison.

Script: `scripts/h1_tracking.py`. Output: `reports/basketevent_h1_tracking/`.

## Addendum, written after the first `dev` run and before the check it describes

The first run was kept by the rule and passed both leak checks. It also showed that the release's
position in the clip depends on the outcome: made shots release at a median frame of 143, misses at
125. Clip cutting is therefore outcome-related, and any feature that can see the clip's start
(`touch_truncated`, uncapped `touch_s`, dribbles counted over an uncapped possession) can carry the
outcome. Added check, fixed before running:

- **Window-safe features (T3):** possession walked back at most 75 frames (3 s) from r.
  `touch_s` is capped at 3 s, `box_dribbles` counts only within that window, `catch_and_shoot` is
  defined without the truncation flag, and `touch_truncated` is dropped. The defence and movement
  features are unchanged (they use frames r-25..r).
- **Window-safe subset:** shots with r >= 75. Within it, no T3 feature can reach the clip start.
  B and B + T3 are refit by forward-only CV on this subset only.
- The tracking gain counts as real only if **B + T3 - B on the window-safe subset** is negative,
  with an interval that excludes zero, and positive for at least 5 of 6 seeds. Otherwise the
  first run's gain is reported as not established.


## Results

Development games only; the test split was not read and OpenRouter was not used ($0 spent).
Script: `scripts/h1_tracking.py build`, `dev`, `safe`. Output: `reports/basketevent_h1_tracking/`
(`comparisons.csv`, `summary.json`, `window_safe.json`). The forward-only CV scored blocks 1-4:
6,061 shots in 145 games, six seeds averaged. Negative = candidate better.

### First run (plan as written)

| Comparison | Brier difference | 95% interval | Seeds better | Rule | Agree subset | Single subset |
|---|---|---|---|---|---|---|
| **C7T - B (main)** | **-0.00131** | -0.00231 to -0.00036 | 6 / 6 | **kept** | -0.00108 | -0.00074 |
| BT - B | -0.00142 | -0.00219 to -0.00057 | 6 / 6 | | -0.00119 | -0.00154 |
| C7T - C7 (T's own effect) | -0.00089 | -0.00139 to -0.00030 | 6 / 6 | **kept** | -0.00085 | -0.00108 |
| C7 - B (reference, round 4) | -0.00042 | -0.00140 to +0.00049 | 6 / 6 | | -0.00023 | +0.00035 |

Brier: B 0.19696, C7 0.19654, BT 0.19553, C7T 0.19565. Both pre-registered leak checks pass. The
eight tracking features on their own (BT) do at least as well as with the seven release-frame box
features added (C7T).

### Window-safe check (addendum, fixed before running)

**Clip cutting depends on the outcome.** Made shots release at a median frame of 143 in their clip,
misses at 125. Shots whose release falls in the first 75 frames are made 9.9% of the time, against
29.5% for the rest. On the 6,920 shots with r >= 75, refit by forward-only CV (5,449 scored):

| Comparison | Brier difference | 95% interval | Seeds better |
|---|---|---|---|
| **B + T3 - B (window-safe; decides)** | **-0.00143** | **-0.00238 to -0.00041** | **6 / 6** |
| B + T - B (same subset) | -0.00138 | -0.00232 to -0.00036 | 6 / 6 |

**Tracking gain established** by the addendum's rule. The same predictions on round 4's leak-check
subsets (descriptive, no refits): both detectors agree, -0.00130 (-0.00248 to -0.00013); single
episode, -0.00199 (-0.00364 to -0.00042); both, -0.00187 (-0.00373 to -0.00012).

## Interpretation

- **The box model's leak-free development gain roughly triples**, from -0.00042 (interval
  includes zero) to about -0.0014 (interval excludes zero). It holds when no feature can see the
  clip start, on the shots where the release choice cannot have leaked, and for all six seeds.
- **The gain comes from how the shot came about, not the release frame.** On its own, the 1-second
  and 3-second context (possession, dribbles, defence over the last second, shooter movement) beats
  the seven release-frame features, and adding those seven does not help further.
- **The direction is not the textbook one.** Box-measured catch-and-shoot shots are made *less*
  often (28.2% vs 30.6% on the window-safe subset), and more dribbles go with more makes (28% with
  none, 33-35% with 2 or more). In public NBA data catch-and-shoot threes are made more often. Here
  it may reflect who takes pull-ups (better shooters), or that the box measure of possession is
  noisy. The features have **not been checked against video**.
- **In absolute terms the gain is still small:** about 0.0014 Brier, or 0.7% of plain XGBoost's
  0.197.

## Limitations

- Exploratory: the features were fixed before running, but after four earlier rounds on the same
  development games. The window-safe check was added after seeing the first run (written down before
  it ran).
- Development only. To confirm it, the test split would have to be scored once, which is not done
  here.
- The release frame is still the current detector's, chosen with clip-level selection (round 4).
  The leak-check subsets suggest this is not driving the gain, but they cannot rule it out
  entirely.
- The outcome-related clip cut means any box feature, here or in the frozen H1, that can see the
  clip start or end can carry the outcome. The frozen H1 features have not been re-audited for this.
- OpenRouter was not used: video exists only for training-game clips, so a vision-model feature
  could not be scored on validation or test shots.


## Test scoring (declared before any test row is read; scored once)

Requested after the development results above. The test split (34 games, scored once already for
the frozen H1 run and round 3) is scored **once** for this study, for exactly these comparisons,
using `scripts/h1_tracking.py final`, which refuses a non-empty output directory:

- **Primary: B + T3 - B.** T3 is the window-safe set that decided the development result: `touch_s3`,
  `box_dribbles3`, `catch_and_shoot3`, `def_min_1s_bh`, `def_mean_1s_bh`, `second_def_bh`,
  `shooter_move_1s_bh`. Population: all unblocked test jump shots. Both models use D0's settings and
  are fit on the training games only, six seeds (42, 1-5), each shot's probability averaged over
  seeds, as in `scripts/h1_test_run.py`. Paired game bootstrap, 1,000 resamples.
- **Secondary:** (a) B + T3 - B on the window-safe subset only (release frame >= 75): fit on training
  shots with r >= 75, scored on test shots with r >= 75. (b) B + T - B (the original eight features)
  on all test jump shots.
- Reported next to the frozen H1 result (-0.00067, -0.00237 to +0.00096) and round 3's P0
  (-0.00080, -0.00254 to +0.00079), without replacing either.
- Exploratory: the test games were already used by H1 and rounds 3 and 4, and this design was
  chosen on development games after those results.


### Test results (scored once)

`scripts/h1_tracking.py final`. Both models were fit on the 152 training games (6,442 shots) and
scored on 1,546 test shots in 34 games, six seeds averaged. Output:
`reports/basketevent_h1_tracking/test/`. Plain XGBoost scored 0.20101, the same as the frozen H1
run.

| Comparison | Brier difference | 95% interval | Seeds better |
|---|---|---|---|
| **B + T3 - B (primary)** | **-0.00172** | **-0.00348 to -0.00017** | **6 / 6** |
| B + T3 - B, window-safe subset (1,379 shots) | -0.00168 | -0.00380 to +0.00021 | 6 / 6 |
| B + T - B (original eight) | -0.00256 | -0.00442 to -0.00093 | 6 / 6 |
| Frozen H1, D0 nine boxes (reference) | -0.00067 | -0.00237 to +0.00096 | |
| Round 3 P0, seven boxes (reference) | -0.00080 | -0.00254 to +0.00079 | |

Brier: plain 0.20101, B + T3 0.19929, B + T 0.19846.

**Reading.** This is the first box-based model whose test interval excludes zero. The primary
gain (-0.0017, 0.9% of plain XGBoost's Brier) is about 2.5 times the frozen H1 effect and matches
the development estimate (-0.0014). On the window-safe subset the estimate is the same size, but
with fewer shots its interval just reaches zero (+0.0002). B + T's larger gain should not be
preferred: T includes `touch_truncated` and uncapped possession, which can see the
outcome-related clip start. The primary T3 set was built to avoid exactly that.

**Still exploratory.** These test games were already scored for H1 and rounds 3 and 4, and the
features were designed after those results. The features have not been checked against video, and
their direction (catch-and-shoot made less often) is unusual. This does not replace the frozen H1
result.


## Follow-ups

- **Clip-position audit** (`h1_clip_position_audit.md`): the frozen H1 box effect is not explained
  by the outcome-related clip cut (restricted estimates keep 90-140% of their size).
- **Video spot-check** (`h1_tracking_video_check.md`): **failed** its pre-set rule. Catch-and-shoot
  agreement was 78% (passes 75%), but dribbles were within +/-1 on only 72% of shots: the box
  dribble count undercounts. The features predict, but they measure possession continuity of the
  ball box more than true touch time and dribbles. Describe them that way.
