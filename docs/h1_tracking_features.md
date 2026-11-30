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
