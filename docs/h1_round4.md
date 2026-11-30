# H1 round 4: K = 2 local lookahead, clip-level release selection, forward-only CV, release angle

The plan below was written and committed before any model in this round was fit. Exploratory,
development games only. **The test split is not scored in this round** (step 3 of the original
request was dropped before running; see "Scope"). The frozen H1 result (`h1_results.md`) and every
earlier round are unchanged.

## Why

The proposal's target is shot-make probability at the instant of release. The frozen H1 pipeline
falls short of that in three places (`h1_results.md`, "Timing and preprocessing limitations"):

1. `steady()` filters each player's boxes against the median height over the **whole clip**.
2. `release_frame()` confirms a release by looking up to **7 frames (0.28 s)** ahead.
3. `ball_rise_bhps` and `defender_in_front` read the ball at r + 4 (already excluded since round 3).

Separately, the development cross-validation fits early blocks on later games whose precomputed
player history contains held-out outcomes. This round removes both problems as far as boxes
allow, and tests the proposal's release angle, which the pilot measured but never modeled.

## Finding recorded before planning: no online detector works at K <= 2

Explored before this plan (no outcomes read; development jump shots and the 43 scorable
references of the blind 50-clip release audit, `reports/release_audit_50/`). The current detector
scans every frame where the ball is at the shooter's hands and keeps the **last** frame in the clip
that is followed by a climb. A truly online detector (keep the **first** such frame, deciding at
each frame from at most K later frames) fires on gathers and dribbles 30-40 frames early:

| Detector | Found | Same frame as cohort | Audit within +/-3 of 43 |
|---|---|---|---|
| Current: K = 7, last, whole-clip `steady()` | 100% | 100% | 29 |
| K = 7, last, causal `steady()` | 99.99% | 99.4% | 29 |
| **K = 2, last, causal `steady()`** | 99.9% | 77% (93% within +/-3) | **33** |
| K = 2, first, causal | 99.9% | 0.4% | 0 (42 early) |
| K = 1 or 3 or 7, first, causal | ~99.8% | ~0.4% | 0 |
| K = 2, first, ball also within the top 0-35% of the shooter box | 93-99% | 1-6% | 1-10 |

So **exactly-at-release detection from boxes is not achieved here**: a release is only recognisable
once the ball has climbed (K >= 1), and even with lookahead, which hold-and-climb is the shot can
only be told from the rest of the clip. **K = 0 is not feasible** (no climb can be seen) and is not
run. This table is a result of this round; `scripts/h1_round4.py detect` regenerates it.

## The pipeline tested: "K = 2 local lookahead, clip-level release selection"

New opt-in functions in `basketevent.py`; existing functions and defaults are unchanged.

- **Causal `steady()`** (`steady_causal`): frame i's box is blanked if its height is more than 2x
  off the median of that player's box heights over frames 0..i (expanding window; frames after i
  are never read). Applied to the shooter and every other player.
- **Release detector** (`release_frame_lookahead(shooter, ball, lookahead=K, select="last")`): a
  candidate is a frame k with the ball at the shooter's hands (same rule as now) whose ball centre
  climbs by more than `0.3 * K / 7` shooter box heights by the last finite frame in k+1..k+K, with
  at least min(3, K) finite ball frames there. With K = 7 this is exactly today's rule (tested).
  The release r is the last candidate in the clip.
- **Features**: the seven pre-release box features (`release_height_bh`, `jump_bh`,
  `shooter_speed_bhps`, `defender_distance_bh`, `defenders_within_1bh`, `defender_hand_up`,
  `defender_closing_bhps`), computed from frames <= r only (tested by perturbing every frame after
  r). `ball_rise_bhps` and `defender_in_front` are excluded everywhere.

**Remaining limitation (stated now, not fixed):** the feature values and the climb check use
frames <= r + 2 (0.08 s), but *which* candidate is the release depends on where the clip ends.
If the shooter recovers their own miss and goes up again, the later climb is selected instead of
the shot, and that path runs through the outcome. Most such clips are already excluded (clips
with two shot events), but not all. This is "K = 2 local lookahead, clip-level release selection",
not "strictly at release".

### No-outcome check of the selection, and the robustness run (fixed now)

Candidates come in runs on consecutive frames. An **episode** is a maximal run of candidates in
which consecutive candidates are at most 10 frames apart; a clip has a **second candidate** when it
has two or more episodes. Measured before planning (no outcomes): 57% of the 7,726 development
shots have two or more episodes (3,274 have one; 11 have no candidate), and the selected K = 2
release is more than 10 frames later than the cohort's (K = 7) release on 3.0% of shots.

Reported: episode counts, the gap from the selected release back to the previous episode, frames
remaining after r, and make rates by episode count. **Robustness run:** C7 - B refit and scored by
the same forward-only CV on only the shots with at most one episode (single-episode shots plus the
11 with none). It is descriptive and does not change the verdict.

## Cohort and missingness

Cohort: the frozen cohort `data/processed/basketevent_cohort_rebuild`, unblocked jump shots in
train and validation games: 7,726 shots, 184 games. That cohort was itself defined by the current
(K = 7, whole-clip) detector finding a release; shots it missed cannot be added without rebuilding
splits, which this round must not do. So:

- Shots where K = 2 finds no release stay in the cohort with blank box features (the imputer's
  missing indicator), and B, C7 and CA are always scored on identical shots.
- Reported for each detector: shots found / not found and the make rate of each; a make-rate gap
  for not-found shots is flagged as a leakage risk.
- Also reported: the same detection and make rates over **all** single-shooter clip shot events in
  development games (any shot family, including the events the frozen cohort excluded because no
  release was found), with the outcome taken from the clip's action type.

## Release angle (pre-registered, pre-release version)

The pilot's angle (`h1_release_angle_pilot.md`) uses the ball over r..r+4, all after release, so it
is not used. Pre-release version, the pilot's method moved to **frames r-4..r**: camera-corrected
ball-centre displacement from r-4 to r (median feet shift of at least 3 other players, causal
`steady()`), run divided by `cos_phi`, `angle = atan2(rise, run)` in degrees; not measured when
closer than 8 ft or `cos_phi < 0.7`, as in the pilot. Feature: `release_angle_pre_deg`, blank when
not measured (missing indicator from the imputer).

It is kept only if it passes, on development shots and before any model with it is fit, both of
the pilot's no-outcome checks:
- **Range:** median within 40-60 degrees and at least 80% of angles within 20-75 degrees.
- **Split-half reliability:** angle over r-4..r-2 vs r-2..r, Spearman rho >= 0.5 with 95% bootstrap
  lower end > 0.3 (1,000 resamples, seed 42).

(The pilot's gravity check does not apply: the ball is in the hands before release.) If either
check fails, the angle is reported as not usable causally and CA is not run.

## Evaluation: forward-only, date-blocked CV

- The development pool is split into the same 5 contiguous date blocks as every earlier round
  (`models.date_folds`). Block k (k = 1..4) is predicted by models fit only on blocks < k; block 0
  is never scored. Player history is precomputed from strictly earlier dates, so no fit sees the
  outcome of a held-out or later shot. **Fold-aware history recomputation is not done** (not needed
  for forward-only folds; the first cut of the request).
- D0's settings (`configs/basketevent_h1_final.json`), six XGBoost seeds (42, 1-5), each shot's
  probability averaged over seeds. Paired game bootstrap (1,000 resamples) over scored games;
  1 SE = 95% interval width / 3.92.

| ID | Model |
|---|---|
| B | Plain XGBoost (tabular + history) |
| C7 | B + 7 box features, K = 2 local lookahead, causal `steady()` (**primary pipeline**) |
| CA | C7 + `release_angle_pre_deg` (only if the angle passes its checks) |
| C7-K7 | B + 7 box features, K = 7, causal `steady()` (comparison) |
| C7-old | B + the frozen cohort's 7 box features (current pipeline) |

**Decision rule (round 3's):** a step is kept only if its gain over the reference exceeds one
bootstrap SE **and** is positive for at least 5 of 6 seeds. Main comparisons, both forward-only:
**C7 - B** and **CA - C7**.

**Old-vs-new grid (descriptive, so each change's effect is visible on its own):** C7-old - B and
C7 - B under both round 3's standard date-blocked CV (every block fit on all other blocks) and
forward-only CV; C7-K7 - B forward-only. As a check of the loop, the standard-CV C7-old - B must reproduce round 3's P0
(-0.00094, six seeds averaged).

## Guards

- No test row is read: shots are loaded with a parquet filter on `split in {train, validation}`,
  the loaded table is asserted to contain no other split, and per-game box labels can only be
  opened for development games. A test checks both guards.
- Outputs go to new directories; nothing frozen is overwritten.

## Scope (decided before running)

- **Step 3 (single test scoring) is skipped:** the pipeline still selects releases using the clip
  end, so a "correction" test score would not be of a strictly at-release model.
- **Fold-aware history:** cut, as above.
- **K = 0:** not feasible, as above.

Script: `scripts/h1_round4.py` (`detect`, `angle`, `dev`). Output: `reports/basketevent_h1_round4/`.
