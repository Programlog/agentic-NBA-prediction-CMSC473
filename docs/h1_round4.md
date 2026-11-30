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

## Results (run after the plan above was committed at `1767748`)

Script: `scripts/h1_round4.py detect` (the angle checks run inside `detect`, not as a separate
`angle` command as the plan said), then `dev`, then `explore` (exploratory, added after `dev`).
Output: `reports/basketevent_h1_round4/` (`detect_summary.json`, `summary.json`,
`detector_variants.csv`, `missingness.csv`, `episodes.csv`, `comparisons.csv`,
`exploratory_subgroups.csv`, `detection_by_k.png`, `effect_intervals.png`). No test row was read:
shots were loaded through the split filter, and box labels were opened only for the 184
development games (all 50 audit clips are in them).

**Checks.** With the old settings (K = 7, whole-clip `steady()`), the opt-in functions reproduce
the frozen cohort exactly: 7,726 of 7,726 release frames, largest feature difference 0. The
standard-CV old pipeline reproduces round 3's P0 (-0.00094; largest prediction difference 3e-8).

### Detection by K

| Detector | Found | Same frame as cohort | Within +/-3 of cohort | Audit within +/-3 (of 43) | Early / late / missing |
|---|---|---|---|---|---|
| K7, last, whole-clip `steady()` (current) | 100% | 100% | 100% | 29 | 9 / 4 / 1 |
| K7, last, causal `steady()` | 99.99% | 99.4% | 99.8% | 29 | 9 / 4 / 1 |
| **K2, last, causal `steady()` (this round)** | **99.86%** | 77.3% | 93.0% | **33** | 6 / 3 / 1 |
| K1, first (online) | 99.90% | 0.4% | 1.3% | 0 | 42 / 0 / 1 |
| K2, first (online) | 99.86% | 0.4% | 1.2% | 0 | 42 / 0 / 1 |
| K3, first (online) | 99.78% | 0.4% | 1.2% | 0 | 42 / 0 / 1 |
| K7, first (online) | 99.99% | 0.4% | 1.2% | 0 | 42 / 0 / 1 |
| K2, first, ball above the box top | 93.2% | 5.6% | 22.5% | 10 | 27 / 1 / 5 |
| K2, first, ball in top 15% of the box | 98.7% | 1.0% | 4.6% | 1 | 40 / 0 / 2 |
| K2, first, ball in top 35% of the box | 99.1% | 0.6% | 2.9% | 1 | 40 / 0 / 2 |

K = 0 was not run, because a climb cannot be seen without a later frame. The audit references are
the blind 50-clip audit's assistant annotations (`reports/release_audit_50/`), not human ground
truth.

### Missingness

| Pipeline | Population | Events | Not found | Make rate found | Make rate not found |
|---|---|---|---|---|---|
| Old (K7, whole-clip) | cohort dev jump shots | 7,726 | 0 | 27.5% | - |
| Causal K7 | cohort dev jump shots | 7,726 | 1 | 27.5% | 0% (1 shot) |
| Causal K2 | cohort dev jump shots | 7,726 | 11 | 27.5% | 18.2% (11 shots) |
| Old (K7, whole-clip) | all dev clip shot events with a ball, any family | 13,956 | 810 | 37.3% | 38.6% |
| Causal K2 | all dev clip shot events with a ball, any family | 13,956 | 682 | 37.4% | 37.0% |

The 11 cohort shots that K2 misses stay in every comparison with blank box features. Their lower
make rate (2 makes in 11) is too few shots to call. Over all development clip events, K2's
not-found make rate is within half a point of its found rate. **The cohort is still defined by
the old detector** (shots it missed are not in the frozen cohort), so this round cannot remove
that selection. The old detector's missed events are made 38.6% of the time, against 37.3%.

### Selection check (no outcomes), and what the outcomes then showed

57.5% of shots have two or more candidate episodes (11 have none, 3,274 one, 1,868 two, 1,053
three, 1,520 four or more). Where there is an earlier episode, it ends a median 37 frames (IQR 28
to 59) before the selected release. The selected K2 release is a median 103 frames before the clip
ends. It is the same frame as the old release on 77.3% of shots, more than 10 frames later on
3.0%, and more than 10 frames earlier on 0.6%.

Make rate by episode count: 18% (none), 26.1% (one), 26.6% (two), 26.3% (three), **32.4% (four or
more)**. **Flag:** episode count relates to the outcome, so the single-episode robustness subset is
not outcome-neutral.

### Release angle (pre-release, frames r-4..r)

Measured on 4,753 shots (not measured: toward or away from the camera 2,731, closer than 8 ft 175,
ball missing 43, no camera reference 12, no release 11, too early in the clip 1).

| Check | Result | Verdict |
|---|---|---|
| Range | median **60.2 degrees** (IQR 52.3 to 68.5); 81.6% within 20-75 | **fail** (median above 60) |
| Split-half | rho 0.51 (0.48 to 0.53); early half 67.9, late half 55.2 degrees | pass |

**Under the pre-registered rule the angle is not usable causally, so CA was not run.** It failed
narrowly, and the reason is physical: before release the ball moves with the hands, at a steeper
angle than its flight. So a pre-release direction is not the release angle the pilot measured
(47 degrees, frames r..r+4).

### Forward-only development results

There are 5 date blocks (39, 38, 40, 35, 32 games). Forward-only CV scores blocks 1-4: 6,061 shots
in 145 games. Six seeds are averaged. Brier differences are candidate minus baseline, so negative
means the candidate is better.

| Comparison | Brier difference | 95% interval | 1 SE | Seeds better | Verdict |
|---|---|---|---|---|---|
| **C7 - B** (K2, forward-only; main) | **-0.00096** | -0.00213 to +0.00008 | 0.00056 | 6 / 6 | **kept by the rule** (but see below) |
| **CA - C7** (main) | - | - | - | - | **not run**: angle failed its range check |
| C7-old - B (current pipeline, forward-only) | -0.00042 | -0.00140 to +0.00049 | 0.00048 | 6 / 6 | descriptive |
| C7-K7 - B (causal `steady()`, K7, forward-only) | -0.00037 | -0.00137 to +0.00053 | 0.00049 | 6 / 6 | descriptive |
| C7-old - B (current pipeline, standard CV) | -0.00094 | -0.00169 to -0.00018 | 0.00039 | 6 / 6 | descriptive (= round 3 P0) |
| C7 - B (K2, standard CV) | -0.00153 | -0.00231 to -0.00071 | 0.00041 | 6 / 6 | descriptive |
| C7 - C7-old (pipeline change, forward-only) | -0.00055 | -0.00125 to +0.00012 | 0.00035 | 6 / 6 | descriptive |
| C7 - B, single-episode shots (robustness, forward-only) | **+0.00078** | -0.00062 to +0.00239 | 0.00077 | **0 / 6** | descriptive |

Brier, forward-only: B 0.19696, C7-old 0.19654, C7-K7 0.19658, C7 0.19600. The robustness run
used 3,285 shots, of which 2,601 were scored, in 144 games.

**Old vs new, one change at a time.**
- **Removing CV leakage** (standard to forward-only, current pipeline): -0.00094 becomes -0.00042,
  and the interval now includes zero. Part of that change is lost power: forward-only CV fits on
  less data and scores only 4 of 5 blocks.
- **Causal `steady()`** (old to C7-K7, forward-only): -0.00042 vs -0.00037, no material change.
- **K = 2 lookahead** (C7-K7 to C7): -0.00037 becomes -0.00096. This step accounts for the whole
  gain, and the gain does not hold up (next section).

### Exploratory, after `dev`: where C7's gain comes from (not planned; no refits)

`explore` splits the cached forward-only, seed-averaged predictions by how the K2 release relates
to the old one (`exploratory_subgroups.csv`):

| Subgroup | Shots | Make rate | C7 - B | C7-old - B |
|---|---|---|---|---|
| K2 release = old release | 4,709 | 27.3% | +0.00033 (-0.00093 to +0.00143) | -0.00023 (-0.00147 to +0.00086) |
| K2 release differs | 1,352 | 27.3% | -0.00544 (-0.00822 to -0.00275) | -0.00106 (-0.00384 to +0.00181) |
| K2 release > 10 frames later | **186** | **14.0%** | **-0.02322** (-0.03128 to -0.01518) | -0.00071 (-0.00657 to +0.00512) |
| One or no episode | 2,601 | 26.1% | +0.00003 (-0.00166 to +0.00155) | +0.00035 (-0.00117 to +0.00188) |
| Two or more episodes | 3,460 | 28.1% | -0.00171 (-0.00316 to -0.00034) | -0.00099 (-0.00232 to +0.00035) |

The C7 gain comes from the 3% of shots where K = 2 picks a release more than 10 frames after the
old one. Those shots are made 14% of the time, half the cohort's rate. On the 77% of shots where
both detectors pick the same frame, the K2 box model is no better than plain XGBoost. This matches
the limitation stated in the plan. K = 2 uses a weaker climb test (0.086 box heights over 2 frames
instead of 0.3 over 7), so "the last candidate in the clip" more often lands on a later climb after
the shot, such as a rebound or a re-gather. Such a climb is likelier after a miss, so the outcome
leaks through the choice of frame. In the single-episode run, where no later re-climb is possible,
the box model is worse for all six seeds.

## Interpretation

- **The C7 - B "kept" verdict should not be read as a causal box effect.** The rule is met
  (-0.00096, gain over 1 SE, 6 of 6 seeds). But the exploratory breakdown traces the gain to an
  outcome-linked release-selection artifact introduced by the K = 2 change. The planned
  robustness run points the same way (+0.00078, 0 of 6 seeds).
- **Without that artifact, there is no detectable development gain from the boxes once CV leakage
  is removed.** The current pipeline under forward-only CV gives -0.00042 (-0.00140 to +0.00049),
  and causal filtering at K = 7 gives -0.00037 (-0.00137 to +0.00053). Both point the same way as
  every earlier estimate, but both are small and uncertain. The earlier development intervals that
  excluded zero (-0.00094 here, about -0.0009 in §22-29) relied on the leaky standard CV.
- **Boxes cannot give an at-release detector.** No online (first-candidate) rule works at any K
  tried. The only workable rule picks the release using the end of the clip, and that choice is
  exactly how outcome information gets in.
- **The release angle is not available causally.** Before release the ball moves with the hands,
  and its direction narrowly fails the range check.

## Limitations

- The cohort was selected by the old (K = 7, whole-clip) detector. This round cannot undo that
  without rebuilding the frozen splits.
- Player history is precomputed from strictly earlier dates over the whole cohort. In forward-only
  CV, no fit reads a held-out or later outcome. A held-out shot's history does include earlier
  held-out games in the same block, but that information is available at prediction time.
  Fold-aware recomputation was not done.
- Forward-only CV scores only 4 of 5 blocks and fits early blocks on little data (1,665 shots for
  block 1), so it has less power than standard CV.
- The subgroup breakdown was not planned and was run after the results were seen. Its subgroups
  are defined without outcomes, but it is exploratory.
- The audit references are single-assistant annotations, made at a different BasketEvent
  revision.
- The test split was not scored (dropped before running), so none of this reaches the test split.

## What was cut or changed from the request

- **Step 3 (single test scoring): skipped.** This was decided before running, because releases are
  still selected using the clip end. In hindsight, the selection artifact found here confirms the
  decision.
- **Fold-aware history check: cut**, as the first cut allows.
- **K = 0: not feasible**, so not run. K = 7 was run with causal filtering, as a comparison.
- **CA: not run**, because the pre-release angle failed its pre-registered range check.
- **Added:** the online-detector table and the single-episode robustness run (both written into
  the plan before running), and the exploratory subgroup breakdown (run after `dev`, and labelled
  as exploratory).
