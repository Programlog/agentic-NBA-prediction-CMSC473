# H1 results: do video-box measurements improve NBA shot prediction?

**Hypothesis 1:** adding computer-vision measurements of the shooter and nearest defender at
release improves shot-make prediction beyond traditional shot data.

**Answer:** the held-out result is inconclusive. Adding nine shooter and defender measurements
from broadcast tracking boxes lowered XGBoost's Brier score by about 0.00067 on 2025-26 jump
shots, but the 95% interval includes zero. Development cross-validation points in the same
direction; it does not replace the frozen held-out decision. The features and preprocessing
also use information after release, so this is not confirmation of a strictly pre-release model.

| | Brier change (box − baseline) | 95% interval | Verdict |
|---|---|---|---|
| Cross-validation, 184 games, 7,726 shots | **−0.0009** | −0.0017 to −0.0001 | significant |
| Test split, 34 unseen games, 1,546 shots (scored once) | **−0.0007** | −0.0024 to +0.0010 | not significant alone |
| Release height vs. YOLO pose, jump shots | Spearman **ρ 0.32** (all shot types 0.51) | 0.25 to 0.39 | weak agreement |
| Box jump vs. CoTracker3, 500 jump shots | Spearman **ρ 0.60** | 0.51 to 0.67 | agrees |

Negative Brier change means the box features helped. Intervals are paired bootstraps over whole
games (1,000 resamples).

**Since then:** later studies found a different set of box features (how the shot came about:
possession, dribbles and the defense over the last second) whose test gain does exclude zero, and
a SportVU study showing that even perfect tracking adds only about twice that. Both are summarized
in [After the frozen test](#after-the-frozen-test-what-the-follow-up-studies-found). They are
exploratory and don't replace the frozen result.

## Data and features

- **Shots:** BasketEvent's 2025-26 clips, matched one-to-one to NBA shot records (99.99% of clip
  events matched, at the same rate for makes and misses). The cohort is unblocked jump shots with a
  detected release.
- **Box features:** BasketEvent publishes per-frame player and ball boxes from broadcast video. At
  the detected release we compute 9 features in units of the shooter's standing box height, which
  cancels camera zoom: release height, jump, ball rise speed, shooter speed; nearest defender
  distance, defenders within one body height, defender closing speed, defender on the basket
  side, defender arms up.
- **Baseline features:** shot distance, court x/y, 2 vs 3, period, game clock, home/away, shot
  type, zone, area, and the shooter's earlier-date make rate. (Defender distance, shot clock,
  dribbles and touch time have no public per-shot source for 2025-26.)
- **Model:** XGBoost, depth 2, at least 50 shots per leaf, 200 trees (design D0,
  `configs/basketevent_h1_final.json`), the same with and without the box features.

## Timing and preprocessing limitations

The frozen nine-feature design includes `ball_rise_bhps` and `defender_in_front`, both computed
using the ball at `r + 4` (0.16 seconds after the detected release). Release selection checks
up to seven following frames (0.28 seconds), and `steady()` filters player boxes against the
median height over the whole clip. Those steps can depend on future frames even when the final
feature values are read at or before the selected frame. See `src/nba_shots/basketevent.py`.

[Experiment 10](../experiments/h2/10_matched_feature_comparison/README.md) and
[H1 round 3](h1_round3.md) exclude the two explicit post-release features. Neither changes the
release detector or whole-clip filter, so "seven pre-release features" describes the measurement
windows, not the complete pipeline. Their results remain exploratory and do not establish a
strictly causal, at-release prediction system. The frozen results below are preserved.

Round 3's seven-feature model had test Δ Brier −0.00080 [−0.00254, +0.00079]; its selected
quality-feature model had −0.00046 [−0.00212, +0.00122]. Neither established an improvement.
The [pose study](h1_pose_round.md) found no detectable benefit from five single-frame pose
features on 911 development shots in 22 games; no test-split shot had video.

A [blind release-detection audit](../reports/release_audit_50/report.md) of 50 randomly
sampled video shots ([method](release_audit.md)) found the automatic release frame within ±3
frames of a reviewed reference on 27 of 43 scorable shots (62.8%, 95% Wilson CI 47.9–75.6%);
8 were early, 5 late and 3 missing. The references are assistant visual annotations, not
independent human ground truth, and the audit tested the detector at commit `8a45ea0`, before
later changes to `basketevent.py` (glitch filtering, blocked-shot flags). It supports the
conclusion above that the detected release frame is often slightly off.

The development CV loop uses precomputed earlier-date player history while fitting on the other
date folds. Later training rows can therefore include outcomes from the held-out fold in their
history. The development intervals should not be interpreted as independent confirmation until
fold-aware history or a forward-only design is validated. This readiness update does not refit
models or change the frozen chronological test result.

[Round 4](h1_round4.md) (development only) tested causal filtering, a 2-frame-lookahead release
detector and forward-only CV. Forward-only CV shrinks the seven-feature gain to −0.00042
[−0.00140, +0.00049]. No box-only online release detector worked, and the K = 2 gain traced to an
outcome-linked release-selection artifact.

## Every estimate points the same way

![H1 effect estimates](../reports/basketevent_h1_test/h1_effect_estimates.png)

| Evaluation | Run | Brier change ×10⁻³ | 95% interval | Significant |
|---|---|---|---|---|
| Cross-validation | Original run (Mac), seed 42 | −0.93 | −1.69 to −0.08 | yes |
| Cross-validation | Rebuild (Windows), seed 42 | −0.73 | −1.53 to +0.08 | no |
| Cross-validation | Rebuild, seeds 1–5 | −0.86 to −0.98 | upper ends −0.09 to −0.14 | yes, all five |
| **Test split** | **Six-seed average (primary)** | **−0.67** | **−2.37 to +0.96** | **no** |
| Test split | Seeds 42, 1–5 | −0.29 to −0.88 | all cross zero | no |

XGBoost's random row sampling makes results vary slightly by seed and machine (the cohort itself
rebuilt identically: same 7,726 shot IDs, games and labels). Because one seed could land on either
side of significance by chance, the test protocol averaged six seeds, decided before scoring.

## Test-split scores

Fit on the 152 training games (22 Oct–10 Nov 2025), scored once on the 34 test games (16–20 Nov),
XGBoost probabilities averaged over six seeds. 1,546 shots, 29% made.

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy ↑ |
|---|---|---|---|---|
| Constant (training make rate) | 0.2075 | 0.6056 | 0.500 | 0.707 |
| Logistic regression | 0.2009 | 0.5903 | 0.610 | 0.709 |
| XGBoost, tabular baseline | 0.2010 | 0.5904 | 0.605 | 0.707 |
| **XGBoost + 9 box features** | **0.2003** | **0.5888** | 0.609 | 0.708 |

The box model has the best Brier score and log loss by small margins; logistic regression edges it
on AUC. Jump shots are hard to predict: no model exceeds an AUC of 0.61.

**Accuracy** counts a shot as a predicted make when its probability is 0.5 or higher (a fixed
threshold, not tuned). It barely separates the models. Only 29% of test shots went in, and almost
no shot gets a predicted chance above 50%: the baseline gives none, the box model 5 (3 went in),
logistic regression 7 (5 went in). So every model is close to calling every shot a miss, which is
right 70.7% of the time. This is why we judge the models by Brier score and log loss, which
reward good probabilities rather than a yes/no call.

**Reliability.** We split the test shots into ten equal groups by predicted probability and
compared the average prediction in each group with how often those shots went in.

![Reliability diagram, XGBoost baseline vs box model](../reports/basketevent_h1_accuracy/reliability.png)

Both XGBoost models follow the diagonal closely, and the differences between them sit inside
the error bars. Both under-predict their most confident group: the baseline's top group
expected 42% and made 47%, the box model's expected 42% and made 51%. The box model's predictions
are slightly more spread out (18% to 42% across the groups, against 19% to 42%), which matches its
small Brier gain.

Numbers: `reports/basketevent_h1_accuracy/` (`accuracy.csv`, `summary.json`). These come from the
saved test predictions; nothing was refit or rescored, and the Brier, log loss and AUC recomputed
from the same file match the table above exactly.

## Do the boxes measure what we claim?

Most of the gain comes from release height: the ball's height above the shooter's feet at the
detected release. We checked it against an independent measurement, YOLO11 pose on the same
video frame, for all 1,492 cohort shots with video (pose matched the shooter on 1,196).

| Shot type | Shots | Agreement with pose (Spearman ρ) |
|---|---|---|
| Layup | 216 | 0.56 |
| Dunk | 38 | 0.53 |
| Floater | 101 | 0.44 |
| Hook | 42 | 0.33 |
| **Jump (the H1 cohort)** | **784** | **0.32** |

The threshold set before measuring was 0.5. Pooled over all shot types agreement is 0.51, mostly
because release height differs between shot types; within jump shots it is weak. In jump-shot
release frames the ball sat within a torso length of the higher wrist only 49% of the time
(threshold 70%), so the detected release frame is often slightly off. We therefore describe the
feature as a box-derived height near release, not a clean measure of shooting posture.

We also checked two motion features with CoTracker3 point tracking on a fixed random sample of 500
of these jump shots:

| Feature | Shots measured | Agreement with tracking (Spearman ρ) | Verdict |
|---|---|---|---|
| Jump | 359 | 0.60 (0.51 to 0.67) | pass (threshold 0.5) |
| Ball rise | 423 | 0.09 (0.00 to 0.18) | fail |

Box jump tracks real lower-body motion, though part of it is camera movement (agreement 0.43 once
camera motion is removed). The ball-rise failure reflects the tracker: its ball point barely moved
while the box ball rose a median 66 px, so ball rise remains unverified. Neither feature drives the
gain.

## What the model learned

Exploratory, after the test run: SHAP values from the six frozen box models, on the 7,726
development shots (no test data). Script: `scripts/h1_explain.py`.

![Feature importance](../reports/basketevent_h1_explain/feature_importance.png)

Shot distance matters most, release height second. Box features account for 43% of the model's
total reliance, though they add only a small amount of accuracy beyond the tabular features.

![Release height](../reports/basketevent_h1_explain/release_height.png)

The model mostly learned one rule: **releases below about 0.9 shooter body heights go in much less
often.** These are 6% of jump shots and are made 17% of the time, against 28% for the rest, with
the same share of threes in both groups (74%). Above that, release height changes predictions
little. A jump-shot release this low is physically unusual, so the group likely mixes rushed, low
releases with shots whose detected release frame is early (see the measurement check above).

## Shots the model got completely wrong

Exploratory failure-case analysis (definitions fixed before looking; `h1_failure_cases.md`).

- **On the test split, wrong shots look like right ones.** Made shots the model gave its lowest
  chances, and misses it gave its highest, match the shots it got right on distance, release
  height, defender distance and shot type. What remains is mostly shot-to-shot chance.
- **The gain is concentrated.** The 10% of test shots whose prediction the boxes changed most
  account for all of the test improvement, and 28% of them are low releases (4.5% overall).
- **Video review of the 12 worst cross-validated predictions** (no test shot has video):

| | Measurement error | Features right | Unclear |
|---|---|---|---|
| Surprising makes (6) | 4: two wrong release frames, a duplicate defender box, a scale error | 1 contested make | 1 |
| Surprising misses (6) | 3: merged box in traffic, inflated release height, contest under-measured | 3 contested short shots | 0 |

![A surprising make: wrong release frame](../reports/basketevent_h1_failure_cases/review/01_surprising_make.jpg)

*Example: the model gave this made three 13%. At the detected "release" (middle) there is no shot;
the shot clock had already reset, so the real shot happened earlier. Blue: shooter; orange:
nearest defender; yellow: ball.*

Two failure sources stand out: release frames detected at moments with no shot (which create the
low releases the model distrusts) and close contests on short shots, which a distance in body
heights does not capture.

## How the comparison was kept fair

- **Outcome fields excluded, but not strictly pre-release:** the frozen extractor uses some
  post-release ball motion, release-selection look-ahead, and whole-clip filtering. See the
  timing limitations above; excluding the outcome field does not remove those dependencies.
- **Missing data can leak:** clips holding several shots are mostly a miss and its putback, so
  blank box features would signal "miss". Shots without a detected release are dropped for every
  model.
- **Same shots, paired tests:** baseline and box model score identical shots; intervals resample
  whole games.
- **Chronological splits:** whole dates go to train, validation or test.
- **Written down first:** each improvement round, the measurement check and the test protocol were
  committed before being run, with their decision rules.
- **Frozen primary test:** after the initial development experiments the design was frozen and
  evaluated. Later rounds reused these games as explicitly exploratory studies; they are not
  new confirmatory tests.

## What we can claim

- The recorded box-model point estimates are slightly better than the tabular baseline. The
  frozen test interval includes zero, so it does not establish an improvement. Development
  history and timing limitations restrict stronger interpretations of the CV findings.
- The test estimates agree in direction across seeds, but this 34-game comparison does not
  resolve whether the small apparent gain generalizes (95% interval width 0.0033).
- The main feature tracks pose only loosely within jump shots; box jump agrees with point
  tracking, and ball rise could not be checked.
- Results describe BasketEvent's clips, which over-represent misses (27% of cohort jump shots made
  vs 45% of all jump shots in the same games).

## After the frozen test: what the follow-up studies found

Our first research question asked whether computer-vision derived features can help predict NBA
shot success better than relying only on traditional NBA statistics. The frozen test above left
that open. We kept going, with each study's plan and decision rule committed before it ran. None
of these studies changes the frozen result; they're exploratory, and the test games below had
already been looked at.

The short answer: **yes, a little, and a little seems to be about all there is.** The best
CV-enhanced XGBoost improves Brier by about 0.0017 on held-out games (though its interval reaches
zero once we adjust for this being the third design scored on those games), and real player and
ball tracking gets only about twice that.

| Study | What we compared | Brier change | 95% interval | Takeaway |
|---|---|---|---|---|
| Frozen H1 (above) | 9 release-frame box features, test | −0.0007 | −0.0024 to +0.0010 | not significant |
| [Round 4](h1_round4.md) | 7 release-frame features, leak-free development CV | −0.0004 | −0.0014 to +0.0005 | gain mostly disappears |
| [Tracking-style features](h1_tracking_features.md) | possession, dribbles, recent defense, test | **−0.0017** | **−0.0035 to −0.0002** | first interval that excludes zero |
| [SportVU ceiling](sportvu_ceiling.md) | real tracking, 2015-16, development CV | −0.0033 | −0.0048 to −0.0021 | the most this context offers |

### 1. Making the pipeline strictly pre-release (round 4)

The frozen extractor peeks a little past the release (see the timing limitations above), and the
development CV let later games' outcomes slip into player history. Round 4 fixed both: a causal
box filter, a release detector with only 2 frames of lookahead, and forward-only CV that always
trains on earlier games. With those fixes the release-frame features' gain shrank to −0.0004, and
its interval includes zero.

Two surprising results came out of it. First, we couldn't build a release detector that works
online from the boxes alone; it has to see the whole clip to pick the right frame. Second,
BasketEvent's clips are cut in a way that depends on the outcome: made shots are released later in
the clip (median frame 143) than misses (125), and shots released in the first 75 frames go in
only 10% of the time. Any feature that can "see" the start of the clip can therefore pick up the
result. We also tried a pre-release version of the shooter release angle the proposal named as a
target. It narrowly failed its range check (median 60 degrees; before release the ball moves with
the hands, at a steeper angle than its flight), so it was never added to the model.

### 2. How the shot came about, not just the release frame

The proposal listed defender proximity as one of the factors behind a make, and for 2025-26 there
is no public per-shot source for it, touch time or dribbles. So instead of measuring the release frame more carefully, we measured the
second or so before it from the boxes: how long the shooter had the ball, how many times they
dribbled, whether it was a catch-and-shoot, how close the defense stayed over the last second, the
second-nearest defender, and how far the shooter moved. We only used features that never look more
than 3 seconds back, so they can't reach the outcome-related clip start.

- Development (forward-only): −0.0014 (−0.0024 to −0.0004), better for all six seeds.
- Held-out test, scored once: **−0.0017 (−0.0035 to −0.0002)**, about 2.5 times the frozen H1
  effect, better for all six seeds, and with an interval that excludes zero.
- On the clean subset (release at least 75 frames into the clip, 1,379 test shots), the estimate
  is the same size but its interval just includes zero: −0.0017 (−0.0038 to +0.0002).
- This was the third design scored on these test games (after the frozen H1 and round 3). With a
  Bonferroni-style adjustment for three looks (98.3% interval, same game bootstrap on the saved
  test predictions), the primary interval reaches zero: −0.0038 to +0.0001.

That is about 0.9% of plain XGBoost's Brier. On their own these features beat the release-frame
ones, and adding the release-frame features on top doesn't help further.

### 3. Checking that the features match the video

The proposal said we would take a sample of our videos and check that the extracted features look
reasonable and match what's happening in the video. We ran three checks:

- **Clip-position audit:** the frozen H1 effect is not explained by the outcome-related clip cut.
  Restricting to shots far from the clip edges keeps 90–140% of each estimate.
- **Blind video spot-check (31 shots):** catch-and-shoot agreed with the video on 78% of shots
  (passed), but the dribble count was within one of the true count on only 72% (threshold 75%,
  failed). The box count misses dribbles on long possessions. So these features predict, but what
  they really measure is how continuously the ball box stays with the shooter, not exact touch
  time and dribbles. Box catch-and-shoot shots are also made less often here, which is the
  opposite of the usual pattern and is likely a measurement effect.
- **Vision-language models as annotators:** we tried Gemini 2.5 Flash and Pro (through
  OpenRouter) as a cheaper way to label many more clips. Neither passed the calibration check
  (catch-and-shoot agreement 74% and 67%, against 80% needed), and both called almost every shot
  "contested". The study stopped there as planned, after $0.19 of API spend.

### 4. How much could perfect tracking add? (SportVU)

To know whether these small gains reflect noisy boxes or the problem itself, we went back to one
of the proposal's datasets: the 2015-16 SportVU game logs (`linouk23/NBA-Player-Movements`), which
have exact player and ball positions 25 times a second. We used a random 80-game subset (79
usable; one archive was empty), 8,320 jump shots, the same baseline features and model, and
forward-only CV.

- Real tracking features improve Brier by **−0.0033 (−0.0048 to −0.0021)**, or 1.5%, for all six
  seeds. Releases were found equally often for makes and misses, so there's no sign of leakage.
- Defender proximity behaves as expected: shots with the nearest defender within 2 ft go in 34% of
  the time, against 46% when the nearest defender is more than 10 ft away. This matches the
  literature's finding that location and defender distance are the most important public
  information.
- Catch-and-shoot measured properly is made at about the usual rate (36.9% against 37.3%), which
  supports the idea that the box version's lower make rate is an artifact.

The best broadcast-box features reach about half of this ceiling (0.9% against 1.5%), and the
frozen H1 features about a fifth. The seasons differ in make rate and shot mix, so this comparison
is approximate.

### What this means for H1

Computer-vision derived features do help a little, but even perfect tracking only moves Brier by
about 0.003. Most of what predicts a jump shot going in is already in shot location, shot type and
who is shooting. As the proposal put it, shot outcomes are random by nature: the realistic goal is
better-calibrated shot success probabilities, not perfect predictions, and the gains we found are
in line with that. H1's small effects mostly reflect the problem, not only how we measured it.

For player development (evaluating shot quality, defensive performance and player decision-making),
the most useful signals turned out to be how the shot came about and how close the defense stayed,
rather than the release mechanics the proposal first aimed at. Those mechanics, like release angle
and ball spin, could not be measured reliably from broadcast boxes.

**Limits:** these studies came after the frozen test and reused its games, so they're exploratory.
The tracking-style features were designed after seeing earlier results, their test interval
reaches zero once adjusted for three looks at the same test games, and they failed the video
check on dribbles. The SportVU data is unofficial, from a different season, and covers 79 games.

<a id="reproduce"></a>

## Historical execution recipe and reproduction limits

The following commands describe the H1 data/execution route, not a verification that the current
checkout regenerates the frozen study. The [frozen protocol](h1_test_protocol.md) records code at
`15f6eea`; reproduce it in an isolated checkout with the recorded source data and fresh output
paths. Do not rerun a final evaluation to retune on the same games. For a data-free check of the
committed predictions, use `python -m nba_shots.frozen_metrics_verification` instead.

```bash
uv sync --frozen --all-extras
uv run --frozen --all-extras nba-shots collect-basketevent --output data/basketevent_rebuild/collection
uv run --frozen --all-extras nba-shots prepare-basketevent \
  --collection data/basketevent_rebuild/collection \
  --output data/processed/basketevent_cohort_rebuild --config configs/basketevent_h1_final.json
# Cross-validation (train + validation games only)
uv run --frozen --all-extras nba-shots cross-validate \
  --shots data/processed/basketevent_cohort_rebuild/shots.parquet \
  --cv data/processed/basketevent_cohort_rebuild/box_features.parquet \
  --config configs/basketevent_h1_final.json --output artifacts/h1_cv_d0
# Measurement check and the one-time test run
python scripts/h1_measurement_check.py measure COHORT COLLECTION OUT --stage pose
python scripts/h1_measurement_check.py measure COHORT COLLECTION OUT --stage track \
  --sample reports/basketevent_h1_measurement/track_sample.txt
python scripts/h1_measurement_check.py summarize COHORT OUT
python scripts/h1_test_run.py data/processed/basketevent_cohort_rebuild artifacts/h1_test_run
# Accuracy and reliability diagram from the saved test predictions
python scripts/h1_accuracy_reliability.py reports/basketevent_h1_accuracy
```

Collection needs a Hugging Face login (`hf auth login`); downloads are rate-limited otherwise.

## Sources

- `h1_experiments.md`: the full log of all H1 experiments, including ones that did not work.
- Follow-up studies: `h1_round4.md`, `h1_tracking_features.md`, `h1_clip_position_audit.md`,
  `h1_tracking_video_check.md`, `h1_vlm_annotation.md`, `sportvu_ceiling.md`.
- `h1_test_protocol.md` and `h1_measurement_check.md`: the pre-registered plans and their results.
- `reports/basketevent_h1_test/summary.json`: test-split numbers;
  `reports/basketevent_h1_cv_final/`: the original cross-validated run.
