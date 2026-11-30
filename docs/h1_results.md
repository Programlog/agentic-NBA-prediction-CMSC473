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

- `h1_experiments.md`: the full log of all H1 experiments (sections 1–28), including ones that did
  not work.
- `h1_test_protocol.md` and `h1_measurement_check.md`: the pre-registered plans and their results.
- `reports/basketevent_h1_test/summary.json`: test-split numbers;
  `reports/basketevent_h1_cv_final/`: the original cross-validated run.
