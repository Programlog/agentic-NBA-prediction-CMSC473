# Proposal Completion Audit

**Project:** NBA Shot Prediction with Agentic AI and Computer Vision
**Audit date:** 2026-11-25
**Baseline:** main at c01507d (merged PR #30)
**Readiness update:** November 30, 2026, based on main `5a8dd7b` plus local readiness edits.
The date and baseline above identify the original audit; this update includes later studies.
**Scope:** Original written proposal, 15-slide proposal presentation,
and existing H1/H2 research evidence.

## Purpose

We use this review to compare what we proposed with what we completed: the models we built,
the experiments we ran, the measurements we could check, and the work still unverified.
An inconclusive result still answers part of the research question. Building a feature extractor
also leaves us with a separate question: does it measure the shooting motion accurately?

## 1. Completed core research

### Traditional ML baselines

Status: Complete.

The repository contains logistic regression and XGBoost baselines,
data preprocessing, held-out evaluations, and associated metrics.

Evidence:
- README.md
- docs/h1_results.md
- reports/basketevent_h1_test/summary.json
- experiments/h2/02_final_test_100/README.md

### H1: Computer vision features

Status: Primary experiment complete; measurement limitations remain.

The frozen H1 study compared XGBoost with and without nine
video-box-derived measurements on the same shot cohort.

Development cross-validation:
- 7,726 shots across 184 games.
- Brier difference (CV minus baseline): approximately -0.00093.
- 95% interval: [-0.00169, -0.00008].

Frozen held-out test:
- 1,546 shots across 34 games.
- XGBoost Brier: 0.2010.
- XGBoost + boxes Brier: 0.2003.
- Brier difference: approximately -0.00067.
- 95% interval: [-0.00237, +0.00096].

Interpretation:
The added features produced a small improvement in Brier score.
The held-out interval includes zero, so the held-out test alone
does not establish a statistically significant improvement.

Evidence:
- docs/h1_results.md
- docs/h1_test_protocol.md
- docs/h1_measurement_check.md

### H2: Agentic AI

Status: Primary experiment complete.

The frozen H2 study compared a multi-agent LLM with a
budget-matched single-agent LLM and XGBoost on held-out shots.

Frozen 100-shot test:
- XGBoost Brier: 0.2056.
- Multi-agent Brier: 0.2483.
- Budget-matched single-agent Brier: 0.2735.
- Multi-agent minus single-agent Brier: approximately -0.0252.

The frozen experiment favored the multi-agent architecture over
the matched single-agent control, but XGBoost performed better.

Later exploratory experiments with stronger models, calibration,
and tool-assisted prompting substantially qualified the initial
multi-agent advantage.

Exploratory experiments 08–11 then ran the LLMs on BasketEvent
2025-26 test shots with the box features:
- 08 (200 shots) and 09 (400 shots, base-rate anchoring): the
  four-specialist multi-agent system did not beat the
  budget-matched single LLM (+0.0078 and +0.0026 Brier, both
  intervals containing 0).
- 10 (500 shots): every architecture with and without CV
  features, with identical inputs. None of the nine planned
  comparisons showed a detectable difference.
- 11 (446 remaining test shots): prior-season shooting and names
  produced no detectable difference in five planned comparisons.

The original H2 primary conditions used three calls per shot.
The four-specialist conditions in 08–11 and their matched
single-LLM controls each used five, with one-call references
reported separately where run.

Evidence:
- experiments/h2/02_final_test_100/README.md
- experiments/h2/05_stronger_model/README.md
- experiments/h2/07_prompt_tuning/README.md
- experiments/h2/08_unified_cv_comparison/README.md
- experiments/h2/09_anchored_multi_agent/README.md
- experiments/h2/10_matched_feature_comparison/README.md
- experiments/h2/11_player_skill_retrieval/README.md

### Validation and failure analysis

Status: Substantially complete.

The repository contains unit tests, video measurement checks,
H1 failure-case investigations, robustness experiments, and
H2 calibration and model-comparison studies.

A failed measurement check is a reported research result,
not evidence that no validation occurred.

H1 round 3 (tuning, measurement quality, shot-type splits) and
the 911-shot, 22-game pose study are also complete and
exploratory. Neither established an additional improvement.
Pose had no test-split video; round 3 reused the H1 test games.

Evidence:
- docs/h1_measurement_check.md
- docs/h1_failure_cases.md
- docs/h1_box_error_round.md
- docs/h1_round3.md
- docs/h1_pose_round.md
- experiments/h2/README.md

## 2. Deviations and limitations requiring disclosure

### Proposed versus implemented CV measurements

The proposal named release angle, elbow angle, defender
contest height, defender positioning, and related mechanics.

The final H1 predictive experiment primarily used box-derived
features, including release height, jump, ball rise, shooter
speed, and defender-location or contest proxies.

An approximate image-based release-angle measurement passed
its exploratory checks but was not added to the frozen model.

Box-derived measurements are not calibrated physical
measurements of true shooting mechanics or 3D contest distance.

Two of H1's nine box features use frames after the release:
ball rise (the next 0.16 s of ball motion) and defender-in-front
(the side judged from the ball's flight). The release frame
itself is also located from the following 0.28 s. Experiment 10
left the two features out. Refitting XGBoost without them
changed its Brier score by +0.0000 [−0.0003, +0.0004] on 500
test shots (exploratory), so H1's small effect does not appear
to depend on them. The frozen H1 result itself is unchanged and
still uses all nine.

The `steady()` player-box filter also uses the whole clip's
median height. Consequently, omitting the two explicit future
features does not make release selection or preprocessing
strictly pre-release. The seven-feature analyses in experiment
10 and round 3 retain those steps. Development CV also uses
precomputed history while fitting on later folds, which can
carry held-fold outcomes into training rows. These remain
research limitations; no frozen pipeline is changed here.

Evidence:
- docs/h1_results.md
- docs/h1_release_angle_pilot.md
- experiments/h2/10_matched_feature_comparison/README.md

### Video-event matching and release reliability

Video-linked shots and box trajectories were successfully
used in the H1 study.

However, release-frame timing and player identification can
be wrong. Independent pose agreement for box-derived release
height was weak within jump shots (Spearman rho approximately
0.32).

These limitations restrict how confidently the features can
be interpreted as physical release mechanics.

Evidence:
- docs/h1_measurement_check.md
- docs/h1_failure_cases.md
- docs/h1_manual_video_feasibility_audit.md

### Separate H1 and H2 evaluation cohorts

The proposal describes both separate hypothesis tests and
comparisons involving traditional XGBoost, CV-enhanced
XGBoost, a single LLM, and the multi-agent system.

H1 used BasketEvent/NBA 2025-26 data.
H2 used Kaggle 2014-15 shot logs.

Both primary comparisons were completed separately.

Status update: a unified evaluation now exists, as exploratory
work. Experiment 10 evaluates XGBoost, XGBoost + CV, the
budget-matched single LLM and the multi-agent LLM (each LLM with
and without CV) on the same 500 BasketEvent test shots. Each
condition gets identical predictor information:
- the shot-chart fields were removed from XGBoost;
- the same 7 traditional features and 7 pre-release box
  features are given to every model in a condition;
- the inputs are checked in code.

Remaining qualifications:
- The 500 shots cover 33 of the 34 H1 test games already used
  for H1, 08 and 09. The evaluated local cohort has no unused
  test games, so the unified comparison is exploratory,
  not a second frozen test.
- Training is not matched: XGBoost is fit on 6,442 shots, the
  LLMs get a training base-rate table plus their pre-training.
- No model was detectably better than another (nine planned
  comparisons, Bonferroni-adjusted), which is not evidence that
  they are equivalent.

Do not directly rank the frozen H1 and H2 scores across different
datasets; use experiment 10 for same-shot comparisons.

Evidence:
- README.md
- docs/h1_results.md
- experiments/h2/README.md
- experiments/h2/10_matched_feature_comparison/README.md

## 3. Items requiring final verification

### Computational and inference costs

Status: Measured for the matched comparison (experiment 10).

Experiment 10 reports, per shot and per model, measured from
the run:
- LLMs: calls, prompt and output tokens, API cost and latency
  ($0.00015–$0.00145 and 7–45 s per shot).
- Supervised models: fit time and prediction time on the laptop
  CPU (about 20–50 microseconds per shot, no API cost).
- Figures plot Brier against cost and against latency.

Local compute was not priced, and no GPU-hour or hardware-
equivalent cost is claimed. Earlier H2 experiments record their
own API costs; they used different models and are not
comparable across experiments.

Evidence:
- experiments/h2/07_prompt_tuning/README.md
- experiments/h2/10_matched_feature_comparison/README.md
- experiments/h2/README.md

### Reproducibility

Status: Instructions and recorded results exist. See the
[current readiness checks](final_reproducibility_audit.md#current-readiness-check-november-30-2026)
for local tests, artifact checks, and saved-metric verification.
Full raw-data and inference reproduction remains unverified.

Checks:
- Confirm the current source and dependency lock file.
- Run the project test suite without modifying frozen results.
- Confirm committed result paths and figure references exist.
- Identify external datasets, credentials, and ignored artifacts
  needed for reproduction.
- Confirm demonstration commands work on the intended machine.

Evidence:
- README.md
- docs/h1_results.md
- experiments/h2/README.md

### Final written report, slides, and demo

Status: Not verified in this audit.

Confirm submission readiness and consistency with the frozen
experimental results, including negative findings and
measurement limitations.

## 4. Priorities

1. Verify the latest checkout, tests, recorded results, and demo.
2. Present experiment 10 as the exploratory unified, matched-input
   comparison, with its cohort and training caveats.
3. Ensure the final materials explain changed CV measurements,
   including the two post-release box features.
4. Confirm computational costs are described accurately
   (experiment 10's measured costs).
5. Include release-timing and measurement limitations.

Optional further work:
- Independently adjudicate selected video release annotations.
- Explore release-angle features with development data only.
- Investigate event-selection failures using a fresh audit.

The frozen test sets must not be repeatedly reused to choose
or tune new model designs.

## 5. Audit conclusion

The core H1 and H2 implementations and primary experiments
are complete.

Remaining concerns concern fidelity to the proposal,
measurement reliability, reproducibility, and final
communication. The unified matched-input comparison the proposal
described now exists as exploratory experiment 10. It is not a
second frozen test, because no unused game cohort is available.

These concerns should not be represented as entirely missing
implementations or as proof that the research hypotheses
were confirmed.
