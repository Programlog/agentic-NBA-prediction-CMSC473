# NBA Shot Prediction with Computer Vision and Agentic AI

CMSC473 research project investigating whether video-derived features and multi-agent LLMs improve NBA shot-make probability estimates.


## Start here: Results, reproducibility, and demonstration

This repository contains two completed primary research evaluations: H1 compares tabular XGBoost with a computer-vision-enhanced version, while H2 compares multi-agent and single-agent LLM approaches against traditional machine-learning references.

For a quick review of the project, use the following resources:

| Resource | What it provides |
| --- | --- |
| [H1 results](docs/h1_results.md) | Frozen computer-vision comparison, Brier scores, confidence intervals, calibration, and limitations |
| [H2 results](experiments/h2/02_final_test_100/README.md) | Frozen multi-agent versus single-agent comparison, statistical evidence, and traditional ML baselines |
| [H2 replication (experiment 12)](experiments/h2/12_replication_of_02/README.md) | Pre-registered replication of the frozen H2 test on 544 fresh Kaggle test shots; the multi-agent advantage replicated, mostly through calibration |
| [Matched-input comparison (experiment 10)](experiments/h2/10_matched_feature_comparison/README.md) | Exploratory: XGBoost, single LLM and multi-agent LLM, each with and without CV features, on the same 500 BasketEvent test shots with identical predictor information |
| [Player-skill retrieval (experiment 11)](experiments/h2/11_player_skill_retrieval/README.md) | Exploratory: prior-season shooting statistics and player names; none of five planned comparisons detected a difference |
| [H1 round 3](docs/h1_round3.md) and [pose study](docs/h1_pose_round.md) | Completed exploratory checks of tuning, box quality, and single-frame pose; no detectable additional improvement |
| [Proposal completion audit](docs/proposal_completion_audit.md) | Comparison of the original proposal with the implemented and evaluated work |
| [Research-claim consistency audit](docs/final_research_claim_audit.md) | Supported findings, required qualifications, and claims that should not be made |
| [Reproducibility audit](docs/final_reproducibility_audit.md) | Verified tests, dependency-lock consistency, committed artifacts, and independent-reproduction limitations |
| [Demo-readiness guide](docs/final_demo_readiness.md) | Verified CLI help commands, available visualizations, external requirements, and recommended demonstration sequence |
| [Demo notebook](notebooks/demo.ipynb) | Existing notebook for exploring the tabular modeling workflow; execution was not independently verified in the final audit |

### Key figures

- **H1:** [Held-out effect estimates](reports/basketevent_h1_test/h1_effect_estimates.png) and [prediction reliability](reports/basketevent_h1_accuracy/reliability.png).
- **H2:** [Frozen model comparison](experiments/h2/02_final_test_100/report/figures/h2_1_brier_all_models.png) and [paired effect intervals](experiments/h2/02_final_test_100/report/figures/h2_2_effect_intervals.png).

### Important interpretation boundaries

- H1 found a small improvement from video-box-derived features, but its held-out confidence interval includes zero.
- H2 found a multi-agent advantage over the budget-matched single-agent LLM in the frozen experiment, and it replicated on 544 fresh test shots (experiment 12). The advantage is mostly lower overprediction of makes, and XGBoost remained the stronger predictor.
- H1 and H2 use different datasets and shot cohorts. Their scores must not be presented as a unified, directly comparable model leaderboard.
- Exploratory experiments 08–11 compare XGBoost and the LLMs on BasketEvent test shots; experiment 10 also matches their predictor inputs within each feature condition. Those shots come from the H1 test games, so these comparisons do not replace the frozen H1 or H2 results. Experiments 10 and 11 detected no difference in their planned comparisons; this does not establish equivalence.
- The video-box features are image-based proxies, not independently validated physical shooting measurements.
- Frozen H1 includes two explicit post-release features. Later seven-feature analyses remove them, but release selection uses up to 0.28 seconds of future ball motion and `steady()` filters boxes using the whole clip. None establishes a strictly pre-release pipeline; see [H1 limitations](docs/h1_results.md#timing-and-preprocessing-limitations).
- The [reproducibility audit](docs/final_reproducibility_audit.md) separates current local checks from dated historical checks. Complete independent end-to-end reproduction remains unverified.

For setup commands and detailed experiment instructions, see [Setup and reproduction](#setup-and-reproduction) below.

## Research questions and results

| Hypothesis | Comparison | Main finding |
| --- | --- | --- |
| **H1 — Computer vision** | XGBoost with vs. without video-derived features | Small improvement across development and held-out games; held-out confidence interval includes zero. |
| **H2 — Agentic AI** | Multi-agent vs. single-agent LLMs with matched inputs and call budgets; XGBoost reference | Frozen small-model test supports H2 against the budget-matched LLM, and the advantage replicated on 544 fresh shots (experiment 12: −0.0135 [−0.0215, −0.0056]). It is mostly calibration (lower overprediction of makes), and no LLM beats XGBoost. Later stronger-model and calibration experiments limit the generality of the advantage. |

Both primary held-out evaluations are complete. Follow-up experiments are reported separately from frozen results. The exploratory [matched-input comparison](experiments/h2/10_matched_feature_comparison/README.md) (experiment 10) runs all three architectures with and without CV features on the same 500 BasketEvent test shots; none of its nine planned comparisons showed a detectable difference.

## H1 — Computer vision

**Dataset:** BasketEvent 2025–26, matched to NBA shot records. The frozen cohort contains unblocked jump shots with detected releases: 7,726 development shots across 184 games and 1,546 test shots across 34 later games.

**Models:** Identical constrained XGBoost designs using traditional shot features (including earlier-date player history), with or without nine box-derived measurements: release height, jump, ball rise, shooter speed, defender distance, nearby defender count, closing speed, defender position relative to basket, and arms-up proxy.

### Held-out results (November 23, 2026)

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| Constant | 0.2075 | 0.6056 | 0.5000 | 0.707 |
| Logistic regression | 0.2009 | 0.5903 | **0.6100** | **0.709** |
| XGBoost | 0.2010 | 0.5904 | 0.6048 | 0.707 |
| XGBoost + CV boxes | **0.2003** | **0.5888** | 0.6089 | 0.708 |

| Evaluation | Brier difference (CV − baseline) | 95% game-bootstrap CI |
| --- | ---: | --- |
| Development cross-validation | −0.00093 | [−0.00169, −0.00008] |
| Frozen held-out test (six seeds averaged) | −0.00067 | [−0.00237, +0.00096] |

The improvement is consistent in direction but not statistically significant on the held-out test alone. Release height drives much of the gain, yet agrees only weakly with independent pose measurements within jump shots (Spearman 0.32). The cohort over-represents misses. Box features are image-based proxies, not calibrated physical measurements.

The exploratory [round-3 seven-feature model](docs/h1_round3.md) also had an inconclusive test effect (−0.00080 Brier, 95% interval [−0.00254, +0.00079]). Added quality features did not improve on it. The [pose study](docs/h1_pose_round.md) evaluated 911 shots across 22 development games and found no detectable benefit; it had no test-split video. These checks leave the frozen result unchanged and retain the timing limitations above.

Accuracy uses a fixed 0.5 threshold. Only 29% of test shots went in and almost no prediction reaches 0.5, so every model scores about the same as calling every shot a miss (0.707). For this task Brier score and log loss are the more informative measures. The [reliability diagram](reports/basketevent_h1_accuracy/reliability.png) shows both XGBoost models stay close to calibrated across the range they predict.

[Full H1 results](docs/h1_results.md) · [Frozen protocol](docs/h1_test_protocol.md) · [Test metrics](reports/basketevent_h1_test/summary.json) · [Predictions](reports/basketevent_h1_test/test_predictions_seed_mean.csv) · [Effect estimates](reports/basketevent_h1_test/h1_effect_estimates.png) · [Accuracy and reliability](reports/basketevent_h1_accuracy/)

### H1 experiment index

The following index covers the numbered experiments in the [full H1 log](docs/h1_experiments.md), including unsuccessful approaches.

| # | Experiment | Stage |
| --- | --- | --- |
| 01 | [Original comparison on one validation split (runs 1 and 2)](docs/h1_experiments.md#1-original-comparison-on-one-validation-split-runs-1-and-2) | Development / measurement |
| 02 | [Dropping shots with no detected release (commit 40cd4fd)](docs/h1_experiments.md#2-dropping-shots-with-no-detected-release-commit-40cd4fd) | Development / measurement |
| 03 | [Camera perspective and two more defender features (commit a682b75)](docs/h1_experiments.md#3-camera-perspective-and-two-more-defender-features-commit-a682b75) | Development / measurement |
| 04 | [Blind review of the labels (25 clips)](docs/h1_experiments.md#4-blind-review-of-the-labels-25-clips) | Development / measurement |
| 05 | [Checking which baseline features are filled](docs/h1_experiments.md#5-checking-which-baseline-features-are-filled) | Development / measurement |
| 06 | [Box features alone](docs/h1_experiments.md#6-box-features-alone) | Development / measurement |
| 07 | [Dataset composition](docs/h1_experiments.md#7-dataset-composition) | Development / measurement |
| 08 | [Stronger tabular baseline (run 3)](docs/h1_experiments.md#8-stronger-tabular-baseline-run-3) | Development / measurement |
| 09 | [Jump shots only (run 3)](docs/h1_experiments.md#9-jump-shots-only-run-3) | Development / measurement |
| 10 | [Open-shot validity check](docs/h1_experiments.md#10-open-shot-validity-check) | Development / measurement |
| 11 | [Glitch filter for player boxes (cohort v4, run 4)](docs/h1_experiments.md#11-glitch-filter-for-player-boxes-cohort-v4-run-4) | Development / measurement |
| 12 | [Date-blocked cross-validation and a constrained model (primary test)](docs/h1_experiments.md#12-date-blocked-cross-validation-and-a-constrained-model-primary-test) | Development / measurement |
| 13 | [Defender features only](docs/h1_experiments.md#13-defender-features-only) | Development / measurement |
| 14 | [Feature ablation](docs/h1_experiments.md#14-feature-ablation) | Development / measurement |
| 15 | [Robustness checks](docs/h1_experiments.md#15-robustness-checks) | Development / measurement |
| 16 | [Blocked shots](docs/h1_experiments.md#16-blocked-shots) | Development / measurement |
| 17 | [CoTracker3 point tracking (pilot, 25 reviewed clips)](docs/h1_experiments.md#17-cotracker3-point-tracking-pilot-25-reviewed-clips) | Development / measurement |
| 18 | [YOLO pose wrists (pilot, 25 reviewed clips)](docs/h1_experiments.md#18-yolo-pose-wrists-pilot-25-reviewed-clips) | Development / measurement |
| 19 | [Looking for more data](docs/h1_experiments.md#19-looking-for-more-data) | Development / measurement |
| 20 | [Improvement round 1: measuring release height better](docs/h1_experiments.md#20-improvement-round-1-measuring-release-height-better) | Development / measurement |
| 21 | [Improvement round 2: more posture from the boxes](docs/h1_experiments.md#21-improvement-round-2-more-posture-from-the-boxes) | Development / measurement |
| 22 | [Rebuilt cohort and seed sensitivity](docs/h1_experiments.md#22-rebuilt-cohort-and-seed-sensitivity) | Development / measurement |
| 23 | [Measurement check against video](docs/h1_experiments.md#23-measurement-check-against-video) | Development / measurement |
| 24 | [Test split (scored once)](docs/h1_experiments.md#24-test-split-scored-once) | Frozen test |
| 25 | [What the box model learned (exploratory, after the test run)](docs/h1_experiments.md#25-what-the-box-model-learned-exploratory-after-the-test-run) | Exploratory follow-up |
| 26 | [Release-angle pilot (exploratory, after the test run)](docs/h1_experiments.md#26-release-angle-pilot-exploratory-after-the-test-run) | Exploratory follow-up |
| 27 | [Failure cases (exploratory, after the test run)](docs/h1_experiments.md#27-failure-cases-exploratory-after-the-test-run) | Exploratory follow-up |
| 28 | [Accuracy and reliability of the test predictions](docs/h1_experiments.md#28-accuracy-and-reliability-of-the-test-predictions) | Added metric (saved predictions) |

### H1 video pipeline and supporting studies

These separate reports document early feasibility work, annotation, and feature-quality checks; they are not additional confirmatory predictive tests.

| Study | Report |
| --- | --- |
| NBA video retrieval, BasketEvent pilot, YOLO11m/11x, CoTracker3 and visual audits | [Early experiment timeline (including failures)](docs/experiments/H1_EXPERIMENT_LOG.md) |
| Assisted annotation | [Guide](docs/experiments/h1_assisted_annotation_guide.md) |
| Automatic annotation iterations | [V1](docs/experiments/h1_auto_annotation_v1.md) · [V2](docs/experiments/h1_auto_annotation_v2.md) · [V3](docs/experiments/h1_auto_annotation_v3.md) · [Visual review](docs/experiments/h1_auto_annotation_visual_review_v1.md) |
| Manual event and video verification | [Workflow](docs/h1_manual_event_review_workflow.md) · [Feasibility audit](docs/h1_manual_video_feasibility_audit.md) · [Quality gate](docs/h1_video_verification_quality_gate.md) |
| Multi-game data expansion | [Report](docs/experiments/h1_multigame_dataset_expansion.md) |
| Point tracking and frame-by-frame audit | [Tracking guide](docs/experiments/h1_motion_tracking_guide.md) · [Visual audit V2](docs/experiments/h1_tracking_visual_audit_v2.md) |
| Camera-motion compensation (2- and 10-shot pilots) | [Pilot](docs/experiments/h1_camera_motion_pilot.md) · [Results](docs/experiments/h1_camera_motion_results.md) |
| Feature engineering rounds | [Protocols and results](docs/h1_improvement_round.md) |
| Independent YOLO / CoTracker3 measurement checks | [Protocol and results](docs/h1_measurement_check.md) |
| Release-angle measurement pilot (November 24) | [Report](docs/h1_release_angle_pilot.md) |
| Failure-case analysis (November 24) | [Report](docs/h1_failure_cases.md) · [Video review](reports/basketevent_h1_failure_cases/review.csv) |

The release-angle pilot measured 4,779 of 7,726 development shots and passed its three planned measurement checks (median image-based angle 47.1°, split-half Spearman 0.75). It is not a calibrated physical angle and has not been added to the frozen predictive model.

## H2 — Agentic AI

**Dataset:** Kaggle 2014–15 NBA shot logs. The frozen November 19, 2026 test used 100 held-out shots from 50 games, identical inputs for all models, and local Ollama `qwen3:4b-instruct`. Neither CV nor player-history features were included in this primary test.

### Held-out results

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | **0.2056** | **0.5990** | **0.7414** | **0.740** |
| Logistic regression | 0.2198 | 0.6299 | 0.6810 | 0.670 |
| Constant | 0.2448 | 0.6827 | 0.5000 | 0.580 |
| Multi-agent LLM | 0.2483 | 0.6821 | 0.6874 | 0.510 |
| Budget-matched single LLM | 0.2735 | 0.7451 | 0.6636 | 0.530 |
| One-call single LLM | 0.2931 | 0.7915 | 0.6537 | 0.440 |

Primary paired Brier difference (multi − budget-matched single): **−0.0252**, 95% game-bootstrap CI **[−0.0441, −0.0073]**. Both used three calls per shot. This supports the frozen H2 decision against the matched LLM control, but no LLM beat XGBoost. Later exploratory results suggest the benefit is largely model- and calibration-dependent.

**Replication (experiment 12):** the same frozen code, model and decision rule on 544 fresh Kaggle test shots from 136 games gave **−0.0135 [−0.0215, −0.0056]**, so the advantage **replicated**, at about half 02's size. Pooled with 02: −0.0152 [−0.0225, −0.0080]. Most of it is lower overprediction of makes (with means shifted to the make rate: −0.0027 [−0.0097, +0.0044]), and neither LLM beats the constant, logistic regression or XGBoost. [Replication results](experiments/h2/12_replication_of_02/README.md)

[Full H2 results](experiments/h2/02_final_test_100/README.md) · [Frozen protocol](experiments/h2/02_final_test_100/protocol.md) · [Metrics](experiments/h2/02_final_test_100/report/combined_metrics.csv) · [Predictions](experiments/h2/02_final_test_100/report/predictions.csv) · [Figures](experiments/h2/02_final_test_100/report/figures/)

### H2 experiment index

| # | Experiment | Status / finding |
| --- | --- | --- |
| 01 | [30-shot validation pilot](experiments/h2/01_validation_pilot_30/README.md) | Complete; no multi-agent advantage |
| 02 | [100-shot held-out test](experiments/h2/02_final_test_100/README.md) | Frozen primary test; multi-agent beats matched single LLM |
| 03 | Disagreement-aware aggregation: [4-shot pilot](experiments/h2/03_disagreement_aggregation/pilot_4_shots.md), [partial 10-shot run](experiments/h2/03_disagreement_aggregation/validation_10_partial.md) | Pilot complete; follow-up partial (7 matched shots); inconclusive |
| 04 | [Overconfidence: anchoring and recalibration](experiments/h2/04_brier_followup/README.md) | Complete, exploratory; calibration removes most multi-agent advantage |
| 05 | [Stronger model: GPT-6 Luna](experiments/h2/05_stronger_model/README.md) | Complete, exploratory; multi and single tie |
| 06 | [Shooter history and player-name contamination](experiments/h2/06_shooter_history/README.md) | Complete, exploratory; small history benefit, XGBoost remains best |
| 07 | [Prompt tuning, similar shots, and XGBoost as a tool](experiments/h2/07_prompt_tuning/README.md) | Complete, exploratory; 1,000 test shots, tool-assisted LLM ties XGBoost largely by copying it |
| 08 | [All four systems on the same H1 test shots](experiments/h2/08_unified_cv_comparison/README.md) | Complete, exploratory; 200 BasketEvent test shots; multi-agent does not beat the matched single LLM; LLMs overpredict makes |
| 09 | [Anchored multi-agent on fresh H1 test shots](experiments/h2/09_anchored_multi_agent/README.md) | Complete, exploratory; 400 test shots; base rates fix overprediction; multi = single; anchored single LLM ties XGBoost + boxes |
| 10 | [Matched inputs, with and without CV](experiments/h2/10_matched_feature_comparison/README.md) | Complete, exploratory; 500 test shots, 10 models, identical inputs within each condition; no detectable difference in any of 9 planned comparisons |
| 11 | [Player-skill retrieval](experiments/h2/11_player_skill_retrieval/README.md) | Complete, exploratory; 446 test shots; prior-season shooting and names produced no detectable difference in 5 planned comparisons |
| 12 | [Pre-registered replication of 02](experiments/h2/12_replication_of_02/README.md) | Complete, pre-registered; 544 fresh Kaggle test shots; multi-agent beats matched single LLM again (−0.0135 [−0.0215, −0.0056]), mostly through calibration; no LLM beats XGBoost |

[Complete H2 experiment directory and reproduction index](experiments/h2/README.md). Only experiment 02 determines the frozen H2 decision; experiment 12 is its pre-registered replication.

## Repository structure

| Path | Contents |
| --- | --- |
| [src/nba_shots/](src/nba_shots/) | Data processing, supervised models, vision, annotation, agents and evaluation |
| [configs/](configs/) | Dataset, feature and model configurations |
| [scripts/](scripts/) | Dataset collection, audits and H1 experiment runners |
| [docs/](docs/) | Research protocols, H1 reports and technical documentation |
| [reports/](reports/) | Baseline and H1 metrics, predictions, figures and experiment outputs |
| [experiments/h2/](experiments/h2/) | H2 protocols, scripts and results |
| [notebooks/](notebooks/) | Demo notebook |
| [tests/](tests/) | Automated tests |

## Setup and reproduction

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/). On macOS, install XGBoost's runtime with `brew install libomp`.

```bash
uv sync --frozen
uv run --frozen nba-shots baseline --output artifacts/baseline
```

The baseline command downloads the Kaggle shot logs and evaluates validation data only. Use a new output directory per run; add `--input /path/to/shot_logs.csv` for a local CSV.

For optional vision and agent dependencies:

```bash
uv sync --frozen --all-extras
uv run --frozen nba-shots --help
```

- [H1 reproduction instructions](docs/h1_results.md#reproduce) (BasketEvent collection requires Hugging Face authentication).
- [H2 reproduction instructions](experiments/h2/02_final_test_100/README.md#reproduction) (frozen H2 runner uses commit `64ee854`; later agent changes are not equivalent).
- [General experiment instructions](docs/experiments.md), including the video annotation tool.
- [Initial tabular baseline results](reports/day1.md) and [demo notebook](notebooks/demo.ipynb).

Keep whole games and dates together, fit preprocessing on training data only, and reserve test evaluation for frozen configurations. Raw data and many generated artifacts are ignored by Git; early pilot reports may rely on local outputs. H1 and H2 use different cohorts, so their absolute metrics should not be directly compared.

### Checks

```bash
uv run --frozen pytest -q
uv run --frozen ruff check src tests
uv run --frozen ruff format --check src tests
```

Use `uv run --frozen --all-extras pytest -q` to include optional integration tests.

### Repository integrity checks

Run the offline repository integrity checker to verify required research artifacts and supported local Markdown links:

```bash
python tools/check_repository_integrity.py
```

Run its dedicated regression tests:

```bash
python -m pytest tests/test_repository_integrity.py -q
```

The checker validates committed documentation and selected H1/H2 result artifacts. It does not check external websites, reproduce experimental results, or verify every Markdown syntax variant.

These checks also run automatically through [GitHub Actions](.github/workflows/repository-integrity.yml) on pull requests and pushes to `main`. The workflow requires no NBA datasets, API credentials, GPU, or LLM service.

## Additional documentation

**Project planning:** [Project requirements](docs/PRD.md) · [Technical specification](docs/SPEC.md) · [Roadmap](docs/roadmap.md)

**Research completion:** [Proposal completion audit](docs/proposal_completion_audit.md) · [Research-claim audit](docs/final_research_claim_audit.md)

**Reproducibility and demonstration:** [Reproducibility audit](docs/final_reproducibility_audit.md) · [Demo-readiness guide](docs/final_demo_readiness.md) · [Troubleshooting](docs/troubleshooting.md)
