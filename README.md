# NBA Shot Prediction with Computer Vision and Agentic AI

Our CMSC473 project asks whether computer vision and agentic AI can help predict NBA shot
success. Traditional NBA statistics capture factors like shot distance, defender proximity,
and player history, but leave out much of the shooting motion. We test whether video features
and specialized LLM agents add useful information.

As we described in our proposal, shots are random by nature. Our goal is to produce
better-calibrated shot success probabilities.

## Research questions and results

We separate the computer vision and agentic AI questions so we can see what each contributes.

| Question | What we found |
| --- | --- |
| **H1:** Do computer-vision features help XGBoost predict shot success better than traditional NBA statistics alone? | The video-box features slightly lowered Brier score, but the test interval includes zero. We cannot conclude that they improve predictions. |
| **H2:** Given the same information and features, does a multi-agent LLM pipeline do better than a single LLM? | Multi-agent beat the single LLM with the same call budget in the frozen small-model test and its replication. XGBoost did better than all LLMs. Stronger-model and calibration follow-ups limit how broadly the advantage applies. |

Both primary experiments are complete. Experiment 12 repeats the frozen H2 setup on new test
shots. Other follow-ups explore new ideas using games that have already been evaluated.

## H1 — Computer vision

We compared XGBoost with and without nine measurements from BasketEvent's player and ball
tracking boxes. The test covered **1,546 jump shots across 34 later games**.

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.2010 | 0.5904 | 0.6048 | 0.707 |
| XGBoost + CV boxes | 0.2003 | 0.5888 | 0.6089 | 0.708 |

The Brier difference was **−0.00067**, with a 95% interval of **[−0.00237, +0.00096]**.
Release height explains much of the small gain, but agrees only weakly with pose measurements
within jump shots. The boxes give us image-based estimates of shooting motion and defense;
they are not calibrated physical measurements.

The frozen model also uses information after release. Later studies remove two features
that explicitly use future frames, but release selection and box filtering still look ahead.
See the [timing limitations](docs/h1_results.md#timing-and-preprocessing-limitations).
Development cross-validation also needs a check of how player history is built across folds.

[Full results and figures](docs/h1_results.md) · [Experiment log](docs/h1_experiments.md) ·
[Frozen protocol](docs/h1_test_protocol.md) · [Pose study](docs/h1_pose_round.md) ·
[Follow-up tuning](docs/h1_round3.md)

## H2 — Agentic AI

We compared specialized LLM agents with one LLM given the same inputs and number of calls.
The frozen test used **100 Kaggle shots across 50 games**.

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.2056 | 0.5990 | 0.7414 | 0.740 |
| Multi-agent LLM | 0.2483 | 0.6821 | 0.6874 | 0.510 |
| Single LLM, same call budget | 0.2735 | 0.7451 | 0.6636 | 0.530 |

Multi-agent lowered Brier by **0.0252** compared with the single LLM
(95% interval **[−0.0441, −0.0073]**). This supports H2 for that setup, but XGBoost remained
better. Stronger models, better calibration, and later comparisons limit how broadly we can
apply the multi-agent result.

**Replication (experiment 12):** the same frozen code, model and decision rule on 544 fresh Kaggle test shots from 136 games gave **−0.0135 [−0.0215, −0.0056]**, so the advantage **replicated**, at about half 02's size. Pooled with 02: −0.0152 [−0.0225, −0.0080]. Most of it is lower overprediction of makes (with means shifted to the make rate: −0.0027 [−0.0097, +0.0044]), and neither LLM beats the constant, logistic regression or XGBoost. [Replication results](experiments/h2/12_replication_of_02/README.md)

[Full frozen results](experiments/h2/02_final_test_100/README.md) ·
[All H2 experiments and reproduction commands](experiments/h2/README.md)

### Follow-ups

[Experiment 10](experiments/h2/10_matched_feature_comparison/README.md) compares XGBoost,
a single LLM, and multiple agents with and without CV features on the same 500 shots, with
the same predictor information. [Experiment 11](experiments/h2/11_player_skill_retrieval/README.md)
adds prior-season shooting statistics and player names on 446 shots. Neither found a detectable
difference in its planned comparisons. That does not prove the models are equivalent.

These studies reuse H1 test games and remain exploratory. The original H1 and H2 studies use
different datasets, so their scores should be compared within each study.

On BARD development games, experiment 13 used 118 verified release clips to test whether
pre-release tags improve XGBoost. The multi-agent variant lowered Brier by 0.000309
over the calibrated baseline, with a 95% interval spanning zero. The baseline predicted
one probability for all shots. The reserved games stayed unopened.
[Pre-release video experiment](experiments/h2/13_prerelease_video_tags/README.md)

## Setup and reproduction

Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run the commands from the repository root in a full Git clone. The replication tests
read a frozen commit from Git history. On macOS, install OpenMP with `brew install libomp`.
On Ubuntu 24.04, install `libgomp1` for XGBoost and `libgl1` and `libglib2.0-0t64` for the
vision extras. On Windows, use the Ubuntu instructions in WSL for the Bash-based workflows.
The checkout defaults to Python 3.11. To choose Python 3.12, run `export UV_PYTHON=3.12`
in the same Bash or Zsh session before running uv.

### Run the tabular baseline

```bash
uv sync --locked
uv run --no-sync nba-shots --help
uv run --no-sync nba-shots baseline --output artifacts/baseline
```

This downloads the Kaggle shot logs, fits three baselines, and scores validation data.
Use a fresh output folder for each run. Add `--input path/to/shot_logs.csv` to use a local CSV
without making a download request. Run `nba-shots baseline --help` through uv for the options.

| Output | What to look for |
| --- | --- |
| `prepared/shots.parquet` | Normalized shot records with game-disjoint chronological splits |
| `prepared/audit.json` and `prepared/splits.json` | Input checks and split assignments |
| `models/validation_metrics.csv` | Validation metrics for the constant, logistic regression, and XGBoost baselines |
| `models/validation_predictions.csv` | Actual outcomes and per-model shot probabilities on validation |
| `models/run.json` | Run metadata and input provenance |

### Reproduce a vision or agent experiment

For vision and LLM dependencies:

```bash
uv sync --locked --all-extras
```

You can also select one feature with `--extra vision` or `--extra agents`.
Follow the study-specific instructions to reproduce [H1](docs/h1_results.md#reproduce) or
[H2](experiments/h2/02_final_test_100/README.md#reproduction). H1 needs Hugging Face access;
frozen H2 uses code pinned at `64ee854`. Later agent code changes the experiment.
The [experiment guide](docs/experiments.md) covers the general workflow.
A full reproduction from raw data has not been independently verified.

### Validate the repository

```bash
uv sync --locked --all-extras
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv run --no-sync python tools/check_repository_integrity.py
uv run --no-sync python -m nba_shots.frozen_metrics_verification
```

Pytest discovers the main suite and the experiment-local tests. It uses synthetic fixtures,
mocked providers, and checked-in artifacts. The annotation integration test needs permission
to bind a loopback socket. The GitHub Actions workflow runs the suite on Linux and macOS with
both Python versions. [Validation workflow](.github/workflows/repository-integrity.yml)

See [troubleshooting](docs/troubleshooting.md) if Python cannot find `nba_shots`.
The integrity checker validates required saved results and supported local Markdown links.
The frozen-metrics verifier recomputes the primary H1 and H2 scores from saved predictions.

## Repository structure

| Path | What is here |
| --- | --- |
| [src/nba_shots/](src/nba_shots/) | Data preparation, models, video tools, agents, and evaluation |
| [configs/](configs/) | Data, feature, and model settings |
| [scripts/](scripts/) | Data collection, checks, and experiment runners |
| [docs/](docs/) | Study plans, results, and technical details |
| [reports/](reports/) | Saved metrics, predictions, and figures |
| [experiments/h2/](experiments/h2/) | H2 experiments, scripts, and results |
| [notebooks/](notebooks/) | Demo notebook |
| [tests/](tests/) | Automated checks |
| [tools/](tools/) | Repository and annotation review utilities |

Raw data and many generated files are ignored by Git. Some early pilot reports depend on local files.

For extensions, keep the CLI focused on parsing arguments and routing work. Put reusable
preparation, feature extraction, model, and scoring code in the matching `nba_shots` module.
Keep study-specific inputs and orchestration in the experiment directory. Use a module
docstring to describe each Python file's role, with invocation and prerequisites for scripts.
Add comments where the data contract, timing boundary, or leakage safeguard needs context.

## Additional documentation

- [User guide](docs/USER_GUIDE.md): install, command reference, configuration, testing and how to extend the code.
- [Project goals](docs/PRD.md), [technical reference](docs/SPEC.md), and [remaining work](docs/roadmap.md).
- [What we completed from the proposal](docs/proposal_completion_audit.md) and [what the results support](docs/final_research_claim_audit.md).
- [Reproduction checks](docs/final_reproducibility_audit.md) and [demo guide](docs/final_demo_readiness.md).
- [Initial baseline results](reports/day1.md) and [demo notebook](notebooks/demo.ipynb).
  The notebook needs local baseline files; its execution has not been independently verified.
