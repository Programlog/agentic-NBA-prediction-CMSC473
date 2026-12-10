# NBA Shot Prediction with Computer Vision and Agentic AI

A CMSC473 project that asks whether **video features** or **LLM agents** improve NBA
shot-make probabilities over standard statistics. Shots are random by nature, so the goal is
better-calibrated probabilities, not perfect predictions.

**Bottom line:**

- **H1 (vision):** video-box features gave a tiny, inconclusive gain for XGBoost.
- **H2 (agents):** a multi-agent LLM beat a single LLM with the same call budget, and this
  replicated. XGBoost still beat every LLM.

## Results at a glance

**Brier score** is the mean squared error of the probabilities: lower is better. A
difference whose 95% interval includes zero is not a reliable improvement.

| Question | Test set | Brier difference (95% interval) | Verdict |
| --- | --- | --- | --- |
| **H1:** Do CV features help XGBoost? | 1,546 jump shots, 34 later games | −0.00067 [−0.00237, +0.00096] | Not shown |
| **H2:** Is multi-agent better than single LLM? | 100 Kaggle shots, 50 games | −0.0252 [−0.0441, −0.0073] | Supported for this setup |
| **H2 replication** (experiment 12) | 544 new shots, 136 games | −0.0135 [−0.0215, −0.0056] | Replicated, about half the size |

## H1: Computer vision

XGBoost with and without nine measurements from BasketEvent's player and ball boxes:

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.2010 | 0.5904 | 0.6048 | 0.707 |
| XGBoost + CV boxes | 0.2003 | 0.5888 | 0.6089 | 0.708 |

Limits to keep in mind:

- Release height explains much of the small gain, but agrees only weakly with pose
  measurements within jump shots.
- Box features are image-based estimates, not calibrated physical measurements.
- The frozen model uses some information from after release. Later studies remove two
  look-ahead features, but release selection and box filtering still look ahead
  ([timing limitations](docs/h1_results.md#timing-and-preprocessing-limitations)).
- How player history is built across development folds still needs a check.

More: [results and figures](docs/h1_results.md) · [experiment log](docs/h1_experiments.md) ·
[frozen protocol](docs/h1_test_protocol.md) · [pose study](docs/h1_pose_round.md) ·
[follow-up tuning](docs/h1_round3.md)

## H2: Agentic AI

Specialized LLM agents against one LLM with the same inputs and number of calls:

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.2056 | 0.5990 | 0.7414 | 0.740 |
| Multi-agent LLM | 0.2483 | 0.6821 | 0.6874 | 0.510 |
| Single LLM, same call budget | 0.2735 | 0.7451 | 0.6636 | 0.530 |

**Replication (experiment 12)** used the same frozen code, model and decision rule:

- Pooled with the original test: −0.0152 [−0.0225, −0.0080].
- Most of the gain is that multi-agent overpredicts makes less. With both models' means
  shifted to the make rate, the difference is −0.0027 [−0.0097, +0.0044].
- Neither LLM beats the constant, logistic regression or XGBoost baselines.

Stronger models, better calibration and later comparisons limit how far the multi-agent
result generalizes.

More: [frozen results](experiments/h2/02_final_test_100/README.md) ·
[replication](experiments/h2/12_replication_of_02/README.md) ·
[all H2 experiments and commands](experiments/h2/README.md)

### Follow-up studies (exploratory)

| Study | What it tested | Result |
| --- | --- | --- |
| [Experiment 10](experiments/h2/10_matched_feature_comparison/README.md) | XGBoost, single LLM and multi-agent, with and without CV, on the same 500 shots | No detectable difference |
| [Experiment 11](experiments/h2/11_player_skill_retrieval/README.md) | Adding prior-season stats and player names, 446 shots | No detectable difference |
| [Experiment 13](experiments/h2/13_prerelease_video_tags/README.md) | Pre-release video tags for XGBoost, 118 verified BARD development clips | Multi-agent tags: −0.000309 vs a calibrated baseline that gave every shot the same probability; interval spans zero. Reserved games unopened |

"No detectable difference" does not prove the models are equal. Experiments 10 and 11 reuse
H1 test games. H1 and H2 use different datasets, so compare scores only within a study.

## Setup and reproduction

**You need:** Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/),
and a full Git clone (the replication tests read a frozen commit). Run commands from the
repository root.

| Platform | Extra setup |
| --- | --- |
| macOS | `brew install libomp` (for XGBoost) |
| Ubuntu 24.04 | `libgomp1`; for vision extras also `libgl1` and `libglib2.0-0t64` |
| Windows | Use the Ubuntu steps inside WSL |

Python 3.11 is the default. For 3.12, run `export UV_PYTHON=3.12` first.

### Run the tabular baseline

```bash
uv sync --locked
uv run --no-sync nba-shots baseline --output artifacts/baseline
```

This downloads the Kaggle shot logs, fits three baselines and scores the validation split.
Use a new output folder for every run. To use a local CSV, add `--input path/to/shot_logs.csv`.

| Output | Contents |
| --- | --- |
| `prepared/shots.parquet` | Cleaned shots with game-disjoint, chronological splits |
| `prepared/audit.json`, `prepared/splits.json` | Input checks and split assignments |
| `models/validation_metrics.csv` | Metrics for the constant, logistic regression and XGBoost models |
| `models/validation_predictions.csv` | Outcome and predicted probability per shot and model |
| `models/run.json` | Run metadata and input provenance |

### Reproduce a vision or agent study

```bash
uv sync --locked --all-extras   # or --extra vision / --extra agents
```

- **H1:** follow [its reproduction steps](docs/h1_results.md#reproduce). Needs Hugging Face access.
- **H2:** follow [its reproduction steps](experiments/h2/02_final_test_100/README.md#reproduction).
  Uses code pinned at `64ee854`; later agent code changes the experiment.
- **General workflow:** the [experiment guide](docs/experiments.md).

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

- Tests use synthetic data, mocked providers and checked-in artifacts. One annotation test
  needs to bind a local (loopback) socket.
- The integrity checker confirms required results exist and local Markdown links work.
- The frozen-metrics verifier recomputes the main H1 and H2 scores from saved predictions.
- [GitHub Actions](.github/workflows/repository-integrity.yml) runs all of this on Linux and
  macOS with both Python versions.

If Python cannot find `nba_shots`, see [troubleshooting](docs/troubleshooting.md).

## Repository structure

| Path | Contents |
| --- | --- |
| [src/nba_shots/](src/nba_shots/) | Data preparation, models, video tools, agents and evaluation |
| [configs/](configs/) | Data, feature and model settings |
| [scripts/](scripts/) | One-off data collection, checks and experiment runners |
| [tools/](tools/) | Repository and annotation review utilities |
| [experiments/h2/](experiments/h2/) | H2 experiments, scripts and results |
| [docs/](docs/) | Study plans, results and technical details |
| [reports/](reports/) | Saved metrics, predictions and figures |
| [notebooks/](notebooks/) | Demo notebook |
| [tests/](tests/) | Automated checks |

Raw data and most generated files are not in Git. Some early pilot reports depend on local
files. To extend the code, see the [user guide](docs/USER_GUIDE.md#10-extending-the-code).

## More documentation

- [User guide](docs/USER_GUIDE.md): install, commands, configuration, testing and extending.
- [Annotated proposal (PDF)](docs/proposal_annotated.pdf), [project goals](docs/PRD.md), [technical reference](docs/SPEC.md),
  [remaining work](docs/roadmap.md).
- [Proposal completion](docs/proposal_completion_audit.md) and
  [what the results support](docs/final_research_claim_audit.md).
- [Reproduction checks](docs/final_reproducibility_audit.md) and
  [demo guide](docs/final_demo_readiness.md).
- [Initial baseline results](reports/day1.md) and [demo notebook](notebooks/demo.ipynb). The
  notebook needs local baseline files, and its run has not been independently verified.
