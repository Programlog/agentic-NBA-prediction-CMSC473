# User Guide

This guide explains how to install, run, test and extend the `nba-shots` code. For the research
questions and results, see the [README](../README.md). For the full video and LLM workflow,
see the [experiment guide](experiments.md).

## 1. What the code does

`nba-shots` estimates the probability that an NBA shot goes in. Each experiment compares
models on exactly the same shots:

- **Tabular baselines:** a constant rate, logistic regression and XGBoost on shot-log features.
- **Vision features (H1):** XGBoost with release-time features from player and ball boxes
  (BasketEvent) or from YOLO pose.
- **LLM agents (H2):** one local LLM call compared with a multi-agent CrewAI panel.

The code is one Python package (`src/nba_shots/`) behind one command, `nba-shots`. Each
subcommand is one pipeline stage. Stages share data only through files in a run directory, so
you can rerun and inspect any stage on its own.

## 2. Install

You need Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
On macOS, also run `brew install libomp`, which XGBoost needs.

```bash
uv sync --locked               # core: data, models, evaluation, reports
uv sync --locked --all-extras  # adds vision (YOLO, OpenCV, nba_api, Hugging Face) and agents (CrewAI)
uv run nba-shots --help
```

If Python reports `ModuleNotFoundError: nba_shots`, see [troubleshooting](troubleshooting.md).

## 3. Quick start

```bash
uv run nba-shots baseline --output artifacts/baseline
```

This command downloads the Kaggle 2014-15 shot logs and splits games by date into
train/validation/test. It then fits the three baselines and scores only the validation split.
To skip the download, add `--input path/to/shot_logs.csv`. The main outputs are:

| File | Contents |
| --- | --- |
| `prepared/shots.parquet` | One row per shot, with features, label and `split` |
| `prepared/audit.json`, `prepared/splits.json` | Input checks; the games in each split |
| `models/<model>.joblib` | Fitted pipelines (preprocessing included) |
| `models/validation_predictions.csv` | One row per shot and model (format in section 6) |
| `models/validation_metrics.csv` | Brier score, log loss, ROC AUC and accuracy per model |
| `models/run.json` | Configuration, package versions, git commit and input hashes |

## 4. Command reference

Run `uv run nba-shots <command> --help` for every option. Each command prints a JSON summary
when it finishes. Expected failures, such as a missing file or a used output folder, print one
`Error:` line and exit with status 1.

### Kaggle data and tabular models (core install)

| Command | What it does | Key options |
| --- | --- | --- |
| `download` | Fetch `shot_logs.csv`, recording its source and hash | `--output` |
| `prepare` | Normalize the CSV and assign chronological splits | `--input`, `--output`, `--config` |
| `baseline` | `download` + `prepare` + `train` in one step | `--input`, `--output`, `--config` |
| `train` | Fit on train, score validation | `--shots`, `--output`, `--cv` (extra features) |
| `cross-validate` | Score train+validation with date-blocked folds | `--folds`, `--forward`, `--cv` |
| `evaluate` | Score saved models without refitting | `--run`, `--shots`, `--split`, `--final` |
| `compare` | Paired, game-clustered bootstrap of the Brier difference between two models | `--predictions`, `--baseline`, `--candidate` |
| `report` | Combine prediction files into `report.md` | `--predictions`, `--selection` |

### Video cohort and pose features (`vision` extra)

| Command | What it does |
| --- | --- |
| `collect-recent` | Cache one season of NBA shot-chart records |
| `make-manifest` | Choose games and shots by seeded hash, never by outcome |
| `prepare-cohort` | Register the chosen shots and freeze their splits |
| `fetch-videos` | Download clips and log every failure |
| `annotate` | Open the local annotation web app (http://127.0.0.1:8765) |
| `extract-cv` | YOLO pose on the single annotated release frame |
| `collect-basketevent`, `prepare-basketevent` | Build the H1 BasketEvent cohort and its box features |

### Release-frame audit (`vision` extra)

Run these steps in order: `sample-release-audit`, `release-review-frames`,
`freeze-release-references`, `unblind-release-audit`, `score-release-audit`. Each human
reference is frozen before the detector output is shown. See [release_audit.md](release_audit.md).

### LLM agents (`agents` extra and a local [Ollama](https://ollama.com) server)

| Command | What it does |
| --- | --- |
| `predict-llm` | Run the single-call and multi-agent conditions on a sample of shots |

Helper modules check a run before and after it:

```bash
uv run python -m nba_shots.experiment_preflight --shots S --output OUT --limit 30 --games 10  # before: writes nothing
uv run nba-shots predict-llm --shots S --output OUT --limit 30 --games 10
uv run python -m nba_shots.experiment_validation OUT          # traces, cache and cost accounting
uv run python -m nba_shots.experiment_acceptance OUT --shots 30 --games 10
uv run python -m nba_shots.experiment_summary --run OUT --output OUT_SUMMARY
```

### Other module commands

| Command | What it does |
| --- | --- |
| `python -m nba_shots.feature_importance` | Permutation importance for a saved XGBoost model |
| `python -m nba_shots.sampling` | Write an outcome-blind shot selection for LLM evaluation |
| `python -m nba_shots.release_diagnostics` | Explain release-detector outcomes clip by clip |
| `python -m nba_shots.frozen_metrics_verification` | Recompute the published H1/H2 metrics |
| `python -m nba_shots.h1_motion_tracker`, `h1_camera_motion`, `h1_track_visualizer` | Exploratory CoTracker3 motion tools |

## 5. Configuration

The files in [configs/](../configs/) are *partial overrides* of `DEFAULT_CONFIG` in
`src/nba_shots/common.py`. Any key you leave out keeps its default. The keys inside `xgboost`
are merged one by one, so you can change one hyperparameter. An unknown key, or a feature
outside the allowlists, stops the run immediately.

```json
{"include_player_history": true, "xgboost": {"n_estimators": 500}}
```

| Key | Meaning |
| --- | --- |
| `train_fraction`, `validation_fraction` | Share of games in each chronological split (the rest is test) |
| `numeric_features`, `categorical_features` | Base model inputs (tabular or shot-chart features only) |
| `include_player_history` | Add the shooter's prior make rate from strictly earlier dates |
| `extra_features` | Use only this subset of the pose or box features with `--cv` |
| `shot_families` | Train and score only these shot types (e.g. `["jump"]`) |
| `exclude_blocked` | Drop blocked shots |
| `xgboost` | XGBoost hyperparameters |
| `seed` | Random seed for all models |

## 6. Prediction file format

Every model writes the same columns, so `compare` and `report` work with any model:

| Column | Meaning |
| --- | --- |
| `shot_id`, `game_id`, `cohort`, `split` | Which shot this is, and where it belongs |
| `model` | Model or LLM condition name |
| `y_true` | 1 = made, 0 = missed |
| `p_make` | Predicted make probability, or empty when the prediction failed |
| `status` (optional) | `ok` or `error`. Failures count against coverage and are never scored. |

## 7. Rules the code enforces

These rules protect the experiments. The code refuses to break them:

- **Test split is opt-in.** You must add `--final` to score test data. Use validation or
  cross-validation during development.
- **New output folder for every run.** A command stops if its output folder is not empty, so
  a frozen split or a finished run cannot be overwritten.
- **Failures stay visible.** Missing clips, undetected releases and failed LLM calls stay in
  the tables as failures. The code never drops or fills them in silently.
- **Release-time features only.** Vision features read frames up to and including the release,
  never later frames or outcomes.
- **Hash-pinned files.** `src/nba_shots/agents.py`, `basketevent.py`, `release_audit.py` and
  every file under `experiments/` have SHA-256 hashes stored in committed results. Changing even
  a comment breaks that provenance, so leave them untouched. To change one of them, start a new
  preregistered round (see `docs/h1_improvement_round.md`).

## 8. Repository layout

| Path | Role |
| --- | --- |
| `src/nba_shots/` | The package: one module per stage (see the table below) |
| `tools/` | Reusable review and integrity utilities (`python tools/<name>.py --help`) |
| `scripts/` | One-off research scripts for specific H1 rounds. Each header explains how to run it. |
| `experiments/h2/NN_*/` | Self-contained, frozen H2 studies, each with a README and a protocol |
| `configs/` | Configuration overrides (section 5) |
| `tests/` | Unit tests, one file per module or script; `conftest.py` has shared fixtures |
| `docs/`, `reports/` | Plans, logs and committed results |

| Module | Responsibility |
| --- | --- |
| `cli.py` | Argument parsing and routing only |
| `common.py` | Default config, feature allowlists, shared helpers |
| `data.py` | Kaggle ingestion, chronological splits, player history |
| `models.py` | Baseline pipelines, training, cross-validation, evaluation |
| `evaluation.py` | Metrics, calibration plots, paired bootstrap |
| `report.py` | Markdown report from saved predictions |
| `vision.py`, `annotate.py` | Video cohort, annotation app, pose features |
| `basketevent.py` | BasketEvent release detection and box features (frozen) |
| `agents.py` | Ollama/CrewAI LLM conditions (frozen) |
| `release_audit.py`, `release_diagnostics.py` | Release-frame audit and diagnostics |
| `experiment_*.py`, `sampling.py` | Checks before and after an LLM run |

## 9. Testing

```bash
uv sync --locked --all-extras
uv run python -m pytest -q                            # whole suite (about 30 s)
uv run python -m pytest tests/test_models.py -q       # one file
uv run python -m pytest tests/test_cli.py::test_execute_rejects_unknown_command
uv run ruff check && uv run ruff format --check       # style; line length 100
uv run python tools/check_repository_integrity.py     # docs links and required artifacts
```

Use `python -m pytest`, not bare `pytest`, because some tests import `scripts.<name>` or
`tools.<name>` from the repository root. The tests use small synthetic data, fake models and
fake network clients. They never download data, call an LLM or need a GPU. GitHub Actions runs
the suite on Linux and macOS with Python 3.11 and 3.12.

Every package module and tool is covered by a test file, and so is each research script that can
be imported without data. For example, `src/nba_shots/report.py` is tested by
`tests/test_report.py`, and `scripts/h1_explain.py` by `tests/test_h1_explain.py`. Each test
checks one behavior, for example "baseline refuses a non-empty output folder". A few tests,
such as the first one in `tests/test_cli.py`, run a whole command on synthetic data.

## 10. Extending the code

| To add... | Do this |
| --- | --- |
| A feature | Add its name to the right set in `common.py` (`TABULAR_FEATURES`, `BOX_FEATURES`, ...). Compute it from release-time data only. Do not add it to `ALLOWED_FEATURES` unless the LLM should see it, because that changes the H2 prompts. |
| A model | Add a branch to `models.make_pipeline` and the name to the model lists in `train_baselines` and `cross_validate`. It then writes the shared prediction format automatically. |
| A CLI command | Add the arguments in the matching `_add_*_commands` function in `cli.py`, write a `_run_<name>(args)` handler, and register it in `HANDLERS`. Keep the work in a stage module; the handler should only parse and route. `tests/test_cli.py` fails if a command has no handler. |
| A model pair in reports | Append `(baseline, candidate)` to `report.COMPARISON_PAIRS`. |
| A new experiment round | Write the plan and decision rule in `docs/` before running it. Use new output folders, and log every result in `docs/h1_experiments.md`. |
