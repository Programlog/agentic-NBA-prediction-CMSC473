# User Guide

How to install, run, test and extend `nba-shots`. For research results, see the
[README](../README.md). For the full video and LLM workflow, see the
[experiment guide](experiments.md).

## 1. What the code does

`nba-shots` predicts the probability that an NBA shot goes in. Every experiment compares models
on exactly the same shots:

| Model family | Inputs |
| --- | --- |
| Tabular baselines | Constant rate, logistic regression and XGBoost on shot-log features |
| Vision (H1) | XGBoost plus release-time features from player/ball boxes or YOLO pose |
| LLM agents (H2) | One local LLM call vs a multi-agent CrewAI panel |

The code is one package (`src/nba_shots/`) behind one command, `nba-shots`. Each subcommand is
one pipeline stage. Stages pass data only through files in a run folder, so you can rerun or
inspect any stage on its own.

## 2. Install

You need Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
On macOS, also run `brew install libomp` (XGBoost needs it).

```bash
uv sync --locked               # core: data, models, evaluation, reports
uv sync --locked --all-extras  # + vision (YOLO, OpenCV, nba_api, Hugging Face) and agents (CrewAI)
uv run nba-shots --help
```

`ModuleNotFoundError: nba_shots`? See [troubleshooting](troubleshooting.md).

## 3. Quick start

```bash
uv run nba-shots baseline --output artifacts/baseline
```

This downloads the Kaggle 2014-15 shot logs, splits games by date into train/validation/test,
fits three baselines and scores **only** the validation split. Add `--input shot_logs.csv` to
skip the download.

| File | Contents |
| --- | --- |
| `prepared/shots.parquet` | One row per shot: features, label and `split` |
| `prepared/audit.json`, `prepared/splits.json` | Input checks; the games in each split |
| `models/<model>.joblib` | Fitted pipelines, preprocessing included |
| `models/validation_predictions.csv` | One row per shot and model ([format](#6-prediction-file-format)) |
| `models/validation_metrics.csv` | Brier score, log loss, ROC AUC and accuracy per model |
| `models/run.json` | Config, package versions, git commit and input hashes |

## 4. Command reference

Run `uv run nba-shots <command> --help` for all options. Each command prints a JSON summary.
Expected failures (missing file, used output folder) print one `Error:` line and exit with 1.

### Kaggle data and tabular models (core install)

| Command | What it does | Key options |
| --- | --- | --- |
| `download` | Fetch `shot_logs.csv` and record its source and hash | `--output` |
| `prepare` | Clean the CSV and assign chronological splits | `--input`, `--output`, `--config` |
| `baseline` | `download` + `prepare` + `train` | `--input`, `--output`, `--config` |
| `train` | Fit on train, score validation | `--shots`, `--output`, `--cv` |
| `cross-validate` | Date-blocked folds over train+validation | `--folds`, `--forward`, `--cv` |
| `evaluate` | Score saved models without refitting | `--run`, `--shots`, `--split`, `--final` |
| `compare` | Paired bootstrap of the Brier difference, resampling whole games | `--predictions`, `--baseline`, `--candidate` |
| `report` | Combine prediction files into `report.md` | `--predictions`, `--selection` |

`--cv` adds an extra feature table (pose or box features) and trains an extra model on it.

### Video cohort and pose (`vision` extra)

| Command | What it does |
| --- | --- |
| `collect-recent` | Cache one season of NBA shot-chart records |
| `make-manifest` | Pick games and shots by seeded hash, never by outcome |
| `prepare-cohort` | Register the picked shots and freeze their splits |
| `fetch-videos` | Download clips and log every failure |
| `annotate` | Local annotation web app at http://127.0.0.1:8765 |
| `extract-cv` | YOLO pose on the single annotated release frame |
| `collect-basketevent`, `prepare-basketevent` | Build the H1 BasketEvent cohort and box features |

### Release-frame audit (`vision` extra)

Run in order: `sample-release-audit` → `release-review-frames` → `freeze-release-references`
→ `unblind-release-audit` → `score-release-audit`. Human answers are frozen before the
detector's output is shown. Details: [release_audit.md](release_audit.md).

### LLM agents (`agents` extra + local [Ollama](https://ollama.com))

`predict-llm` runs the single-call and multi-agent conditions. Helper modules check a run
before and after:

```bash
uv run python -m nba_shots.experiment_preflight --shots S --output OUT --limit 30 --games 10  # writes nothing
uv run nba-shots predict-llm --shots S --output OUT --limit 30 --games 10
uv run python -m nba_shots.experiment_validation OUT          # traces, cache, cost accounting
uv run python -m nba_shots.experiment_acceptance OUT --shots 30 --games 10
uv run python -m nba_shots.experiment_summary --run OUT --output OUT_SUMMARY
```

### Other module commands

| Command | What it does |
| --- | --- |
| `python -m nba_shots.feature_importance` | Permutation importance for a saved XGBoost model |
| `python -m nba_shots.sampling` | Outcome-blind shot selection for LLM evaluation |
| `python -m nba_shots.release_diagnostics` | Explain release-detector results clip by clip |
| `python -m nba_shots.frozen_metrics_verification` | Recompute the published H1/H2 metrics |
| `python -m nba_shots.h1_motion_tracker` (also `h1_camera_motion`, `h1_track_visualizer`) | Exploratory CoTracker3 motion tools |

## 5. Configuration

Files in [configs/](../configs/) only list what they change from `DEFAULT_CONFIG` in
`src/nba_shots/common.py`. Keys inside `xgboost` merge one by one, so you can change a single
hyperparameter. An unknown key, or a feature outside the allowlists, stops the run.

```json
{"include_player_history": true, "xgboost": {"n_estimators": 500}}
```

| Key | Meaning |
| --- | --- |
| `train_fraction`, `validation_fraction` | Share of games per chronological split (rest is test) |
| `numeric_features`, `categorical_features` | Base model inputs (tabular or shot-chart only) |
| `include_player_history` | Add the shooter's make rate from strictly earlier dates |
| `extra_features` | Use only this subset of pose/box features with `--cv` |
| `shot_families` | Only these shot types, e.g. `["jump"]` |
| `exclude_blocked` | Drop blocked shots |
| `xgboost` | XGBoost hyperparameters |
| `seed` | Random seed for all models |

## 6. Prediction file format

Every model writes the same columns, so `compare` and `report` accept any model:

| Column | Meaning |
| --- | --- |
| `shot_id`, `game_id`, `cohort`, `split` | Which shot, and where it belongs |
| `model` | Model or LLM condition name |
| `y_true` | 1 = made, 0 = missed |
| `p_make` | Predicted make probability; empty if the prediction failed |
| `status` (optional) | `ok` or `error`. Failures count against coverage and are never scored. |

## 7. Rules the code enforces

| Rule | Why |
| --- | --- |
| Scoring the test split needs `--final` | Keeps test data unseen during development |
| Output folder must be new or empty | Finished runs and frozen splits can't be overwritten |
| Failures stay in the tables | Dropping missing clips or failed calls could leak the outcome |
| Vision features use frames up to release only | No look-ahead to the ball's flight or result |
| Hash-pinned files stay byte-identical | Their SHA-256 hashes are stored in committed results |

The hash-pinned files are `src/nba_shots/agents.py`, `basketevent.py`, `release_audit.py` and
every file under `experiments/`. Even a comment change breaks provenance. To change one, start a
new preregistered round (see `docs/h1_improvement_round.md`).

## 8. Repository layout

| Path | Role |
| --- | --- |
| `src/nba_shots/` | The package: one module per stage (table below) |
| `tools/` | Reusable review and integrity tools (`python tools/<name>.py --help`) |
| `scripts/` | One-off research scripts; each file's header says how to run it |
| `experiments/h2/NN_*/` | Frozen H2 studies, each with a README and protocol |
| `configs/` | Config overrides ([section 5](#5-configuration)) |
| `tests/` | Unit tests, about one file per module or script; shared fixtures in `conftest.py` |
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
uv run python -m pytest -q                            # whole suite, about 30 s
uv run python -m pytest tests/test_models.py -q       # one file
uv run python -m pytest tests/test_cli.py::test_execute_rejects_unknown_command
uv run ruff check && uv run ruff format --check       # style, line length 100
uv run python tools/check_repository_integrity.py     # doc links and required artifacts
```

- Use `python -m pytest`, not `pytest`: some tests import `scripts.<name>` or `tools.<name>`.
- Tests use small synthetic data and fake models and clients. No downloads, LLM calls or GPU.
- Test files mirror the code: `report.py` → `tests/test_report.py`,
  `scripts/h1_explain.py` → `tests/test_h1_explain.py`.
- Each test checks one behavior, e.g. "baseline refuses a non-empty output folder". A few, like
  the first test in `tests/test_cli.py`, run a whole command on synthetic data.

## 10. Extending the code

| To add... | Do this |
| --- | --- |
| A feature | Add it to the right set in `common.py` (`TABULAR_FEATURES`, `BOX_FEATURES`, ...). Use release-time data only. Add it to `ALLOWED_FEATURES` only if the LLM should see it: that changes the H2 prompts. |
| A model | Add a branch to `models.make_pipeline` and the name to the model lists in `train_baselines` and `cross_validate`. It then writes the shared prediction format. |
| A CLI command | Add arguments in the matching `_add_*_commands` function in `cli.py`, write a `_run_<name>(args)` handler and register it in `HANDLERS`. Keep real work in a stage module. `tests/test_cli.py` fails if a command has no handler. |
| A model pair in reports | Append `(baseline, candidate)` to `report.COMPARISON_PAIRS`. |
| An experiment round | Write the plan and decision rule in `docs/` first. Use new output folders and log every result in `docs/h1_experiments.md`. |
