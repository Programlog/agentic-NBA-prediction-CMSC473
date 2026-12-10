# Experiment Execution Guide

Step-by-step guide to the original video and pose workflow: Kaggle baseline → video cohort →
annotation → pose features → models → LLM conditions → report.

> **Updated November 30, 2026.** H1, H2, the matched-input comparison, pose and player-skill
> studies already have results; see the [phase checklist](phases.md). To **reproduce a frozen
> study**, don't use this guide. Use its own instructions instead:
>
> - H1: [recorded protocol and implementation](h1_test_protocol.md) (`15f6eea`)
> - H2: [reproduction instructions](../experiments/h2/02_final_test_100/README.md) (`64ee854`)
> - Later studies: their protocols in the [H2 index](../experiments/h2/README.md)
>
> The [verification record](final_reproducibility_audit.md#current-readiness-check-november-30-2026)
> lists which checks were run. Checking saved scores is much smaller than redownloading data and
> rerunning inference.

**Ground rules for every step:**

- Run from the repository root with Python 3.11 or 3.12.
- Use a new output folder for each run, and a separate checkout per reproduced study.
- Never overwrite source snapshots, frozen splits or finished runs.
- Keep previously scored test games out of tuning.
- Generated data and artifacts are not in Git.

## 1. Environment

```bash
uv sync --frozen --all-extras
brew install libomp   # macOS only; XGBoost needs it
```

The first YOLO run may download `yolo11n-pose.pt`. Use the same weights for annotation and
extraction.

## 2. Kaggle tabular baseline

```bash
uv run --frozen nba-shots baseline --output artifacts/baseline_run1
# Local CSV instead of download: add --input path/to/shot_logs.csv

uv run --frozen nba-shots report \
  --predictions artifacts/baseline_run1/models/validation_predictions.csv \
  --output reports/baseline_run1
```

- `prepared/` holds data and chronological splits; `models/` holds fitted models, validation
  predictions, metrics and calibration plots. Only validation is scored.
- Player history is **off** by default. If your experiment uses it, turn it on deliberately and
  keep it on throughout.
- The report is `reports/baseline_run1/report.md`. Kaggle results are a separate benchmark:
  they cannot show the effect of adding CV to a recent-season cohort.

## 3. Register the video cohort before annotation

The paths below are a historical example layout, not data you're guaranteed to have. If a
snapshot, manifest or cohort already exists, reuse it and skip its step. For a new experiment,
pick new paths and use them consistently.

### 3a. Collect source shot records

```bash
uv run --frozen nba-shots collect-recent --season 2025-26 --output data/raw/nba_2025_26
```

- Check `source.json`, date coverage, game count and `possible_row_cap` before choosing a
  cohort. A snapshot does not prove the season is complete.
- This source has no shot clock, defender distance, dribbles or touch time. Leave them missing.

### 3b. Select shots without looking at outcomes

```bash
uv run --frozen nba-shots make-manifest \
  --shots data/raw/nba_2025_26/shots.parquet \
  --output data/video/manifest.csv --games 30 --shots-per-game 35
```

Keep the selection audit and every registered shot ID, including unavailable clips and failed
pose extractions. Never swap a failure for a convenient made or missed shot.

### 3c. Freeze the cohort and splits

```bash
uv run --frozen nba-shots prepare-cohort \
  --shots data/raw/nba_2025_26/shots.parquet \
  --manifest data/video/manifest.csv \
  --output data/processed/video_cohort
```

- Train and run LLMs on `data/processed/video_cohort/shots.parquet`. The raw table has no
  splits, so those commands reject it.
- Review `splits.json`: few held-out games means weak statistical conclusions.
- To use player history, pass the config here with `--config`. Training reloads the saved
  cohort config. Decide this before any evaluation.

## 4. Retrieve, annotate and extract

### 4a. Download clips

```bash
uv run --frozen nba-shots fetch-videos \
  --manifest data/video/manifest.csv --output data/video/clips --limit 50
```

- `--limit N` processes the first N manifest rows. Rerunning with the same N retries those rows;
  it does not move on to the next batch.
- Check `retrieval.jsonl`, and watch every clip to confirm its game and play. A valid MP4 can
  still be a placeholder. An empty video URL is a failure, not usable footage.
- **Clips you found by hand:** either set `clip_path` in the manifest (relative to the
  manifest's folder, or absolute), or save the MP4 in the clips folder as the shot ID with `:`
  replaced by `_` (e.g. `nba_0022500004_163.mp4`). Leave shot IDs and retrieval logs unchanged.

### 4b. Mark the release frame

```bash
uv run --frozen nba-shots annotate --manifest data/video/manifest.csv --videos data/video/clips
```

| Step | Action |
| --- | --- |
| 1 | Play the clip to find roughly where the release happens |
| 2 | Pause and step frame by frame; the decoded still is the authority, not browser playback |
| 3 | Press **R** on the release frame; this runs YOLO |
| 4 | Click the shooter's box, and the contesting defender's box if visible |
| 5 | Choose the shooting hand and press **S** to save |

- Frame numbers start at 0. The tool reads each clip's real frame rate rather than assuming
  30 FPS.
- Changing frames clears the boxes, so boxes from one frame can't be saved on another.
- Saving also stores the clip path relative to the manifest, so extraction finds clips that were
  located automatically.
- Before a batch, reopen one saved annotation and check its frame and boxes.
- Record only release-time measurements. Never enter the outcome or the ball's flight.

### 4c. Extract and check pose features

```bash
uv run --frozen nba-shots extract-cv --manifest data/video/manifest.csv --output data/video/cv_run1
```

- Check `extraction.json`, `cv_features.parquet` and `audit_frames/`. Confirm the frame and
  player identities, and report complete, partial and failed coverage.
- Rows with missing clips, annotations or keypoints stay in the table. Saved overlays cover up
  to the first 50 manifest rows that succeed.
- An all-missing table is not a finished vision experiment.
- These are 2D pose estimates, not physical release angles, heights or ball spin.

## 5. Train matched tabular and CV models

Once the pilot shows usable features, train both conditions in one run:

```bash
uv run --frozen nba-shots train \
  --shots data/processed/video_cohort/shots.parquet \
  --cv data/video/cv_run1/cv_features.parquet \
  --output artifacts/video_run1/models

uv run --frozen nba-shots compare \
  --predictions artifacts/video_run1/models/validation_predictions.csv \
  --baseline xgboost --candidate xgboost_cv \
  --output artifacts/video_run1/comparison_xgboost_cv.json
```

- `train` fits constant, logistic regression, `xgboost` and `xgboost_cv` on the same training
  shots and scores the same validation shots.
- The CV table must cover every registered shot, failures included.
- In `compare`, a negative Brier difference favors CV. An interval that includes zero does not
  show improvement. Report the number of held-out games as well as shots.

## 6. Run local LLM conditions

```bash
ollama pull qwen3:4b-instruct
ollama list

uv run --frozen nba-shots predict-llm \
  --shots data/processed/video_cohort/shots.parquet \
  --cv data/video/cv_run1/cv_features.parquet \
  --output artifacts/agent_eval_run1 --limit 100 --model qwen3:4b-instruct
```

This runs three conditions on a fixed selection of validation shots: one-call single agent,
four-call single agent and four-call multi-agent.

- Start with a small `--limit` to check that inference, probabilities, call counts and failure
  coverage look right.
- For a tabular-only pilot, drop `--cv` and use a separate output folder. Prepared Kaggle data
  also works for a tabular pilot.
- Tests with fake LLM responses are not experimental results.
- Keep `experiment.json`, `selection.csv`, caches, traces, predictions and metrics. A different
  model, input, prompt or inference setting needs a new folder.

## 7. Report on matching shots

The LLM run may cover fewer shots, so align every model to its saved selection:

```bash
uv run --frozen nba-shots report \
  --predictions \
    artifacts/video_run1/models/validation_predictions.csv \
    artifacts/agent_eval_run1/predictions.csv \
  --selection artifacts/agent_eval_run1/selection.csv \
  --output reports/video_agent_run1
```

- Read `report.md`, `paired_comparisons.json` and `selection_audit.json`.
- Compare multi-agent with **both** the budget-matched single agent and the one-call agent.
- Paired comparisons reject incomplete coverage, so resolve or report failed predictions.
- When comparing tabular models with agents, state each one's feature set. The default tabular
  config excludes player history.

## 8. Final evaluation

Leave the test split unused during development. Before the single test run with
`--split test --final`, freeze configs, features, prompts, model identity and evaluation
selection. Save test results apart from validation results.

The frozen LLM test (RQ2) is specified in
[`experiments/h2/02_final_test_100/protocol.md`](../experiments/h2/02_final_test_100/protocol.md).
It runs with `experiments/h2/02_final_test_100/run_llm_final.sh` (at commit `64ee854` it was
`scripts/run_llm_final.sh`). The script checks the freeze, smoke-tests on validation, runs the
test split once with `--final` and bundles the artifacts.
