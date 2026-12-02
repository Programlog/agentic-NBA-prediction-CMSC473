# Final Reproducibility Audit

**Project:** NBA Shot Prediction with Computer Vision and Agentic AI

**Audit date:** November 27, 2026

**Scope:** Local environment, dependency configuration, H1/H2 result artifacts, automated tests, and repository-wide code quality checks.

## Code-quality and portability check (December 1, 2026)

Verification ran on `chore/repository-quality`, based on local `main` at `cd24992`.
Use the [README validation commands](../README.md#validate-the-repository).

| Check | Observed result |
| --- | --- |
| macOS arm64, Python 3.11 | 525 passed |
| macOS arm64, Python 3.12 | 525 passed in an environment installed with `uv sync --locked --all-extras` |
| Python source | Ruff lint, module docstring rules, and formatting passed |
| Repository integrity | All 23 required artifacts present and zero invalid supported local references |
| Saved H1 and H2 metrics | Recomputed successfully for eight H1 and six H2 model evaluations |
| Other checks | Locked dependency resolution, Bash syntax, and `git diff --check` passed |

The suite now includes Experiment 13 by default and runs a synthetic CSV through the installed
baseline CLI from outside the checkout. Both macOS runs included the annotation HTTP test and
reported 1,484 dependency warnings. The workflow defines Linux and macOS jobs for both Python
versions. Linux and Windows execution and full reproduction from raw inputs remain unverified.

## Current readiness check (November 30, 2026)

**Checkout:** main `5a8dd7b4e75ee8d83240135f58e30be76ec34b66`, with local readiness edits.
**Environment:** macOS 15.8.3, arm64, Python 3.11.7, existing `.venv`.
The November 27 Windows results below are historical and do not describe this checkout.

### Test fixes

- The frozen-prompt regression now checks whether CrewAI is installed without importing it
  during collection. It uses temporary storage and enters through the existing adapter, which
  disables platform authentication before importing CrewAI. The prompt snapshot is unchanged.
- The experiment-10 deadline regression uses temporary cohort parquet files, real provenance
  hashes, and a controlled clock. It verifies the early-stop exit code, unstarted count, and
  successful resumption without duplicate predictions. No production runner was changed.

### Commands and observed results

Run these commands from the repository root in the existing environment:

```bash
PYTHONPATH=src MPLCONFIGDIR=/private/tmp/nba-readiness-mpl .venv/bin/python -m pytest -q -ra --tb=short --disable-warnings
UV_CACHE_DIR=/private/tmp/nba-readiness-uv uv lock --check --offline
PYTHONPATH=src .venv/bin/python tools/check_repository_integrity.py
PYTHONPATH=src .venv/bin/python -m pytest tests/test_repository_integrity.py -q
PYTHONPATH=src .venv/bin/python -m nba_shots.frozen_metrics_verification
.venv/bin/ruff check tests/test_h2_default_prompts_unchanged.py tests/test_h2_10_matched_features.py tools/check_repository_integrity.py
.venv/bin/ruff format --check tests/test_h2_default_prompts_unchanged.py tests/test_h2_10_matched_features.py tools/check_repository_integrity.py
```

| Check | Observed result |
|---|---|
| Repaired prompt and deadline regressions | 2 passed |
| Full suite with localhost binding permitted | **487 passed, 0 skipped**, 1,484 dependency warnings, 9.08 seconds |
| Restricted sandbox run | 486 passed; annotation HTTP test failed solely on denied `127.0.0.1` socket binding |
| Offline lock check | Passed; 205 packages resolved, lock file unchanged |
| Artifact and supported local-link check | Passed; **23 required artifacts**, zero missing artifacts or invalid supported local references |
| Integrity regression suite | 16 passed |
| Frozen saved-metric verifier | Passed: 8 H1 and 6 H2 model evaluations |
| Changed Python files | Ruff lint passed; all 3 files already formatted |
| CLI help | Main, `baseline`, `evaluate`, `report`, `predict-llm`: each exited 0 |

The successful full-suite run used additional execution permission for the annotation test's
temporary loopback HTTP server. The test remains enabled; its socket failure was not hidden
or converted into a skip. No real LLM or external dataset was needed by these checks. Warnings
were retained in the count; most are CrewAI dependency deprecations.

### Saved evidence and unchanged research inputs

Read-only recomputation from committed prediction CSVs matched the saved summaries for:

- Experiment 10: 10 main model metric rows (Brier, log loss, AUC, accuracy), shot/game counts,
  common-shot membership, and all nine primary Brier point estimates.
- Experiment 11: the same checks for 10 model metric rows and five primary point estimates.
- H1 round 3 and pose: four Brier scores and cohort sizes each.

The existing frozen verifier checked the primary H1/H2 published metrics. These checks reuse
saved predictions; they do not rerun inference or independently validate measurement quality,
development CV, or bootstrap coverage. The newer interval endpoints were read from the saved
summaries, not independently regenerated during this pass.

SHA-256 checks against the starting checkout confirmed **556 protected files unchanged**:
production source, scripts, configurations, dependency manifests/lock, result artifacts,
experimental code/protocols/selections, frozen prompt fixtures, and selected H1 protocols.
No frozen result, prompt, feature extractor, split, or model setting was rewritten.

### Remaining limits

- The ignored local `data/` cohort is absent. Full reproduction still needs source datasets,
  intermediate inputs, pinned implementations, and the appropriate local model or API access.
- Fresh dependency installation, raw-data regeneration, video extraction, new inference,
  notebook execution, and presentation rehearsal were not performed.
- H1 timing/look-ahead and development-history issues remain research limitations; see
  [H1 limitations](h1_results.md#timing-and-preprocessing-limitations).
- Repository-wide Ruff cleanup was not repeated or performed. The historical findings below
  are not a current file count; only the changed Python files were checked here.
- Final paper, slides, and submission are outside this readiness pass. Changes are local;
  no commit or push was made.

## Historical audit (November 27, 2026)

The remaining sections preserve the original Windows audit. Their commands, test totals,
verification boundaries, and conclusions describe that dated revision. Use the current record
above for the November 30 checkout and later experiment coverage.

## 1. Purpose

This audit documents which parts of the project were successfully verified and which requirements remain unresolved for independent reproduction.

The goal is to evaluate the repository's reproducibility without retraining models, modifying frozen experimental results, or making changes to the H1/H2 evaluation pipelines.

## 2. Environment and Dependencies

The following environment was verified on Windows:

| Component | Result |
|---|---|
| Python | 3.11.4 |
| uv | 0.11.28 |
| pyproject.toml | Present |
| uv.lock | Present |
| README.md | Present |
| Proposal completion audit | Present |
| Dependency-lock check | Passed |

The command `uv lock --check` completed successfully and resolved 205 packages.

This confirms that the existing lock file is consistent with the current project configuration. It does not demonstrate that all dependencies can be installed successfully on a fresh machine.

## 3. Automated Test Verification

The following command was executed:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Results:

- 384 tests passed
- 2 tests skipped
- Runtime: approximately 17.5 seconds

The existing local test suite passed without failures.

However, the skipped tests were not independently investigated, and passing unit tests does not establish complete end-to-end experiment reproducibility.

## 4. H1 Artifact Verification

The following H1 paths were confirmed to exist locally:

- `docs/h1_results.md`
- `docs/h1_test_protocol.md`
- `reports/basketevent_h1_test/summary.json`
- `reports/basketevent_h1_test/test_predictions_seed_mean.csv`
- `reports/basketevent_h1_test/h1_effect_estimates.png`

The three checked H1 result artifacts were also confirmed to be tracked by Git.

These files preserve the recorded experimental results and supporting analysis. However, the frozen H1 evaluation was not rerun during this audit.

## 5. H2 Artifact Verification

We found these H2 files locally:

- `experiments/h2/02_final_test_100/README.md`
- `experiments/h2/02_final_test_100/protocol.md`
- `experiments/h2/02_final_test_100/report/combined_metrics.csv`
- `experiments/h2/02_final_test_100/report/predictions.csv`

Both checked result files were tracked by Git. We did not rerun frozen H2 inference.

## 6. Repository-Wide Code Quality

Ruff lint and formatting checks were performed across the following directories:

- `src`
- `tests`
- `tools`

### Lint findings

The lint check found existing issues:

- Lines exceeding the configured length limit
- Unsorted imports
- Unused imports

We recorded these issues and left the code unchanged.

### Formatting findings

The Ruff formatting check reported:

- 15 files would be reformatted
- 57 files were already formatted

At that check, Ruff did not pass across the repository. No source files were reformatted.

## 7. External Data and Software Requirements

The repository's documentation identifies several requirements for reproducing the complete experiments.

### H1: Computer Vision

Full H1 reproduction may require:

- BasketEvent 2025–26 source data
- Hugging Face authentication for data collection
- Video files and corresponding trajectory information
- Computer-vision dependencies and appropriate computing resources

Some generated files and raw datasets are intentionally excluded from Git.

### H2: Agentic AI

Full H2 reproduction may require:

- Kaggle 2014–15 NBA shot logs
- The specified local Ollama runtime and model
- The frozen H2 experimental runner and configuration
- Required locally generated intermediate inputs

The H2 documentation distinguishes the original frozen runner from subsequent agent implementations.

These requirements come from the study docs. We did not verify them with a fresh full run.

## 8. Verification Boundaries

### Successfully verified

1. Local Python version and dependency configuration files.
2. Dependency-lock consistency.
3. Execution of the automated test suite.
4. Presence of the nine checked H1/H2 protocol and result paths.
5. Git tracking of five key frozen result artifacts.
6. Repository-wide lint and formatting status.

### Not independently verified

1. Installation in a completely fresh environment.
2. Downloading and preparing every original dataset.
3. End-to-end execution of the H1 computer-vision pipeline.
4. Reproduction of frozen H2 model inference.
5. Independent regeneration of the reported experimental metrics.
6. GPU availability and hardware-equivalent performance.
7. Complete computational-cost measurements.
8. All optional demonstration commands.

These unverified items should not be described as completed independent reproductions.

## 9. Research Interpretation

The studies use different shots and datasets. H1's small Brier reduction is inconclusive on
the frozen test. H2 favors multi-agent over the single LLM with the same call budget, while
XGBoost does better and later studies limit the multi-agent finding. Release timing and
tracking errors also affect how we interpret the video features.

Recomputing scores from saved predictions checks the arithmetic. It does not validate the
feature measurements or reproduce the data collection and inference.

## 10. Conclusion

The November 27 check recorded 384 passing tests, a consistent dependency lock, and the
selected H1/H2 results in Git. Ruff still had existing issues. A complete rerun from raw data
was not performed. Use the November 30 record at the top for the later checkout's checks.

No frozen H1/H2 experiment, prediction, model configuration, or detector threshold was modified during this audit.
