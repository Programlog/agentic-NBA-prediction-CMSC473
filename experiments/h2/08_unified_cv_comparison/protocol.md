# Protocol: all four systems on the same H1 test shots

**Status:** fixed before any test-split LLM call. Committed on branch
`experiment/h2-unified-cv-comparison`; the commit hash is recorded in this folder's `README.md`.
**Runner:** [`run_unified_test.sh`](run_unified_test.sh), which calls
[`run_openrouter.py`](run_openrouter.py) with the client in
[`openrouter_client.py`](openrouter_client.py).

Our proposal promised one comparison of all four systems on the same shots: baseline XGBoost,
XGBoost with computer-vision features, a single LLM, and a multi-agent LLM, with separate
specialists for game context, player history, shot mechanics and defensive context. Until now H1
(BasketEvent 2025-26, box features, XGBoost) and H2 (Kaggle 2014-15, LLMs, no CV features) were
answered on different data. This experiment runs the LLMs on a fixed sample of the frozen H1 test
shots, with the box features and player history as inputs, and compares them with the H1
predictions we already saved for those shots.

It is a new, separately reported experiment. It does not replace the pre-registered H2 result
(`02_final_test_100`) or the official H1 result (1,546 test shots, `docs/h1_results.md`).

## Question

On the same held-out BasketEvent jump shots, with the same inputs, does the four-specialist
multi-agent LLM predict makes better than a single LLM given the same number of calls? And how do
the LLMs compare with the XGBoost models from H1?

## Shots

| Setting | Fixed value |
|---|---|
| Cohort | `data/processed/basketevent_cohort_rebuild` (`shots.parquet`, `box_features.parquet`) |
| Population | the 1,546 H1 test shots (unblocked jump shots, 34 games), i.e. exactly the shot IDs in `reports/basketevent_h1_test/test_predictions_seed_mean.csv` (`--eligible-shots`) |
| Shots | 200 |
| Sampling | `select_evaluation_rows`, seed 42, `legacy_hash_v1` (each shot ranked by a hash of the seed and its shot ID; never by outcome) |
| Games | all 34 test games appear (1 to 12 shots per game) |

Why not the balanced-by-game sampler: it needs at least 6 eligible shots in every game for 200
shots over 34 games, and one test game has only 3. The plain hash sample was checked (using shot
IDs only, no outcomes) and already covers all 34 games.

The selected shot IDs are saved in `results/selection.csv` and in `spec.shot_ids` of the run's
`experiment.json`.

## Inputs (identical for all three LLM conditions)

`--feature-set boxes` shows the LLM these 16 features, with a written definition of each in
every prompt (`BOX_FEATURE_DEFINITIONS` in `src/nba_shots/agents.py`):

- **Game context:** `period`, `game_clock_seconds`, `shot_value`, `location` (home or away).
- **Player history:** `player_prior_attempts`, `player_prior_make_rate`. These are the same
  columns H2 uses, computed by the same function (`data.add_player_history`: earlier game dates
  only, with one make and one miss added). Here they count the player's shots in the BasketEvent
  cohort.
- **Shot mechanics:** `shot_distance`, `release_height_bh`, `jump_bh`, `ball_rise_bhps`,
  `shooter_speed_bhps`.
- **Defensive context:** `defender_distance_bh`, `defenders_within_1bh`,
  `defender_closing_bhps`, `defender_in_front`, `defender_hand_up`.

Box features are described in the prompt as image-based stand-ins in units of the shooter's
standing box height, not physical measurements. A missing box value is shown as null. Defender
distance, shot clock, dribbles and touch time are always empty in 2025-26 data, so they are left
out rather than shown as null. The XGBoost models also saw shot-chart fields (shot type, zone,
court position) that the LLMs do not see; the LLMs see the same features as each other.

## Conditions and model

| Setting | Fixed value |
|---|---|
| Layout | `--agent-layout four`: game context, player history, shot mechanics and defensive context analysts, then an aggregator that sees every feature and all four opinions |
| `llm_multi` | up to 5 calls per shot (a specialist with no known inputs is skipped) |
| `llm_single_budget` | one analyst, the same number of calls as `llm_multi` on that shot, each call seeing its earlier answers (`call_budget`) |
| `llm_single` | one analyst, one call (secondary control) |
| Model | `qwen/qwen3-30b-a3b-instruct-2507` via OpenRouter, provider pinned to SiliconFlow (fp8), fallbacks off; an answer served by any other provider counts as a failure |
| Inference | temperature 0, at most 512 output tokens, JSON-schema output (`OUTPUT_SCHEMA`); no seed, because this provider does not support one |
| Cost cap | $3 per execution in the client, and the API key's own $10 limit |
| Prompt version | `h1-boxes-four-agent-v1` |
| `src/nba_shots/agents.py` SHA-256 | `fa1cf7ecea6810cb3058f453a22208f42615194de194dadd42173dde8cdb7d14` |

| `openrouter_client.py` SHA-256 | `f800e8c18c314739bf8225980f892d4d38380be38ab64e424ab080cb202fdde8` |
| `run_openrouter.py` SHA-256 | `9f9da05a0fbbac6e6a833c8db5c4ca78f5940469fe837b4cfc139e5d7cd19f4a` |

The runner refuses to start if any of these three files differs from its hash, or if `src/`,
`configs/`, the lockfile or this protocol have uncommitted changes.

### Why not the frozen H2 model

The plan was `qwen3:4b-instruct` on local Ollama, the model of the frozen H2 run. On this laptop
(4-core CPU, no usable GPU) one box-feature prompt took 193 s, so the 2,200 calls would take
4 to 5 days, and many calls would pass the 240 s timeout. OpenRouter does not serve Qwen3-4B. The
closest hosted model is Qwen3-30B-A3B Instruct 2507, from the same Qwen3 2507 instruct release:
larger (30B parameters, about 3B active per token). Everything else in the design is unchanged.

What this changes: the three LLM conditions still share one model, the same inputs and the same
call budget, so the primary comparison stays matched. But the LLMs here are not the frozen H2
model, so a difference from experiment 02 cannot be put down to the CV features alone.

The first smoke attempt, on the local model, ended after one call timed out (240 s); it produced
no prediction. One more local call was timed by hand on a validation shot to measure the speed.
Neither touched the test split.

## Comparators (no refitting, no rescoring)

`constant`, `logistic_regression`, `xgboost` and `xgboost_boxes` from the saved six-seed averaged
H1 test predictions, `reports/basketevent_h1_test/test_predictions_seed_mean.csv`, restricted to
the same 200 shot IDs. These are read from the file; no model is fit or scored again.

## Analysis

- **Metrics per model:** Brier score, log loss, ROC-AUC, accuracy at a fixed 0.5 threshold, mean
  predicted probability and actual make rate, and coverage (successful predictions / 200).
- **Primary comparison:** Brier(`llm_multi`) − Brier(`llm_single_budget`). Paired bootstrap of
  whole games, 1,000 resamples, seed 42 (`evaluation.paired_comparison`). If any LLM prediction
  failed, the pair is compared on the shots where both succeeded
  (`evaluation.paired_common_success_comparison`, which calls `paired_comparison` on those
  shots) and the excluded shots are reported.
- **Secondary comparisons** (same method):
  - `llm_multi` − `xgboost_boxes`
  - `llm_multi` − `xgboost`
  - `llm_multi` − `llm_single`
  - `xgboost_boxes` − `xgboost` on these 200 shots. This one is descriptive only: the official
    H1 result stays the 1,546-shot test.
- **Seven-model table:** all models on the shots where every model succeeded. If that is fewer
  than 200, each model's own coverage is reported too.

## Decision rule

For each comparison, Δ = Brier(candidate) − Brier(baseline); negative favours the candidate.

- 95% interval entirely below 0: the candidate **improves** on the baseline.
- 95% interval entirely above 0: the candidate is **worse**.
- Interval contains 0: **no detectable difference** on these 200 shots.

Only the primary comparison answers this experiment's question. The secondary comparisons are
descriptive and not corrected for multiple comparisons.

## Run order

1. Unit tests, including the regression test that the default H2 prompts are unchanged.
2. One validation smoke run through OpenRouter (10 H1 validation shots, `artifacts/`), only to
   check that the pipeline works end to end. Prompt wording was frozen before it (commit
   `65a8cba`). Crashes may be fixed; predictions may not be tuned. It was run before this protocol
   was committed. Result: 10 shots, 110 calls, no failures, every call served by
   SiliconFlow, budget matched on every shot, $0.027. Nothing in the prompts, features, model or
   client changed after it; only the analysis scripts were adjusted (cost recorded per call, a
   clipped figure label).
3. This protocol is committed.
4. The test run (`--split test --final`), once, resumable from its cache. No prompt, feature or
   model change after any test outcome is seen.
5. Analysis and figures from the saved predictions only.

## Worked example

The presentation example is the **first selected shot ID** in `results/selection.csv` (sorted
order), whatever its outcome or predictions. It shows the shot's inputs, each specialist's
probability and rationale, the aggregator's answer, the XGBoost and XGBoost + boxes
probabilities, and whether the shot went in.

## Limitations, stated before running

- A small open model (Qwen3-30B-A3B, about 3B active parameters) served by one hosted provider.
  Hosted inference at temperature 0 is close to, but not guaranteed to be, deterministic.
- Not the frozen H2 model (see above).
- 200 shots in 34 games: a Brier difference much smaller than about 0.01 is unlikely to be
  detected (the frozen H2 run, 100 shots, had an interval half-width of about 0.019).
- Box features are image-based proxies, not calibrated physical measurements.
- The H1 cohort lacks defender distance in feet, shot clock, dribbles and touch time, which
  Kaggle has.
- The H1 test shots were already used once, to score XGBoost. The LLM conditions are new and
  were never tuned on them, so the LLM results are unaffected; the XGBoost numbers are read from
  that single scoring.
- The comparison with XGBoost is not input-matched: XGBoost also saw shot-chart fields and was
  trained on 152 games, while the LLMs see 16 described features and no training data.
