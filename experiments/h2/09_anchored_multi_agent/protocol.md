# Protocol: anchored multi-agent LLM on fresh H1 test shots

**Status:** fixed before any experiment-09 LLM call, validation or test. Committed on branch
`experiment/h2-09-anchored-multi-agent`; the commit hash is recorded in this folder's
`README.md`.

## Why

In [08](../08_unified_cv_comparison/README.md) the four-specialist multi-agent LLM did not beat
a single LLM given the same number of calls (Brier +0.0078 [−0.0014, +0.0164]). All LLMs ranked
shots about equally well (AUC 0.60–0.61), but they predicted too many makes. The multi-agent
system was the worst: it averaged 44% against a 34% make rate. Three of its four specialists had
no information about how often shots go in and started near 50%, and the aggregator averaged
towards them.

This experiment tests two fixes for that flaw, chosen before seeing any 09 result:

1. **Anchoring.** Every call is given the make rate of similar training shots (by shot value and
   distance) and told to start from it. The single-LLM conditions get exactly the same anchor,
   so the comparison stays fair.
2. **Adjustments.** Each specialist reports the base rate plus the adjustment its own evidence
   justifies. The aggregator is given each specialist's adjustment in percentage points and told
   to add them to the base rate, not to average the specialists' probabilities.

## Question

On fresh BasketEvent test shots, with the same inputs and the same number of calls, does the
anchored multi-agent LLM predict makes better (lower Brier score) than the anchored single LLM?

## Fixed design

| Setting | Fixed value |
|---|---|
| Cohort | `data/processed/basketevent_cohort_rebuild`, H1 population (unblocked jump shots) |
| Features | 08's 16 features and definitions (`agents.BOX_INSTRUCTIONS`, `H1_LLM_FEATURES`) |
| Specialists | 08's four-specialist split (`agents.FOUR_AGENT_LAYOUT`), aggregator sees all features |
| Base rates | [base_rates.json](base_rates.json): 6,442 H1 **training** shots, 6 groups by shot value and distance (each ≥ 300 shots), overall 27.5%. No validation or test outcome is used |
| Prompts | [prompts.py](prompts.py), `PROMPT_VERSION = "h1-boxes-anchored-v1"`: 08's instructions + the anchor; the adjustment wording for `llm_multi_delta` |
| Model | `qwen/qwen3-30b-a3b-instruct-2507` via OpenRouter, pinned to SiliconFlow (fp8), fallbacks off; 08's client unchanged |
| Inference | temperature 0, at most 512 output tokens, JSON-schema output, no seed (unsupported) |
| Call budget | 08's: `llm_single` 1 call; `llm_single_budget` and both multi-agent conditions 5 calls per shot (4 specialists + aggregator) |
| Caching | every call cached by its exact messages; a resumed run repeats only unfinished calls |
| Cost cap | $3 per execution, plus the API key's own limit |

### Conditions

| Condition | What it is |
|---|---|
| `llm_single` | one anchored analyst call |
| `llm_single_budget` | one anchored analyst, 5 sequential calls, each seeing its earlier answers |
| `llm_multi_anchor` | 08's multi-agent system with every call anchored (idea 1) |
| `llm_multi_delta` | anchored, and specialists report adjustments that the aggregator adds up (ideas 1 + 2) |

## Shots

| | Validation | Test |
|---|---|---|
| Population | 1,284 H1 validation shots | the 1,546 H1 test shots **minus the 200 used in 08** (1,346 never shown to an LLM) |
| Shots | 200 | 400 |
| Sampling | `select_evaluation_rows`, seed 42, hash of shot ID | same |
| File | [selection_validation.csv](selection_validation.csv) (32 games) | [selection_test.csv](selection_test.csv) (34 games) |

Both selections were made from shot and game IDs only ([prepare.py](prepare.py)).

## Run order

1. Unit tests (`tests/test_h2_09_anchored_prompts.py`, and the full suite).
2. **This protocol is committed.**
3. **Smoke run:** the first 5 validation shots, all four conditions, only to check that the
   pipeline works. Crashes may be fixed; prompts may not be changed because of its predictions.
4. **Validation run:** 200 validation shots, all four conditions.
5. **Variant choice** (below), recorded in the README before the test run.
6. **Test run:** 400 fresh test shots, conditions `llm_single`, `llm_single_budget` and the chosen
   multi-agent variant, once (`--final`), resumable from its cache. No prompt, base rate,
   feature or model change after any validation result is seen.
7. Analysis from the saved predictions only.

## Variant choice (validation only)

The multi-agent variant with the lower validation Brier score goes to the test. If the two are
equal to 4 decimals, `llm_multi_delta` goes. The test runs whatever validation shows, including
if neither variant beats `llm_single_budget` on validation. No other variant may be added
after the validation run.

## Analysis

- **Metrics per condition:** Brier score, log loss, ROC-AUC, accuracy at 0.5, mean predicted
  probability, make rate, coverage.
- **Primary comparison (test):** Brier(chosen multi-agent) − Brier(`llm_single_budget`). Paired
  bootstrap of whole games, 1,000 resamples, seed 42 (`evaluation.paired_common_success_comparison`).
  Failed predictions are reported and the pair is compared on shots where both succeeded.
- **Secondary comparisons (test, descriptive):** chosen multi-agent − `llm_single`; chosen
  multi-agent − `xgboost_boxes`; chosen multi-agent − `xgboost`; `llm_single_budget` −
  `xgboost_boxes`. XGBoost predictions are read from
  `reports/basketevent_h1_test/test_predictions_seed_mean.csv` (no refitting).
- **Validation** results are reported with the same metrics and comparisons (against
  `validation_predictions_seed_mean.csv`) but answer nothing; they only choose the variant.

## Decision rule

Δ = Brier(candidate) − Brier(baseline); negative favours the candidate.

- 95% interval entirely below 0: the candidate **improves** on the baseline.
- Entirely above 0: the candidate is **worse**.
- Contains 0: **no detectable difference** on these 400 shots.

Only the primary comparison answers the question. The secondary comparisons are descriptive and
not corrected for multiple comparisons.

## Limitations, stated before running

- Same model and provider as 08, not the frozen H2 model.
- The base rates come from training games (27.5% made). If test games have a different make
  rate (08's 200 test shots had 33.5%), anchoring pulls predictions towards the training level.
  XGBoost, trained on the same games, has the same exposure.
- Giving every specialist the base rate tells it the shot's value-and-distance group, which in
  08 only the game-context (shot value) and mechanics (distance) specialists knew.
- Exploratory: does not replace the pre-registered H2 result (02) or the official H1 result.
