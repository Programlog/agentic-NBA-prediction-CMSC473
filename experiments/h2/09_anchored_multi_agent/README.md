# Experiment 09: Anchored Multi-Agent LLM on Fresh H1 Test Shots

**Status:** complete.
**Protocol:** [protocol.md](protocol.md), committed before any experiment-09 LLM call (`0bd770f`).
The variant choice was committed after validation and before any test call (`7477d84`).
**Role:** exploratory. It does not replace the pre-registered H2 result
([02](../02_final_test_100/README.md)) or the official H1 result.

## Answer

**Anchoring fixed the LLMs' overprediction, but the multi-agent system still did not beat a
single LLM given the same number of calls.** On 400 fresh H1 test shots, the anchored
multi-agent system's Brier score was 0.0026 higher (worse) than the anchored single LLM's, with a
95% interval of [−0.0005, +0.0055]. The interval contains 0, so by the protocol's decision rule
this is **no detectable difference**. The point estimate favours the single LLM.

Anchoring did help the LLMs as a group. In [08](../08_unified_cv_comparison/README.md) they
predicted 39–44% makes when 34% went in. Here every LLM is within 1.5 points of the actual
28%. The anchored single LLM with matched calls tied XGBoost + boxes (0.1903 each, Δ −0.0000
[−0.0040, +0.0038]), and it had the highest ROC-AUC of any model (0.652).

The second idea, specialists reporting adjustments that the aggregator adds up, made the
multi-agent system worse on validation, so it was not run on the test split.

## Test results

400 H1 test shots that no LLM had seen before (34 games, 112 makes, make rate 28.0%). Every
model made a prediction for every shot.

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy (0.5) | Mean P(make) |
|---|---:|---:|---:|---:|---:|
| Constant (training make rate) | 0.2016 | 0.593 | 0.500 | 0.720 | 0.275 |
| Logistic regression | 0.1919 | 0.570 | 0.637 | 0.725 | 0.277 |
| XGBoost | 0.1914 | 0.569 | 0.638 | 0.720 | 0.275 |
| XGBoost + boxes | **0.1903** | **0.565** | 0.647 | 0.720 | 0.277 |
| Single LLM, 1 call (anchored) | 0.1905 | 0.568 | 0.631 | **0.733** | 0.292 |
| Single LLM, matched calls (anchored) | **0.1903** | 0.567 | **0.652** | 0.725 | 0.284 |
| Multi-agent LLM (anchored) | 0.1929 | 0.572 | 0.639 | 0.720 | 0.267 |

![Brier score for all seven models](results_test/figures/brier_all_models.png)

### Paired comparisons

Δ = Brier(first) − Brier(second); negative favours the first model. 95% intervals from a paired
bootstrap of whole games (1,000 resamples, seed 42), on all 400 shots.

| Comparison | Δ Brier | 95% interval | Verdict |
|---|---:|---|---|
| **Multi-agent − single LLM, matched calls (primary)** | **+0.0026** | **[−0.0005, +0.0055]** | **no detectable difference** |
| Multi-agent − single LLM, 1 call | +0.0024 | [−0.0012, +0.0058] | no detectable difference |
| Multi-agent − XGBoost + boxes | +0.0026 | [−0.0014, +0.0065] | no detectable difference |
| Multi-agent − XGBoost | +0.0015 | [−0.0031, +0.0062] | no detectable difference |
| Single LLM, matched calls − XGBoost + boxes | −0.0000 | [−0.0040, +0.0038] | no detectable difference |

![Paired Brier differences](results_test/figures/paired_effects.png)

The secondary comparisons are descriptive and not corrected for multiple comparisons.

![Mean predicted probability vs. actual make rate](results_test/figures/mean_vs_actual.png)

## Interpretation

**What anchoring changed.** In 08, three of the four specialists saw no make rate and started
near 50%. Here every specialist starts from the shot's base rate, and their average predictions
sit between 24% and 29% (table below, from `mean_p_make_by_role` in
`results_test/summary.json`). The aggregator now averages 26.7%, just under the actual 28.0%.

| Multi-agent role | Mean P(make), 08 | Mean P(make), 09 test |
|---|---:|---:|
| Game context analyst | 0.48 | 0.28 |
| Player history analyst | 0.37 | 0.28 |
| Shot mechanics analyst | 0.52 | 0.29 |
| Defensive context analyst | 0.53 | 0.24 |
| Aggregator (final answer) | 0.44 | 0.27 |

(08 and 09 use different test shots, so the two columns describe the systems, not a paired
comparison.)

**Why the multi-agent system still did not win.** With the level fixed, what is left is
ranking, and the single LLM that sees every feature at once ranked the shots slightly better
(AUC 0.652 vs. 0.639). The multi-agent system also ended up a little low (26.7%), pulled down by
the defensive specialist (24%). Neither gap is large, and the primary interval contains 0, so
the honest reading is that splitting the shot across four specialists gives no advantage over
one analyst with the same calls on this data.

**Across 08 and 09.** Two different multi-agent designs, on 600 different test shots, both gave
a point estimate in favour of the single LLM (+0.0078 and +0.0026), and neither interval
excludes 0. The multi-agent benefit in the pre-registered H2 test (02, Kaggle data, a smaller
model) has not appeared on the H1 data.

**LLMs vs. XGBoost.** Anchored LLMs given 16 described features and a small base-rate table tied
XGBoost trained on 152 games. This is the closest any LLM has come to XGBoost in this project,
but it is a tie, not a win, and the comparison is not input-matched (XGBoost also saw shot-chart
fields).

## Validation and the variant choice

On 200 validation shots (32 games, make rate 28.1%), all four LLM conditions were run.
`llm_multi_anchor` had the lower Brier score of the two multi-agent variants (0.1989 vs. 0.2022
on all attempted shots), so by the protocol's rule it went to the test. On the 199 shots where
every model succeeded:

| Model | Brier | AUC | Mean P(make) |
|---|---:|---:|---:|
| Constant | 0.2023 | 0.500 | 0.275 |
| Logistic regression | 0.1995 | 0.529 | 0.264 |
| XGBoost | 0.2002 | 0.537 | 0.265 |
| XGBoost + boxes | 0.2024 | 0.541 | 0.262 |
| Single LLM, 1 call (anchored) | 0.1994 | 0.520 | 0.286 |
| Single LLM, matched calls (anchored) | 0.1991 | 0.505 | 0.278 |
| Multi-agent, anchored | 0.1996 | 0.529 | 0.261 |
| Multi-agent, adjustments | 0.2022 | 0.501 | 0.260 |

| Validation comparison | Δ Brier | 95% interval |
|---|---:|---|
| Multi-agent anchored − single matched | +0.0004 | [−0.0032, +0.0040] |
| Multi-agent adjustments − single matched | +0.0030 | [−0.0007, +0.0069] |
| Multi-agent adjustments − multi-agent anchored | +0.0026 | [+0.0002, +0.0048] |

The adjustment variant was worse than plain anchoring (interval above 0). 64% of its specialist
answers were 0-point adjustments (the game-context analyst gave 0 on every shot, the defensive
analyst on 25%), so the aggregator had little to add up. It was also the only condition
with failures (below). Figures: `results_validation/figures/`.

## Run facts

| | Validation | Test |
|---|---|---|
| Shots | 200 (32 games) | 400 (34 games), none used in 08 |
| Conditions | 4 | 3 (`llm_single`, `llm_single_budget`, `llm_multi_anchor`) |
| Distinct calls | 2,958 | 3,937 |
| Failures | 1 of 800 predictions (`llm_multi_delta`) | **0** of 1,200 |
| Cost | $0.81 | $1.12 |
| Provider | SiliconFlow only | SiliconFlow only |

Total for experiment 09, including the 5-shot smoke run ($0.02): **$1.95**. Calls with identical
messages share one cached answer (for example, the single LLM's call is the same as the matched
single LLM's first call), which is why there are fewer distinct calls than 5 per shot per
condition.

## Deviations and incidents

1. **Validation failures (during validation).** 11 `llm_multi_delta` shots first failed because
   one call's answer was cut off at the 512-token limit, leaving invalid JSON. Hosted inference
   at temperature 0 is not fully deterministic, so the protocol's resume-through-the-cache retry
   was used twice; 1 shot (`nba:0022500218:222`) still failed and is reported. While diagnosing
   the error, one failed call was repeated by hand ($0.0004), and its answer was written to the
   same cache. The token limit was not changed.
2. **Workers.** The validation run was restarted once, about a minute in, to go from 6 to 12
   parallel workers. The cache kept every finished call.
3. **Interrupted test run.** Claude Code stopped the test run when the laptop ran low on memory,
   after about 1,047 of 1,200 predictions. It was resumed from the cache on request and
   finished with no failures. Nothing about the inputs changed. Because the stopped run never
   wrote its execution record, `executions.jsonl` holds one record (the resumed run's), whose
   totals cover every cached call.
4. **Analysis.** `analyze.py` and `make_figures.py` were written during the validation run and
   used unchanged for the test.

## Limitations

- **Sample size.** 400 test shots in 34 games: the primary interval is about ±0.003 wide.
  A multi-agent advantage smaller than that would not be detected.
- **Same model as 08**, not the frozen H2 model (Qwen3-30B-A3B via OpenRouter, one provider).
- **Base rates come from training games.** Here the test make rate (28.0%) matched the training
  rate (27.5%); on data with a different make rate the anchor would pull predictions off.
- **Anchoring changes what the specialists know.** Every specialist learns the shot's
  value-and-distance group through the base rate.
- **Exploratory.** One design per idea, chosen in advance; other multi-agent designs could do
  differently.
- **XGBoost comparison is not input-matched** (shot-chart fields, 152 training games).

## Reproduction

From the repository root, with the BasketEvent cohort in
`data/processed/basketevent_cohort_rebuild/` and `OPENROUTER_API_KEY` in the gitignored `.env`:

```bash
H=experiments/h2/09_anchored_multi_agent
PYTHONPATH=src uv run --frozen --all-extras python $H/prepare.py          # base rates, selections
PYTHONPATH=src uv run --frozen --all-extras python $H/run_experiments.py \
    --split validation --workers 12 --output artifacts/h2_09_validation_200
PYTHONPATH=src uv run --frozen --all-extras python $H/run_experiments.py \
    --split test --final --conditions llm_single llm_single_budget llm_multi_anchor \
    --workers 12 --output artifacts/h2_09_test_400
PYTHONPATH=src uv run --frozen --all-extras python $H/analyze.py \
    artifacts/h2_09_test_400 test $H/results_test
PYTHONPATH=src uv run --frozen --all-extras python $H/make_figures.py $H/results_test
```

Both runs resume from their cache when re-run. `analyze.py` refuses an output folder that is
not empty. The H1 comparators are read from `reports/basketevent_h1_test/`; nothing is refit or
rescored.

## Files

| Path | What it is |
|---|---|
| [protocol.md](protocol.md) | design, variant-choice rule and decision rule, fixed before any call |
| [prepare.py](prepare.py) | base rates (training shots only) and the two shot selections |
| [base_rates.json](base_rates.json) | make rates of 6,442 training shots in 6 groups |
| [prompts.py](prompts.py) | the anchor and adjustment wording on top of 08's prompts |
| [run_experiments.py](run_experiments.py) | runner: parallel workers, message cache, identifier guard |
| [analyze.py](analyze.py), [make_figures.py](make_figures.py) | metrics, comparisons, figures |
| `selection_validation.csv`, `selection_test.csv` | the fixed shot IDs |
| `results_validation/`, `results_test/` | predictions (CSV and every call as JSONL), `summary.json`, figures |

Tests: `tests/test_h2_09_anchored_prompts.py` (prompts, call budget, specialist inputs, the
identifier guard; fake client, no network).
