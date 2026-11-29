# Experiment 08: All Four Systems on the Same H1 Test Shots

**Status:** complete.
**Protocol:** [protocol.md](protocol.md), committed before any test-split LLM call (`25d2e78`).
**Role:** exploratory. It does not replace the pre-registered H2 result
([02](../02_final_test_100/README.md)) or the official H1 result (1,546 test shots,
`docs/h1_results.md`).

## Answer

On 200 held-out BasketEvent jump shots, with the box features and player history as inputs,
**the four-specialist multi-agent LLM did not beat a single LLM given the same number of
calls.** Its Brier score was 0.0078 *higher* (worse), with a 95% interval of
[−0.0014, +0.0164]. The interval contains 0, so by the protocol's decision rule this is **no
detectable difference**.

No LLM condition beat XGBoost either. All three LLMs were within about 0.01 Brier of the XGBoost
models, and every interval contains 0. On these 200 shots the best model was the
logistic regression (0.212), and XGBoost with boxes tied XGBoost without them (+0.0001).

## Results

All 7 models on the same 200 test shots (34 games, 67 makes, make rate 33.5%). Every model made
a prediction for every shot, so the "common shots" and "all attempted" tables are identical.

| Model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy (0.5) | Mean P(make) |
|---|---:|---:|---:|---:|---:|
| Constant (training make rate) | 0.2264 | 0.646 | 0.500 | 0.665 | 0.275 |
| Logistic regression | **0.2123** | **0.615** | **0.654** | 0.675 | 0.271 |
| XGBoost | 0.2165 | 0.625 | 0.623 | 0.665 | 0.271 |
| XGBoost + boxes | 0.2165 | 0.625 | 0.595 | 0.670 | 0.272 |
| Single LLM, 1 call | 0.2200 | 0.631 | 0.605 | 0.670 | 0.404 |
| Single LLM, same calls as multi-agent | 0.2168 | 0.624 | 0.613 | **0.680** | 0.385 |
| Multi-agent LLM (4 specialists + aggregator) | 0.2246 | 0.641 | 0.597 | 0.660 | 0.437 |

![Brier score for all seven models](results/figures/brier_all_models.png)

### Paired comparisons

Δ = Brier(first) − Brier(second); negative favours the first model. 95% intervals come from a
paired bootstrap of whole games (1,000 resamples, seed 42). All pairs use all 200 shots.

| Comparison | Δ Brier | 95% interval | Verdict |
|---|---:|---|---|
| **Multi-agent − single LLM, matched calls (primary)** | **+0.0078** | **[−0.0014, +0.0164]** | **no detectable difference** |
| Multi-agent − XGBoost + boxes | +0.0081 | [−0.0133, +0.0299] | no detectable difference |
| Multi-agent − XGBoost | +0.0082 | [−0.0136, +0.0302] | no detectable difference |
| Multi-agent − single LLM, 1 call | +0.0046 | [−0.0056, +0.0147] | no detectable difference |
| XGBoost + boxes − XGBoost (descriptive) | +0.0001 | [−0.0046, +0.0040] | no detectable difference |

![Paired Brier differences](results/figures/paired_effects.png)

The secondary comparisons are descriptive and not corrected for multiple comparisons. The
XGBoost + boxes vs. XGBoost row uses only 200 of the 1,546 test shots; the official H1 answer
is the full test in `docs/h1_results.md`.

### Run facts

| | |
|---|---|
| Model | `qwen/qwen3-30b-a3b-instruct-2507` via OpenRouter, pinned to SiliconFlow (fp8), temperature 0 |
| Calls | 2,200: 200 single, 1,000 matched single, 1,000 multi-agent (exactly 5 per shot for both) |
| Failures | **0** of 600 predictions; every call was served by SiliconFlow |
| Budget matched | yes, on every shot (5 calls each) |
| Missing box values | shown as null in 10 prompt fields over 200 shots (`defender_closing_bhps` 4, `shooter_speed_bhps` 3, `jump_bh` 2, `ball_rise_bhps` 1) |
| Cost | **$0.53** for the test run (plus $0.027 for the validation smoke run) |
| Wall time | about 4 hours on one connection (15:32–19:38 UTC, 29 Nov 2026) |

## Interpretation

**The multi-agent system's problem is its average level, not its ranking.** All three LLMs
ranked shots about equally well (AUC 0.60–0.61, close to XGBoost + boxes at 0.59), but they
predicted too many makes. The actual make rate was 34%; the matched single LLM averaged 39%,
the single call 40% and the multi-agent system 44%. The tabular models, trained on BasketEvent
data, averaged 27–28%.

![Mean predicted probability vs. actual make rate](results/figures/mean_vs_actual.png)

Looking at the specialists' answers shows where the multi-agent system's extra height comes
from. This is a descriptive breakdown done after the test run (`multi_agent_mean_p_make_by_role`
in `results/summary.json`), not a planned test:

| Multi-agent role | Mean P(make) |
|---|---:|
| Game context analyst | 0.48 |
| Player history analyst | 0.37 |
| Shot mechanics analyst | 0.52 |
| Defensive context analyst | 0.53 |
| **Aggregator (final answer)** | **0.44** |

Three of the four specialists see no information that tells them how often shots go in, so
they start near 50%. Only the player-history analyst, which sees a make rate, lands near the
true level. The aggregator averages towards the specialists, so it ends up higher than a single
analyst who sees every feature at once. This is the same overconfidence problem found on Kaggle
data in [04](../04_brier_followup/README.md), where anchoring to training make rates fixed most
of it. That fix was not used here, because the protocol froze the H2-style prompts.

**Comparison with 02.** In the pre-registered H2 test (02), the multi-agent system beat the
matched single LLM by 0.025. Here the point estimate goes the other way. The two can't be
compared directly: 08 uses a different model (Qwen3-30B-A3B instead of the frozen Qwen3-4B),
different data (2025-26 BasketEvent, not Kaggle 2014-15), different inputs (box features, no
defender distance in feet, shot clock, dribbles or touch time) and a four-specialist layout.
08 does not overturn 02. It shows the multi-agent benefit did not carry over to this setting.

**Comparison with XGBoost.** The LLMs see 16 described features and no training data, yet land
within about 0.01 Brier of XGBoost trained on 152 games. Most of that gap is the overprediction
above. But the comparison is not input-matched (XGBoost also saw shot-chart fields), and with
200 shots the intervals are about ±0.02 wide, so this result can't say which is better.

**Box features.** As in the full H1 test, the box features did not help XGBoost on these
shots (+0.0001). For the LLMs, the box features were the only shot-level detail besides
distance. The single LLM ranked shots slightly better than XGBoost + boxes (AUC 0.61 vs. 0.59),
but this experiment had no LLM condition without box features, so it can't measure what the
boxes added.

### Worked example

[`worked_example.md`](worked_example.md) shows one shot end to end, chosen by the rule fixed in
the protocol (the first selected shot ID, `nba:0022500233:242`, a made 17-foot two). It shows
the 16 inputs, each specialist's probability and reasoning (55%, 38%, 78%, 32%), the
aggregator's 42%, and every other model's probability. One shot shows how the system reasons;
it says nothing about which model is better.

## Deviations from the original plan

All of these were written into the protocol before the test run, except the last three, which
happened during or after it.

1. **Model.** The plan was the frozen H2 model, `qwen3:4b-instruct` on local Ollama. On this
   laptop one box-feature prompt took 193 s, so 2,200 calls would take 4–5 days. The run used
   Qwen3-30B-A3B Instruct 2507 (the same Qwen3 2507 instruct release) through OpenRouter
   instead, pinned to one provider. One local smoke attempt was aborted after a 240 s timeout,
   and one local call was timed by hand on a validation shot; neither touched the test split.
2. **Sampling.** The balanced-by-game sampler needs at least 6 eligible shots per game; one test
   game has 3. The plain hash sampler (`legacy_hash_v1`, seed 42) was used. It was checked on
   shot IDs only, with no outcomes, and covers all 34 games (1–12 shots each).
3. **Extra comparison.** `llm_multi` − `llm_single` was added as a secondary comparison in
   the protocol.
4. **Interrupted run (during).** Claude Code stopped the shell that launched the run because
   the laptop ran low on memory, while the session was idle. The Python run itself kept going
   and finished on its own, with no failures. Nothing about the inputs changed. The provenance
   file records the run (15:32–19:38 UTC).
5. **Cached rerun (after).** The runner script was run once more after the run had finished,
   to record the final status. It made 0 calls and cost $0; every answer came from the cache.
   This is why the provenance file has two attempt blocks and `results/experiment.json` lists
   two executions. The first execution made all 2,200 calls.
6. **Analysis additions (after).** The provenance is now kept as ordered lines and the usage of
   every execution is reported, so the rerun no longer hides the first execution's numbers. The
   mean probability per multi-agent role was added as a descriptive table. The Brier figure's
   legend was moved off the bars. None of these change any reported metric or comparison.

## Limitations

- **Small sample.** 200 shots in 34 games. The primary interval is about ±0.009 wide, and the
  XGBoost comparisons are about ±0.022 wide. Smaller differences would not be detected.
- **Not the frozen H2 model.** A difference from 02 can't be put down to the box features alone.
- **One hosted provider.** Temperature 0 on a hosted model is close to deterministic, but not
  guaranteed, and the provider supports no seed.
- **Unmatched inputs for XGBoost.** XGBoost also saw shot-chart fields and was trained on 152
  games; the LLMs see 16 described features and no training data.
- **Box features are proxies.** They are image-based, in units of the shooter's box height, not
  physical measurements. The 2025-26 data lacks defender distance in feet, shot clock, dribbles
  and touch time.
- **The H1 test shots were used before**, once, to score XGBoost. The LLM conditions were never
  tuned on them; the XGBoost numbers are read from that one scoring.
- **No calibration fix.** The LLMs' overprediction is the main source of error here. Correcting
  it (as in 04) would be a new experiment and would need new validation-only tuning.

## Reproduction

From the repository root, with the BasketEvent cohort in
`data/processed/basketevent_cohort_rebuild/` and `OPENROUTER_API_KEY` in the gitignored `.env`:

```bash
git checkout 25d2e78          # the protocol commit; the runner checks the frozen file hashes
bash experiments/h2/08_unified_cv_comparison/run_unified_test.sh
git checkout -                # back to this branch for the analysis
PYTHONPATH=src uv run --frozen --all-extras python \
    experiments/h2/08_unified_cv_comparison/analyze.py \
    artifacts/h2_08_unified_test_200 experiments/h2/08_unified_cv_comparison/results
PYTHONPATH=src uv run --frozen --all-extras python \
    experiments/h2/08_unified_cv_comparison/make_figures.py \
    experiments/h2/08_unified_cv_comparison/results
```

`analyze.py` refuses an output folder that is not empty. The runner resumes from
`artifacts/h2_08_unified_test_200/cache`, so an interrupted run only repeats unfinished calls.
The H1 comparators are read from `reports/basketevent_h1_test/test_predictions_seed_mean.csv`;
no model is refit or rescored.

The validation smoke run (10 shots) called `run_openrouter.py` directly:

```bash
uv run --frozen --all-extras python experiments/h2/08_unified_cv_comparison/run_openrouter.py \
    --split validation --limit 10 --output artifacts/h2_08_smoke_validation_10_openrouter
```

## Files

| Path | What it is |
|---|---|
| [protocol.md](protocol.md) | frozen design, decision rule, stated limitations |
| [run_unified_test.sh](run_unified_test.sh) | frozen test runner (hash and clean-tree checks, retries through the cache) |
| [run_openrouter.py](run_openrouter.py) | runs `nba_shots.agents.run_agents` with the OpenRouter client |
| [openrouter_client.py](openrouter_client.py) | pinned-provider client: cost cap, retries, no fallbacks, never logs the key |
| [analyze.py](analyze.py) | metrics, paired comparisons, worked example, run metadata |
| [make_figures.py](make_figures.py) | the three figures |
| [worked_example.md](worked_example.md) | one test shot end to end |
| `results/predictions.csv` | one row per shot and model (7 × 200) |
| `results/predictions.jsonl` | LLM predictions with every call's role, probability and reasoning |
| `results/selection.csv` | the 200 selected shot IDs |
| `results/summary.json` | metrics, comparisons, failures, per-role means |
| `results/experiment.json` | model, hashes, provenance, usage and cost per execution |
| `results/figures/` | Brier, paired effects, mean vs. actual |

The code changes behind this experiment are on this branch: `65a8cba` adds the opt-in
box-feature, four-specialist profile (`--feature-set boxes --agent-layout four`), and `d9222ea`
adds a regression test that the default H2 prompts are byte-identical to `main`.
