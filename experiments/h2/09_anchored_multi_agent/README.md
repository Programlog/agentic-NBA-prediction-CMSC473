# Experiment 09: Anchored Multi-Agent LLM on Fresh H1 Test Shots

**Status:** validation complete; test run pending.
**Protocol:** [protocol.md](protocol.md), committed before any experiment-09 LLM call (`0bd770f`).
**Role:** exploratory. It does not replace the pre-registered H2 result
([02](../02_final_test_100/README.md)) or the official H1 result.

## Variant choice (recorded before the test run)

On the 200 validation shots, `llm_multi_anchor` had the lower Brier score of the two
multi-agent variants (0.1989 vs. 0.2022 on all attempted shots; 0.1996 vs. 0.2022 on the 199
shots where every model succeeded). By the rule in the protocol, **`llm_multi_anchor` goes to
the test**. `llm_multi_delta` is not run on the test split.

Validation results, 199 shots where every model succeeded (32 games, make rate 28.1%):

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

Validation answers nothing; it only chose the variant. Validation run: 800 predictions,
3,000+ calls, $0.81, every call served by SiliconFlow. Failures: 11 `llm_multi_delta` shots
first returned an answer cut off at the 512-token limit; the run was resumed twice (the
protocol's retry through the cache), and 1 shot (`nba:0022500218:222`) still failed and stays
reported as a failure. One of the 11 was retried by hand while diagnosing the error (one call,
$0.0004, written to the same cache). No other condition had a failure.
