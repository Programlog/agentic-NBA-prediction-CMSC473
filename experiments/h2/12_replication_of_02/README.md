# Experiment 12: pre-registered replication of experiment 02

**Answer: replicated.** On 544 fresh Kaggle 2014-15 test shots from 136 games, the multi-agent
LLM again beat the budget-matched single LLM. The Brier difference (multi − single) is
**−0.0135, 95% interval [−0.0215, −0.0056]**, entirely below 0. That was the pre-registered
decision rule ([protocol](protocol.md), commit `4bbf2c0`, frozen before any test call).

- **Effect size:** about half of 02's −0.0252.
- **Pooled 02 + 12 estimate:** −0.0152 [−0.0225, −0.0080].
- **What drives it:** 02 suggested most of the gain comes from multi-agent overpredicting makes
  less, and 12 confirms this. With each condition's mean shifted to the actual make rate, the
  difference is −0.0027 [−0.0097, +0.0044], which is not detectable.
- **References:** both LLMs remain worse than every reference model, including the constant
  make rate.

## Results (544 shots, 136 games, make rate 44.9%)

| Model | Brier | Log loss | ROC-AUC | Accuracy | Mean P(make) |
|---|---:|---:|---:|---:|---:|
| Constant (reference) | 0.2474 | 0.6879 | 0.500 | 0.552 | 45.5% |
| Logistic regression (reference) | 0.2345 | 0.6617 | 0.634 | 0.610 | 45.5% |
| XGBoost (reference, rebuilt; deviation 4) | **0.2274** | **0.6444** | **0.650** | **0.621** | 45.9% |
| Single LLM, 3 calls (`llm_single_budget`) | 0.2747 | 0.7609 | 0.599 | 0.535 | 62.2% |
| Multi-agent, 3 calls (`llm_multi`) | 0.2612 | 0.7211 | 0.592 | 0.537 | 58.7% |

All 1,088 shot-conditions succeeded with exactly 3 calls each, so there were no failures and none
were excluded from the pairing. For comparison, on 02's 100 shots the Brier scores were:
- single 0.2735, multi 0.2483;
- XGBoost 0.2056, logistic regression 0.2198, constant 0.2448.

![Brier of every model](results/figures/brier_all_models.png)

## Primary comparison

| | Shots (games) | Δ Brier, multi − single | 95% interval | Bootstrap SE |
|---|---|---:|---|---:|
| Experiment 02 | 100 (50) | −0.0252 | [−0.0441, −0.0073] | 0.0096 |
| **Experiment 12** | **544 (136)** | **−0.0135** | **[−0.0215, −0.0056]** | **0.0040** |
| Pooled 02 + 12 (inverse-variance fixed effect) | 644 | −0.0152 | [−0.0225, −0.0080] | 0.0037 |

- **Method:** 02's paired game bootstrap (`evaluation.paired_common_success_comparison`), 1,000
  resamples, seed 42.
- **Verdict:** the interval lies entirely below 0, so the verdict is **replicated**.
- **Pool weights:** 0.15 for 02 and 0.85 for 12. As declared in the protocol, the pool is
  descriptive; 12's own interval decides the verdict.
- **Log loss** agrees with Brier: 0.7211 for multi vs. 0.7609 for single.
- **12 vs. 02 (not pre-registered):** 12's estimate is smaller than 02's.
  - 02's point estimate lies just outside 12's interval.
  - The two differ by 0.0117 (SE 0.0104, z ≈ 1.1), which is consistent with sampling error.
  - A first, smaller study often overestimates the effect, as 02 appears to have.

![Effect intervals](results/figures/effect_intervals.png)

## Why multi-agent wins: the calibration-shift diagnosis

Both LLMs predict makes far too often:

| Condition | Mean P(make) | Actual make rate | Overprediction |
|---|---:|---:|---:|
| Single LLM | 62.2% | 44.9% | 17.3 points |
| Multi-agent | 58.7% | 44.9% | 13.9 points |

The squared mean error alone accounts for about 0.011 of the 0.0135 Brier gap:
- single (0.622 − 0.449)² = 0.030;
- multi (0.587 − 0.449)² = 0.019.

02's diagnosis tests this directly. It shifts each condition's predictions so their mean equals
the actual make rate (clipped to [0, 1]) and recomputes Δ:

| | Δ as run | Δ after the shift |
|---|---:|---|
| Experiment 02 | −0.0252 | −0.0080 [−0.0231, +0.0060] |
| Experiment 12 | −0.0135 | **−0.0027 [−0.0097, +0.0044]** |

About 80% of 12's effect is the mean level. Without it the difference is not detectable, and
ROC-AUC is the same (0.592 vs. 0.599), so multi-agent does not rank shots better. The shift
uses the outcomes, so it is a diagnosis, not a usable model (as in 02).

In short, the multi-agent pipeline is **less overconfident about makes than a single LLM given
the same 3 calls**. It is not better at telling makes from misses. Experiment 04 is consistent
with this: once both are recalibrated, multi-agent and single-agent tie on test.

![Mean prediction vs actual](results/figures/mean_vs_actual.png)

## LLMs vs. the references (descriptive)

Paired game bootstrap; a positive value means the LLM is worse.

| LLM − reference | Single LLM | Multi-agent |
|---|---|---|
| − constant | +0.0273 [+0.0092, +0.0459] | +0.0138 [+0.0001, +0.0278] |
| − logistic regression | +0.0402 [+0.0246, +0.0554] | +0.0267 [+0.0151, +0.0386] |
| − XGBoost | +0.0473 [+0.0314, +0.0636] | +0.0338 [+0.0215, +0.0466] |

Both LLMs are worse than all three references. Multi-agent is even slightly worse than
predicting the training make rate for every shot.

A descriptive [failure analysis](failure_analysis.md) of 02's and 12's saved predictions (no
LLM calls) shows where the LLMs fail. Their costliest errors are misses near the rim with a close
defender that they called likely makes. They overpredict makes in every distance, defender and
shot-clock bin, and multi-agent's advantage appears in every bin.

## Power (pre-registered table)

| True effect | Power at N = 100 (02) | Power at N = 544 (12) |
|---|---:|---:|
| 0.025 | 74% | >99.9% |
| 0.013 | 27% | 88% |
| 0.008 | 13% | 49% |

The observed 0.0135 is close to the 0.013 row: 12 had 88% power for an effect that size.

## Interpretation

- **The H2 result holds.** With the same 3-call budget, the multi-agent CrewAI pipeline gets a
  lower Brier score than a single LLM. 12 confirms this on 5× the shots, in 136 games instead of
  50, on different hardware.
- **The effect is about half 02's**, and most of it is calibration: the multi-agent pipeline
  overpredicts makes by 3.5 points less.
- **No LLM is close to the tabular models.** This is unchanged from 02.

## Deviations (all declared in the protocol before the run)

1. **Hardware:**
   - Google Colab Tesla T4 (Linux, Ollama 0.40.19, Python 3.12.16), instead of 02's Apple M2
     (macOS, Ollama 0.40.8).
   - The same model digest `0edcdef3…`, checked before the run and recorded in the manifest.
2. **Equivalence check:** on 02's first 3 test shots, 4 of 6 probabilities differed from 02's,
   with the same digest. That is hardware nondeterminism. 12 replicates the model, prompts and
   settings, not 02's exact per-shot outputs.
3. **`llm_single` was not run.** It was 02's secondary comparison.
4. **XGBoost reference:** the rebuilt day-1 XGBoost does not reproduce 02's (largest difference
   0.045 on 02's shots). It was used anyway, by decision before the run. The constant and logistic
   regression reproduce 02 exactly. The references do not enter the primary comparison.
5. **Sample:** 4 shots per game in 136 games, vs. 02's 2 per game in 50 games, from the same
   test split.

No deviation arose during the run:
- one execution;
- no failures, retries or resumed shots;
- no interim look at scores;
- the analysis was run once.

## Limitations

- One small local model (qwen3 4B) and one season of public tabular data (2014-15).
- The test games are the ones 02 and experiments 04–07 drew from; only the shots are new.
- **Different shots per game:** 4 shots per game means shots within a game are correlated. The
  game bootstrap accounts for that, but the power table's √N scaling is an approximation.
- **What the comparison covers:** the effect is mostly mean calibration. A simple recalibration
  of the single LLM would likely remove it (04, and the shift diagnosis above). The result
  compares the two pipelines *as frozen*, not their best calibrated versions.
- **The XGBoost reference is a rebuild** (deviation 4). The LLMs trail even the constant, so this
  doesn't change any conclusion about them.

## Cost

| Item | Value |
|---|---|
| GPU | Colab Tesla T4, 1 session |
| Test run | 12,124 s = **3.37 GPU hours** (22:42–02:04 UTC), about 22.3 s per shot for both conditions |
| Checks before the run | Equivalence (3 shots) and timing (3 validation shots): a few GPU minutes |
| LLM calls | 3,264 (1,632 per condition) |
| Tokens | 3.50 M prompt, 0.56 M completion |
| API spend | $0. Local Ollama only, no hosted API |

## Files

| File | Contents |
|---|---|
| [protocol.md](protocol.md) | frozen design, N, decision rule, deviations |
| [selection.csv](selection.csv) | the 544 shots (digest `84dd1792…a756`) |
| [exclusions.csv](exclusions.csv), [pool.json](pool.json) | 1,000 earlier test shots excluded; fresh pool of 16,928 shots in 136 games |
| [reference_check.json](reference_check.json) | rebuilt references vs. 02 |
| `selection.py`, `references.py` | selection and reference scoring (laptop) |
| `run_frozen.py`, `colab_run.ipynb`, `build_notebook.py`, [COLAB.md](COLAB.md) | Colab runner using 64ee854's `agents.py` unchanged |
| `analyze.py`, `make_figures.py` | analysis and figures |
| `results/predictions.csv` | every model's prediction on every shot (long format) |
| `results/summary.json` | all numbers in this README |
| `results/experiment.json` | run manifest: hashes, digest, GPU, Ollama, timings |
| `results/figures/` | the three figures above |
| [failure_analysis.md](failure_analysis.md), `failure_analysis.py` | descriptive failure analysis of 02 and 12 (added after the analysis; not pre-registered) |

## Reproduction

The selection and references run on the laptop. `artifacts/day1` comes from
`nba-shots baseline --output artifacts/day1`; its data hash is checked.

```bash
PYTHONPATH=src uv run --frozen python experiments/h2/12_replication_of_02/selection.py --n 544
PYTHONPATH=src uv run --frozen --all-extras python experiments/h2/12_replication_of_02/references.py
```

LLM run on Colab: open `colab_run.ipynb` (see [COLAB.md](COLAB.md)) and run cells 1–10. Cell 9:

```bash
cd /content/frozen && uv run --frozen --all-extras --python 3.12 python \
    /content/repo/experiments/h2/12_replication_of_02/run_frozen.py --mode final --final
```

Unzip `exp12_results.zip` to `artifacts/h2_12_colab/`, then:

```bash
PYTHONPATH=src uv run --frozen --all-extras python \
    experiments/h2/12_replication_of_02/analyze.py artifacts/h2_12_colab/final
PYTHONPATH=src uv run --frozen --all-extras python experiments/h2/12_replication_of_02/make_figures.py
PYTHONPATH=src uv run --frozen --all-extras python -m pytest -q tests/test_h2_12_replication.py
```

`analyze.py` refuses to run if `results/summary.json` already exists.
