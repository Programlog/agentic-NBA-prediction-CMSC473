# Experiment 10: Matched Inputs for XGBoost, Single and Multi-Agent LLMs, With and Without CV

**Status:** complete.
**Protocol:** [protocol.md](protocol.md), committed before any experiment-10 LLM call and before
any experiment-10 model was scored on a test shot (`26d8a65`).
**Role:** exploratory. The test shots are new to every model, but they come from the 34 H1 test
games already used by H1, 08 and 09 (no unused game cohort exists). It does not replace the
pre-registered H2 result ([02](../02_final_test_100/README.md)) or the official H1 result
([docs/h1_results.md](../../../docs/h1_results.md)).

## Answer

We gave XGBoost, a single LLM, and multiple agents the same predictor information on 500
BasketEvent jump shots, with and without CV features. **None of the nine planned comparisons
showed a clear difference.** Every 95% interval includes zero, including after the Bonferroni
adjustment for testing several comparisons.

- **CV features:** the point estimates favour CV for XGBoost (−0.0019 Brier) and the single LLM
  (−0.0008), and go against it for the multi-agent LLM (+0.0008). None of the three is
  detectable, and whether the CV effect differs between architectures is also inconclusive.
- **Multi-agent vs. single LLM** (same calls, same information): −0.0008 without CV and +0.0009
  with CV. Neither is detectable. As in 08 and 09, the multi-agent system did not beat the
  single LLM.
- **LLMs vs. XGBoost** (same information): every point estimate favours XGBoost (+0.0005 to
  +0.0032), none detectably. The best model was XGBoost + CV (0.2098).
- **Cost:** the LLM systems cost $0.00015–$0.00145 and 7–45 seconds per shot. XGBoost costs no
  API money and predicts in about 40 microseconds per shot on a laptop CPU. On these data the
  extra cost bought no detectable accuracy.

"No detectable difference" means the 500 shots cannot separate the models, not that they are
equivalent. The 95% intervals are about ±0.001 to ±0.005 Brier wide.

## Why this experiment

Our proposal promised one comparison of four systems: XGBoost, XGBoost with computer-vision
(CV) features, a single LLM, and a multi-agent LLM. Experiments 08 and 09 put the LLMs and
XGBoost on the same BasketEvent shots, but two gaps remained:

1. **The inputs were not matched.** XGBoost also saw shot-chart fields (court x/y, shot type,
   zone, area) that the LLMs never saw.
2. **There was no LLM condition without CV features**, so we could not tell whether the box
   features help an LLM.

Experiment 10 closes both gaps with a 2 × 3 design: three architectures, each with and without
the CV features, all on the same shots with the same predictor information.

## How the inputs were matched

| Condition | Features (identical for XGBoost, logistic regression and every LLM call) |
|---|---|
| **Tabular** (7) | shot distance, shot value (2 or 3), period, game clock, home/away, the shooter's earlier-date attempts and make rate |
| **+ CV** (14) | the 7 above + release height, jump, shooter speed, nearest-defender distance, defenders within one body height, defender closing speed, defender arms up |

- **XGBoost lost its extra fields** rather than the LLMs gaining new ones. The shot-chart fields
  are gone, and XGBoost uses H1's frozen design D0 otherwise (same population, preprocessing and
  hyperparameters, six seeds averaged).
- **Two box features were left out for every model.** While checking that every feature is known
  at release, we found that H1's `ball_rise_bhps` (the ball's climb over the 0.16 s *after*
  release) and `defender_in_front` (which side the basket is on, judged from the ball's flight
  *after* release) use post-release frames. Experiment 10 drops them. An exploratory XGBoost with
  all nine H1 box features scored the same as the 7-feature version (Δ +0.0000 [−0.0003,
  +0.0004]), so leaving them out changed nothing measurable.
- **The LLM prompts differ only in the CV content.** Both conditions use 09's anchored prompt
  (with the training base rate for the shot's value and distance). The tabular prompt is the
  + CV prompt with the box sentence and box definitions deleted, and nothing else changed
  ([prompts_matched.py](prompts_matched.py)).
- **Checked in code, not assumed:**
  - every fitted supervised pipeline's input columns are compared with the feature list;
  - every tabular prompt is refused at run time if it contains a CV name or box vocabulary;
  - every prompt is refused if it contains the shot, game or player ID, the label, or a
    post-release feature name;
  - every prediction records the features it was shown, and the analysis rejects any mismatch.
- **Same architecture and budget.** The multi-agent system is 09's: game context, player history,
  shot mechanics and defensive context specialists, then an aggregator. All four specialists are
  always called, so every multi-agent and budget-matched single-LLM shot used exactly 5 calls.
  Without CV the defensive specialist has no inputs (2025-26 data has no traditional defensive
  measurement), so it can only report the base rate.
- **Training differs, and that is not hidden.** The supervised models are fit on 6,442 training
  shots. The LLMs are not trained: they get a base-rate table computed from those same training
  shots, plus whatever the model learned in pre-training. Matched predictor information does
  not mean matched training knowledge.

## Setup

| | |
|---|---|
| Test shots | 500 H1 test shots never shown to an LLM (33 games, 16–20 Nov 2025), hash sample, seed 42; make rate 30.8% |
| Validation shots | 09's 200 validation shots (32 games), used only to check the pipeline; nothing was tuned |
| Supervised models | constant, logistic regression, XGBoost, XGBoost + CV; fit on the 152 training games |
| LLM | `qwen/qwen3-30b-a3b-instruct-2507` via OpenRouter, pinned to SiliconFlow (fp8), temperature 0, ≤ 512 output tokens, JSON output |
| LLM conditions | single LLM 1 call; single LLM with matched calls (5); multi-agent (4 specialists + aggregator); each without and with CV |
| Statistics | Brier (primary); paired bootstrap of whole games (1,000 resamples, seed 42); 9 primary comparisons, Bonferroni-adjusted (99.44%) |

## Results (test, 500 shots)

Every model predicted every shot (0 failures out of 3,000 LLM predictions), so the "common
shots" and "all attempted" tables are the same.

| Model | Features | Brier ↓ | Log loss ↓ | ROC-AUC ↑ | Accuracy | Mean P(make) | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Constant | – | 0.2142 | 0.620 | 0.500 | 0.692 | 0.275 | 0.033 |
| Logistic regression | tabular | 0.2126 | 0.617 | 0.569 | 0.692 | 0.270 | 0.050 |
| XGBoost | tabular | 0.2117 | 0.614 | 0.580 | 0.692 | 0.269 | 0.046 |
| **XGBoost + CV** | + CV | **0.2098** | **0.611** | **0.592** | 0.692 | 0.273 | 0.035 |
| Single LLM, 1 call | tabular | 0.2132 | 0.619 | 0.547 | 0.692 | 0.274 | 0.046 |
| Single LLM, 1 call + CV | + CV | 0.2117 | 0.615 | 0.559 | **0.696** | 0.270 | 0.046 |
| Single LLM (matched calls) | tabular | 0.2129 | 0.618 | 0.554 | 0.692 | 0.274 | 0.045 |
| Single LLM + CV (matched calls) | + CV | 0.2121 | 0.616 | 0.567 | 0.692 | 0.265 | 0.065 |
| Multi-agent | tabular | 0.2122 | 0.616 | 0.551 | 0.692 | 0.275 | 0.052 |
| Multi-agent + CV | + CV | 0.2130 | 0.619 | 0.570 | 0.692 | 0.249 | 0.059 |

ECE is the expected calibration error (10 bins). Accuracy at 0.5 is close to "always miss"
(69.2%) for every model, because almost no prediction goes above 50%.

![Brier score for all ten models](results_test/figures/brier_all_models.png)

### Planned comparisons

Δ = Brier(first) − Brier(second); negative favours the first model.

| # | Question | Comparison | Δ Brier | 95% interval | Adjusted (99.44%) | Verdict |
|---|---|---|---:|---|---|---|
| 1 | CV helps XGBoost? | XGBoost + CV − XGBoost | −0.0019 | [−0.0049, +0.0015] | [−0.0062, +0.0027] | no detectable difference |
| 2 | CV helps single LLM? | Single + CV − Single | −0.0008 | [−0.0035, +0.0020] | [−0.0045, +0.0033] | no detectable difference |
| 3 | CV helps multi-agent? | Multi + CV − Multi | +0.0008 | [−0.0024, +0.0046] | [−0.0043, +0.0063] | no detectable difference |
| 4 | Multi beats single, no CV? | Multi − Single | −0.0008 | [−0.0022, +0.0005] | [−0.0026, +0.0009] | no detectable difference |
| 5 | Multi beats single, + CV? | Multi + CV − Single + CV | +0.0009 | [−0.0017, +0.0033] | [−0.0028, +0.0041] | no detectable difference |
| 6 | Multi vs. XGBoost, no CV | Multi − XGBoost | +0.0005 | [−0.0019, +0.0030] | [−0.0030, +0.0042] | no detectable difference |
| 7 | Multi vs. XGBoost, + CV | Multi + CV − XGBoost + CV | +0.0032 | [−0.0016, +0.0079] | [−0.0038, +0.0097] | no detectable difference |
| 8 | Single vs. XGBoost, no CV | Single − XGBoost | +0.0012 | [−0.0012, +0.0036] | [−0.0022, +0.0046] | no detectable difference |
| 9 | Single vs. XGBoost, + CV | Single + CV − XGBoost + CV | +0.0023 | [−0.0024, +0.0066] | [−0.0048, +0.0085] | no detectable difference |

"Single" is the budget-matched single LLM (5 calls).

![Paired comparisons](results_test/figures/paired_effects.png)

### Does the CV effect depend on the architecture? (exploratory)

| Comparison | Δ | 95% interval |
|---|---:|---|
| CV effect on XGBoost − CV effect on single LLM | −0.0011 | [−0.0049, +0.0030] |
| CV effect on XGBoost − CV effect on multi-agent | −0.0028 | [−0.0076, +0.0022] |
| CV effect on single LLM − CV effect on multi-agent | −0.0017 | [−0.0040, +0.0007] |
| Single LLM 1 call: + CV − without | −0.0015 | [−0.0046, +0.0016] |
| Logistic regression − XGBoost | +0.0008 | [−0.0011, +0.0029] |
| XGBoost with all nine H1 box features − XGBoost + CV (7) | +0.0000 | [−0.0003, +0.0004] |

![CV effect by architecture](results_test/figures/cv_effect_by_architecture.png)

## Interpretation

**Did CV features help?** For XGBoost, the estimate (−0.0019) points the same way as H1's
official test (−0.0007 on 1,546 shots), but 500 shots cannot confirm it. For the LLMs the
estimates are small and go both ways. On validation, CV made XGBoost *worse* (+0.0052), which is
a reminder of how noisy differences of this size are on a few hundred shots.

**Did multiple agents help?** No detectable benefit, with or without CV. The specialists' answers
(in `results_test/predictions.jsonl`; descriptive counts, not planned tests) show why:

- **Without CV the specialists mostly repeat the base rate.** Their average predictions are all
  27.4–27.5%, and the aggregator's answer is within half a point of the base rate on 413 of 500
  shots (83%). There is little for the aggregator to combine.
- **With CV the defensive specialist dominates.** It goes below the base rate on 375 of 500
  shots (75%; average 22.8%), and the aggregator copies its number exactly on 96 shots (19%),
  far more often than any other specialist's (37–40 shots each). The final answer averages
  24.9%, below the actual 30.8%, so the multi-agent + CV system ended up the most
  underconfident model, which hurt its Brier score.

![Mean prediction vs. actual make rate](results_test/figures/mean_vs_actual.png)

**LLMs vs. XGBoost.** With identical information, the LLMs came within about 0.001–0.003 Brier
of XGBoost but never beat it. Every model under-predicted makes on these games (30.8% made, 27.5%
in training), which is the training base rate showing through.

**Ranking vs. calibration.** XGBoost + CV ranks shots best (AUC 0.592); the LLMs with CV rank
better than without (AUC 0.559–0.570 vs. 0.547–0.554), which suggests the box features carry
some signal for the LLMs too. But the gain is too small to show in the Brier score, and the
multi-agent + CV system's low average offsets it.

![Reliability](results_test/figures/reliability.png)

### Costs and trade-offs

Per shot, measured in this run. LLM costs count every call a condition needs, as if run on its
own. Latency is the sum of the shot's sequential API calls.

| Model | Calls | Prompt tokens | Output tokens | API cost (US$) | Latency |
|---|---:|---:|---:|---:|---:|
| Single LLM, 1 call | 1 | 1,082 | 177 | 0.00015 | 8.2 s |
| Single LLM, 1 call + CV | 1 | 1,934 | 239 | 0.00025 | 7.4 s |
| Single LLM (matched) | 5 | 7,149 | 879 | 0.00091 | 43.2 s |
| Single LLM + CV (matched) | 5 | 12,070 | 1,219 | 0.00145 | 45.2 s |
| Multi-agent | 5 | 5,681 | 621 | 0.00070 | 27.8 s |
| Multi-agent + CV | 5 | 9,590 | 839 | 0.00112 | 34.6 s |

Supervised models (laptop CPU, Intel i5-8250U): fitting takes 0.05 s (constant, logistic
regression) to 0.24 s (XGBoost + CV) per seed on 6,442 shots, and prediction about 20–50
microseconds per shot. They have no API cost. We did not price local compute, so no dollar
figure is given for them.

The multi-agent system is cheaper per shot than the budget-matched single LLM (each specialist
sees a shorter prompt) but slower than one call. None of the LLM systems bought a detectable
gain over XGBoost for the money and time.

![Brier vs. cost](results_test/figures/brier_vs_cost.png)
![Brier vs. latency](results_test/figures/brier_vs_latency.png)

## Worked example and case studies

- [results_test/worked_example.md](results_test/worked_example.md) follows one shot (the first
  selected shot ID, as fixed in the protocol): a made 27-foot three by a home player with a 26%
  earlier make rate. Without CV every specialist and the aggregator stay at the 23.5% base rate.
  With CV, the defensive specialist sees a close, closing defender with arms up and drops to 18%,
  and the aggregator follows it to 18%. XGBoost gives 19% without CV and 20% with it. The shot
  went in. It shows how the systems reason, not which is better.
- [results_test/failure_cases.md](results_test/failure_cases.md) lists, by fixed rules, the shots
  where CV helped or hurt each architecture most, where XGBoost and the multi-agent system
  disagreed most in each direction, where multi-agent and the single LLM differed most, and
  where the four specialists disagreed most. Two patterns stand out (descriptive only):
  - The three shots where CV hurt the multi-agent system most were all made shots. On each, the
    other three specialists said 38–41%, the defensive specialist said 18–21%, and the aggregator
    copied the defensive specialist exactly.
  - XGBoost's largest CV changes move a shot by about 10 points either way. The multi-agent
    system's largest move it by 17–23 points, as the defensive specialist's reading becomes the
    final answer.

  On average, the four specialists in the multi-agent + CV system were 6.8 points apart.

## Deviations from the protocol

1. **Runner bug fixed during the test run.** When the time limit passed right after a condition
   finished, the runner stopped without counting the later conditions as unfinished, so one
   resumable piece exited as "complete" before the + CV conditions had started. We found this by
   checking the prediction counts, fixed the accounting, added a regression test
   (`test_time_limit_reports_conditions_it_never_reached`) and resumed. No prediction was
   affected; each execution's `run_experiments.py` hash is in `executions.jsonl`.
2. **More parallel calls.** The test run went from 12 to 24 workers part-way through, to finish
   faster. This changes speed only, not prompts or settings.
3. **Figure layout** (legend positions, label placement, cost axis labels) was adjusted after the
   test figures were drawn. No number changed.

The design choices that differ from 08 and 09 were made before any call and are in the protocol:
the 7 pre-release box features, all four specialists always called, and new prompts (so no 09
answer was reused).

## Limitations

- **Not an independent game cohort.** The 500 test shots were never shown to an LLM or to any
  experiment-10 model, but they come from the 34 H1 test games used before. This makes the
  experiment exploratory.
- **Power.** 500 shots in 33 games. With nine comparisons and the Bonferroni adjustment, the
  adjusted intervals reach 0.002–0.006 Brier on each side of the estimate, so smaller
  differences are unlikely to be detected.
- **Training is not matched.** XGBoost learned from 6,442 shots; the LLMs got a base-rate table
  from the same shots plus their pre-training.
- **XGBoost was not retuned** for the smaller feature set (H1's hyperparameters were tuned with
  the shot-chart fields).
- **Release timing still uses later frames.** The release frame itself is found by checking that
  the ball rises over the next 0.28 s, so whether a shot has a release (and is in the cohort) and
  which frame it is uses post-release motion. This is shared by every model.
- **The tabular defensive specialist has no input** and can only report the base rate.
- **One open model** (Qwen3-30B-A3B) from one provider. Hosted temperature 0 is close to, not
  exactly, deterministic.
- **The + CV LLM systems are not 08/09's systems:** they see 7 box features instead of 9 and
  always call all four specialists.

## Run facts

| | Smoke | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Shots | 5 | 200 | 500 | |
| LLM predictions | 30 | 1,200 | 3,000 | |
| Failed predictions | 0 | 0 | 0 | 0 |
| New API calls | 100 | 3,604 | 8,924 | 12,628 |
| API cost | $0.02 | $0.78 | $1.95 | **$2.75** |

Every call was served by SiliconFlow. The spending cap ($4.50 across all experiment-10 runs,
checked before every call with a reserve for calls in flight) was never reached.

## Reproduction

From the repository root, with the BasketEvent cohort in
`data/processed/basketevent_cohort_rebuild/` and `OPENROUTER_API_KEY` in the gitignored `.env`:

```bash
H=experiments/h2/10_matched_feature_comparison
PYTHONPATH=src uv run --frozen --all-extras python $H/prepare.py              # selections, integrity
PYTHONPATH=src uv run --frozen --all-extras python $H/fit_supervised.py --split validation
PYTHONPATH=src uv run --frozen --all-extras python $H/run_experiments.py \
    --split validation --workers 12 --output artifacts/h2_10_validation_200
PYTHONPATH=src uv run --frozen --all-extras python $H/fit_supervised.py --split test --final
PYTHONPATH=src uv run --frozen --all-extras python $H/run_experiments.py \
    --split test --final --workers 24 --output artifacts/h2_10_test_500
PYTHONPATH=src uv run --frozen --all-extras python $H/analyze.py \
    artifacts/h2_10_test_500 test $H/results_test
PYTHONPATH=src uv run --frozen --all-extras python $H/make_figures.py $H/results_test
```

- Add `--max-seconds 420` to run in resumable pieces; exit code 3 means "run again to continue".
- The runner resumes from its cache. `analyze.py` refuses a non-empty output folder.
- Tests: `uv run --frozen --all-extras python -m pytest -q tests/test_h2_10_matched_features.py`.

## Files

| Path | What it is |
|---|---|
| [protocol.md](protocol.md) | design, comparisons and decision rule, fixed before any call |
| [features.py](features.py) | the exact feature lists, supervised config and specialist inputs |
| [prompts_matched.py](prompts_matched.py) | 09's prompts reduced by deletion only |
| [prepare.py](prepare.py), [integrity.json](integrity.json) | selections and data-integrity checks |
| [fit_supervised.py](fit_supervised.py), [supervised_config.json](supervised_config.json) | supervised models on the matched features |
| [run_experiments.py](run_experiments.py) | LLM runner: cache, spending cap, prompt guards, resumable |
| [analyze.py](analyze.py), [make_figures.py](make_figures.py) | metrics, comparisons, costs, case studies, figures |
| `selection_validation.csv`, `selection_test.csv` | the fixed shot IDs |
| `results/` | supervised predictions and timing for both splits |
| `results_validation/`, `results_test/` | predictions (CSV, and every LLM call as JSONL), `summary.json`, case studies, worked example, figures |
