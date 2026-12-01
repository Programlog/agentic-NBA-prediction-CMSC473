# H2 Experiments: Multi-Agent vs. Single-Agent LLMs

**Our H2 question:** given the same information and features, does a multi-agent LLM pipeline
predict NBA shot success better than a single LLM? We also compare both with XGBoost.

Every H2 experiment lives in this folder, in the order it was run. Each
subfolder holds its write-up (`README.md`), the scripts that produced it, and
its committed results. Raw run caches stay in `artifacts/`, which Git ignores.

| # | Experiment | Split | Status | Headline result |
| --- | --- | --- | --- | --- |
| 01 | [30-shot validation pilot](01_validation_pilot_30/README.md) | validation, 30 shots | complete | No multi-agent benefit on 30 shots; used to develop the frozen protocol |
| 02 | [Final held-out test](02_final_test_100/README.md) (**pre-registered H2 result**) | test, 100 shots | complete, frozen | Multi-agent beat the budget-matched single LLM: Brier −0.025 [−0.044, −0.007]. No LLM beat XGBoost (0.206) |
| 03 | [Disagreement-aware aggregation](03_disagreement_aggregation/pilot_4_shots.md) | validation, 4 and 7 shots | exploratory, partial | Small Brier gains on very few shots; inconclusive |
| 04 | [Fixing LLM overconfidence](04_brier_followup/README.md) | validation, 100 shots (+ test recalibration) | complete, exploratory | Anchoring to training make rates: Brier 0.273 → 0.238. Recalibrated multi- and single-agent tie on test |
| 05 | [Stronger model: GPT-6 Luna](05_stronger_model/README.md) | validation + test, 100 shots each | complete, exploratory | Luna beats qwen by 0.03–0.06 Brier unanchored, but anchored qwen matches it (0.218 vs. 0.217); multi- and single-agent tie (−0.0004 [−0.002, +0.001]); best LLM 0.213 vs. XGBoost 0.206 |
| 06 | [Shooter history](06_shooter_history/README.md) | validation + test, 100 shots each | complete, exploratory | History helps multi-agent slightly (−0.004 [−0.009, −0.0003]); multi then beats single (−0.004 [−0.008, −0.001]); player names add nothing (model memorized season FG%); XGBoost still best |
| 07 | [Better prompts, similar shots, XGBoost as a tool](07_prompt_tuning/README.md) | validation 500 + test 1,000 shots | complete, exploratory | Rewritten prompts and similar shots don't reach XGBoost; with the XGBoost estimate as a tool the multi-agent system **ties** it (+0.0001 [−0.002, +0.002]) by mostly copying it; multi = single again |
| 08 | [All four systems on the same H1 test shots](08_unified_cv_comparison/README.md) | H1 (BasketEvent 2025-26) test, 200 shots | complete, exploratory | With box features and player history (Qwen3-30B-A3B via OpenRouter), multi-agent vs. matched single LLM: +0.0078 [−0.0014, +0.0164], no detectable difference. No LLM beat XGBoost (0.2246 multi vs. 0.2165); LLMs overpredict makes (44% vs. 34% actual) |

| 09 | [Anchored multi-agent on fresh H1 test shots](09_anchored_multi_agent/README.md) | H1 validation 200 + fresh test 400 shots | complete, exploratory | Training base rates fix the LLMs' overprediction (every LLM within 1.5 points of the 28% make rate), but multi-agent vs. matched single LLM: +0.0026 [−0.0005, +0.0055], no detectable difference. Anchored single LLM ties XGBoost + boxes (0.1903 each). Specialist "adjustments" were worse on validation |
| 10 | [Matched inputs, with and without CV](10_matched_feature_comparison/README.md) | H1 validation 200 + test 500 shots never shown to an LLM | complete, exploratory | XGBoost, single LLM and multi-agent LLM each with 7 traditional features and with 7 pre-release box features added; identical inputs within each condition. None of 9 planned comparisons is detectable: CV effect XGBoost −0.0019, single −0.0008, multi +0.0008; multi − single −0.0008 (no CV), +0.0009 (CV); XGBoost + CV best (0.2098). $2.75 |
| 11 | [Player-skill retrieval](11_player_skill_retrieval/README.md) | H1 validation 200 + the 446 remaining H1 test shots no LLM had seen | complete, exploratory | 2024-25 zone shooting given to XGBoost and the LLMs, plus the shooter's name to extra LLM conditions. None of 5 planned comparisons is detectable: prior season helps XGBoost −0.0011; the name adds +0.0003; multi − single −0.0010 (with name), −0.0021 (without); XGBoost + CV + PS best (0.1905); a plain average of the four specialists matches the LLM aggregator. $3.82 |
| 12 | [Pre-registered replication of 02](12_replication_of_02/README.md) | test, 544 fresh shots (136 games) | complete, pre-registered | **Replicated**: multi-agent beat the budget-matched single LLM, Brier −0.0135 [−0.0215, −0.0056] (about half 02's); pooled 02 + 12 −0.0152 [−0.0225, −0.0080]. Mostly calibration: with means shifted to the make rate, −0.0027 [−0.0097, +0.0044]. Both LLMs still worse than the constant, logistic regression and XGBoost (0.2274). Colab T4, 3.4 GPU hours |
| 13 | [Pre-release video tags](13_prerelease_video_tags/README.md) | BARD development, 118 verified releases | complete, exploratory | Multi-agent Brier was 0.089721 over 120 validation shots, a difference of −0.000309 [−0.001257, +0.000608] versus calibrated XGBoost. The baseline was constant, both pilot thresholds were missed, and reserved games stayed unopened. |

We use **02** to answer the primary H2 question under the rule fixed before testing.
**12** repeats that setup on new test shots. Experiments 01, 03–11, and 13 explore follow-up
ideas and are reported separately.

Call budgets are experiment-specific. The frozen 02 test used three calls per shot for each
primary LLM condition because the unavailable mechanics specialist was skipped. Experiments
08–11 use four specialists plus an aggregator and a five-call single-LLM control. The one-call
single LLM is a separate reference. Equal calls do not imply equal token counts or training.

In 10 and 11, the seven retained box measurements exclude the two explicit post-release
features; release selection and whole-clip filtering still look ahead. See
[H1 timing limitations](../../docs/h1_results.md#timing-and-preprocessing-limitations).

## Layout

```
experiments/h2/
├── 01_validation_pilot_30/       write-up only
├── 02_final_test_100/
│   ├── protocol.md               frozen before test inference
│   ├── README.md                 results, limitations, reproduction
│   ├── run_llm_final.sh          frozen runner (reproduce at commit 64ee854)
│   ├── make_figures.py
│   └── report/                   metrics, paired comparisons, predictions, figures
├── 03_disagreement_aggregation/
│   ├── pilot_4_shots.md
│   └── validation_10_partial.md
├── 04_brier_followup/
│   ├── README.md
│   ├── run_experiments.py        validation runner (cached Ollama calls)
│   ├── analyze.py                metrics, recalibration, game bootstrap
│   ├── make_figures.py
│   └── results/                  predictions, summary.json, figures
├── 05_stronger_model/
│   ├── README.md
│   ├── protocol.md               frozen before test calls
│   ├── openai_client.py          OpenAI client (cost cap, throttle)
│   ├── run_experiments.py        Ollama or OpenAI, validation or test
│   ├── analyze.py
│   ├── make_figures.py
│   └── results/                  per-run predictions, summary.json, figures
├── 06_shooter_history/
│   ├── README.md
│   ├── protocol.md               frozen before test calls
│   ├── prepare.py                history features + baselines with history
│   ├── run_experiments.py
│   ├── contamination.py          does the model remember season FG%?
│   ├── analyze.py
│   ├── make_figures.py
│   └── results/
├── 07_prompt_tuning/
│   ├── README.md
│   ├── protocol.md               validation rules + test protocol, frozen before calls
│   ├── prepare.py                selections, kNN evidence, rate tables, baselines
│   ├── prompts.py                prompt variants V0–V4
│   ├── run_experiments.py
│   ├── analyze.py
│   ├── make_figures.py
│   └── results/
├── 08_unified_cv_comparison/
│   ├── README.md
│   ├── protocol.md               frozen before test calls (25d2e78)
│   ├── run_unified_test.sh       frozen test runner
│   ├── run_openrouter.py         run_agents with the OpenRouter client
│   ├── openrouter_client.py      pinned provider, cost cap
│   ├── analyze.py
│   ├── make_figures.py
│   ├── worked_example.md
│   └── results/
├── 09_anchored_multi_agent/
│   ├── README.md
│   ├── protocol.md               frozen before any call (0bd770f)
│   ├── prepare.py                training base rates, shot selections
│   ├── prompts.py                anchor + adjustment wording
│   ├── run_experiments.py        parallel, cached OpenRouter runner
│   ├── analyze.py
│   ├── make_figures.py
│   ├── results_validation/
│   └── results_test/
├── 10_matched_feature_comparison/
│   ├── README.md
│   ├── protocol.md               frozen before any call (26d8a65)
│   ├── features.py               the exact feature lists for every model
│   ├── prompts_matched.py        09's prompts reduced by deletion only
│   ├── prepare.py                selections + integrity checks (integrity.json)
│   ├── fit_supervised.py         XGBoost / logistic regression on the matched features
│   ├── run_experiments.py        LLM runner with a spending cap and prompt guards
│   ├── analyze.py
│   ├── make_figures.py
│   ├── results/                  supervised predictions and timing
│   ├── results_validation/
│   └── results_test/
├── 11_player_skill_retrieval/
│   ├── README.md
│   ├── protocol.md               committed before any validation call (e83c8f5)
│   ├── player_skill.py           2024-25 zone shooting, shrinkage, season checks
│   ├── build_player_table.py     nba_api pull -> player_prior_season.csv, data_audit.json
│   ├── contamination_probe.py    does the model claim to know 2025-26 stats?
│   ├── shared.py                 loads 10's modules unchanged
│   ├── features.py, prompts_ps.py  10's cv set + prior season (+ name); additions only
│   ├── prepare.py                selections + integrity checks
│   ├── fit_supervised.py         XGBoost + CV (reproduces 10) and + prior season
│   ├── run_experiments.py, analyze.py, make_figures.py
│   ├── results/                  supervised predictions and timing
│   ├── results_validation/
│   └── results_test/
└── 12_replication_of_02/
    ├── README.md
    ├── protocol.md               N and selection frozen before any test call (4bbf2c0)
    ├── selection.py              exclusions, fresh pool, fixed outcome-blind ordering
    ├── references.py             day-1 reference models scored on the laptop
    ├── run_frozen.py             Colab runner importing 64ee854's agents.py unchanged
    ├── colab_run.ipynb, build_notebook.py, COLAB.md
    ├── analyze.py, make_figures.py
    └── results/                  predictions, summary.json, experiment.json, figures
```

Shared agent code (prompts, conditions, sampling) is in `src/nba_shots/agents.py`;
run every script from the repository root.

## Next

- Finish the report and demonstration with 02 as the frozen H2 decision and 03–11 and 13 as exploratory.
  Present calibration, measured cost, and the lack of a consistent later multi-agent advantage.
- Experiment 11 did not detect a gain from names or a difference between the LLM aggregator and
  a plain specialist average. Those intervals do not prove equivalence or that names never help.
- Any stronger confirmation needs unused games and a frozen protocol. For video inputs it also
  needs a strictly pre-release extraction pipeline and independent measurement checks. More
  prompts or model variants on the already evaluated games remain exploratory; no new inference
  is required for the repository-readiness pass.
- Experiment 12 replicated 02 on 544 test shots no model had seen (−0.0135 [−0.0215, −0.0056]),
  at about half 02's size and mostly through calibration (with means shifted to the make rate:
  −0.0027 [−0.0097, +0.0044]). Its games are ones 02 and 04–07 drew from, so it is not an unused-game
  confirmation; a calibrated single LLM is the natural next H2 baseline.
- Experiment 13's video tags gave a small, uncertain improvement over a constant XGBoost fit.
  The next video comparison should use a tabular baseline selected on training games and
  control for whether a clip could be reviewed. [Experiment 13 follow-up](13_prerelease_video_tags/README.md#follow-up)
