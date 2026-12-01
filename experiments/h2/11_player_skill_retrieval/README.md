# Experiment 11: Player-Skill Retrieval for the Player History Agent (and XGBoost)

**Status:** complete.
**Protocol:** [protocol.md](protocol.md), committed before any experiment-11 validation LLM call
and before any test shot was scored (`e83c8f5`); changes after it are listed at its end and under
[Deviations](#deviations).
**Role:** exploratory. The 446 test shots are new to every experiment-11 model, but their 34 games
were used before by H1 and experiments 08-10. It does not replace the pre-registered H2 result
([02](../02_final_test_100/README.md)) or the official H1 result
([docs/h1_results.md](../../../docs/h1_results.md)).

## Answer

We added the shooter's **2024–25 shooting statistics by court zone** and tested whether giving
the LLMs the **player's name** helped further. On 446 BasketEvent jump shots, **none of the five
planned comparisons showed a clear difference**. All 95% intervals and Bonferroni-adjusted
99% intervals include zero.

- **Prior-season skill and XGBoost:** XGBoost + CV + prior season was the best model of all
  (Brier 0.1905, AUC 0.614). It beat XGBoost + CV by 0.0011, not detectably.
- **Player names:** we found no detectable benefit. Multi-agent with the name minus without: +0.0003
  (−0.0009 to +0.0015). The Player History analyst names the player in its rationale but barely
  moves (mean 32.0% → 32.4%).
- **Multi-agent vs. the matched single LLM:** the multi-agent system was ahead in both conditions
  (−0.0010 with the name, −0.0021 without), but neither is detectable.
- **LLMs vs. XGBoost** (same statistics): every LLM was behind XGBoost + CV + PS by 0.0023 to
  0.0044. In the secondary comparisons, the single LLM without the name is the only one whose 95%
  interval excludes 0 (+0.0044, +0.0005 to +0.0080, not adjusted for multiple comparisons).
- **The LLM aggregator adds nothing over averaging:** a plain log-odds average of the four
  specialists scores the same (+0.0000 and −0.0003).
- **Cost:** the LLM systems cost $0.0015-0.0019 and 36-51 s per shot; XGBoost fits in 0.2 s and
  predicts in about 30 microseconds per shot. Experiment 11 cost $3.82 in total.

## Data

One cached `nba_api` request (`LeagueDashPlayerShotLocations`, 2024-25 regular season, totals,
by zone): see [data_audit.json](data_audit.json) and [player_prior_season.csv](player_prior_season.csv).
The zones are the shot chart's `SHOT_ZONE_BASIC`, the cohort's `shot_zone`. Code refuses any other
season, season type or date filter; the 2024-25 regular season ended 13 April 2025, six months
before the cohort's first game.

| Feature | Definition |
|---|---|
| `ps_zone_attempts` | 2024-25 field goal attempts in the shot's zone |
| `ps_zone_make_rate` | (makes + 400 × league zone rate) / (attempts + 400) |
| `ps_overall_attempts` | 2024-25 attempts, all zones |
| `ps_overall_make_rate` | (makes + 6400 × league rate) / (attempts + 6400) |

k was chosen on the 6,442 training-split shots only (recalibrated log loss over a grid). The
overall rate carried almost no information (the curve was flat), so k = 6400 shrinks it nearly
to the league rate for everyone. All 408 cohort players' names resolved.

| Selection | Shots | Games | Players | No 2024-25 data (shots / players) | Zone attempts 0 / 1-99 / 100+ |
|---|---|---|---|---|---|
| Validation | 200 | 32 | 130 | 10 / 6 | 12 / 69 / 119 |
| Test | 446 | 34 | 201 | 33 / 19 | 38 / 160 / 248 |

Shots without 2024-25 data were kept, with 0 attempts and the league rates.

**Contamination check** ([contamination_probe.json](contamination_probe.json)): the model,
`qwen/qwen3-30b-a3b-instruct-2507`, was released in July 2025 with a stated knowledge cutoff of
2025-06-30 (third-party listings; Qwen states none). Asked at temperature 0 for the 2025-26 FG%
of 10 training-only players, it claimed to know **0 of 10** ("the 2025-26 NBA regular season has
not yet occurred").

## Results (test, 446 shots, 34 games, 26.9% made)

![Brier score for every model](results_test/figures/brier_all_models.png)

| Model | Brier | Log loss | ROC-AUC | Accuracy | Mean P(make) | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Constant | 0.1967 | 0.5824 | 0.500 | 0.731 | 27.5% | 0.006 |
| Logistic regression + CV + PS | 0.1919 | 0.5700 | 0.599 | 0.733 | 28.2% | 0.022 |
| XGBoost + CV | 0.1916 | 0.5693 | 0.604 | 0.731 | 27.9% | 0.013 |
| **XGBoost + CV + PS** | **0.1905** | **0.5667** | **0.614** | 0.729 | 27.7% | 0.016 |
| Single LLM + PS | 0.1949 | 0.5779 | 0.589 | 0.733 | 31.4% | 0.047 |
| Multi-agent + PS | 0.1928 | 0.5732 | 0.587 | 0.733 | 28.0% | 0.023 |
| Single LLM + PS + name | 0.1942 | 0.5762 | 0.605 | 0.733 | 32.3% | 0.058 |
| Multi-agent + PS + name | 0.1932 | 0.5741 | 0.571 | 0.733 | 28.9% | 0.030 |
| *Multi-agent + PS, plain average* | 0.1929 | 0.5732 | 0.590 | 0.731 | 27.9% | 0.011 |
| *Multi-agent + PS + name, plain average* | 0.1929 | 0.5732 | 0.591 | 0.731 | 28.0% | 0.013 |

CV = the 7 pre-release box features; PS = the 4 prior-season features. Every model is scored on
the same 446 shots; there were no failed predictions. The single LLM and both multi-agent systems
used exactly 5 calls on every shot. Accuracy at 0.5 cannot separate the models (calling every shot
a miss scores 0.731).

### The five primary comparisons

![Paired comparisons](results_test/figures/paired_effects.png)

Brier difference, candidate − baseline (negative = candidate better), game-clustered paired
bootstrap (1,000 resamples, seed 42). A difference counts only if the Bonferroni 99% interval
excludes 0.

| # | Comparison | Difference | 95% interval | 99% (Bonferroni) | Verdict |
|---|---|---:|---|---|---|
| 1 | XGBoost + CV + PS − XGBoost + CV | −0.0011 | −0.0034 to +0.0014 | −0.0039 to +0.0021 | no detectable difference |
| 2 | Multi-agent + PS + name − single LLM + PS + name | −0.0010 | −0.0053 to +0.0040 | −0.0082 to +0.0052 | no detectable difference |
| 3 | Multi-agent + PS + name − XGBoost + CV + PS | +0.0026 | −0.0013 to +0.0069 | −0.0028 to +0.0084 | no detectable difference |
| 4 | Single LLM + PS + name − XGBoost + CV + PS | +0.0036 | −0.0011 to +0.0083 | −0.0022 to +0.0106 | no detectable difference |
| 5 | Multi-agent + PS + name − multi-agent + PS | +0.0003 | −0.0009 to +0.0015 | −0.0013 to +0.0019 | no detectable difference |

### Secondary comparisons (descriptive)

| Comparison | Difference | 95% interval |
|---|---:|---|
| Multi-agent + PS − single LLM + PS | −0.0021 | −0.0061 to +0.0023 |
| Multi-agent + PS − XGBoost + CV + PS | +0.0023 | −0.0020 to +0.0069 |
| Single LLM + PS − XGBoost + CV + PS | +0.0044 | **+0.0005 to +0.0080** |
| Single LLM + PS + name − single LLM + PS | −0.0008 | −0.0033 to +0.0018 |
| **Plain average** − LLM aggregator (PS) | +0.0000 | −0.0026 to +0.0028 |
| **Plain average** − LLM aggregator (PS + name) | −0.0003 | −0.0031 to +0.0023 |
| Plain average (PS) − single LLM + PS | −0.0021 | −0.0061 to +0.0022 |
| Plain average (PS + name) − single LLM + PS + name | −0.0013 | −0.0065 to +0.0040 |
| Plain average (PS + name) − XGBoost + CV + PS | +0.0023 | −0.0010 to +0.0060 |

The plain-average aggregator is the mean of the four specialists' log-odds (probabilities clipped
to 0.01-0.99), computed from the logged specialist outputs with no new calls.

### Per-role mean P(make) (test)

| Role | Inputs | + PS | + PS + name |
|---|---|---:|---:|
| Game context analyst | period, clock, shot value, home/away | 27.7% | 27.7% |
| Player history analyst | this-season history + prior season (+ name) | 32.0% | 32.4% |
| Shot mechanics analyst | 4 shooter box features + distance | 28.8% | 28.8% |
| Defensive context analyst | 4 defender box features | 23.6% | 23.6% |
| **Aggregator** | everything | **28.0%** | **28.9%** |
| Plain average of the four | | 27.9% | 28.0% |
| Base rate given to every call | | 27.7% | 27.7% |
| Actual make rate | | 26.9% | 26.9% |

The three specialists without the name get identical prompts in both conditions, so their numbers
match exactly (the cached calls are shared). The aggregator copies one specialist's number exactly
on 26% (PS) and 25% (PS + name) of shots, and stays within half a point of the base rate on 8%
and 6%.

### Brier by prior-season zone attempts (descriptive)

![Brier by prior attempts](results_test/figures/brier_by_prior_attempts.png)

| Zone attempts in 2024-25 | Shots | Made | XGBoost + CV | XGBoost + CV + PS | Multi + PS | Multi + PS + name | Single + PS + name |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 38 | 18% | 0.1564 | 0.1488 | 0.1493 | 0.1487 | 0.1652 |
| 1-99 | 160 | 26% | 0.1916 | 0.1877 | 0.1921 | 0.1925 | 0.1904 |
| 100+ | 248 | 29% | 0.1970 | 0.1988 | 0.2000 | 0.2004 | 0.2010 |

XGBoost's gain from prior-season skill comes from shooters with few or no 2024-25 attempts in the
zone (often rookies or players who rarely shoot from there), not from established shooters with
100+ attempts. The groups are small, so this is a description, not a finding.

![Mean predicted vs actual make rate](results_test/figures/mean_vs_actual.png)

## Interpretation

1. **Player skill helps XGBoost a little, not detectably.** Prior-season skill lowered Brier by
   0.0011 and raised AUC from 0.604 to 0.614. That is the same size as the CV features' effect in
   H1 and experiment 10, and 446 shots cannot confirm it.
2. **The name added nothing.** The Player History analyst uses the name ("The shooter, Nicolas
   Batum, has a strong zone make rate…") but reasons from the supplied statistics, and its
   estimate moves by 0.4 points on average. A 30B model's knowledge of role players is thin. The
   prompts also kept experiment 10's "Do not infer player identities, retrieve facts" and
   CrewAI's "without outside information", which may hold it back (see the protocol).
3. **Multi-agent vs. single LLM: closer to multi-agent than before, still not detectable.** With
   the same 5 calls and the same information, the multi-agent system was ahead by 0.0010 (with
   the name) and 0.0021 (without). In experiment 10 the same comparison was −0.0008 and +0.0009.
   Part of the gap is calibration: the prior-season statistics push the single LLM up to 31-32%
   predicted against 27% made (ECE 0.05-0.06), while the multi-agent aggregator stays at 28-29%.
4. **The aggregator is not doing anything an average cannot.** A plain log-odds average of the
   four specialists matches the LLM aggregator. Most of the multi-agent system's value comes from
   splitting the inputs and averaging, not from the final LLM call.
5. **XGBoost is still best.** Given exactly the same statistics, every LLM system trails XGBoost +
   CV + PS by 0.002-0.004 Brier, while costing $1.45-1.88 in API calls per 1,000 shots (XGBoost:
   none) and 36-51 s per shot instead of about 30 microseconds.
6. **A misreading worth knowing.** The shrunk overall rate is close to the league rate (46.7%)
   for nearly everyone, but the Player History analyst sometimes reads it as a sign of high skill
   ("well above league average" in the worked example; 18 of 446 of its multi-agent + PS
   rationales by a simple text search), even though its definition says it counts every shot type.
   The supplied statistics are only as useful as the model's reading of them.

## Worked example

[results_test/worked_example.md](results_test/worked_example.md): shot `nba:0022500233:121`, the
first test shot (sorted by ID) whose shooter has 100+ prior-season zone attempts. Nicolas Batum, a
25-ft three, 101 zone attempts in 2024-25 (36.4% shrunk), base rate 23.5%; **made**. The Player
History analyst gave 28.5% with and without the name, and the aggregator 26.5% in both
conditions; XGBoost + CV gave 29.3% and XGBoost + CV + PS 31.1%. Every specialist's rationale is
in the file.

## Cost and runtime (test, per shot)

| Condition | Calls | Prompt tokens | Output tokens | API cost | Latency (sum of calls) |
|---|---:|---:|---:|---:|---:|
| Single LLM + PS | 5 | 16,022 | 1,388 | $0.00186 | 43.5 s |
| Multi-agent + PS | 5 | 13,101 | 914 | $0.00145 | 35.7 s |
| Single LLM + PS + name | 5 | 16,335 | 1,379 | $0.00188 | 51.5 s |
| Multi-agent + PS + name | 5 | 13,248 | 941 | $0.00147 | 39.8 s |
| XGBoost + CV + PS | – | – | – | $0 | fit 0.22 s per seed; predict 29 µs |

Each condition is costed as if run alone. In the actual run, calls with identical messages were
shared through the cache (the three specialists without the name are the same in both multi-agent
conditions). **Spend:** smoke $0.030, validation $1.175, test $2.611, contamination probe $0.0003:
**$3.82 in total**, under the $4.50 cap. Every call was served by SiliconFlow.

## Deviations

All are listed in [protocol.md](protocol.md).

1. **Before the protocol, training data only:** the rule for choosing k changed from raw Brier to
   recalibrated log loss, because the raw rule was dominated by the level mismatch between
   all-shot-type 2024-25 rates and jump shots.
2. **Smoke run, crash fix:** the first guard refused the words "The shooter is", which the single
   LLM's own earlier rationales contain; 3 of 5 smoke shots failed. The guard now refuses the full
   name and the name sentence's distinctive clause.
3. **Validation, reproduction check:** the refit XGBoost + CV first differed from experiment 10
   by 3e-8 (float32 averaging of identical per-seed models); averaging in float64 reproduces 10
   to 1e-16.
4. **Figures:** colours and legend placement changed after the first validation figures; no
   numbers changed.

Nothing was tuned on validation results, and the test shots were scored once.

## Limitations

- One month of 2025-26 and 446 test shots in 34 games: differences around 0.002-0.004 Brier
  are not detectable.
- The test games were used before by H1 and experiments 08-10; the shots are new to every
  experiment-11 model.
- Box features are image-based proxies, and the release frame is located with the next 0.28 s.
- The name conditions are deliberately not input-matched with XGBoost.
- 2024-25 zone rates count every shot type, not only jump shots, and the overall rate is shrunk
  almost to the league rate.
- One model and one provider. The probe only shows that the model does not *claim* to know
  2025-26 statistics.
- The prompts still discourage outside knowledge (kept unchanged on purpose), so the name test
  measures the name as offered here, not the model's best possible use of it.

## Reproduction

From the repository root (an `OPENROUTER_API_KEY` in `.env` is needed for LLM calls):

```bash
uv sync --frozen --all-extras
D=experiments/h2/11_player_skill_retrieval
PYTHONPATH=src uv run --frozen --all-extras python $D/build_player_table.py     # nba_api, cached
PYTHONPATH=src uv run --frozen --all-extras python $D/contamination_probe.py
PYTHONPATH=src uv run --frozen --all-extras python $D/prepare.py                # selections, integrity.json
PYTHONPATH=src uv run --frozen --all-extras python $D/run_experiments.py --split validation \
    --limit 5 --output artifacts/h2_11_smoke_5
PYTHONPATH=src uv run --frozen --all-extras python $D/run_experiments.py --split validation \
    --max-seconds 420 --output artifacts/h2_11_validation_200      # repeat until it exits 0
PYTHONPATH=src uv run --frozen --all-extras python $D/fit_supervised.py --split validation
PYTHONPATH=src uv run --frozen --all-extras python $D/analyze.py artifacts/h2_11_validation_200 \
    validation $D/results_validation
PYTHONPATH=src uv run --frozen --all-extras python $D/run_experiments.py --split test --final \
    --max-seconds 420 --output artifacts/h2_11_test_446            # repeat until it exits 0
PYTHONPATH=src uv run --frozen --all-extras python $D/fit_supervised.py --split test --final
PYTHONPATH=src uv run --frozen --all-extras python $D/analyze.py artifacts/h2_11_test_446 \
    test $D/results_test
PYTHONPATH=src uv run --frozen --all-extras python $D/make_figures.py $D/results_test
uv run --frozen --all-extras python -m pytest -q tests/test_h2_11_player_skill.py
```

## Files

| File | What it is |
|---|---|
| `protocol.md` | plan, committed before any validation call; changes at its end |
| `player_skill.py`, `build_player_table.py` | prior-season data, shrinkage, k, `data_audit.json` |
| `player_prior_season.csv`, `data_audit.json` | the derived player table and its audit |
| `contamination_probe.py`, `contamination_probe.json` | the 10-player knowledge probe |
| `shared.py` | loads experiment 10's modules unchanged |
| `features.py`, `prompts_ps.py` | feature sets, layouts and prompts (additions to 10's only) |
| `prepare.py`, `selection_*.csv`, `integrity.json` | shot selections and checks |
| `run_experiments.py` | LLM runner: 5 calls per shot, name guard, spending cap |
| `fit_supervised.py`, `results/` | supervised models (reproduce experiment 10's XGBoost + CV) |
| `analyze.py`, `make_figures.py` | statistics, worked example and figures |
| `results_validation/`, `results_test/` | predictions (every specialist's probability and rationale), summaries, figures |
