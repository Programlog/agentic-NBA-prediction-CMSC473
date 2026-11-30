# Experiment 12 protocol: pre-registered replication of experiment 02

**Status:** frozen on 2026-11-30, before any experiment-12 test-split LLM call. N does not change
after this commit. The only LLM calls made before it were the equivalence check (3 of
experiment 02's already-published test shots) and the timing check (3 validation shots).

## Question and design

Experiment 02 (the pre-registered H2 test, [protocol](../02_final_test_100/protocol.md)) found
that the multi-agent LLM beat the budget-matched single LLM: Brier −0.0252, 95% interval
[−0.0441, −0.0073], on 100 Kaggle 2014-15 test shots from 50 games. Experiment 12 repeats it
exactly on more Kaggle test shots that no model has seen. Only three things change: **which shots,
how many, and the hardware**. The model, prompts, agents, settings and decision rule are 02's.

| Setting | Value |
|---|---|
| Code | `src/nba_shots/agents.py` from commit `64ee854`, SHA-256 `aec1e4fe23e723cf89e7de12ffbec30c448a22d99624e93ba5e18f67a9fadac4` (02's frozen value), run from a worktree of that commit; new code only imports it (`run_frozen.py`) |
| Model | `qwen3:4b-instruct` through Ollama on localhost (Colab), digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0` (02's run digest; checked before every run) |
| Inference | 02's: temperature 0, seed 42, `num_predict` 512, `num_ctx` 8192, 240 s read timeout, prompt version `release-v4-feature-semantics`, default tabular features, player history disabled |
| Conditions | `llm_multi` and `llm_single_budget`, 3 calls per shot each (02's budget). `llm_single` is not run |
| Data | 02's prepared Kaggle data, SHA-256 `4528a5be2a3bfca9349043a9e2c5331bb2096fdf568bcdd297e2e4f9efce69f1` |
| References | the day-1 constant, logistic regression and XGBoost (`artifacts/day1/models`), scored on the laptop without refitting |

## Shots

- **Excluded:** every Kaggle test shot ID in any committed file (experiments 02, 04, 05, 06, 07):
  **1,000 shots** ([exclusions.csv](exclusions.csv)).
- **Fresh pool:** the Kaggle test split minus the exclusions, **16,928 shots in 136 games**.
- **Ordering** ([selection.py](selection.py)): no outcome is read. Games are ranked by a seeded
  hash of the game ID and shots within a game by a seeded hash of the shot ID (02's
  `balanced_games_v1` hashes, seed 42). The ordering takes one shot from every game in game
  order, then a second from every game, up to at most 4 per game (544 shots).
- **N = 544** (all of the ordering: 4 shots from each of the 136 test games).
  - The upper limit came from the 4-per-game rule; the run time did not bind.
  - The timing check measured **20.4 seconds per shot** (both conditions, 6 calls) on a Tesla T4.
  - 544 shots then take about 3.1 h, or 3.9 h with a 25% margin, against about 26 h available
    before the Tuesday 10:00 ET deadline.
- [selection.csv](selection.csv) holds the 544 shots. **Shot-ID digest** (SHA-256 of the IDs
  joined by newlines, in file order, independent of line endings):
  `84dd179254386e6623781cbf6a52e32e3383009e0e56d662b0a131f88226a756`. The Colab runner refuses
  to start the test run unless `selection.csv` has this digest.

## Primary comparison and decision rule (02's)

- **Effect:** Δ = Brier(`llm_multi`) − Brier(`llm_single_budget`) on all N shots (on the common
  successful shots if any call fails; failures are reported). Negative favours multi-agent.
- **Uncertainty:** 95% percentile interval from 1,000 paired bootstrap resamples of games, seed
  42: `evaluation.paired_common_success_comparison`, 02's function (it reproduces 02's
  −0.0252 [−0.0441, −0.0073] from 02's published predictions).
- **Verdict:**
  - **replicated** if the two-sided 95% interval lies entirely below 0;
  - **not replicated** otherwise;
  - if the interval lies entirely above 0, that is reported as the opposite effect.

## Pooled estimate (declared now)

Inverse-variance fixed-effect pool of 02 and 12. Each estimate's standard error is the SD of its
1,000 bootstrap resamples, using the same resampling as the interval. 02's SE is 0.00964. The pool
is pooled = Σ wᵢ Δᵢ / Σ wᵢ with wᵢ = 1/SEᵢ², SE = 1/√Σwᵢ, and a normal 95% interval. The pooled
estimate is descriptive. Only 12's own interval decides "replicated".

## Power (from 02's bootstrap SE, scaled by √(100/N))

| True effect (Brier) | Power at 02's N = 100 | Power at N = 544 (SE 0.0041) |
|---|---:|---:|
| 0.025 (02's estimate) | 74% | >99.9% |
| 0.013 (02's minimum detectable) | 27% | 88% |
| 0.008 (02's effect after the calibration shift) | 13% | 49% |

These are two-sided 5% tests. The SE is scaled by shots: 12 has more shots per game than 02 (4
vs. 2) and more games (136 vs. 50), so this is an approximation.

## Secondary (descriptive only)

- Brier, log loss, ROC-AUC, accuracy at 0.5, mean predicted vs. actual make rate for every model.
- Both LLMs vs. XGBoost, logistic regression and the constant (paired, same bootstrap).
- **Calibration-shift diagnosis** (02's): each condition's predictions shifted by (make rate − its
  mean prediction), clipped to [0, 1], and Δ recomputed. This uses the outcomes, so it is a
  diagnosis only, as in 02 (where it narrowed −0.025 to −0.008).

## Deviations from experiment 02, stated before the run

1. **Hardware:** a Google Colab Tesla T4 GPU (Linux) instead of 02's Apple M2 (macOS). Ollama
   version: the one Colab installs, recorded in the manifest (02: 0.40.8). Python 3.12 in the
   frozen worktree environment (`uv run --python 3.12`), as in the equivalence and timing checks.
2. **Equivalence check:** the same digest, but **4 of 6 probabilities differ from 02's** on 02's
   first 3 test shots:

   | Shot | Condition | 02 (M2) | Colab (T4) |
   |---|---|---:|---:|
   | `kaggle:0021400775:203924:5` | `llm_single_budget` | 0.45 | 0.36 |
   | `kaggle:0021400775:203924:5` | `llm_multi` | 0.32 | 0.45 |
   | `kaggle:0021400775:2738:11` | `llm_single_budget` | 0.58 | 0.52 |
   | `kaggle:0021400775:2738:11` | `llm_multi` | 0.62 | 0.62 |
   | `kaggle:0021400777:203501:1` | `llm_single_budget` | 0.56 | 0.55 |
   | `kaggle:0021400777:203501:1` | `llm_multi` | 0.52 | 0.52 |

   This is hardware nondeterminism with the same model build. Experiment 12 therefore replicates
   the same model, prompts and settings on different hardware, not 02's exact per-shot numbers.
   These 3 shots are not in experiment 12's sample.
3. **`llm_single` is not run** (it was 02's secondary comparison, not the primary).
4. **XGBoost reference:** the rebuilt day-1 XGBoost does not reproduce 02's XGBoost (largest
   difference 0.045 on 02's 100 shots; fit on Windows, 02's on the M2, with the same data hash and
   library versions). It is used as the reference anyway, by the user's decision. The constant and
   logistic regression reproduce 02 exactly ([reference_check.json](reference_check.json)). The
   references do not enter the primary comparison.
5. **Sample:** 4 shots per game in 136 games, vs. 02's 2 per game in 50 games, from the same test
   split.

## Commitments

- **One test run.** Cell 9 runs every selected shot with `--final`. Reruns only resume
  unfinished or failed shot-conditions from the cache.
- **No interim looks.** The run prints progress counts only. No score, probability summary or
  outcome is looked at before the run is complete and packaged.
- **The analysis is run once** (`analyze.py`, `make_figures.py`), after strict validation:
  - every selected shot in both conditions with 3 calls;
  - the digest matches;
  - the `agents.py` hash matches;
  - the selection digest matches.
- **Results are reported whatever they show.** Failed calls are kept and reported, never dropped
  silently.

## Limitations stated in advance

- One small local model (4B parameters) and one season of public tabular data (2014-15).
- The test games are the ones 02 and experiments 04-07 drew from; the shots are new.
- Hardware nondeterminism (deviation 2) means per-shot outputs differ from what an M2 would give.
