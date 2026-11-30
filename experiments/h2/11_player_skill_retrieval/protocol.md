# Experiment 11 protocol: player-skill retrieval for the Player History agent and XGBoost

Committed before any experiment-11 validation LLM call and before any test shot is scored. The
only LLM calls before this file are the 10-player contamination probe below (training-split
players, no shots). Exploratory, like experiments 08-10.

## Question

The BasketEvent cohort covers 22 October - 20 November 2025, so the only player information any
model has had is `player_prior_make_rate` from a few weeks of shots. The proposal promised a
Player History agent that retrieves player context. Experiment 11 adds it in two forms:

- **Prior-season shooting** (2024-25 regular season, by court zone and overall), given to XGBoost
  and to the LLMs, so that comparison stays input-matched.
- **The shooter's name**, given only to extra LLM conditions, to test whether the model's
  pretraining knowledge of players adds anything beyond the statistics.

## Data (step 1; `build_player_table.py`, `data_audit.json`, `player_prior_season.csv`)

- One `nba_api` request: `LeagueDashPlayerShotLocations(season="2024-25",
  season_type_all_star="Regular Season", distance_range="By Zone", per_mode_detailed="Totals")`,
  cached under `data/h2_11_prior_season/` (not committed). Its zones are the shot chart's
  `SHOT_ZONE_BASIC`, the cohort's `shot_zone` (checked: all six cohort zones occur in it;
  "Backcourt" occurs only in the response, "Corner 3" duplicates the two corners and is unused).
- **No 2025-26 data, enforced in code** (`player_skill.check_source`): the response must be the
  2024-25 regular season, totals, by zone, with no date, month or last-N filter; the 2024-25
  regular season ended 13 April 2025, before the cohort's first game (22 October 2025).
- Names: `nba_api.stats.static.players` by `player_id`; all 408 cohort players resolve.
- League rates (2024-25, all players): restricted area 66.4%, paint 44.4%, mid-range 41.7%,
  left corner 3 38.6%, right corner 3 39.0%, above the break 3 35.3%, overall 46.7%.
- Per-shot features (`player_skill.shot_features`), rates rounded to 4 decimals once, so XGBoost
  and the prompts get identical values:
  - `ps_zone_attempts`: 2024-25 FGA in the shot's zone.
  - `ps_zone_make_rate`: (makes + k_zone x league zone rate) / (attempts + k_zone).
  - `ps_overall_attempts`, `ps_overall_make_rate`: the same over all zones, k_overall.
  - A player with no 2024-25 shots gets 0 attempts and the league rates (the formula's value at
    0 attempts). No shot is dropped.
- **k, chosen on the 6,442 training-split shots only**: grid {0, 5, 10, 25, 50, 100, 200, 400,
  800, 1600, 3200, 6400}; for each rate separately, the k whose shrunk rate gives the lowest
  in-sample log loss of a one-variable logistic recalibration (outcome ~ a + b logit(rate));
  ties go to the smaller k. **k_zone = 400, k_overall = 6400.**
  - *Changed before this protocol, on training data only:* the first rule was the raw Brier score
    of the shrunk rate. It was dominated by a level mismatch (the 2024-25 rates count every shot
    type, overall 46.7%, while the cohort is jump shots, 31% made), so it mostly rewarded moving
    the rate toward whichever level was closer, not player skill. Both curves are in
    `data_audit.json`.
  - The overall rate is uninformative on training shots (recalibrated log loss flat to 1e-5
    across the grid), so k_overall sits at the grid edge and the overall rate is close to the
    league rate for most players. The zone curve has an interior minimum.
- Coverage (shots without any 2024-25 data / players): training 436 / 43, validation 93 / 25,
  test 137 / 28 of the whole H1 population. Selected shots: validation 10 of 200 (6 players),
  experiment-11 test 33 of 446 (19 players). Zone attempts in the 446 test shots: 0 for 38,
  1-99 for 160, 100+ for 248.

## Contamination check (step 4; `contamination_probe.json`)

- Model: `qwen/qwen3-30b-a3b-instruct-2507` (Qwen3-30B-A3B-Instruct, July 2025 update; "2507"
  is the release month). Released 29 July 2025 per OpenRouter's model listing; knowledge cutoff
  2025-06-30 per third-party listings (PromptLayer model page: "Knowledge cutoff: 2025-06-30").
  Qwen's Hugging Face card states no cutoff. Both dates are before the cohort's first game, so
  the experiment proceeds.
- Probe: the 10 players with the most training-split shots among players with no validation or
  test shot (no test player named), asked at temperature 0 for their 2025-26 FG%. **0 of 10
  claimed to know**; every answer said the 2025-26 season had not yet occurred. Cost $0.0003.

## Feature sets (`features.py`, asserted at import)

- Base: experiment 10's `cv` set (7 traditional + 7 pre-release box features), unchanged.
- `ps`: base + the 4 prior-season features (18).
- `ps_name`: `ps` + `player_name` (LLMs only).

## Models and conditions

**Supervised** (`fit_supervised.py`): experiment 10's design (H1 D0 settings, no shot-chart
fields), fit on the 152 training games, six seeds (42, 1-5) averaged:
- `xgboost_cv`: 10's XGBoost + CV, refit; must reproduce 10's saved validation and test
  predictions for its own selections (difference under 1e-9), or the run stops.
- `xgboost_cv_ps`: the same + the 4 prior-season features.
- `logistic_regression_cv_ps`: reference. `constant`: reference.

**LLMs** (`run_experiments.py`): 10's model, provider pinning (SiliconFlow, fp8), temperature 0,
512-token limit, cache and anchored prompts.
- `llm_single_budget_ps`, `llm_multi_ps`, `llm_single_budget_ps_name`, `llm_multi_ps_name`.
- Exactly 5 calls per shot in every condition, asserted per shot (a shot that does not make 5
  calls is an error, kept and reported).
- Four specialists: 10's cv layout; the Player History analyst gets the history features + the 4
  prior-season features (+ the name in ps_name); the other three are unchanged. The single LLM and
  the aggregator see every input of the condition.

**Prompts** (`prompts_ps.py`): additions only. 10's cv instructions unchanged, then definitions
of the 4 prior-season features, then 10's base-rate anchor. In ps_name, calls whose inputs include
the name (single LLM, Player History analyst, aggregator) end with: "The shooter is {name}. You
may use what you know about this player's shooting ability from before the 2025–26 season." The
name is not sent as a JSON field, so ps and ps_name prompts differ only by that sentence (tested).
**Known tension, left as specified:** 10's text still says "Do not infer player identities,
retrieve facts, or assume an outcome", and the CrewAI system line says "You assess supplied
measurements without outside information". The name sentence comes after them and explicitly
allows prior-season knowledge, but the earlier sentences may make the model use the name less.

**Leakage guards** (code): 10's guard (shot, game and player IDs, the label, the two post-release
features) on every call; in ps conditions the shooter's full name and the name sentence's clause "You may use what you know about this player" are also
refused.

## Shots

- **Validation:** experiment 09/10's 200 validation shots (32 games). Pipeline check only: crashes
  are fixed, predictions are not.
- **Test:** every H1 test shot not selected by experiments 08, 09 or 10: **446 shots, 34 games**
  (1,546 - 200 - 400 - 500), sorted by shot ID, all used. These shots are new to every
  experiment-11 model, but their games were used before by other models. Scored once (`--final`).

## Primary comparisons

Brier score difference (candidate - baseline; negative favours the candidate), paired, on shots
where both models produced a prediction, game-clustered bootstrap (1,000 resamples, seed 42, the
same resampling as `evaluation.paired_comparison`). Bonferroni across 5: each also reported at the
99% level, and a difference counts only if its 99% interval excludes zero.

1. `xgboost_cv_ps` - `xgboost_cv`: does player skill help the supervised model?
2. `llm_multi_ps_name` - `llm_single_budget_ps_name`: does multi-agent beat single?
3. `llm_multi_ps_name` - `xgboost_cv_ps`: our architecture vs the strongest fair baseline.
4. `llm_single_budget_ps_name` - `xgboost_cv_ps`.
5. `llm_multi_ps_name` - `llm_multi_ps`: does the name add anything?

## Secondary (descriptive only)

- Comparisons 2-4 with the `_ps` LLM conditions instead of `_ps_name`; and
  `llm_single_budget_ps_name` - `llm_single_budget_ps`.
- **Plain-average aggregator:** the multi-agent system re-scored as the mean of the 4 specialists'
  log-odds (probabilities clipped to [0.01, 0.99]), from the logged specialist outputs, no new
  calls; compared with its LLM aggregator and with the single LLM.
- Per-role mean P(make) and spread for the multi-agent conditions (as in experiment 09), and how
  often the aggregator copies one specialist.
- Brier by prior-season zone attempts bucket (0, 1-99, 100+).

## Metrics

Brier, log loss, ROC-AUC, accuracy at 0.5, mean predicted vs actual make rate, ECE (10 equal-width
bins), calibration intercept and slope; failures per model; cost, tokens and latency per shot.

## Worked example

The first test shot ID (sorted) whose shooter has 100+ prior-season zone attempts: its inputs
(including the prior-season statistics and the name), every specialist's and the aggregator's
probability and rationale in both multi-agent conditions, the single LLM's final answers, both
XGBoost probabilities, and the outcome.

## Budget and procedure

- Spending cap `--total-cap-usd 4.5` across every `artifacts/h2_11_*` run (the OpenRouter key had
  $4.74 left before the experiment). If the cap is reached the run stops and I report it; no
  workaround.
- Steps: smoke run on 5 validation shots, then a cost and time estimate is reported before going
  on; full validation and its analysis, committed; one `--final` test run; analysis and figures.
- Each run gets a new, empty `artifacts/h2_11_*` folder.

## Limitations, stated before the results

- One month of 2025-26; 446 test shots in 34 games, so differences around 0.002 Brier are not
  detectable.
- Box features are image-based proxies.
- The name conditions are deliberately not input-matched with XGBoost.
- The test games were used before by other models (08-10, H1); the shots are new to every
  experiment-11 model.
- 2024-25 zone rates count every shot type, not only jump shots.
- One model, one provider; the probe tests only whether the model *claims* to know 2025-26 data.

## Changes after this protocol was committed

1. **Smoke run, guard fix (crash, not a prediction).** The first guard also refused the words
   "The shooter is" in ps conditions. The single LLM is shown its own earlier rationales, which
   naturally say things like "The shooter is shooting from 25 ft", so 3 of 5 smoke shots in
   `llm_single_budget_ps` failed as "leaks". The guard now refuses the full name and the name
   sentence's clause "You may use what you know about this player" instead; a test covers both.
2. **Validation, supervised reproduction check (pipeline).** The refit `xgboost_cv` first
   differed from experiment 10's saved predictions by 3e-8. Each seed's model was identical to
   10's saved models (difference 0); the gap came from averaging the six seeds in float32, where
   10 had averaged in float64. Predictions are now cast to float64 before averaging and
   reproduce 10's validation and test predictions to 1e-16, under the 1e-9 rule above.
3. **Figures, layout only.** After the first validation figures: colours per model, legend moved
   below the bucket chart, wider paired-effects figure. No numbers changed.
