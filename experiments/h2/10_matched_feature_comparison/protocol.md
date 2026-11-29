# Protocol: matched-input comparison of XGBoost, single and multi-agent LLMs, with and without CV

**Status:** fixed before any experiment-10 LLM call (smoke, validation or test) and before any
experiment-10 model was scored on a test shot. Committed on branch
`experiment/h2-10-matched-feature-comparison`; the commit hash is recorded in `README.md`.
**Classification:** exploratory (see "Held-out data" below).

## Why

Experiments [08](../08_unified_cv_comparison/README.md) and
[09](../09_anchored_multi_agent/README.md) compared XGBoost and LLM systems on the same
BasketEvent shots, but left two gaps against the proposal:

1. **Inputs were not matched.** XGBoost also saw shot-chart fields (court x/y, shot type, zone,
   area) that the LLMs never saw.
2. **No LLM condition was run without CV features**, so it could not be said whether the box
   features help an LLM.

This experiment closes both with a 2 × 3 design: three architectures (XGBoost, budget-matched
single LLM, multi-agent LLM), each with and without the CV features, all on the same shots with
the same predictor information.

## Questions

1. Do CV features improve XGBoost?
2. Do CV features improve the budget-matched single LLM?
3. Do CV features improve the multi-agent LLM?
4. With identical information, does the multi-agent LLM beat the budget-matched single LLM?
5. With identical information, does an LLM system beat XGBoost?
6. Are any gains worth their inference cost?

## Predictor information (identical within each feature condition)

Defined in code in [features.py](features.py) and checked programmatically for every model.

| Condition | Features |
|---|---|
| **Tabular** (7) | `shot_distance`, `shot_value`, `period`, `game_clock_seconds`, `location` (home/away), `player_prior_attempts`, `player_prior_make_rate` |
| **+ CV** (14) | the 7 above + `release_height_bh`, `jump_bh`, `shooter_speed_bhps`, `defender_distance_bh`, `defenders_within_1bh`, `defender_closing_bhps`, `defender_hand_up` |

- The shot-chart fields XGBoost saw in H1, 08 and 09 (court x/y, shot type, zone, area) are
  **removed from XGBoost**, not added to the LLMs.
- **Two of H1's nine box features are left out**, because `basketevent.clip_features` computes
  them from frames after the release: `ball_rise_bhps` (the ball's climb over the next 0.16 s)
  and `defender_in_front` (which side the basket is on, judged from the ball's sideways flight
  over the same frames). The 7 kept box features are measured at the release frame or before
  it. 08 and 09 gave the LLMs all nine, so experiment 10's + CV prompts are not 09's prompts.
  One caveat remains: the release frame itself is located by checking that the ball climbs over
  the next 7 frames (0.28 s). The features are values at that frame, but which frame it is, and
  whether a shot has one at all (cohort membership), uses those later frames. H1 excluded blocked
  shots for this reason; this is shared by every model and listed as a limitation.
- As an exploratory extra (no API cost), XGBoost is also fit with all nine H1 box features, to
  show whether leaving out the two post-release features changes it.
- All other features are known at release: shot-record fields, and player history from earlier
  game dates only (`data.add_player_history`, re-checked in `integrity.json`).
- **Missing values.** A missing box value is shown to the LLM as `null`; XGBoost gets a median
  fill plus a missing-indicator column (H1's preprocessing). Both exist only in the + CV
  condition. The tabular features are never missing.
- **Training information.** XGBoost, logistic regression and the constant model are fit on the
  6,442 training shots (152 games). The LLMs are not trained: each prompt carries 09's base-rate
  table, computed from the same 6,442 training shots by shot value and distance (both traditional
  features), so the supervised models had access to the same information and much more. Matched
  predictor information does not mean matched training knowledge: the LLM also brings whatever
  it learned in pre-training.

## Models

| Model | Inputs | What it is |
|---|---|---|
| Constant | – | training make rate |
| Logistic regression | tabular | H1's pipeline, tabular features |
| XGBoost | tabular | H1's design D0 (depth 2, ≥ 50 shots per leaf, 200 trees), tabular features |
| XGBoost + CV | + CV | the same + the 7 box features (`models.py`'s `xgboost_boxes`, `extra_features`) |
| Single LLM, 1 call | tabular / + CV | one anchored analyst call (control) |
| Single LLM (budget-matched) | tabular / + CV | one anchored analyst, as many sequential calls as the multi-agent system on that shot |
| Multi-agent LLM | tabular / + CV | 09's four specialists (game context, player history, shot mechanics, defensive context) + aggregator, every call anchored |

- Supervised models: fit once on training games for H1's six seeds (42, 1–5); each shot's
  probability is the six-seed mean, as in H1. Hyperparameters are H1's frozen values, not retuned.
- LLMs: `qwen/qwen3-30b-a3b-instruct-2507` via OpenRouter, pinned to SiliconFlow (fp8), fallbacks
  off (08's client, unchanged); temperature 0, at most 512 output tokens, JSON-schema output, no
  seed. Same model and settings for every LLM condition.
- **Prompts are 09's anchored prompts, reduced by deletion only**
  ([prompts_matched.py](prompts_matched.py)). + CV: 09's text without the two post-release
  definitions. Tabular: additionally without the sentence that explains box measurements and
  the other box definitions. Nothing is reworded or added; the base-rate anchor is 09's.
- **Run-time checks.** Every prompt is refused if it contains the shot, game or player ID,
  `y_true`, or a post-release feature name. Every tabular prompt is also refused if it contains
  a CV feature name or box vocabulary (`box`, `_bh`, `bhps`, `tracking`). Each prediction records
  the feature names it was shown, and the analysis refuses a record whose features differ from
  its condition's list.
- **Specialists.** 09's four roles, each seeing its 09 inputs restricted to the condition:
  game context (period, clock, shot value, home/away), player history (2 features), shot
  mechanics (shot distance; + CV: release height, jump, shooter speed), defensive context
  (+ CV: the 4 defender features; without CV: none, since no traditional defensive measurement
  exists for 2025-26).
- **Call budget: 5 calls on every shot** for the multi-agent system (all four specialists are
  always called, even one whose inputs are all missing or, without CV, the defensive analyst with
  none; such a specialist can only report the base rate) and for the budget-matched single LLM,
  in both conditions. This keeps the architecture and the budget identical everywhere. (09
  skipped a specialist whose inputs were all missing.)

## Shots

| | Validation | Test |
|---|---|---|
| Population | H1 population (unblocked jump shots in the BasketEvent cohort) | same |
| Shots | 200: experiment 09's validation selection (32 games) | **500** of the 946 H1 test shots never shown to an LLM (33 games) |
| Sampling | 09's (`select_evaluation_rows`, seed 42) | `select_evaluation_rows`, seed 42, hash of shot ID, from the 946 |
| File | [selection_validation.csv](selection_validation.csv) | [selection_test.csv](selection_test.csv) |

Every model is evaluated on exactly these shots. Selections use shot and game IDs only;
[prepare.py](prepare.py) records the integrity checks in [integrity.json](integrity.json)
(unique shots, each game in one split, splits in date order, history from earlier dates only,
base rates from training shots only, test shots disjoint from 08 and 09).

### Held-out data

No new game cohort exists: all 218 BasketEvent games with shot events are already in the cohort
(`docs/h1_experiments.md` §19). The 500 test shots are new to every LLM and to every
experiment-10 model, but they come from the **same 34 test games** used for H1's test and for
08 and 09. They are not an independent held-out game cohort, so **experiment 10 is exploratory**.
The cohort is limited to shots where BasketEvent detected a release; this selection is shared by
every model and is not an input to any of them.

## Run order

1. Unit tests (`tests/test_h2_10_matched_features.py` and the full suite); `prepare.py`.
2. **This protocol is committed.**
3. **Smoke run:** the first 5 validation shots, all 6 LLM conditions, to check the pipeline.
   Crashes may be fixed; prompts, features and settings may not be changed because of its
   predictions.
4. **Validation run:** 200 validation shots, all 6 LLM conditions; supervised models scored on
   the same shots. No LLM answer from 08 or 09 is reused (the prompts differ). Validation is used
   only to check the pipeline and report; there is no variant to choose, and nothing is tuned on
   it.
5. **Test run**, once (`--final`): 500 test shots, all 6 LLM conditions, and the supervised
   models scored once on the same shots. Resumable from its cache; failed predictions are
   retried at most twice more and then reported.
6. Analysis and figures from the saved predictions only.

## Budget

Estimated before any call, at 09's measured cost per call ($0.00028 for a + CV prompt; about
$0.0002 for the shorter tabular prompt): 10 distinct calls per shot per feature condition (the
single LLM's one call is the same as the matched single LLM's first call and is cached), so
about 100 smoke calls ($0.03), 4,000 validation calls ($0.95) and 10,000 test calls ($2.40):
**about $3.40**. The OpenRouter key had $7.49 left under its limit when this was written. A hard
cap of **$4.50** for all experiment-10 calls (`--total-cap-usd`) is enforced before every new
call, counting the money already spent by every experiment-10 cache, this execution's spend, and
a $0.001 reserve for every call in flight. If the smoke run's measured cost projects the total above $4.50, the
test sample is reduced (keeping the first N shots of the fixed hash order) **before any test
call**, and the reduction is recorded in the README.

## Analysis

Metrics per model, on the shots every model predicted and on all attempted shots: Brier score
(primary), log loss, ROC-AUC, accuracy at 0.5, mean predicted probability, make rate, expected
calibration error (10 equal-width bins), calibration intercept and slope, successes and failures.
Costs per LLM condition (as if run alone): calls per shot, tokens, API cost and latency (sum of
the shot's sequential call times). Supervised models: fit time and prediction time measured on
this laptop; no money cost is assigned.

Paired comparisons: Δ = Brier(candidate) − Brier(baseline), negative favours the candidate;
bootstrap of whole games, 1,000 resamples, seed 42 (the resampling of
`evaluation.paired_comparison`); each comparison on the shots where both models succeeded, with
exclusions reported.

**Primary family (9 comparisons, Bonferroni-adjusted, 99.44% intervals):**

| # | Question | Candidate − baseline |
|---|---|---|
| 1 | CV helps XGBoost? | XGBoost + CV − XGBoost |
| 2 | CV helps single LLM? | Single LLM + CV − Single LLM |
| 3 | CV helps multi-agent? | Multi-agent + CV − Multi-agent |
| 4 | Multi beats single, no CV? | Multi-agent − Single LLM |
| 5 | Multi beats single, + CV? | Multi-agent + CV − Single LLM + CV |
| 6 | Multi vs. XGBoost, no CV | Multi-agent − XGBoost |
| 7 | Multi vs. XGBoost, + CV | Multi-agent + CV − XGBoost + CV |
| 8 | Single vs. XGBoost, no CV | Single LLM − XGBoost |
| 9 | Single vs. XGBoost, + CV | Single LLM + CV − XGBoost + CV |

("Single LLM" is the budget-matched single LLM.) Unadjusted 95% intervals are reported too.

**Exploratory (95% intervals, not adjusted):** whether the CV effect differs between
architectures (difference-in-differences of per-shot squared error, same bootstrap: XGBoost vs.
single, XGBoost vs. multi, single vs. multi); single LLM 1 call + CV − 1 call; logistic
regression − XGBoost; XGBoost with all nine H1 box features − XGBoost + CV (7 features).

## Decision rule

- Adjusted interval entirely below 0: the candidate **improves** on the baseline.
- Entirely above 0: the candidate is **worse**.
- Contains 0: **no detectable difference** on these shots. This is not evidence that the two
  are equivalent.

## Case studies and worked example (descriptive)

- **Worked example:** the first selected test shot ID (sorted), whatever its outcome, shown with
  and without CV: inputs, each specialist, the aggregator, the single LLMs, XGBoost with and
  without CV, and the outcome.
- **Case studies:** on the shots every model predicted, the 3 shots with the largest change in
  squared error for each of: CV helped / hurt the multi-agent system; CV helped / hurt XGBoost;
  XGBoost + CV beat multi-agent + CV / the reverse; multi-agent + CV beat the matched single
  LLM + CV / the reverse; and the 3 shots with the widest spread between the four specialists'
  probabilities (multi-agent + CV). These illustrate; they are not statistical findings.

## Limitations, stated before running

- Exploratory: test shots come from games already used for testing (see above).
- 500 shots in 33 games: differences much below about 0.003 Brier are unlikely to be detected,
  and less so after the Bonferroni adjustment.
- One open model (Qwen3-30B-A3B) from one hosted provider; hosted temperature 0 is close to, not
  exactly, deterministic.
- The supervised models' hyperparameters were tuned in H1 with the shot-chart fields; they are
  reused, not retuned, for the smaller feature set.
- The LLM and supervised models differ in training (see above).
- Box features are image-based proxies, not physical measurements; the 2025-26 data has no
  defender distance in feet, shot clock, dribbles or touch time.
- The release frame is located using the next 0.28 s of ball motion (see above), so the CV
  features are not entirely free of post-release information even after the two features are
  left out, and the evaluated population is limited to shots with a detected release.
- The + CV LLM conditions are not the 08/09 systems: they see 7 box features instead of 9, and
  always call all four specialists.
