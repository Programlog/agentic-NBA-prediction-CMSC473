# Experiment 13 — Pre-release video tags

Test whether structured setup and contest tags improve tabular XGBoost, and whether
two specialists outperform one agent with two calls. This is an offline comparison
conditional on the BARD jump-shot cohort and on a visually supplied release frame.

## Freeze

The source is the existing BARD confirmation cohort, HF revision
`d98a075d42c46518cf5b3c7255cb4c6d207adeef`. Verify source hashes before use.
Rank shots within each game by SHA-256 of `42:<shot_id>`, ascending. Use eight
shots per training game after the first two dates, twelve per validation game
excluding the earlier audit's 50 engineering shots, and ten per reserved game.
Engineering shots are for workflow checks only. Do not replace unavailable shots.

## Evidence and conditions

Review clips against the intended official event with labels and model outputs
hidden. Record the first frame showing ball-hand separation and a crop containing
the shooter and primary contest. Mask overlays. Unverified reviews or unusable
clips fall back to calibrated XGBoost. Only the eight-frame chronological sheet
from the final second through release is sent to OpenAI. Record clip and sheet
hashes. Reuse the same sheet in both arms. Use the pinned
`gpt-4.1-mini-2025-04-14` snapshot, strict structured output, no tools, and a
shared $5 API cap across pilot and final. The model is pinned for reproducibility;
an unavailable snapshot stops paid inference.

Two specialists make independent calls for setup and contest. One agent makes
an initial full assessment and revises it with the same evidence in a second
call. Unknown fields are allowed. A valid tag from both roles is required for
the validation coverage statistic. Partial valid tags may still contribute to a
prediction. No tag evidence means exact fallback to calibrated XGBoost.

## Models and decision

Use Experiment 10's seven tabular inputs and XGBoost settings, seed 42. History
uses earlier dates and training games only. Fit XGBoost forward over training
dates after the two-date warm-up and fit logistic recalibration on the resulting
training predictions. For each arm fit a one-hot logistic correction using
calibrated XGBoost log-odds as a fixed offset, no intercept and objective mean
log loss plus 0.01 times squared coefficients. Unknown fields contribute zero.
Use all training games for the final base fit. Fit both corrections using only
the selected training rows with at least one tag. All models score identical
shots. Report coverage, calibration, failures, cost and latency.

Advance only if both arms reach 70% validation coverage and multi-agent improves
all-shot Brier by at least 0.002 over both raw and calibrated XGBoost. Freeze the
trained models, protocol, implementation, selections and validation results
before processing reserved footage. Use 10,000 paired whole-game bootstrap
resamples at seed 42. Claim a baseline win only when both 95% intervals are below
zero. Claim a multi-agent advantage only when those comparisons pass and its
interval relative to the single agent is also below zero. Keep raw media, API
cache and credentials local.
