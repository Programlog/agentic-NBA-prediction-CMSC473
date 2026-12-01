# Experiment 13 — Pre-release video tags

See [the experiment protocol](protocol.md) for the frozen cohort, model conditions, and
decision rules. The pilot uses 96 training shots and 120 validation shots. A passing pilot
unlocks one run of 240 shots from 24 reserved games.

The completed exploratory run used 118 verified releases. The multi-agent correction
had the lowest validation Brier point estimate, with a −0.000309 difference against
calibrated XGBoost. The 95% interval included zero and the run fell short of the pilot
thresholds. The reserved games stayed unopened.

## Run from the repository root

```sh
export PYTHONPATH=src
runner=experiments/h2/13_prerelease_video_tags/run.py
.venv/bin/python -m pytest -q experiments/h2/13_prerelease_video_tags/test_experiment.py
.venv/bin/python "$runner" prepare --split train --download
.venv/bin/python "$runner" prepare --split validation --download
```

The runner creates a manifest with the intended period and clock. During review, use coarse
contact sheets to locate the shot, then render consecutive frames around it. Record the
first frame showing ball–hand separation only if you can verify the shooter and intended
attempt. Record the crop and overlay coordinates in original-frame pixels
(`left top right bottom`, exclusive right and bottom). One crop must contain the shooter
and contest through the final second. Capture uncertainty with `--reason`. Missing clips
or unreadable shots remain in the frozen cohort.

```sh
.venv/bin/python "$runner" review-sheet --split train --shot "$shot" \
  --start "$start" --stop "$stop" --step "$step" --output /tmp/h2_13_review.png
.venv/bin/python "$runner" record-review --split train --shot "$shot" \
  --release "$release" --crop "$left" "$top" "$right" "$bottom" --overlay 995 550 1220 715
# Alternate path for an unusable clip:
.venv/bin/python "$runner" record-review --split train --shot "$shot" --reason uncertain_release
```

Use `--no-overlay` when the full crop is clear of overlays. The example overlay bounds
above are illustrative. Inspect the actual clip to choose the bounds.

```sh
.venv/bin/python "$runner" tag --split train
.venv/bin/python "$runner" tag --split validation
.venv/bin/python "$runner" score --split validation
```

Review records, cached responses, and fitted models live in `artifacts/h2_13/`. The tagging
command can process completed reviews in batches with `--reviewed-only`. Scoring
requires every selected shot to have a review disposition and a tagging record. If the pilot passes,
run `freeze-final`, commit the resulting `final_lock.json`, and run the same prepare,
review, tag, and score commands with `--split test`. The runner checks the committed lock
before opening reserved footage.

## Exploratory scoring

All 216 development clips downloaded. Review stopped at 118 verified releases
across 70 training and 48 validation clips, with five additional unusable clips.
The original full-cohort pilot and reserved test remain gated.

Offline reproduction requires the frozen BARD cohort at
`data/confirmation_v1/cohort/` and the original engineering sample at
`artifacts/confirmation_v1/audit_selection.csv`. These inputs live outside Git.
The runner verifies the frozen cohort and selection. The committed reviews and
structured tags supply the scoring inputs without clip downloads or API calls.
The API ledger in the archived metrics records the original tagging run.

```sh
export PYTHONPATH=src
runner=experiments/h2/13_prerelease_video_tags/run.py
mkdir -p artifacts/h2_13
work=$(mktemp -d artifacts/h2_13/reproduce_verified_118.XXXXXX)
.venv/bin/python - "$work" <<'PY'
import json
import sys
from pathlib import Path

root = Path("experiments/h2/13_prerelease_video_tags/results")
snapshot = json.loads((root / "verified_118_reviews.json").read_text())
tags = json.loads((root / "verified_118_tags.json").read_text())
for split, data in snapshot.items():
    for name, records in (("reviews", data["reviews"]), ("tags", tags[split])):
        target = Path(sys.argv[1]) / f"{name}_{split}.json"
        target.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
PY
.venv/bin/python "$runner" --work "$work" score --split validation --exploratory
```

## Exploratory results

| Model | Brier across 120 validation shots | Brier on 48 verified releases |
| --- | ---: | ---: |
| Multi-agent | 0.089721 | 0.075741 |
| Matched single agent | 0.090164 | 0.076850 |
| Raw XGBoost | 0.090135 | 0.077188 |
| Calibrated XGBoost | 0.090030 | 0.076514 |

The intervals use 10,000 paired whole-game bootstrap resamples. A negative delta
favors the multi-agent correction.

| Full-validation comparison | Brier delta | 95% interval |
| --- | ---: | ---: |
| Multi-agent vs. raw XGBoost | −0.000414 | [−0.002482, +0.001716] |
| Multi-agent vs. calibrated XGBoost | −0.000309 | [−0.001257, +0.000608] |
| Multi-agent vs. matched single agent | −0.000443 | [−0.002437, +0.001708] |

All three intervals included zero. The Brier improvements fell short of the
original 0.002 threshold against both XGBoost references.

Multi-agent tags met the two-role coverage criterion on 43 of 120 shots (35.8%),
compared with 48 of 120 (40.0%) for the single agent. On the 48 verified clips the
same counts give 89.6% and 100.0% coverage. Both arms used the calibrated XGBoost
fallback on the 72 validation shots without a verified release. Both fell below
the original 70% full-validation tag coverage threshold.

The 70 verified training clips contained eight misses. The 48 verified validation
clips came from five games and contained four misses. The 120-shot comparison
contains 12 misses. The fitted XGBoost model made zero tree splits at
`min_child_weight=50`, so each XGBoost reference assigned a constant probability
across validation. The setup specialist marked shot setup unknown on 18 of the
48 verified validation clips. Release frames are visual annotations by the reviewing agents.
Reviewers could see the outcome in the source footage, with tabular outcomes and
tagging outputs hidden. Luna received only cropped frames through release.

The run used 472 successful GPT-6 Luna calls and ledgered $0.042584 including
the $0.002 reservation for the earlier rejected request. The reserved games
stayed unopened.

[Metrics](results/verified_118_metrics.json) ·
[Predictions](results/verified_118_predictions.csv) ·
[Structured tags](results/verified_118_tags.json)

## Follow-up

Use forward splits of the training games to diagnose XGBoost and select a tabular
baseline. Then compare the cached single-agent and multi-agent tags against that
baseline and against a single learned adjustment for video availability. This
tests whether the tags add value beyond knowing that a clip could be reviewed.
Treat further comparisons on these games as exploratory. Freeze any new
confirmation protocol before opening fresh games.
