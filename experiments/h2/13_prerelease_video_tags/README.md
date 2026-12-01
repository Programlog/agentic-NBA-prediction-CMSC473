# Experiment 13 — Pre-release video tags

See [the experiment protocol](protocol.md) for the frozen cohort, model conditions, and
decision rules. The pilot uses 96 training shots and 120 validation shots. A passing pilot
unlocks one run of 240 shots from 24 reserved games.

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

Restore the committed reviews and structured tags to reproduce the scores
offline from the frozen cohort. The API ledger in the archived metrics records
the original tagging run.

```sh
work=artifacts/h2_13/reproduce_verified_118
mkdir -p "$work"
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

The multi-agent approach had the lowest Brier point estimate. Its full-validation
delta against calibrated XGBoost was −0.000309 with a 95% paired whole-game bootstrap
interval of [−0.001257, +0.000608]. All three paired intervals included zero,
including the comparison with the matched single agent. The all-shot Brier
improvements fell short of the original 0.002 threshold.

Multi-agent tags met the two-role coverage criterion on 43 of 120 shots (35.8%),
compared with 48 of 120 (40.0%) for the single agent. On the 48 verified clips the
same counts give 89.6% and 100.0% coverage. These clips came from five games
and contained four misses. The 120-shot comparison contains only 12 misses, and
the raw and calibrated baselines each assigned a constant probability within this
validation cohort. Release frames are visual annotations by the reviewing agents.
Reviewers could see the outcome in the source footage, with tabular outcomes and
tagging outputs hidden. Luna received only cropped frames through release.

The run used 472 successful GPT-6 Luna calls and ledgered $0.042584 including
the $0.002 reservation for the earlier rejected request. The reserved games
stayed unopened.

[Metrics](results/verified_118_metrics.json) ·
[Predictions](results/verified_118_predictions.csv) ·
[Structured tags](results/verified_118_tags.json)
