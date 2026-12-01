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

## Pilot status

All 216 development clips downloaded. Two training clips were spot-reviewed locally,
with one verified release and one uncertain release.

The original GPT-4.1 mini request returned HTTP 403. After the protocol amendment,
GPT-6 Luna completed all four calls on the verified crop with schema-valid responses.
The setup specialist returned three `unknown` fields and the contest specialist
returned two known tags. The matched single agent returned all five tags. Ledgered
cost and reserves total $0.002345, including the conservative $0.002 reservation for
the rejected GPT-4.1 mini call.

The other 214 manual release dispositions and pilot scoring are pending. The reserved
games remain gated. This single-clip check establishes API and schema compatibility.
