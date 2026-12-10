# H1 CoTracker3 pre-release motion pilot

**What it is:** a pilot that measures shooter and defender movement in the frames *before*
release, using [CoTracker3](https://github.com/facebookresearch/co-tracker) point tracking.
(`nba-shots extract-cv`, by contrast, measures YOLO pose in one frame.)

**Status:** code and isolated unit tests only. No real-video results or prediction gains are
claimed.

**What it is not:** it doesn't train XGBoost or test H1. CoTracker3 tracks image points, not
players or the ball. Camera pans, blocked views and points drifting onto another person can
distort the numbers, so review the tracks.

## Inputs

An annotated manifest with these columns:

| Column | Format |
| --- | --- |
| `shot_id` | Unique |
| `clip_path` | Absolute, or relative to the manifest's folder |
| `release_frame` | Zero-based frame number |
| `shooter_box` | JSON `[x1,y1,x2,y2]` |
| `defender_box` | Same format, or empty |

The tool trusts that the clip and annotation show the right shooter; it doesn't check the play
match itself.

## No-leakage guarantee

- Only frames `[max(0, release_frame - lookback), release_frame]` are decoded.
- The release frame is the **last** frame CoTracker3 sees. Points are seeded there
  (`queries=[t_release,x,y]`) and tracked backward (`backward_tracking=True`).
- So the model never sees the follow-through, the ball reaching the rim, or the outcome.

## Setup and run

This is an optional, heavy experiment:

1. Run `uv sync --frozen --all-extras`.
2. Install PyTorch and TorchVision into the same `.venv`
   ([instructions](https://pytorch.org/get-started/locally/)).
3. The first run downloads CoTracker3 code and weights from PyTorch Hub. Pin the version before
   a larger study.

```powershell
uv run --no-sync python -m nba_shots.h1_motion_tracker `
  --manifest data/basketevent/batch_01_manifest.csv `
  --output artifacts/cotracker3_pilot_2 `
  --limit 2 --lookback 12 --max-side 384 --device cpu
```

Use `--device cuda` on a CUDA GPU. CPU works but may be slow. Speed and quality on these clips
haven't been measured, so start with one or two shots or use a GPU machine. (The team's Intel
UHD 620 laptop already ran Ollama on CPU only.)

## Outputs

`artifacts/cotracker3_pilot_2/cotracker_features.csv` has one row per attempted shot, including
failures and missing defenders. For each person (`shooter`, `defender`):

| Column (`cotracker_<person>_...`) | Meaning |
| --- | --- |
| `points` | Seed points at release (9 per person) |
| `visibility_fraction` | Share of tracked point-frames marked visible |
| `endpoint_visible_points` | Points visible in both the first and last frame |
| `median_displacement_norm` | Median movement from first frame to release, ÷ frame diagonal |
| `median_step_norm` | Median frame-to-frame step of visible points, ÷ frame diagonal |

`summary.json` lists attempted, succeeded and failed shots and the settings. It warns that these
are **2D image-motion estimates**, not physical angles, speeds, contest heights or ball paths.
Missing values stay missing, and failed shots are kept.

## Next steps

1. Check clips and tracks for the right shooter/defender and for camera pans.
2. If camera movement dominates, subtract background-point motion first. Don't read screen
   motion as player motion.
3. Rerun on a fixed annotated cohort, chosen without looking at outcomes or tracking success.
4. Only then add reliable features to the H1 matched XGBoost comparison, with the split and
   protocol frozen.
5. Report coverage, and compare Brier score, log loss, ROC-AUC and accuracy **on exactly the
   same held-out games**.
