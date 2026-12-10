# H1 BasketEvent-assisted annotation: manual verification protocol

A tool for marking each shot's release frame by hand, with BasketEvent's player boxes shown as
suggestions.

**Input:** `artifacts/h1_multigame_video_v1/manifest.csv`, with `event_matching_report.csv` in
the same folder. The tool writes annotations to a new manifest after each shot and never
changes the source files.

## Smoke test on one shot (Windows PowerShell, repository root)

```powershell
uv run --no-sync pytest -q tests/test_annotate_basketevent_assisted.py
uv run --no-sync python scripts/annotate_basketevent_assisted.py --manifest artifacts/h1_multigame_video_v1/manifest.csv --output artifacts/h1_multigame_video_v1/annotated_smoke.csv --limit 1
```

## Keys

| Key | Action |
| --- | --- |
| `A` / `D` | Previous / next frame |
| `J` / `L` | Back / forward 10 frames |
| `R` | Mark the frame where the ball leaves the shooter's hand |
| Click a box | Select the closest defender; `X` clears it |
| `1` / `2` | Left / right shooting hand (check it yourself) |
| `S` / `K` / `Q` | Save / skip / quit |

## Workflow

1. The tool opens at the clip's midpoint. Watch the clip and check the shooter and boxes.
2. Press `R` at release and choose the shooting hand.
3. Select a defender, or leave it blank if you can't tell who it is.
4. Press `S`. A saved annotation still needs separate checks of tracking accuracy.

**Larger batches:** use a **new** output path, e.g. `annotated_batch.csv`. The tool creates it on
first launch, saves after every shot and refuses to overwrite files. To resume, pass the
previous `annotated_batch.csv` as `--manifest` and another **new** `--output`. Keep the event
report next to the manifest.

## Assumptions and limits

- **Frame alignment:** BasketEvent boxes are per-frame `[x, y, width, height]` in the decoded
  MP4's pixel space. A shot is aborted when the box count differs from the decoded frame count.
  Matching counts alone don't prove alignment.
- **Shooter choice:** comes from `source_role` in the shot-matching audit, never from the outcome.
- **Known data issues:** duplicate tracks for one player, unclear defenders, missing or bad
  boxes and frame misalignment. Check by eye before any model evaluation.
- **No look-ahead features:** you may watch past the release to find the exact moment, but every
  saved box comes from the release frame.
- **Keep everything:** save the full manifest, including failures and skips, so coverage can be
  reported. For modeling, keep game-held-out splits and never let outcomes guide annotation or
  shot choice.
