# Video spot-check of the tracking features (fixed before running)

Written before any contact sheet was made. It checks whether the box-derived possession features
in `h1_tracking_features.md` (`catch_and_shoot3`, `box_dribbles3`) describe what happens on video.
It reads no outcomes and changes no model or result.

## Sample

Every development unblocked jump shot in the cohort whose video is on disk
(`data/basketevent/test/<game>/<clip>.mp4`, 4 training games): **31 shots**, all of them, so the
sample involves no choice.

## Blind sheets

For each shot there is one contact sheet: frames r-75..r (3 s before the cohort's release frame
r), every 3rd frame (26 tiles). Each tile is cropped around the shooter's box at that frame (side
2.5 box heights; changed from 3.5 after the first sheet showed the ball too small to see, before any
annotation was recorded), with the box outlined, and is labelled only with its frame offset from release.
Sheets get shuffled IDs (seed 42). The key from ID to shot is written to a file that is not read
until all annotations are committed. No feature value, outcome or frame after release appears.

## Annotation (assistant visual reference, recorded per sheet before unblinding)

- `catch_and_shoot`: yes if the shooter receives the ball within the last second (or less) before
  release and shoots without dribbling; no if they dribble or hold it longer; unclear otherwise.
- `dribbles`: number of bounces by the shooter visible in the 3 s window (0, 1, 2, 3+), or unclear.

Annotations go to `reports/basketevent_h1_tracking_video/references.json` and are committed
before the comparison runs.

## Comparison and pass rule

Among shots annotated as clear:
- **Catch-and-shoot:** agreement with `catch_and_shoot3`, and Cohen's kappa.
- **Dribbles:** share of shots where `box_dribbles3` (capped at 3) is within +/-1 of the reference,
  and exact agreement.

**Pass** if catch-and-shoot agreement >= 75% and dribbles within +/-1 >= 75%. With about 30 shots
this is a coarse check: a pass means the features are not grossly mismeasured, not that they are
accurate. The references are a single assistant's visual annotations, not human ground truth.

Script: `scripts/h1_tracking_video_check.py` (`sheets`, `compare`).
