# Vision-model annotation of possession and contest (fixed before running)

Written before any new video was downloaded or any model was called. A measurement study: it asks
what the box-derived tracking features (`h1_tracking_features.md`) measure, on many more clips and
games than the 31-clip spot-check (`h1_tracking_video_check.md`), which failed on dribbles. It fits
no prediction model, reads no test-split row, and changes no frozen result.

## Data

- BasketEvent revision `5b9f19af` (2026-11-26) added 1,243 videos for clips whose labels were
  already collected. No label file changed, so the frozen cohort is unchanged. Videos go to a new
  gitignored folder, `data/basketevent_5b9f19af/`, and the frozen collection is not touched.
- **Sample** (development unblocked jump shots with video): all **277 validation-game** shots, plus
  **200 training-game** shots drawn at random (seed 42) from the 1,004 not already on disk. With the
  31 local clips, that is 508 clips. Drawn without outcomes or feature values.
- Contact sheets are made exactly as in the spot-check (frames r-75..r, every 3rd, crop 2.5 shooter
  box heights, shooter box outlined, offsets only). No frame after release, no feature value and
  no outcome is shown.

## Annotator

`google/gemini-2.5-flash` via OpenRouter, temperature 0, JSON output. The prompt gives the
spot-check's definitions word for word:
- `catch_and_shoot`: yes / no / unclear.
- `dribbles`: 0 / 1 / 2 / 3+ / unclear.
- `contest` (exploratory): open / contested / heavily contested, judging the nearest defender at
  release.

The images are the blind sheets only; no identifiers are sent.

**Calibration gate (before the main run).** The model annotates the 31 spot-check sheets, and its
labels are compared with the committed assistant references (`references.json`). It passes if
catch-and-shoot agreement >= 80% and dribbles within +/-1 >= 80%, among shots clear to both. If
gemini-2.5-flash fails, `google/gemini-2.5-pro` is tried once on the same 31 sheets under the same
gate. If both fail, the study stops and reports that.

**Budget.** A ledger of every call's reported cost; the run stops at **$4.00 cumulative** (the
user's limit is $5).

## Analyses (on the 477 new sheets, after annotation)

1. **Agreement of box features with the model's labels:** `catch_and_shoot3` vs catch-and-shoot,
   `box_dribbles3` vs dribbles (exact, within +/-1, Spearman), and `def_min_1s_bh` by contest level
   (Spearman). Reported overall and by split.
2. **Outcome association (descriptive, development games only; outcomes read after all labels are
   saved):** make rate by the model's catch-and-shoot and dribble labels, next to the make rate by
   the box features on the same shots. This shows whether the box features' unusual direction
   (box catch-and-shoot made less often) matches what the video shows.

No pass or fail decides anything downstream; this is a measurement result.

Script: `scripts/h1_vlm_annotation.py` (`download`, `sheets`, `calibrate`, `annotate`, `analyze`).
Output: `reports/basketevent_h1_vlm/`.


## Results: stopped at the calibration gate

Run 2026-12-01. Neither model passed, so, as planned, the study stopped there: no new video was
downloaded, no sample sheet was made, and no outcome was read. Total OpenRouter spend was
**$0.19** (ledger in `artifacts/h1_vlm/ledger.jsonl`, gitignored). Outputs:
`reports/basketevent_h1_vlm/calibration_*.{csv,json}`.

| Model | Catch-and-shoot agreement (clear to both) | Dribbles within +/-1 | Dribbles exact | Cost | Gate |
|---|---|---|---|---|---|
| gemini-2.5-flash | 74% (27) | 72% (29) | 62% | $0.04 | fail |
| gemini-2.5-pro | 67% (27) | 72% (29) | 45% | $0.15 | fail |
| *Box features, for comparison (spot-check)* | *78% (27)* | *72% (29)* | *45%* | | |

- **gemini-2.5-flash** answered "no" to catch-and-shoot on 30 of 31 sheets, so it barely
  discriminates.
- **gemini-2.5-pro** split catch-and-shoot more evenly, but matched the references less often,
  and it undercounted dribbles on long dribbling possessions (reference 3+, answer 1, on 6 sheets).
- **Both rated almost every shot "contested"** (flash 27 of 31, pro 22 of 31), so their contest
  labels carry little information.

**Reading.** On these contact sheets, general vision-language models agree with the assistant's
reference no better than the box features do. So they cannot serve as an independent, more
accurate annotator of possession or contest, and the plan's main run would not have told us what
the box features measure. Possible reasons:
- small, fast-moving ball in 300-pixel tiles;
- frames 0.12 s apart;
- the questions need tracking one player through 26 tiles.

Either a human annotator or a purpose-built ball tracker on full-resolution video would be needed.
The new BasketEvent video (277 validation-game jump shots) is still available for that, at
revision `5b9f19af`.
