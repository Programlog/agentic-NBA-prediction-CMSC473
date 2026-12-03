# BARD (2024-25) feasibility check for a held-out pose test

Feasibility only. No model was built, no analysis plan was written, and no shot outcome was read.
This is separate from the frozen H1 result and follows the NSVA pilot (`h1_nsva_pose.md`), which
stopped because NBA.com served its placeholder card for every clip.

Script: `scripts/h1_bard_feasibility.py` (`gate`, `timing`). It reuses the NSVA script's
placeholder fingerprint (md5 `ba77f14c62...`, 869,898 bytes), decode check, sealed shot-chart
fetcher and the yolo11m-pose + yolo11m ball detectors. Run date: 2026-12-02. Outputs:
`artifacts/bard/` (gitignored); clips and frames in `data/bard/` (gitignored).

## Source

- Project page https://bodai.unibs.it/?p=1198 links the "GitHub folder"
  https://github.com/GabrieleGiudic/BARD, cloned to `data/bard/repo` at commit
  `8c918bcd229bc74f9ca8b2b4616a93e2cf2ac792` (2026-08-13).
- **Where the video is hosted.** The README gives two routes:
  1. *Recommended:* the authors' own Hugging Face dataset `GabrieleGiudici/BARD` (ungated, no
     login, card license `cc-by-4.0`). Pinned here at revision
     `d98a075d42c46518cf5b3c7255cb4c6d207adeef`: 24,692 mp4 files, 181.6 GB, one folder per game
     (`<away>-vs-<home>-<GameID>/<n>.mp4`), plus `dataset.csv`, `dataset_paths.csv`, per-game
     pickles and `captions/caption.json`. **This is the route used for the gate.**
  2. *Alternative:* `src/download_video.py` drives Selenium/Chrome on each NBA.com
     `stats/events` page, copies the browser's cookies and user agent, and downloads the `<video>`
     src with an NBA.com Referer. That is a cookie workaround, so it was **not** used.
- The clips themselves are NBA.com's play-by-play event videos (every frame carries the
  "NBA Advanced Stats" watermark). Hugging Face is a re-upload of NBA.com footage *by the dataset's
  own authors*, not by a third party, and it is the distribution the official repo points to
  first. Flagged here so the project owner can confirm this counts as an allowed source.
- **License / terms.** Repo `LICENSE.txt` and the HF card: CC BY 4.0, (c) 2025 Gabriele Giudici
  (attribution required; cite Giudici, Maurino, Zuccolotto, *CVIU* 2026, 104713). Neither states
  terms for the underlying NBA footage; the authors cannot grant rights in NBA video, so treat the
  clips as research use only and never redistribute them.

**Per-clip metadata** (`dataset.csv`, `;`-separated, 14,676 rows; `dataset_paths.csv` has the same
rows with the HF path in place of the URL; verified row-aligned):
- `urls`: NBA.com `stats/events/?GameEventID=<e>&GameID=<g>&Season=2024-25&title=<text>`, which
  gives **game ID and event ID directly**. The `title` is the NBA play-by-play text
  ("... MISS ..." / "... (21 PTS)"), an outcome source; the script parses only `GameID` and
  `GameEventID`.
- `actions`: a Python-literal list, one entry per labelled event in the clip, with `player`
  (jersey number), `action` (2PT Shot, 3PT Shot, Rebound, Free Throw, Foul, Turnover, Steal,
  Block, Violation), `result`, `assisted`, `other_player`, `color` (jersey colour).
- `numerosity`: number of entries in `actions`.
- No date, period or clock in BARD itself; those come from the shot chart once linked.

## Gate results

| Gate | Requirement | Result | Verdict |
|---|---|---|---|
| A. Real video | >= 8 of 10 | **10 of 10** | **PASS** |
| B. Link to 2024-25 shot chart | >= 90% one-to-one | **10 of 10** (6 direct, 4 previous-FGA) | **PASS** |
| C. Scale | count only | **9,513 shot clips, 60 games** | reported |

**Sample.** Shot clips = clips whose action list has a `2PT Shot` or `3PT Shot` entry (action
field only). Ten were drawn with `numpy.random.default_rng(42).choice` over the 9,513 sorted clip
IDs, without replacement. They come from 8 games: `cle-vs-bkn-0022401224/{149,219,340}`,
`det-vs-gsw-0022400919/49`, `mil-vs-atl-0022400884/407`, `mil-vs-chi-0022400398/14`,
`nyk-vs-nop-0022400384/388`, `okc-vs-sas-0022400871/308`, `phx-vs-den-0022400402/242`,
`sas-vs-phi-0022400394/22`.

**Gate A.** All 10 downloads came from HF with no network errors and are distinct files
(4.3-9.5 MB, 10 different md5s, none of them the placeholder's size or md5). All decode as
1280x720 at 60 fps, 5.8-12.5 s long (345-751 frames). Motion between frames was 37-54 and texture
66-88 (the placeholder card also passes those thresholds, which is why the fingerprint comes
first). One middle frame per clip is in `data/bard/gate_frames/`. I looked at all 10: each one is
live broadcast footage with players on court and a scorebug. None is a still or a title card.

**Gate B.** Link fields: **`GameID` + `GameEventID` from the clip URL** to the shot chart's
`GAME_ID` + `GAME_EVENT_ID` (`shotchartdetail`, 2024-25 regular season, FGA; outcome columns
split to `data/bard/sealed/` on arrival and not read).
- 6 of 10 clips: the clip's own event ID is an FGA row (direct link).
- 4 of 10: the event ID is not an FGA. All 4 have the action list `[Shot, Rebound]`, so the clip
  is anchored on the rebound. Linked to the **nearest earlier FGA event in the same game**
  (event ID minus 1 or 2 here).
- No two clips map to the same row. All 10 pass two checks: the chart's `SHOT_TYPE`
  (2PT/3PT) equals the BARD shot label, and the chart shooter's jersey number
  (`commonteamroster` 2024-25) equals the labelled shooter's jersey. Period and game clock come
  from the linked row (`PERIOD`, `MINUTES_REMAINING`, `SECONDS_REMAINING`), with `LOC_X`/`LOC_Y`,
  `SHOT_DISTANCE`, `SHOT_ZONE_*` and `ACTION_TYPE`, so the baseline features exist.
- One attempted cross-check, reading the anchor event's type from `playbyplayv3`, was blocked by
  Claude Code's permission check and not retried. The fallback link rests only on the event-ID
  order, shot type and jersey.

**Gate C (counts only; result values never read).**
- 14,676 clips from 60 games (59 regular season, plus `0062400001`, the NBA Cup final, which the
  regular-season shot chart will not cover).
- 9,513 clips have at least one 2PT/3PT entry, and every one has the `result` field present
  (not null). They come from all 60 games (128-181 per game, median 159). There are 10,458 shot
  entries in total.
- 8,611 clips have exactly one shot. 4,319 of those have no other label; 902 clips have two or more
  shots, so their clip-to-shot mapping is ambiguous.

## Timing (this laptop, CPU only)

One clip (`cle-vs-bkn-0022401224/149.mp4`, 8.5 MB, 671 frames), Intel i5-8250U (4 cores / 8
threads), yolo11m-pose + yolo11m ball detection at imgsz 1280 (native 1280x720):

| Step | Time |
|---|---|
| HF download (one clip) | 1.7 s |
| Decode all frames | 2.4 s |
| Load both models (once per run) | 19.3 s |
| Pose + ball on 27 frames | 67.9 s (**2.51 s per frame**) |
| **Per shot** (download + decode + 27 frames) | **~72 s** |

At that rate, 9,513 shot clips take about 190 CPU hours, or about 85 h for the 4,319 shot-only
clips. That does not include a release-finding scan, which needs more than 27 frames when the
release frame is unknown. Download volume is about 70 GB for all shot clips.

## Risks a full study must handle (before any outcome is read)

1. **The label structure leaks the outcome.** A `Rebound` entry after a shot almost always means a
   miss, and those clips are the ones anchored on the rebound event. So "links directly" vs
   "needs the previous-FGA rule", the number of actions in a clip, and the shot-only subset all
   correlate with make/miss. A cohort must be defined without these, or with both link routes
   kept and the missingness audited. The action list must never be a feature.
2. **The video shows the outcome after release.** Scorebugs and stat overlays (e.g. "37 POINTS")
   update after a make, and the clips run past the shot. Use release-time frames only, and mask
   or crop the scorebug before any learned model sees pixels. The 10 mid-frame PNGs may already
   show post-shot scores; they were not compared against anything.
3. The previous-FGA link was checked on 4 clips only. It needs a full-dataset check (shot type and
   jersey agreement rate) before the plan is frozen.
4. Compute: the CPU rate fits only a subsample. Use the GPU path or a pre-registered subsample.
5. Hosting: confirm that the authors' HF re-upload of NBA.com footage is an acceptable source.

## Recommendation

**Go, with conditions**, for writing a preregistered held-out pose plan on BARD. Unlike NSVA, the
clips are real 720p/60 fps broadcast video (10/10), they link one-to-one to official 2024-25
shot-chart rows by game and event ID (10/10, with type and jersey agreeing), and about 9,500 shot
clips over 60 games is far more than BasketEvent. Before the plan: the owner confirms the HF
source; the link rule is validated on all clips; the cohort and release window are defined so
that neither the label structure nor the on-screen score can leak the outcome; and compute is
settled (GPU, or a pre-registered subsample of about 1,000 shots, about 20 CPU hours).
