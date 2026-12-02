# NSVA pose pilot (2018-19): stopped at the feasibility gate

Exploratory, time-boxed, and separate from the frozen H1 result. The question was whether YOLO
pose from broadcast video improves XGBoost shot prediction on held-out games, using the NSVA
dataset's 2018-19 play-by-play clips. **Step 1 (feasibility) failed on video availability, so no
plan was written, no pose was run on game video, and no outcome was read.**

Script: `scripts/h1_nsva_pose.py gate`. Run date: 2026-12-02.

## Where NSVA clips come from

Repository `jackwu502/NSVA`, pinned at commit `cf93ad95b4f1be7e13c2db8802243acb4f73f37c`
(2023-05-30), cloned to `data/nsva/repo` (gitignored).

- NSVA does not host the videos. `tools/collect_videos.py` builds NBA.com CDN URLs
  `https://videos.nba.com/nba/pbp/media/<YYYY/MM/DD>/<gameID>/<eventID>/<uuid>_1280x720.mp4`
  from `tools/date_gameid_eventid_uuid.txt` (44,651 rows: date, game ID, event ID, uuid;
  2018-19 season dates, 2018/10 to 2019/04).
- `tools/download_video_by_gameid_eventid_date.py` is the alternative path: it asks
  `stats.nba.com/stats/videoeventsasset` for a current uuid for one (game ID, event ID), then
  downloads from the same CDN pattern.
- `SportsFormer/data/README.md` points to Dropbox folders with *precomputed features*
  (TimeSformer, S3D, fine-grained ball/basket/court features), and to "the original data we
  collected from NBA.com". No videos are provided there.

Metadata that ships with the clips (all keyed by game ID + event ID):
- `tools/gameid_eventid2vid.json`: (game ID-event ID) to video ID (44,649 entries).
- `tools/split2video_id_after_videos_combination.json`: train 24,138 / val 3,929 / test 3,952
  video IDs. `non_overlap_video_gid_eid.json`: 32,019 events.
- `SportsFormer/data/ourds_description_only.json`: per video, the player IDs (`<T1>`), action
  label IDs (`<T2>`, names in `action_list_*.json`) and the play-by-play text (`<T3>`). **That text
  contains MAKE/MISS**, so it is an outcome source. It was not used, and it must not be used for
  any cohort selection.

## Gate results

| Check | Requirement | Result | Verdict |
|---|---|---|---|
| Clips decode as real game video | >= 8 of 10 | **0 of 10** | **FAIL** |
| Clips link to NBA game ID + event ID | >= 90% one-to-one | 524 of 531 FGAs (98.7%) in the 3 sampled games have an NSVA clip; one-to-one; dates agree 524/524 | pass |
| Per-shot CPU timing (download + pose + ball) | measured on 10 clips | not measurable: no real clips | not run |

**Sample.** Games: the first 3 of the NSVA regular-season game IDs (sorted, permuted with seed 42):
`0021800060`, `0021800013`, `0021800500`. Their shot charts (`shotchartdetail`, FGA, 2018-19)
were fetched per game. Outcome columns (`SHOT_MADE_FLAG`, `EVENT_TYPE`) were split off into
`data/nsva/sealed/` on arrival and never read. Ten jump shots were drawn with seed 42 over the
sorted shot IDs of the 306 linked jump shots.

**What the downloads returned.** Every one of the 10 URLs answered HTTP 200 with the same file:
869,898 bytes, md5 `ba77f14c629236bdb1e13d116d9fb07b`, 450 frames at 29.97 fps, 1280x720. The
first frame is NBA.com's "VIDEO NOT AVAILABLE" card. A single extra URL from a fourth game
(`0021800110`, event 7) also returned that same 869,898-byte file. No network errors occurred;
all 10 downloads finished in under 1 s, and each was retried by the same code on a second run
with the same result. So this is the CDN serving its placeholder for the pinned uuids, not a
transient failure.

**Two notes on the gate's own checks.**
- The first decode check (enough frames, motion between frames, texture) **passed the placeholder
  as video**, because the card is a 15 s animation. That run started pose-scanning the
  placeholder and was stopped by hand after about 10 minutes. The script now fingerprints the
  placeholder (md5 and size) and skips it before any model runs.
- Timing from that run is not a valid estimate (it was on placeholder frames), but it shows the
  cost level: yolo11m-pose plus yolo11m detection at 1280 px on this laptop (Intel i5-8250U, 4
  cores, CPU only) did not finish 450 frames in 10 minutes, i.e. more than 1.3 s per frame for
  the two models. A forward release scan over real clips would likely have needed the GPU path
  in any case.

**Not tried, by the study's rules.** NSVA's second path (asking `stats.nba.com/videoeventsasset`
for a fresh uuid) was attempted once for the same 10 events. Claude Code's automatic permission
check blocked the request before it was sent, so that path is untested. No mirrors, re-uploads,
other hosts or other datasets were looked for.

## Decision

Gate failed (0/10 real clips, needed 8/10). By the stop rule, the study ends here: no plan
(step 2), no build (step 3), no scoring (step 4). Nothing was fit and no outcome was read; the
sealed outcome files for the 3 gate games stay unread.

If the study is resumed, these are the things to settle first, all before any outcome is read:
1. Whether NSVA's documented `videoeventsasset` path returns real video for 2018-19 events.
   That is a decision for the project owner, since it was blocked here.
2. The release rule. Section 18's wrist rule alone (ball more than one ball width from both
   wrists) also fires on every dribble and pass when scanning forward from the clip start. The
   gate script adds two conditions: the ball was in that person's hand within the previous 3
   frames, and the ball is above their shoulders. The confirmation step uses at most 2 frames of
   lookahead. This rule has not been checked against video.
3. Compute. On CPU, the two-model forward scan costs more than 1.3 s per frame, so the GPU route
   is likely.
