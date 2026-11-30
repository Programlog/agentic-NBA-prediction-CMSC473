# SportVU ceiling: how much does true tracking add to tabular shot prediction? (fixed before running)

Written before any shot was matched to tracking or any outcome was read. A separate cohort
(2015-16), never mixed with H1. It asks how large the gain from real player and ball tracking is
over the same tabular baseline, so the BasketEvent box gains (H1 about -0.0007; tracking-style
box features -0.0017 on test) have a ceiling to be read against.

## Data

- **Tracking:** SportVU raw game logs for 2015-16 from `linouk23/NBA-Player-Movements`, pinned to
  commit `59b354a`. That covers 636 games, 25 Hz, with x, y (ft) for all ten players and the ball,
  and ball height z. An unofficial public release, used for research only.
- **Subset:** 80 games drawn at random (seed 42) from the 636 by file name. No outcomes are used in
  drawing them. Archives go to `data/sportvu/` (gitignored); each game's JSON is deleted once its
  shots are processed.
- **Shots and outcomes:** NBA shot chart (`shotchartdetail`, 2015-16, FGA) for those games. These
  are the same columns as the BasketEvent cohort, prepared by the same code (`normalize_recent`,
  shot family, zones, player history over strictly earlier dates).
- **Blocked:** play-by-play (`PlayByPlayV3`) with BasketEvent's `blocked_events` rule.
- **Cohort:** unblocked jump shots, as in D0.

## Release from tracking (no outcomes; no clip edges)

All moments of a game are merged into **one game-wide timeline**, deduplicated by period and game
clock. Every window below is read from that timeline, so no feature depends on where an event's
clip starts or ends (the leak found in BasketEvent).

The search window is game clock T+4 s to T-2 s, where T is the shot chart time. The release r is
the **first** frame in that window where all of the following hold:
- the ball is within 4 ft (horizontal) of the shooter;
- the ball is at least 6 ft high;
- within the next 2 frames (0.08 s, K = 2) the ball rises at least 0.6 ft;
- within those 2 frames the ball moves closer, horizontally, to the hoop nearer the shooter.

Choosing the first such frame is an online choice, and the lookahead is 2 frames.

Reported:
- detection rate and the release-minus-chart-time difference, both **by outcome** (any difference
  is a leakage flag);
- a no-outcome sanity check: the hoop distance at release against the chart's shot distance.

Shots without a detected release stay in the cohort with blank tracking features.

## Tracking features (S), frames <= r only, feet and seconds

| Feature | Definition |
|---|---|
| `sv_def_ft` | Nearest opponent's distance to the shooter at r |
| `sv_def_min_1s_ft`, `sv_def_mean_1s_ft` | Min and mean of that distance over r-25..r |
| `sv_second_def_ft` | Second-nearest opponent at r |
| `sv_def_closing_fps` | Nearest distance at r-5 minus at r, per second |
| `sv_shooter_speed_fps` | Shooter's speed over r-5..r |
| `sv_shooter_move_1s_ft` | Shooter's displacement over r-25..r |
| `sv_touch_s3` | Possession (ball within 3 ft, gaps up to 3 frames bridged) walked back from r, at most 75 frames |
| `sv_dribbles3` | Ball height minima below 2 ft during that possession |
| `sv_catch_and_shoot3` | `sv_touch_s3` <= 1 s and no dribble |
| `sv_release_z_ft` | Ball height at r |

## Models and evaluation

- **B:** plain XGBoost with D0's tabular features and settings (`configs/basketevent_h1_final.json`;
  no shot clock, no defender distance from the NBA tracking columns).
- **BS:** B + all 11 S features.
- **BS7:** B + the 7 S features matching BasketEvent's window-safe T3: touch, dribbles,
  catch-and-shoot, def min and mean over 1 s, second defender, shooter movement over 1 s.

Evaluation: forward-only date-blocked CV, 5 blocks, blocks 1-4 scored, each fit on earlier blocks
only (round 4's loop). Six seeds averaged; paired game bootstrap, 1,000 resamples.

- **Primary:** BS - B.
- **Secondary:** BS7 - B, read next to BasketEvent's B + T3 - B (development -0.00143, test
  -0.00172).

No test split, no tuning, no feature search: this file's features are the only ones.

**Reading (fixed now).** If BS - B is much larger than the BasketEvent gains (say more than three
times), the box features capture a small part of what tracking can give. If it is similar, the box
gains are near what this kind of context offers at all. Either way the result is descriptive.

Script: `scripts/sportvu_ceiling.py` (`download`, `build`, `dev`). Output:
`reports/sportvu_ceiling/`.


## Addendum (before any outcome was read): release rule replaced

The planned rule was checked on one downloaded game (176 shots), without outcomes, against a
reference built from the ball's later flight: the last frame with the ball within 2.5 ft of the
shooter before the ball's apex. Two problems showed:
- The chart time lags the shot: the apex comes a median 2.2 s *before* T, and the release up to
  5 s before T. The window starting at T+4 sometimes began after the release.
- The rule fired during the gather (ball rising in the hands), a median 9 frames before the
  reference, and matched it within +/-3 frames on 2% of shots.

Adding a 2-frame separation condition either missed half the shots or still fired early, because
25 Hz ball positions are too noisy for 2 frames. Replacement, fixed now:

- **Window:** game clock T+6 s to T-3 s.
- **Flight start f:** the first frame in the window with the ball at least 9 ft high, at least
  4 ft (horizontal) from the shooter, and closer to the shooter's near hoop 2 frames later.
- **Release r:** the last frame in f-10..f-1 with the ball within 3 ft (horizontal) of the
  shooter. If there is none, the release is not found.

On that game, r matched the reference within +/-3 frames on 63% of shots, and the lookahead f - r
was a median 3 frames (maximum 7). So this is not a 2-frame detector. It is still a first-
occurrence choice that never depends on where a clip ends, and every feature still reads only
frames <= r.

**Caveat on `sv_release_z_ft`:** ball height at r is a median 11 ft, so r is often a frame or two
after the ball leaves the hand, and this feature may partly measure early flight. Added
sensitivity row: **BS10 = BS without `sv_release_z_ft`**, compared with B. The primary comparison
stays BS - B.
