# SportVU ceiling, part 2: confirmation on fresh games, the extras, ablation, learning curve

Part 1 (`docs/sportvu_ceiling.md`) used 79 of the 636 SportVU 2015-16 games and found that real
tracking improves plain XGBoost by -0.0033 Brier (1.5%) [-0.0048, -0.0021] under forward-only CV.
Part 2 runs the **frozen part-1 pipeline, unchanged**, on games part 1 never drew.

## Plan (fixed before any new game was downloaded for analysis or any outcome was read)

Written and committed before the build. Only three games had been processed at that point, for
timing and disk size (tracking features only; no outcome read). They are the first three games of
the fresh order and stay in the cohort. Every analysis below is fixed here, and results are
reported whatever they show.

### Frozen pipeline

Part 1's code is imported unchanged from `scripts/sportvu_ceiling.py`:
- `timeline`: the game-wide timeline;
- `release`: the addendum's release rule (window T+6 to T-3 s, flight start, last hold);
- `features`: the 11 S features, frames <= r only;
- `nba_records`: shot chart and play-by-play.

The rest is also part 1's:
- **Cohort and model:** part 1's cohort preparation (`normalize_recent`, chart columns,
  `blocked_events`, `add_player_history`, unblocked jump shots), the D0 baseline B
  (`configs/basketevent_h1_final.json`), and models through `scripts.h1_round4.fit_predict`.
- **Evaluation:** six seeds (42, 1-5) averaged, forward-only CV with 5 date blocks (blocks 1-4
  scored, each fit on earlier blocks only), and a paired whole-game bootstrap (1,000 resamples,
  seed 42).
- **Test:** `tests/test_sportvu_ceiling_2.py` checks that part 2 calls these same function
  objects.

Part 2 differs from part 1 in two ways, neither of which touches the pipeline:
- **Disk:** each archive is deleted along with its JSON after the game is processed, because the
  disk cannot hold all 556 archives.
- **Network:** a network error never counts as a game failure. The build waits and retries the
  same game. Only real data problems are recorded as failures: an empty or corrupt archive, or a
  game with no shots in the NBA records. An NBA API error while the connection is up is treated
  as a rate limit: back off, retry 3 times, then record the game as failed.

### Games

- The 636 archives at commit `59b354a` minus part 1's 80 draws (its seed-42 sample, including the
  empty `01.14.2016.CLE.at.SAS`) leave **556 fresh games**.
- **Order:** a seed-42 permutation of their sorted file names, chosen without outcomes. Stored in
  `artifacts/sportvu2/order.json` and copied to `reports/sportvu_ceiling_2/games.json`.
- **N = 556**, all of them, chosen by time only (Step 0: about 15 s per game, about 2.3 h for all).
- Four archives are broken in the source and are recorded as excluded, not dropped silently:
  - 32-byte empty archives: `01.14.2016.CHI.at.PHI`, `01.14.2016.DET.at.MEM`,
    `01.23.2016.UTA.at.WAS`;
  - a 2.3 KB archive: `01.23.2016.CHI.at.CLE`.

  That leaves **552 usable games**. Any further game with no tracking JSON or no NBA shots is
  recorded the same way.
- A test proves the fresh set is disjoint from part 1's 80 games.

**Cohorts.**
- **Fresh:** the usable fresh games only. Used for A, B, C and the leak checks.
- **Full:** part 1's 79 games plus the fresh games. Used for D and E.

Player history is built within each cohort from strictly earlier dates, as in part 1.

### Leak checks (fresh cohort; same as part 1)

- **Release found by outcome:** detection rate for misses and for makes, with a 95% interval for
  the difference (normal approximation). **Flag** if the interval excludes 0. Also reported: make
  rate where a release was found vs. not.
- **Release timing by outcome:** release minus chart time, median and quartiles, by outcome.
  **Flag** if the medians differ by more than 0.2 s (5 frames).
- **Release location:** shooter's hoop distance at release vs. the chart's shot distance, as a
  Spearman correlation and median difference. Part 1 had 0.93 and +0.36 ft.
- **Failures:** status counts (`ok`, `no_tracking`, `release_not_found`) and excluded games.

Shots without a release stay in the cohort with blank tracking features, as in part 1.

### A. Confirmation (primary)

- **Primary:** on the fresh cohort only, with part 1's forward-only CV, **BS - B** with its 95%
  game-bootstrap interval.
  - **Confirmed** if the whole interval is below 0. Otherwise **not confirmed**.
  - Also reported: seeds better (out of 6) and the relative gain.
- **Secondary, as in part 1:** BS7 - B and BS10 - B.
- **Pooled (descriptive):** part 1 and part 2's BS - B combined by fixed-effect inverse-variance
  weighting, with se = (hi - lo) / 3.92 from each interval, and a pooled interval of estimate
  +/- 1.96 se. Done the same way for BS7 - B and BS10 - B.

### B. The 4 extra features' own effect

The 4 extras are BS's features outside BS7: `sv_def_ft`, `sv_def_closing_fps`,
`sv_shooter_speed_fps` and `sv_release_z_ft`.
- **Fresh games:** **BS - BS7** as a paired comparison on the same shots, from A's seed-averaged
  predictions, with a game-bootstrap interval.
- **Part 1's 79 games:** the same comparison from part 1's cached predictions
  (`artifacts/sportvu/cv/BS.csv`, `BS7.csv`; present locally), with no refit.

### C. Feature ablation (exploratory, descriptive)

On the fresh cohort, each variant is BS with features removed, scored as **variant - BS** with a
game-bootstrap interval (positive = the removed features helped):
- **Drop one:** each of the 11 features in turn, sorted by the difference.
- **Drop a group:**

  | Group | Features dropped |
  |---|---|
  | Defender | `sv_def_ft`, `sv_def_min_1s_ft`, `sv_def_mean_1s_ft`, `sv_second_def_ft`, `sv_def_closing_fps` |
  | Shooter movement | `sv_shooter_speed_fps`, `sv_shooter_move_1s_ft` |
  | Possession | `sv_touch_s3`, `sv_dribbles3`, `sv_catch_and_shoot3` |
  | Release height | `sv_release_z_ft` (the same model as drop-one and BS10) |

Correlated features share credit, so a small drop-one effect does not mean a feature is useless.
No feature selection follows from this.

### D. Does the gain grow with data? (learning curve)

- **Setup:** the full cohort, 5 date blocks. The scored block is the latest (block 4). The
  earlier games (blocks 0-3) are sorted by (date, game id).
- **Training sizes:** for p in 25%, 50%, 75% and 100%, B and BS are trained on the most recent
  ceil(p x games) earlier games (six seeds averaged) and scored on block 4. Training never uses
  block 4 or anything later; a test checks this.
- **Reported:** BS - B at each size with its game-bootstrap interval, and the difference of gains
  (BS - B at 100%) - (BS - B at 25%). That difference gets a paired game bootstrap on the
  scored-block games (1,000 resamples, seed 42).
- **Reading, fixed now:**
  - If the difference's interval lies entirely below 0 (gain clearly larger at 100%): "about 1.5%
    may be a small-data limit, not a ceiling."
  - Otherwise: "a stable ceiling for this feature set."

  No other sizes or variants.

### E. Defender-distance gradient (sanity check)

On the full cohort's unblocked jump shots with a release: make rate and count by nearest-defender
distance (`sv_def_ft`) in bins (0, 2], (2, 4], (4, 6], (6, 10] and (10+) ft. Shown for the full
cohort, with the fresh and part-1 games also shown separately.

### Outputs

- **Code:** `scripts/sportvu_ceiling_2.py` (`select`, `download`, `build`, `confirm` = A, B, E
  and leak checks, `ablate` = C, `curve` = D).
- **Results:** `reports/sportvu_ceiling_2/` (`summary.json`, CSVs, figures: effect intervals,
  ablation bars, learning curve). Commits are pushed after each analysis.
- **No test split:** none exists for this cohort. There is no tuning, and no features beyond
  part 1's 11.


## Results

`scripts/sportvu_ceiling_2.py`; outputs in `reports/sportvu_ceiling_2/` (`summary.json`,
`confirmation.csv`, `extras.csv`, `ablation.csv`, `learning_curve.csv`, `defender_gradient.csv`,
`effect_intervals.png`, `ablation.png`, `learning_curve.png`).

### Games processed

| | Games |
|---|---|
| Fresh games selected (N) | 556 |
| Excluded: empty archive, no tracking JSON | 3 (`01.14.2016.CHI.at.PHI`, `01.14.2016.DET.at.MEM`, `01.23.2016.UTA.at.WAS`) |
| Usable fresh games | **553** (2015-10-27 to 2016-01-23) |
| Of which: tracking JSON with no usable frames (all shots `no_tracking`) | 1 (`01.23.2016.CHI.at.CLE`) |

No game failed for network or rate-limit reasons. 632 distinct game IDs across part 1 (79) and
part 2 (553), with none repeated. One archive has a malformed name in the source repository
(`2016.NBA.Raw.SportVU.Game.Logs12.05.2015.BOS.at.SAS.7z`). It is a real, distinct game
(0021500296) and was processed normally.

**Fresh cohort:** 56,093 unblocked jump shots, make rate 37.7%. Forward-only CV scores blocks 1-4:
45,270 shots in 447 games.

### Leak checks (fresh cohort)

| Check | Result |
|---|---|
| Status | ok 47,187; release not found 8,742; no tracking 164 |
| Release found, misses vs makes | 84.0% vs 84.3%; difference +0.25 points [-0.37, +0.87] (**no flag**) |
| Make rate, release found vs not | 37.8% vs 37.4% |
| Release minus chart time, median (IQR) | misses 2.62 s (2.16-3.17), makes 2.54 s (2.06-3.14); difference 0.08 s < 0.2 s (**no flag**) |
| Hoop distance at release vs chart distance | Spearman 0.929, median difference +0.46 ft (part 1: 0.93, +0.36 ft) |
| Release more than 6.5 s before chart time (timeline gaps; kept) | 26 shots |

89 fresh jump shots (69 with a release) have a blank chart `shot_distance`. Part 1 had none, and
the correlation leaves those pairs out. It is a reporting fix inside the leak check only; the
models see the column as before.

### A. Confirmation (primary)

| Comparison (Brier, negative = tracking better) | Part 2, fresh games | 95% interval | Seeds better | Relative to B | Part 1 (79 games) | Pooled (fixed effect) |
|---|---|---|---|---|---|---|
| **BS - B (primary)** | **-0.00251** | **-0.00295 to -0.00207** | 6 / 6 | 1.1% | -0.00332 [-0.00480, -0.00206] | -0.00258 [-0.00300, -0.00216] |
| BS7 - B | -0.00235 | -0.00275 to -0.00191 | 6 / 6 | 1.0% | -0.00256 [-0.00381, -0.00140] | -0.00238 [-0.00278, -0.00198] |
| BS10 - B | -0.00249 | -0.00293 to -0.00205 | 6 / 6 | 1.1% | -0.00315 [-0.00465, -0.00186] | -0.00255 [-0.00297, -0.00213] |

Brier: B 0.22828, BS 0.22578.

**Verdict: confirmed.** The whole interval is below 0. On seven times as many games, the gain is
somewhat smaller than part 1's point estimate (1.1% vs 1.5% relative) but lies inside part 1's
interval. Part 1's -0.0033 was on the high side of what tracking gives. The best estimate is the
pooled -0.0026 (about 1.1%).

![effect intervals](../reports/sportvu_ceiling_2/effect_intervals.png)

### B. The 4 extra features' own effect (BS - BS7)

The extras are `sv_def_ft`, `sv_def_closing_fps`, `sv_shooter_speed_fps` and `sv_release_z_ft`.

| Games | BS - BS7 | 95% interval | Seeds better |
|---|---|---|---|
| Fresh (553 games) | -0.00015 | -0.00029 to -0.00001 | 6 / 6 |
| Part 1 (79 games, cached predictions, no refit) | -0.00076 | -0.00131 to -0.00019 | 6 / 6 |

The extras add a little on top of the T3 analogue: about 0.00015 on the fresh games, or 6% of
BS's gain. Part 1's larger figure (0.00076) does not hold up. The seven T3-analogue features carry
about 94% of what tracking gives here.

### C. Feature ablation (exploratory)

The table shows variant - BS on fresh games; positive means the removed features helped. "BS
better" counts the seeds where full BS beat the variant.

| Removed | Variant - BS | 95% interval | BS better (seeds) |
|---|---|---|---|
| **Defender group** (5) | **+0.00044** | +0.00025 to +0.00061 | 6 / 6 |
| **Possession group** (3) | **+0.00035** | +0.00019 to +0.00052 | 6 / 6 |
| **Shooter-movement group** (2) | **+0.00024** | +0.00006 to +0.00040 | 6 / 6 |
| Release height (1) | +0.00002 | -0.00005 to +0.00009 | 3 / 6 |
| `sv_shooter_speed_fps` | +0.00005 | -0.00007 to +0.00017 | 5 / 6 |
| `sv_shooter_move_1s_ft` | +0.00005 | -0.00003 to +0.00012 | 5 / 6 |
| `sv_touch_s3` | +0.00004 | -0.00006 to +0.00013 | 4 / 6 |
| `sv_def_mean_1s_ft` | +0.00002 | -0.00004 to +0.00007 | 4 / 6 |
| `sv_release_z_ft` | +0.00002 | -0.00005 to +0.00009 | 3 / 6 |
| `sv_def_closing_fps` | +0.00001 | -0.00003 to +0.00004 | 4 / 6 |
| `sv_second_def_ft` | -0.00000 | -0.00006 to +0.00005 | 3 / 6 |
| `sv_catch_and_shoot3` | -0.00001 | -0.00004 to +0.00002 | 3 / 6 |
| `sv_dribbles3` | -0.00002 | -0.00006 to +0.00003 | 3 / 6 |
| `sv_def_ft` | -0.00002 | -0.00006 to +0.00002 | 2 / 6 |
| `sv_def_min_1s_ft` | -0.00006 | -0.00011 to -0.00001 | 1 / 6 |

**Reading.**
- No single feature matters much on its own. Every drop-one change is under 0.00006, a quarter or less of the
  smallest group effect, because the features within a group are redundant (e.g. four
  defender distances).
- The groups each carry real, separate signal: defender, then possession, then shooter movement.
  Release height adds nothing measurable.
- The three groups' effects add to about 0.0010, less than BS's 0.0025, so credit is also shared
  across groups (e.g. possession and movement both describe catch-and-shoot vs off-the-dribble).
- Removing `sv_def_min_1s_ft` slightly improves BS. With 15 exploratory comparisons this is
  expected noise and no feature is dropped.

![ablation](../reports/sportvu_ceiling_2/ablation.png)

### D. Does the gain grow with data? (learning curve)

**Setup:** full cohort, 632 games. The scored block is 2016-01-05 to 2016-01-23 (12,292 shots,
121 games). Training uses the most recent games before 2016-01-05.

| Training size | Games | Shots | First training date | BS - B | 95% interval | Relative |
|---|---|---|---|---|---|---|
| 25% | 128 | 12,857 | 2015-12-18 | -0.00299 | -0.00391 to -0.00211 | 1.3% |
| 50% | 256 | 25,964 | 2015-12-01 | -0.00264 | -0.00343 to -0.00179 | 1.2% |
| 75% | 384 | 39,104 | 2015-11-13 | -0.00274 | -0.00352 to -0.00193 | 1.2% |
| 100% | 511 | 52,121 | 2015-10-27 | -0.00276 | -0.00354 to -0.00196 | 1.2% |

**Gain at 100% minus gain at 25%:** +0.00023 [-0.00018, +0.00064]. The interval includes 0 and
the point estimate goes the other way (the gain is slightly *smaller* with more data).

**Reading (fixed rule): a stable ceiling for this feature set.** Both models improve with more
data; B's Brier goes from 0.2285 to 0.2271. The tracking gain stays about 0.0027-0.0030 from 128
to 511 training games. Even the smallest size has more training games than part 1's whole
cohort, so this cannot show what happens below about 100 games.

![learning curve](../reports/sportvu_ceiling_2/learning_curve.png)

### E. Defender-distance gradient

Unblocked jump shots with a release; make rate by nearest-defender distance:

| Nearest defender | All games: shots | All games: make rate | Fresh | Part 1 |
|---|---|---|---|---|
| 0-2 ft | 3,860 | 33.4% | 33.3% | 33.9% |
| 2-4 ft | 19,926 | 35.6% | 35.7% | 35.3% |
| 4-6 ft | 19,107 | 38.7% | 38.9% | 37.3% |
| 6-10 ft | 8,713 | 40.9% | 41.0% | 39.8% |
| 10+ ft | 2,498 | 42.4% | 41.9% | 46.1% |

The gradient is steady and goes the expected way in both parts. On the fresh games it is about 9
points from tight to wide open. Part 1's steeper top bin (46%) was a small-sample high (332 shots).

### Comparison with part 1 and BasketEvent (relative gains only)

The seasons, make rates and shot mix differ, so the BasketEvent rows are approximate.

| | Brier gain over plain XGBoost (relative) |
|---|---|
| SportVU, all 11 tracking features: part 1 (79 games) | 1.5% |
| SportVU, all 11: part 2 (553 fresh games) | 1.1% |
| SportVU, all 11: pooled | 1.1% |
| SportVU, T3 analogue (BS7): part 2 | 1.0% |
| BasketEvent boxes, tracking-style T3 (test) | 0.9% |
| BasketEvent boxes, frozen H1 nine features (test) | 0.3% |

With the better-estimated ceiling (about 1.1%), the BasketEvent tracking-style box features reach
about **80%** of what real tracking gives, up from "about half" in part 1. The frozen H1
single-frame features reach about a quarter. Part 1's reading, that the box gains are near what
this kind of context offers, is strengthened.

### Limitations

- **Season and date range:** one season, three months (2015-10-27 to 2016-01-23). The source has
  no later games, and the NBA's shot mix has changed since.
- **Player history:** built within each cohort (fresh: 553 games), so it is stronger than part 1's
  but still partial-season.
- **Release timing:** the release can be a frame or two after the ball leaves the hand (part 1's
  addendum). Release height adds nothing measurable, so this hardly matters.
- **Data:** unofficial public data. 15.6% of fresh shots have no detected release and keep blank
  tracking features. Detection does not depend on the outcome.
- **No held-out test split:** forward-only CV only. There was no tuning and no feature search, and
  the ablation is descriptive.
- **Learning curve:** the training sizes differ in date range as well as size. The most recent 25%
  is closest in time to the scored block, which may help it a little. Only one scored block.

### Deviations from the plan

1. **`01.23.2016.CHI.at.CLE`.** The plan listed this 2.3 KB archive as excluded. It contains a
   tracking JSON with no usable frames, so under part 1's frozen rule (only archives with no JSON
   are excluded) it was kept, with all 181 shots `no_tracking` and blank features. Usable games
   are 553, not 552.
2. **Leak check.** The Spearman leak check needed `nan_policy="omit"` for 69 blank chart
   distances, which part 1 never met. This is reporting only; the blanks are counted.
3. **Build interruption.** Claude Code stopped the build once for low system memory at game
   357/556. It was resumed; already-processed games were skipped and no game was affected.

No analysis needed a change to the frozen pipeline.

### Cost and runtime

- **Build:** 553 games at a median 12 s each (download 1.4 s, extract and load 6.8 s, NBA API
  1.8 s, features 1.8 s), 1.9 h of processing. Wall time was 17:00-19:11 ET on Dec 1, including an
  18-minute stop.
- **Data:** 3.3 GB of archives and 56 GB of JSON passed through and were deleted game by game. The
  kept tracking tables are 14 MB.
- **Analyses:** A, B, E: about 2 min; C: about 6 min; D: about 1 min (XGBoost on CPU, six seeds).
- **Cost:** no paid services.

### Bottom line

Real player and ball tracking improves jump-shot Brier by about **0.0026 (1.1%)** over the
tabular baseline. That is confirmed on 553 fresh games, and the gain does not grow from 128 to 511
training games. The gain comes from three overlapping kinds of context: defender spacing,
possession type (touch, dribbles, catch-and-shoot), and shooter movement. No single feature
matters on its own. The 4 extras beyond the T3 analogue add little. BasketEvent's tracking-style
box features recover about 80% of this ceiling.
