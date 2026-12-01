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
