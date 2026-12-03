# H1 experiment log

**H1:** adding box-tracking features (shooter and defender measurements from BasketEvent's
per-frame player and ball boxes) improves shot-make prediction beyond tabular shot data.

**Main result (frozen design D0, `configs/basketevent_h1_final.json`):** adding box features
slightly lowered Brier score. The held-out interval includes zero, so we cannot conclude that
they improve prediction. The development results also need the history and timing checks
described in [H1 results](h1_results.md#timing-and-preprocessing-limitations).

- **Cross-validation** (7,726 unblocked jump shots, 184 train and validation games, 5 date-blocked
  folds): Brier lower by **0.0009** (95% game-bootstrap interval 0.0001 to 0.0017), Brier 0.1963
  to 0.1954, AUC 0.572 to 0.583; about a third of what all tabular features add over the constant
  prediction. Across six XGBoost seeds on a second machine: -0.0007 to -0.0010, five of six
  significant (section 22).
- **Test split, scored once** (1,546 shots, 34 later games; six seeds averaged, section 24): Brier
  lower by **0.0007** (-0.0024 to +0.0010), 0.2010 to 0.2003, AUC 0.605 to 0.609. Same direction
  and size, every seed negative, but 34 games cannot confirm an effect this small on their own.
  Accuracy at a 0.5 threshold is about 0.71 for every model (section 28).
- **Measurement check** (section 23): release height, the main source of the gain, agrees with an
  independent YOLO pose estimate across all shots (rho 0.51) but only weakly within jump shots
  (rho 0.32). Read it as a box-derived height near release, not a clean measure of posture.
  CoTracker3 on 500 jump shots confirms box jump (rho 0.60) but could not track the ball to check
  ball rise.

Brier differences below are box model minus baseline; negative favours the boxes. Intervals are
95% paired bootstraps over whole games (1,000 resamples). "Significant" means the interval
excludes zero.

## Data and what the features are

The inputs are not video pixels. BasketEvent's authors ran detection models on broadcast video
and published per-frame `[x, y, w, h]` boxes for each player and the ball, plus the shot event.
Our 9 box features are computed from those boxes at the detected release, in units of the
shooter's standing box height (bh), which cancels camera zoom:

- shooter: release height, jump, ball rise speed, shooter speed;
- nearest defender: distance, defenders within 1 bh, closing speed, on the basket side, arms up.

Raw video exists for only 778 cohort shots (13 games in the dataset's own valid/test folders), all
in our training split.

---

## 1. Original comparison on one validation split (runs 1 and 2)

- **Why:** the simplest fair test: the same XGBoost with and without the 9 box features, scored on
  the 2,138 shots of the 32 validation games.
- **What happened:** no significant difference. Run 1: -0.0005 (-0.0037 to +0.0027). Run 2, after
  the defender corrections in 3: +0.0007 (-0.0024 to +0.0038).
- **Why it didn't work:** three problems found later. The validation set could only detect large
  effects; about 1% of shots had wildly wrong box features (11); and the baseline was weaker than
  it looked, so the comparison was easier to misread (5).

## 2. Dropping shots with no detected release (commit 40cd4fd)

- **Why:** shots whose clip had no detectable release, or held several shots, were kept with blank
  box features. A multi-shot clip is usually a miss and its putback (21% made vs 37%), so "all box
  features blank" told the model "miss".
- **What happened:** an early, apparent gain for the box model disappeared. Only shots with a
  release enter the cohort, for every model, and the audit reports the make rate of each dropped
  group.
- **Intuition:** missingness can carry the outcome; a feature set that is blank for a
  non-random group of shots leaks. This fix is what makes every later result trustworthy.

## 3. Camera perspective and two more defender features (commit a682b75)

- **Why:** distances were measured flat on the screen; the broadcast camera looks down, so a
  defender deeper on the court looks closer than they are. Vertical gaps were stretched by a depth
  factor, and defender-on-basket-side and defender-arms-up were added.
- **What happened:** no measurable change. Depth factors 1.0 to 4.0 differed by under 0.0006 Brier
  in grouped CV on training games.
- **Intuition:** perspective was a real error but a small one next to the glitches in 11.

## 4. Blind review of the labels (25 clips)

- **Why:** to check that the automatic boxes and release frames are right before trusting
  features built on them.
- **What happened:** shooter box correct 25/25, defender box 25/25; release within 1 frame of the
  reviewer 40%, within 3 frames 84%, median error 2 frames (0.08 s). One clip (item 20) is
  unresolved: the reviewer marked frame 179, outside its strip.
- **Intuition:** the labels are good enough to build on; release timing is usually a frame or two
  off.

## 5. Checking which baseline features are filled

- **Why:** to understand why 9 extra features changed nothing.
- **What happened:** 4 of the 9 baseline features (defender distance, shot clock, dribbles, touch
  time) are empty for every 2025-26 shot; they come from a tracking source with no public per-shot
  data this season. The baseline really had 5 features: shot distance, 2 vs 3, period, game clock,
  home or away (`location` is home/away, not court zone).
- **Intuition:** the boxes were the only defender information in either model, which made the
  null result a sign of noise rather than redundancy with real tracking stats.

## 6. Box features alone

- **Why:** to tell "the boxes carry no information" from "their information overlaps with the
  baseline".
- **What happened:** boxes alone AUC 0.605; shot distance alone 0.678; the 5-feature baseline
  0.684; baseline plus boxes 0.683.
- **Intuition:** the boxes predict, but mostly by re-describing the shot: a high release with an
  open defender is a long jump shot, a low release among defenders is a shot at the rim, and the
  model already knows that from distance.

## 7. Dataset composition

- **Why:** a check on the cohort's make rate, which looked low.
- **What happened:** BasketEvent's clips over-represent misses. In the same games, 46.8% of all
  shots went in but 37.4% of cohort shots; for jump shots 45% vs 27%. Makes and misses match to
  the play-by-play at the same 99.99% rate, so this is the dataset's clip selection, not ours.
- **Intuition:** the comparison stays fair because both models score the same shots, but results
  describe BasketEvent's shots, not all NBA shots.

## 8. Stronger tabular baseline (run 3)

- **Why:** a convincing result has to beat the best tabular baseline available; otherwise the boxes
  might only be recovering shot type. Added from the NBA shot chart we already had: shot type
  (e.g. "Pullup Jump Shot"), zone, area, court x/y, and the shooter's earlier-game make rate. Kept
  outside the LLM agents' feature list so their prompts did not change.
- **What happened:** the baseline improved (Brier 0.2079 to 0.2065). Boxes on all shots: +0.0016
  (-0.0008 to +0.0037), not significant.
- **Intuition:** this made the test fairer, not easier; the problems in 1 were still there.

## 9. Jump shots only (run 3)

- **Why:** body mechanics should matter most where distance explains least; mixing in layups and
  dunks lets rim versus perimeter dominate.
- **What happened:** on 1,300 validation jump shots, boxes -0.0003 (-0.0037 to +0.0033). Both
  default XGBoost models were worse than always predicting 27% (Brier 0.1978 and 0.1975 vs
  0.1964).
- **Why it didn't work yet:** the default XGBoost overfit a small, hard subset, the test was too
  small, and the features were still glitchy. The idea was right: this is where the final effect
  shows.

## 10. Open-shot validity check

- **Why:** open shots go in more often; if our defender distance cannot reproduce that, it is not
  measuring what it claims.
- **What happened:** within train and validation jump shots, holding shot distance fixed, the
  effect of log defender distance was 0.04 (-0.10 to +0.15): nothing. Values like defenders 320 bh
  away and jumps of 500 bh were present. Leaving out defender distances over 3 bh gave 0.35 (0.11 to
  0.54); open threes went in 28% vs 22% for the most tightly guarded quarter.
- **Intuition:** the feature measured something real, but a few impossible values flattened the
  relationship. This exposed the glitch problem.

## 11. Glitch filter for player boxes (cohort v4, run 4)

- **Why:** on about 1% of shots the shooter's box near release was about 20 px tall against 149 px
  for the same player elsewhere in the clip: the detector had locked onto a hand or a fragment,
  and every body-height unit blew up. Player boxes more than 2x shorter or taller than the player's
  median in the clip are now treated as missing.
- **What happened:** the largest defender distance fell from 320 to 14 bh and the largest jump
  from 500 to 6; 19 shots lost their release, 403 changed release frame, splits unchanged. The
  open-shot effect became visible with no cutoff: 0.25 (0.04 to 0.42). H1 on one split: all shots
  +0.0013 (-0.0011 to +0.0039), jump shots -0.0008 (-0.0045 to +0.0029).
- **Intuition:** cleaning fixed the features; the single validation split was still too small to
  show a small gain.

## 12. Date-blocked cross-validation and a constrained model (primary test)

- **Why:** to fix the two remaining problems together: too few scored shots, and overfitting.
  Five folds of contiguous dates over the train and validation games (test never read), XGBoost
  limited to depth 2 and 50 shots per leaf. The primary test was written down before running.
- **What happened:** H1 significant. Jump shots -0.0013 (-0.0021 to -0.0004), Brier 0.1951 to
  0.1939, AUC 0.569 to 0.583. All shots, constrained: -0.0013 (-0.0019 to -0.0007). Jump shots with
  default XGBoost: -0.0017 (-0.0036 to -0.0001).
- **Caveat:** the constrained settings were chosen after seeing overfitting on validation games,
  which are inside the cross-validation, so the design is not fully pre-registered.

## 13. Defender features only

- **Why:** the open-shot effect is real; does it add predictive value?
- **What happened:** defender distance and arms up only: -0.0001 (-0.0007 to +0.0005); all 5
  defender features: -0.0002 (-0.0008 to +0.0004).
- **Intuition:** contest matters but is small, and much of it is already implied by shot type,
  distance and the shooter features (a contested shot is released differently).

## 14. Feature ablation

- **Why:** to find where the gain comes from.
- **What happened:** shooter features alone -0.0011 (-0.0018 to -0.0004); all shots -0.0010
  (-0.0016 to -0.0005). Dropping release height alone gave -0.0006 (-0.0013 to +0.0003); dropping
  any other single feature left -0.0011 to -0.0013. Low releases go in least: on 2-point jumpers
  27% in the lowest fifth vs about 37% otherwise; on threes 22% vs about 25%.
- **Intuition:** the boxes help through one thing: how high the ball is released relative to the
  shooter's body, a coarse summary of a rushed, off-balance or contested release.

## 15. Robustness checks

- **Why:** to rule out luck, fold choice, and the objection that early folds train on later games.
- **What happened:** five other seeds -0.0012 to -0.0017, all significant; 10 folds -0.0012
  (-0.0020 to -0.0003); forward-only folds (each block fit on earlier blocks only) on all shots
  -0.0010 (-0.0019 to -0.0002); forward-only on jump shots -0.0007 (-0.0018 to +0.0003).
- **Intuition:** the one miss has the least power: forward-only skips the first block and fits
  early blocks on little data. It points the same way.

## 16. Blocked shots

- **Why:** blocked shots (5.4%, all misses) were concentrated among the lowest releases (3.6% of
  the lowest fifth vs 0.4 to 1.2% elsewhere). Release detection and ball rise look at frames after
  the release, where a block can land, so blocks could leak the outcome into release height.
- **What happened:** blocked shots are flagged from the play-by-play (a BLOCK at the same period
  and clock) and excluded by `exclude_blocked`. H1 became -0.0009 (-0.0017 to -0.0001), about 25%
  smaller and still significant. This is the frozen design D0.
- **Intuition:** part of the release-height signal was "this shot was blocked"; most of it was not.

## 17. CoTracker3 point tracking (pilot, 25 reviewed clips)

- **Why:** to measure the release more precisely from the video pixels and validate the box
  release.
- **What happened:** worse than the boxes. First try: release found on 18 of 25 clips, 6% within
  3 frames of the reviewer. With a tighter crop and several ball seeds: 10 of 25, 30% within 3.
  Boxes: 84%.
- **Intuition:** a point tracker follows surface texture; a small, plain-coloured, motion-blurred
  ball partly hidden by hands is its worst case, and it kept losing the ball.

## 18. YOLO pose wrists (pilot, 25 reviewed clips)

- **Why:** a more direct definition of release: the ball box leaving the shooter's wrists.
- **What happened:** better than the boxes: 64% within 1 frame (boxes 40%), 88% within 3, median
  error 1 frame, at a reach of one ball width chosen before scoring.
- **Limit:** only the 778 video shots (486 unblocked jump shots, all training) can have pose, so
  it can validate the box features but cannot enter the main test.

## 19. Looking for more data

- **Why:** more shots would tighten the interval, whose upper end is close to zero.
- **What happened:** none available. All 218 games with shot events in the latest BasketEvent
  release (last updated 2025-11-04) are collected. The dataset's `valid/` folder (2 games, 557
  clips, 556 videos) has player and ball boxes but no shot events, so its clips cannot be matched
  to make or miss.
- **Still possible within the data:** about 1,200 shots in multi-shot clips (needs the leak audit
  in 2) and about 950 shots with no detected release.

## 20. Improvement round 1: measuring release height better

Plan and decision rule written down and committed before running (`h1_improvement_round.md`):
each step kept only if its box model beats the last kept design by more than one bootstrap
standard error. Summary: `reports/basketevent_h1_round1/summary.csv`.

| Step | H1 | Gain over last kept | 1 SE | Kept |
|---|---|---|---|---|
| D0 | -0.00093 (-0.00169 to -0.00008) | | | |
| E1 sharper release rule | -0.00096 (-0.00170 to -0.00020) | 0.00000 | 0.00028 | no |
| E2 smoothing over 3 frames | -0.00086 (-0.00165 to -0.00005) | -0.00007 | 0.00011 | no |
| E3 relative to the player's earlier shots | -0.00101 (-0.00181 to -0.00022) | 0.00008 | 0.00014 | no |

- **Why:** release height drives the gain, so measuring it better seemed the most direct lever.
- **Intuition:** E1 really did find the release better (15 of 24 reviewed clips within 1 frame,
  up from 10) and the predictions did not change. The signal is posture at release, not its exact
  timing, and single-frame jitter is not what limits it.

## 21. Improvement round 2: more posture from the boxes

Same rule, fixed before running. Summary: `reports/basketevent_h1_round2/summary.csv`.

| Step | H1 | Gain over last kept | 1 SE | Kept |
|---|---|---|---|---|
| D0 | -0.00093 (-0.00169 to -0.00008) | | | |
| F1 arm extension (box height at release / standing) | -0.00100 (-0.00182 to -0.00017) | 0.00007 | 0.00017 | no |
| F2 release vs jump peak (seconds) | -0.00106 (-0.00183 to -0.00028) | 0.00014 | 0.00016 | no |
| F3 lean toward the basket (bh) | -0.00078 (-0.00155 to +0.00002) | -0.00015 | 0.00018 | no |

- **Why:** if release height works because it captures posture, other posture measures from the
  same boxes might add to it.
- **Intuition:** with release height and the stronger baseline in place, further 2D box
  measurements carry no new information about the outcome. Six reasonable additions across two
  rounds all moved the result by noise-sized amounts while the H1 effect stayed between -0.0008 and
  -0.0011. The boxes look used up; F2 came closest and is worth mentioning only as exploratory.

## Not tried

- **Other model types** (planned, then dropped): the box features alone reach only AUC 0.605, so
  the limit is the information, not the learner.
- **Pose or CoTracker3 features in the H1 model:** 486 video jump shots are too few to detect an
  effect of this size.

## Caveats

- Many analyses were run on the same train and validation games. Each was reasonable, and the two
  improvement rounds followed written rules, but a result this close to zero (upper end -0.0001)
  should be read as moderate evidence until the test split confirms it.
- The constrained XGBoost settings were chosen after seeing overfitting on validation games.
- Early cross-validation folds are fit on later games; forward-only folds keep the effect on all
  shots and its direction on jump shots.
- Results describe BasketEvent's miss-heavy shots.

## 22. Rebuilt cohort and seed sensitivity

- **Why:** the test run needed the cohort on a second machine (Windows), and a single-seed result
  should not decide significance.
- **What happened:** the rebuild from BasketEvent revision `c8629460` gave the same 7,726 D0
  shots, games and labels as v5 (after fixing two Windows bugs in `collect-basketevent`: text
  encoding and clip-path separators). Constant and logistic regression reproduced exactly;
  XGBoost differed slightly because its row sampling is platform-dependent. D0 on this machine:
  seed 42 -0.00073 (-0.00153 to +0.00008, not significant); seeds 1-5 -0.00086 to -0.00098, all
  significant. Runs: `artifacts/h1_rebuild_cv_d0*` (local).
- **Intuition:** the effect is stable at about -0.0009; its interval sits so close to zero that
  one seed can tip it. Hence six seeds averaged for the test run.

## 23. Measurement check against video

Fixed before running: `h1_measurement_check.md`. YOLO pose on the release frame of all 1,492
cohort shots with video: release height agrees with pose (Spearman) 0.51 across all shots (pass)
but 0.32 within D0's unblocked jump shots (fail); the ball is within a torso length of the higher
wrist at the detected release in only 55% of shots (49% for D0). Within families: layup 0.56,
dunk 0.53, floater 0.44, hook 0.33, jump 0.32.

- **Intuition:** the pooled agreement mostly reflects shot families differing in release height.
  Within jump shots the box measurement is noisy, and the release frame is often a little off
  (consistent with the blind review in 4).

CoTracker3 on a fixed random sample of 500 D0 jump shots (sample fixed before running): box jump
agrees with tracked lower-body motion at rho 0.60 (0.51 to 0.67, 359 shots, pass), or 0.43 after
removing camera motion (descriptive). Box ball rise agrees at 0.09 (0.00 to 0.18, 423 shots,
fail), but the tracked ball point barely moves (median -5.5 px vs the box's +66.5 px over 4
frames), so the tracker lost the ball, as in the pilot (section 17).

- **Intuition:** jump from the boxes is real motion, partly camera. Ball rise could not be checked
  with a point tracker. Neither drives D0's gain.

## 24. Test split (scored once)

Fixed before running: `h1_test_protocol.md`. Fit on 152 training games, scored on 34 test games,
six seeds averaged. Summary: `reports/basketevent_h1_test/summary.json`.

| Model (test, 1,546 shots) | Brier | Log loss | AUC |
|---|---|---|---|
| Constant | 0.2075 | 0.6056 | 0.500 |
| Logistic regression | 0.2009 | 0.5903 | 0.610 |
| XGBoost baseline | 0.2010 | 0.5904 | 0.605 |
| XGBoost + boxes | 0.2003 | 0.5888 | 0.609 |

H1 (boxes minus baseline): -0.00067 (-0.00237 to +0.00096). Per seed: 42 -0.00066, 1 -0.00038,
2 -0.00077, 3 -0.00080, 4 -0.00088, 5 -0.00029; none significant alone. The same fits on
validation games: -0.00053 (-0.00199 to +0.00105).

- **Intuition:** the test split agrees with cross-validation in sign and size but is about a fifth
  of its size, so its interval (width 0.0033) is several times the effect. The fair summary is a
  small, consistent improvement, significant only when all 184 development games are used.

## 25. What the box model learned (exploratory, after the test run)

Not a test and not pre-registered: a description of the frozen models for presentation.
`scripts/h1_explain.py` reads the six seed models from the test run (fit on training games) and the
7,726 development shots only; no test-split data. Output: `reports/basketevent_h1_explain/`.

- **Importance:** exact tree SHAP from XGBoost, averaged over seeds. Shot distance is first (mean
  |SHAP| 0.16 log-odds), release height second (0.10), then home/away (0.08, a tabular feature
  the baseline also has) and defender distance (0.07). Box features hold 43% of the total, more
  than their 0.0009 Brier gain suggests, because SHAP measures reliance, not added accuracy.
- **Release height:** the model mostly learned one step. Releases below about 0.9 body heights
  (6% of shots) lower the log-odds by about 0.45; above 1.25 the effect is near zero or slightly
  positive. Observed: 17% made below 0.9 vs 28% above, with the same share of threes (74% vs
  74%). By fifths, the lowest goes in least for both 2s (31% vs 33 to 40%) and 3s (22% vs 23 to
  27%); the upper four fifths do not differ clearly.
- **Intuition:** a jump-shot release under one body height is physically unusual, so this group
  likely mixes rushed, low releases with shots whose detected release frame is early (section
  23). The boxes cannot separate the two.

## 26. Release-angle pilot (exploratory, after the test run)

Fixed before running: `h1_release_angle_pilot.md`. An image-based launch angle from the ball box
over `r .. r+4`, camera-corrected with the other players' feet and corrected for shot direction
with the NBA shot location; development shots only, no outcomes. Measured on 4,779 of 7,726 shots
(2,736 aimed too much toward or away from the camera). Gravity check 11.8 m/s^2 (pass), median
angle 47.1 degrees with 95% within 20 to 75 (pass), split-half rho 0.75 (pass).

- **Intuition:** the boxes do capture the ball's arc, and the angle is not just noise. But it
  spreads about three times wider than real release angles, so much of it is likely camera
  viewpoint. Usable as an approximate feature in a separate CV round; not a physical release
  angle.

## 27. Failure cases (exploratory, after the test run)

Definitions fixed before looking: `h1_failure_cases.md`. Test split: the shots the model was most
confident about and got wrong (made shots in the lowest predicted fifth, misses in the highest)
look the same on every feature as the ones it got right. The 10% of shots whose prediction the
boxes changed most carry the whole test gain (Brier -0.0089 there) and are 28% low releases.
Video review of 12 cross-validated training shots: 4 of 6 surprising makes are box errors (two
wrong release frames, a duplicate defender box, a scale error), where the boxes made the
prediction worse; 3 of 6 surprising misses are correctly measured contested short shots.

- **Intuition:** the remaining error is mostly chance plus two fixable things: release frames
  detected at moments with no shot, and contests that a body-height distance does not capture.

## 28. Accuracy and reliability of the test predictions

The proposal lists accuracy with Brier score, log loss and ROC-AUC, but section 24 reported only
the last three. Computed afterwards from the saved six-seed test predictions
(`reports/basketevent_h1_test/test_predictions_seed_mean.csv`); no model was refit, no prediction
changed, and the threshold is fixed at 0.5. Script: `scripts/h1_accuracy_reliability.py`. Output:
`reports/basketevent_h1_accuracy/`.

| Model (test, 1,546 shots) | Accuracy | Shots called a make | Of those, made |
|---|---|---|---|
| Constant | 0.707 | 0 | 0 |
| Logistic regression | 0.709 | 7 | 5 |
| XGBoost baseline | 0.707 | 0 | 0 |
| XGBoost + boxes | 0.708 | 5 | 3 |

29.3% of test shots went in (453), so calling every shot a miss scores 0.707. The Brier, log loss
and AUC recomputed from the same file match section 24 exactly.

Reliability diagram (`reliability.png`, ten equal-count groups of about 155 shots): both XGBoost
models stay close to the diagonal. Both under-predict their top group (predicted 42%, made 47% for
the baseline and 51% for the box model).

- **Intuition:** with a 29% make rate and predictions that rarely reach 50%, accuracy cannot
  tell these models apart. Brier score and log loss remain the right measures for H1.

## 29. Round 3: tuning, measurement quality, shot-type splits (exploratory, after the test run)

Plan and decision rule written down and committed before running (`h1_round3.md`), with the
box-error round's lesson built in: every design averaged over six seeds, and a step kept only if
its gain exceeds one bootstrap standard error *and* is positive for at least 5 of 6 seeds. Starts
from P0 = D0 with only the seven pre-release box features (§ experiment 10). Script:
`scripts/h1_round3.py`; output `reports/basketevent_h1_round3/`.

| Step (development CV, 7,726 shots) | Box vs plain | Gain over last kept | 1 SE | Seeds > 0 | Kept |
|---|---|---|---|---|---|
| P0 seven pre-release boxes | -0.00094 (-0.00169 to -0.00018) | | | | start |
| T both models tuned (nested search) | -0.00057 (-0.00118 to +0.00001) | +0.00003 | 0.00019 | 5 | no |
| Q + four measurement-quality features | -0.00116 (-0.00193 to -0.00029) | +0.00023 | 0.00021 | 6 | yes |
| I + release height, defender distance split by 2s/3s | -0.00110 (-0.00190 to -0.00024) | -0.00007 | 0.00010 | 2 | no |

Test split, scored once (1,546 shots): Q minus plain XGBoost -0.00046 (-0.00212 to +0.00122);
P0 minus plain -0.00080 (-0.00254 to +0.00079); Q minus P0 +0.00034 (-0.00073 to +0.00153).

- **Intuition:** tuning mostly picked fewer trees, which helped the plain model and not the box
  model. The quality features' development gain did not carry to test. Four rounds and 12
  reasonable changes have not widened the gap; the box features' small effect (about -0.0008) looks
  like what release-time 2D boxes carry, and only more shots would narrow its interval.

## 30. Pose features: elbow and wrist from video (exploratory, after the test run)

Plan fixed before extracting keypoints (`h1_pose_round.md`). YOLO pose (`yolo11x-pose`) on the
release frame of the 911 unblocked jump shots with video (22 games, all training; no validation or
test shot has video). Five features: shooting-arm elbow angle, wrist and elbow height above the
shoulder, pose release height, knee angle. Each video shot predicted by models fit on every other
development shot (video folds by date), 6 seeds averaged. Pose matched 788 shots (86.5%); make rate
30.8% with pose vs 30.1% without.

- Pose vs plain: +0.00080 (-0.00058 to +0.00246), worse for all 6 seeds.
- Pose added to boxes: +0.00048 (-0.00052 to +0.00176), worse for all 6 seeds.
- **Intuition:** single-frame 2D pose angles are noisy, and about 730 pose-carrying training shots
  per fold cannot learn a small effect from five of them. The proposal's elbow-angle idea is now
  tested and gives nothing detectable here; it cannot reach the test split.

## 31. Round 4: K = 2 local lookahead, forward-only CV, pre-release angle (exploratory, development only)

The plan was committed before running (`h1_round4.md`). The release rule was changed to look at most
2 frames ahead (from 7), and `steady()` now filters using only past frames. The release is still
the last candidate in the clip, which depends on where the clip ends. Evaluation used forward-only
date-blocked CV (6,061 scored shots, 145 games), six seeds, and round 3's decision rule. No test
scoring. Script: `scripts/h1_round4.py`; output `reports/basketevent_h1_round4/`.

- **Detection:** K2 found a release in 99.86% of shots and matched 33 of 43 audit references within
  ±3 frames (the current detector: 29). Every online (first-candidate) detector at K = 1-7 matched
  0 of 43. K = 0 was not feasible.
- **Pre-release angle (frames r-4..r):** median 60.2 degrees, so it fails the range check (40-60
  degrees). Split-half rho 0.51 passes. CA was not run.
- **Forward-only CV:** C7 - B was -0.00096 (-0.00213 to +0.00008), with all 6 seeds better, so it
  was **kept by the rule**. The current pipeline under forward-only CV gave -0.00042 (-0.00140 to
  +0.00049); under standard CV it gave -0.00094 (round 3's P0).
- **But:** in the robustness run on single-episode shots, C7 - B was +0.00078, worse for all 6
  seeds. An exploratory breakdown traced the whole K2 gain to 186 shots (3%) where K2 picks a
  release more than 10 frames later than before. Those shots are made 14% of the time, and C7 - B
  on them is -0.023. Where both detectors agree, C7 - B is +0.00033.
- **Intuition:** with a weaker 2-frame climb test, "the last climb in the clip" more often lands on
  a rebound or re-gather after a miss, so the outcome leaks in through the choice of frame. Once CV
  leakage and this artifact are removed, the boxes show no detectable development gain (about
  -0.0004, interval includes zero). A box-only at-release detector was not achieved.

## 32. NSVA pose pilot, 2018-19 (separate study; stopped at the feasibility gate)

- **Why:** test YOLO pose on held-out games, which BasketEvent's video cannot reach (section 18).
- **What happened:** NSVA links 98.7% of shot-chart FGAs one-to-one to a clip, but all 10 sampled
  clips downloaded as NBA.com's identical "VIDEO NOT AVAILABLE" placeholder (needed 8 of 10 real
  clips). Stopped before any plan, model or outcome. Details: `h1_nsva_pose.md`.

## 33. BARD feasibility check, 2024-25 (separate study; feasibility only)

- **Why:** find a held-out video source with real footage after NSVA's placeholder failure.
- **Source:** the BARD authors' own Hugging Face dataset (`GabrieleGiudici/BARD`, ungated,
  CC BY 4.0, 24,692 NBA.com event clips, 182 GB). The repo's alternative NBA.com scraper needs
  browser cookies and was not used.
- **Gates:** A real video 10/10 (720p, 60 fps, no placeholder); B link 10/10 one-to-one to the
  2024-25 shot chart on GameID + GameEventID (6 direct, 4 rebound-anchored clips via the previous
  FGA; shot type and jersey agree on all 10); C 9,513 shot clips from 60 games, all with a result
  field (values not read). CPU timing: about 72 s per shot (2.5 s per frame for pose + ball).
- **Decision:** go, with conditions: confirm the HF source; validate the link at scale; keep the
  label structure (rebound entries) and the on-screen score out of cohort selection and features;
  GPU or a pre-registered subsample. No plan, model or outcome yet. Details:
  `h1_bard_feasibility.md`.

## 34. BARD pose: unplanned main extraction with the failed tiled-YOLO detector (2026-12-03; features not usable)

- **Context:** the BARD pose study (`h1_bard_pose.md`) is stopped at release validation. The tiled
  YOLO ball detector failed (0 of 9 Cup final clips found a release), and a WASB-SBDT detector was
  set up and frozen for a fresh 25-clip validation (commits `acffcc0`-`3224951`), not yet run.
- **What happened:** intending the WASB validation, the owner ran the plan's older stage 2 cells.
  These run the main extraction (`scripts/h1_bard_pose_colab.py`, tiled YOLO pass 1 + `yolo11m`
  pass 2, **not WASB**) on the cohort order. The cells had no "do not run" warning. That has now
  been added.
- **Counts (owner-reported):** 382 shots (order seq 0-381; 277 train, 105 test; 59 games) in 3.83 h
  of GPU time (about 36 s per shot) before the session ended. 53 `ok` (**release found on 14%**),
  211 `no_release`, 118 `no_candidate`.
- **Status:** unplanned, with an unvalidated (failed) detector. **Its features must not be used**,
  whatever happens next. Quarantine the Drive folder so no later run resumes from it.
- **Sealed:** no outcome, BARD label or title read; no strip written or seen; nothing scored.
- **Next:** the WASB validation is still the only planned step. Its settings were frozen before
  this run and its clips are outside the cohort.

## What is left

- Optional: recover the multi-shot clips with the leak audit, to tighten the interval.
- Optional: a written-down CV round adding the approximate release angle (section 26).
