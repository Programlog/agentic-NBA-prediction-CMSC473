# Worked example: one shot with prior-season skill, with and without the name

Shot `nba:0022500039:331` (validation split). Chosen by the rule fixed in `protocol.md`: the first selected shot ID in sorted order whose shooter has 100+ prior-season zone attempts, whatever its outcome.

## Inputs

| Input | Value | Seen by |
|---|---|---|
| `defender_closing_bhps` | 0.6681 | every model |
| `defender_distance_bh` | 1.009 | every model |
| `defender_hand_up` | 1.1154 | every model |
| `defenders_within_1bh` | 0.0 | every model |
| `game_clock_seconds` | 178 | every model |
| `jump_bh` | 0.0 | every model |
| `location` | H | every model |
| `period` | 2 | every model |
| `player_name` | Karl-Anthony Towns | name conditions only (the Player History analyst, the aggregator, the single LLM) |
| `player_prior_attempts` | 71 | every model |
| `player_prior_make_rate` | 0.411 | every model |
| `ps_overall_attempts` | 1215 | every model except XGBoost + CV |
| `ps_overall_make_rate` | 0.4766 | every model except XGBoost + CV |
| `ps_zone_attempts` | 316 | every model except XGBoost + CV |
| `ps_zone_make_rate` | 0.3859 | every model except XGBoost + CV |
| `release_height_bh` | 1.5594 | every model |
| `shooter_speed_bhps` | 0.632 | every model |
| `shot_distance` | 31 | every model |
| `shot_value` | 3 | every model |

## Multi-agent + PS

**Game context analyst:** 25.5%

> The shot is a 3-pointer from 28+ feet, which has a base make rate of 25.5% in the training data. No measurements are provided that would alter this base rate—no information on release height, defender proximity, shooter motion, jump height, or player history. The game clock (178 seconds) and period (2) are neutral, and the home venue (H) has no known impact on this model. Without any evidence of difficulty or advantage, the probability remains at the base rate for this shot type and distance.

**Player history analyst:** 32.5%

> The shot is a 3-pointer from 28+ feet, starting with a base rate of 25.5%. The player has a strong prior make rate (0.411) and high volume in the zone (316 attempts), with a zone make rate of 38.6%, which is well above the base rate. This suggests the player is highly proficient in this shot type. The player's overall make rate (47.7%) is also high, indicating general shooting ability. These factors collectively increase the probability of a make. The prior attempts (71) and zone volume (316) support confidence in the player's consistency. While no defensive or shot mechanics data is provided, the strong historical performance in this zone and overall suggests a significant upward adjustment from the base rate. The adjusted probability is 32.5%, reflecting elevated confidence in the shot's success given the player's track record.

**Shot mechanics analyst:** 25.5%

> The shot is a 3-pointer from 31 feet, which falls in the '3-pointers, 28 ft or more' base rate category (25.5%). The release height (1.56 bh) is moderately high, which slightly increases difficulty but not enough to significantly alter the base rate. The jump height is 0.0 bh, indicating no vertical lift, which increases difficulty by reducing arc and making the shot more vulnerable to blocks or rim contact. Shooter speed (0.63 bhps) is low, suggesting minimal momentum, which may reduce shot consistency. However, no defender measurements are provided, and no prior player or season data is available. With no evidence to adjust the base rate upward or downward, the probability remains at the base rate of 25.5%.

**Defensive context analyst:** 23.8%

> The shot is a 3-pointer from 28+ ft (base rate 25.5%). The defender is 1.01 bh away (about one body length), with no defenders within 1 bh, suggesting minimal immediate pressure. The defender is closing at 0.67 bhps, indicating moderate defensive pressure. The defender's hand is raised (1.12), suggesting a contest. These factors slightly increase difficulty. The absence of nearby defenders and moderate closing speed reduce the threat, but the raised hand adds contest risk. Overall, the conditions slightly reduce the base rate, leading to a conservative estimate of 23.8%.

**Shot probability aggregator:** 30.2%

> The base rate for a 3-pointer from 28+ feet is 25.5%. The player has a strong historical performance: a high prior make rate (0.411), significant zone volume (316 attempts), and a zone make rate of 38.6%, which is well above the base rate. This supports a meaningful upward adjustment. The shot has a moderate release height (1.56 bh), which helps, but zero jump height (0.0 bh) increases difficulty by reducing arc and elevation. Shooter speed is low (0.63 bhps), which may reduce consistency. Defensively, the nearest opponent is 1.01 bh away, with no defenders within 1 bh, indicating space, but the defender is closing at 0.67 bhps and has a raised hand (1.12), suggesting a contest. These defensive factors slightly increase difficulty, but the lack of immediate pressure limits the negative impact. The combination of strong player history and moderate shot mechanics leads to a moderate upward adjustment from the base rate, resulting in a final estimate of 30.2%.


## Multi-agent + PS + name

**Game context analyst:** 25.5%

> The shot is a 3-pointer from 28+ feet, which has a base make rate of 25.5% in the training data. No measurements are provided that would alter this base rate—no information on release height, defender proximity, shooter motion, jump height, or player history. The game clock (178 seconds) and period (2) are neutral, and the home venue (H) has no known impact on this model. Without any evidence of difficulty or advantage, the probability remains at the base rate for this shot type and distance.

**Player history analyst:** 32.1%

> The shot is a 3-pointer from 28+ feet, starting with a base rate of 25.5%. The shooter, Karl-Anthony Towns, has a strong prior track record: a 41.1% make rate on 71 prior attempts and a 38.6% zone make rate in 316 attempts in this zone (2024-25 season), indicating above-average proficiency from deep. His overall 2024-25 make rate of 47.7% further supports high shooting ability. These positive player-specific metrics increase the probability above the base rate. No defensive pressure indicators (defender distance, hand-up, closing speed, or number within 1 bh) are provided, so no adjustment for defense is made. The shot's difficulty is not increased by motion or jump height details. Thus, the prior performance elevates the estimate to 32.1%, reflecting confidence in Towns' ability to make this shot despite the long distance.

**Shot mechanics analyst:** 25.5%

> The shot is a 3-pointer from 31 feet, which falls in the '3-pointers, 28 ft or more' base rate category (25.5%). The release height (1.56 bh) is moderately high, which slightly increases difficulty but not enough to significantly alter the base rate. The jump height is 0.0 bh, indicating no vertical lift, which increases difficulty by reducing arc and making the shot more vulnerable to blocks or rim contact. Shooter speed (0.63 bhps) is low, suggesting minimal momentum, which may reduce shot consistency. However, no defender measurements are provided, and no prior player or season data is available. With no evidence to adjust the base rate upward or downward, the probability remains at the base rate of 25.5%.

**Defensive context analyst:** 23.8%

> The shot is a 3-pointer from 28+ ft (base rate 25.5%). The defender is 1.01 bh away (about one body length), with no defenders within 1 bh, suggesting minimal immediate pressure. The defender is closing at 0.67 bhps, indicating moderate defensive pressure. The defender's hand is raised (1.12), suggesting a contest. These factors slightly increase difficulty. The absence of nearby defenders and moderate closing speed reduce the threat, but the raised hand adds contest risk. Overall, the conditions slightly reduce the base rate, leading to a conservative estimate of 23.8%.

**Shot probability aggregator:** 30.2%

> The base rate for a 3-pointer from 28+ feet is 25.5%. The shot is from 31 feet, which falls in this category. Karl-Anthony Towns has a strong prior performance: a 41.1% make rate on 71 prior attempts and a 38.6% make rate in 316 attempts in this zone (2024-25 season), indicating above-average proficiency from deep. His overall 2024-25 make rate of 47.7% further supports high shooting ability. These player-specific metrics justify an upward adjustment from the base rate. The defender is 1.01 bh away, with no defenders within 1 bh, suggesting minimal immediate pressure. The defender is closing at 0.67 bhps and has a raised hand (1.12), indicating a contest, which slightly increases difficulty. However, the lack of a jump (0.0 bh) and moderate shooter speed (0.63 bhps) reduce shot quality, but the high release height (1.56 bh) helps. The net effect is a moderate increase from the base rate, resulting in a final estimate of 30.2%.


## Single LLM + PS (5 calls)

Five calls: 28.7%, 29.2%, 29.5%, 29.5%, 29.5%. Final call:

**Shot probability analyst:** 29.5%

> The shot is a 3-pointer from 31 ft (28+ ft), so the base rate is 25.5%. The release height (1.56 bh) is elevated, improving shot quality. However, the shooter has no jump (jump_bh = 0.0), reducing shot consistency and increasing difficulty. The defender is 1.01 bh away (about one body length), with a raised hand (defender_hand_up = 1.12), indicating a contest, and is closing in at 0.67 bhps, increasing defensive pressure. There are no defenders within 1 bh, so the contest is isolated but still impactful. The shooter is moving at 0.63 bhps, which may reduce shot stability. The player has 71 prior attempts and a prior make rate of 41.1%, slightly below average. The 2024-25 zone make rate (38.6%) is significantly above the base rate, indicating strong proficiency in this zone, which provides a positive offset. The overall prior make rate (47.7%) is high, but the shot context (long distance, no jump, defensive pressure) limits its influence. The net effect slightly increases the probability above base rate to 29.5%.


## Single LLM + PS + name (5 calls)

Five calls: 28.7%, 27.3%, 27.8%, 27.5%, 27.5%. Final call:

**Shot probability analyst:** 27.5%

> The shot is a 3-pointer from 31 ft (28+ ft), so the base rate is 25.5%. The release height (1.56 bh) is above average, improving trajectory and reducing blockability. However, the shooter has zero jump height (jump_bh = 0), eliminating any elevation advantage. The defender is at 1.01 bh, close enough to contest, and defender_hand_up (1.12) indicates a raised arm, suggesting active contest. Defender_closing_bhps (0.67) shows the defender is closing in, increasing pressure. No defenders within 1 bh (defenders_within_1bh = 0) is neutral. Shooter speed (0.63 bhps) is moderate, not adding significant advantage. The player has 71 prior attempts and a prior make rate of 41.1%, slightly below average. His 2024-25 zone make rate (38.6%) is strong for a 3-point shot, and overall make rate (47.7%) is high, indicating skill. The long distance and defensive pressure slightly reduce confidence, but the elevated release height and strong prior zone performance provide a modest boost. The net effect slightly increases the base rate to 27.5%.

## Every model's probability

| Model | P(make) |
|---|---|
| Constant | 27.5% |
| Logistic regression + CV + PS | 19.9% |
| XGBoost + CV | 22.8% |
| XGBoost + CV + PS | 21.6% |
| Single LLM + PS | 29.5% |
| Multi-agent + PS | 30.2% |
| Single LLM + PS + name | 27.5% |
| Multi-agent + PS + name | 30.2% |
| Multi-agent + PS, plain average | 26.7% |
| Multi-agent + PS + name, plain average | 26.6% |

Base rate given to every LLM: 25.5%.
**Actual outcome:** missed.

One shot shows how the systems reason; it says nothing about which model is better.
