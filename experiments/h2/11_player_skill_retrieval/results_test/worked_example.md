# Worked example: one shot with prior-season skill, with and without the name

Shot `nba:0022500233:121` (test split). Chosen by the rule fixed in `protocol.md`: the first selected shot ID in sorted order whose shooter has 100+ prior-season zone attempts, whatever its outcome.

## Inputs

| Input | Value | Seen by |
|---|---|---|
| `defender_closing_bhps` | 1.8741 | every model |
| `defender_distance_bh` | 1.034 | every model |
| `defender_hand_up` | 1.0368 | every model |
| `defenders_within_1bh` | 0.0 | every model |
| `game_clock_seconds` | 128 | every model |
| `jump_bh` | -0.012 | every model |
| `location` | A | every model |
| `period` | 1 | every model |
| `player_name` | Nicolas Batum | name conditions only (the Player History analyst, the aggregator, the single LLM) |
| `player_prior_attempts` | 24 | every model |
| `player_prior_make_rate` | 0.2692 | every model |
| `ps_overall_attempts` | 238 | every model except XGBoost + CV |
| `ps_overall_make_rate` | 0.4661 | every model except XGBoost + CV |
| `ps_zone_attempts` | 101 | every model except XGBoost + CV |
| `ps_zone_make_rate` | 0.3638 | every model except XGBoost + CV |
| `release_height_bh` | 1.1826 | every model |
| `shooter_speed_bhps` | 0.4117 | every model |
| `shot_distance` | 25 | every model |
| `shot_value` | 3 | every model |

## Multi-agent + PS

**Game context analyst:** 23.5%

> The shot is a 3-pointer from 25-27 ft, which has a base make rate of 23.5% in the training data. No other measurements are provided (e.g., defender proximity, release height, shooter motion, player history, or game context like score or time pressure) that would justify adjusting this base rate. Therefore, the probability remains at the base rate for this shot type and distance.

**Player history analyst:** 28.5%

> The shot is a 3-pointer from 25-27 ft, so the base rate is 23.5%. The player has a high prior make rate (0.269) and a strong zone make rate (0.364) in this shot type, with 101 attempts in the zone, indicating consistent performance. The player's overall make rate (0.466) is well above league average, suggesting high skill. These factors increase confidence in the shot's success. The prior attempts (24) are moderate, but the zone-specific performance is strong. No defensive or motion indicators are provided, so no adjustment for difficulty from defense or movement. The elevated zone make rate justifies a modest increase above the base rate, resulting in p_make = 0.285.

**Shot mechanics analyst:** 23.5%

> The shot is a 3-pointer at 25 feet, falling within the 25-27 ft range, which has a base make rate of 23.5%. The jump height (jump_bh = -0.012) suggests minimal upward motion, indicating a low or flat release, which slightly reduces shot difficulty. The release height (1.18 bh) is slightly above standing height, which is typical and offers minimal advantage. Shooter speed (0.41 bhps) is moderate, not indicating a high-speed drive that might create better angles. No defender or player history data is provided, so no adjustments for contest, experience, or prior performance are possible. With no evidence to increase or decrease the base rate, the probability remains at 23.5%.

**Defensive context analyst:** 23.5%

> The shot is a 3-pointer at 25-27 ft, with a base rate of 23.5%. The defender is 1.03 bh away (about one body length), with no defenders within 1 bh, indicating minimal immediate pressure. The defender is closing at 1.87 bhps, suggesting active pursuit but not immediate contact. The defender's hand is slightly raised (1.04), indicating some contest, but not a strong block threat. No other measurements (e.g., shooter motion, release height, player history) are provided, so the assessment remains at the base rate. The conditions are slightly harder than average due to closing defender and slight contest, but not enough to justify a significant deviation from the base rate.

**Shot probability aggregator:** 26.5%

> The base rate for a 3-pointer from 25-27 ft is 23.5%. The shooter has a strong zone make rate (0.364) with 101 attempts in this zone, indicating consistent performance in this shot type. The player's overall make rate (0.466) is well above league average, suggesting high skill. The shot is taken in a neutral context (period 1, away game, 128 seconds left), with no time pressure. The defender is 1.03 bh away, no defenders within 1 bh, and closing at 1.87 bhps—indicating pursuit but not immediate contact. The defender's hand is slightly raised (1.04), suggesting minor contest. The release height (1.18 bh) is slightly above standing height, offering a modest advantage. The jump height is nearly flat (-0.012 bh), which slightly reduces difficulty, and shooter speed (0.41 bhps) is moderate. These factors—especially the strong zone performance and above-average player skill—justify a moderate increase above the base rate. The defensive and mechanical factors do not significantly reduce the probability. Thus, p_make is adjusted upward to 0.265.


## Multi-agent + PS + name

**Game context analyst:** 23.5%

> The shot is a 3-pointer from 25-27 ft, which has a base make rate of 23.5% in the training data. No other measurements are provided (e.g., defender proximity, release height, shooter motion, player history, or game context like score or time pressure) that would justify adjusting this base rate. Therefore, the probability remains at the base rate for this shot type and distance.

**Player history analyst:** 28.5%

> The base rate for a 3-pointer from 25-27 ft is 23.5%. The shot is a 3-pointer at 25-27 ft, so the base rate applies. The shooter, Nicolas Batum, has a strong zone make rate (36.4% in his zone, 2024-25 season) and a high overall make rate (46.6%), suggesting above-average shooting ability. His prior make rate (26.9%) is slightly below the base rate but consistent with his career profile. With 101 zone attempts, the ps_zone_make_rate is well-supported. The player's prior attempts (24) are modest but sufficient for a stable prior. No defensive pressure indicators (defender distance, hand-up, closing speed, or number within 1 bh) are provided, so no adjustment for defense is made. The shot is not in a high-pressure moment (game clock and period not specified). Thus, the prior performance elevates the base rate by about 5 percentage points, resulting in a final estimate of 28.5%.

**Shot mechanics analyst:** 23.5%

> The shot is a 3-pointer at 25 feet, falling within the 25-27 ft range, which has a base make rate of 23.5%. The jump height (jump_bh = -0.012) suggests minimal upward motion, indicating a low or flat release, which slightly reduces shot difficulty. The release height (1.18 bh) is slightly above standing height, which is typical and offers minimal advantage. Shooter speed (0.41 bhps) is moderate, not indicating a high-speed drive that might create better angles. No defender or player history data is provided, so no adjustments for contest, experience, or prior performance are possible. With no evidence to increase or decrease the base rate, the probability remains at 23.5%.

**Defensive context analyst:** 23.5%

> The shot is a 3-pointer at 25-27 ft, with a base rate of 23.5%. The defender is 1.03 bh away (about one body length), with no defenders within 1 bh, indicating minimal immediate pressure. The defender is closing at 1.87 bhps, suggesting active pursuit but not immediate contact. The defender's hand is slightly raised (1.04), indicating some contest, but not a strong block threat. No other measurements (e.g., shooter motion, release height, player history) are provided, so the assessment remains at the base rate. The conditions are slightly harder than average due to closing defender and slight contest, but not enough to justify a significant deviation from the base rate.

**Shot probability aggregator:** 26.5%

> The base rate for a 3-pointer from 25-27 ft is 23.5%. The shot is taken from 25 ft, so the base rate applies. The shooter, Nicolas Batum, has a strong 2024-25 zone make rate of 36.4% (ps_zone_make_rate) with 101 attempts in this zone, indicating high proficiency in this area. His overall 2025-26 make rate (46.6%) and prior make rate (26.9%) further support above-average shooting ability. The defender is 1.03 bh away, with no defenders within 1 bh, and closes at 1.87 bhps—moderate pressure but not immediate contest. The defender's hand is slightly raised (1.04), suggesting mild contest. The release height (1.18 bh) is slightly above standing height, offering a minor advantage. The jump height is nearly flat (-0.012 bh), which slightly reduces shot quality, and shooter speed (0.41 bhps) is moderate. These mechanical factors slightly reduce difficulty, but the strong player performance history outweighs the minor mechanical drawbacks. Adjusting the base rate upward by 3 percentage points (from 23.5% to 26.5%) reflects the player's high zone efficiency and consistent prior performance, while remaining conservative given limited defensive and mechanical data.


## Single LLM + PS (5 calls)

Five calls: 25.8%, 26.3%, 26.1%, 26.1%, 26.1%. Final call:

**Shot probability analyst:** 26.1%

> The shot is a 3-pointer at 25 ft, so the base rate is 23.5%. The shooter has a strong prior zone make rate (36.4% in 101 attempts), which significantly increases the probability. The release height (1.18 bh) is slightly above standing height, offering a minor advantage. The jump is nearly flat (-0.012 bh), which slightly reduces the shot's difficulty. The shooter is moving slowly (0.41 bhps), which is neutral. No defenders are within 1 bh, and the nearest defender is 1.03 bh away with no hand-up contest (1.037), indicating minimal defensive pressure. The defender is closing at 1.87 bhps, which is moderate but not extreme. The player has 24 prior attempts and a modest prior make rate (26.9%), which slightly lowers confidence. The overall prior-season make rate (46.6%) is high but includes all shot types, so it's less relevant. The net effect is a modest increase from base rate, resulting in 26.1%.


## Single LLM + PS + name (5 calls)

Five calls: 28.7%, 28.7%, 28.7%, 28.7%, 28.7%. Final call:

**Shot probability analyst:** 28.7%

> The shot is a 3-pointer from 25 ft, with a base rate of 23.5%. Nicolas Batum has a strong 2024-25 zone make rate of 36.4% (101 attempts), which significantly boosts confidence. His overall 2025-26 make rate (46.6%) further supports high shooting ability. The release height (1.18 bh) is slightly above standing height, aiding trajectory. The shooter is not jumping (jump_bh = -0.012), which reduces elevation but is offset by the high prior performance. No defenders are within 1 bh (defenders_within_1bh = 0), and the nearest defender is 1.03 bh away—close but not pressing. The defender is not raising hands (defender_hand_up = 1.037), and is closing at 1.87 bhps, indicating pressure but not immediate contest. Shooter speed (0.41 bhps) is moderate. The game clock (128 sec) and period (1) are neutral. The location (away) has no known effect. The player's prior make rate (26.9%) is below base rate, but the strong zone history dominates. Adjusting upward from 23.5% to 28.7% reflects favorable zone performance and minimal defensive pressure, despite long distance and minimal jump.

## Every model's probability

| Model | P(make) |
|---|---|
| Constant | 27.5% |
| Logistic regression + CV + PS | 27.1% |
| XGBoost + CV | 29.3% |
| XGBoost + CV + PS | 31.1% |
| Single LLM + PS | 26.1% |
| Multi-agent + PS | 26.5% |
| Single LLM + PS + name | 28.7% |
| Multi-agent + PS + name | 26.5% |
| Multi-agent + PS, plain average | 24.7% |
| Multi-agent + PS + name, plain average | 24.7% |

Base rate given to every LLM: 23.5%.
**Actual outcome:** made.

One shot shows how the systems reason; it says nothing about which model is better.
