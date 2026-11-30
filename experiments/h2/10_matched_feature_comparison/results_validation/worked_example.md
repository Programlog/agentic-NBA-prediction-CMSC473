# Worked example: one shot with and without CV features

Shot `nba:0022500039:154` (validation split). Chosen by the rule fixed in `protocol.md`: the first selected shot ID in sorted order, whatever its outcome.

## Inputs

| Feature | Value | Seen by |
|---|---|---|
| `game_clock_seconds` | 49 | every model |
| `location` | H | every model |
| `period` | 1 | every model |
| `player_prior_attempts` | 71 | every model |
| `player_prior_make_rate` | 0.410958904109589 | every model |
| `shot_distance` | 23 | every model |
| `shot_value` | 3 | every model |
| `defender_closing_bhps` | 0.764 | + CV models only |
| `defender_distance_bh` | 0.52 | + CV models only |
| `defender_hand_up` | 1.108 | + CV models only |
| `defenders_within_1bh` | 1.0 | + CV models only |
| `jump_bh` | 0.032 | + CV models only |
| `release_height_bh` | 1.544 | + CV models only |
| `shooter_speed_bhps` | 0.161 | + CV models only |

## Multi-agent, no CV

**Game context analyst:** 26%

> The shot is a 3-pointer within 24 feet, matching the base rate of 26.1%. No information is provided about shot distance beyond the value, so the base rate applies. The game clock (49 seconds) and period (1) are not predictive of shot difficulty in this dataset. The location (home) and period number have no known impact on make probability in the provided base rates. No prior player data is available. Thus, the probability remains at the base rate for 3-pointers up to 24 ft.

**Player history analyst:** 26%

> The shot is a 3-pointer within 24 feet, so the base rate is 26.1%. The player has 71 prior attempts and a prior make rate of 41.1%, which is above the base rate. However, the prior make rate is not significantly higher than the base rate for 3-pointers, and the sample size (71 attempts) is moderate. There is no evidence to suggest this shot is easier or harder than average based on the given data. Therefore, the probability remains at the base rate of 26.1%.

**Shot mechanics analyst:** 26%

> The shot is a 3-pointer within 24 feet, matching the base rate of 26.1%. No other measurements (game_clock_seconds, location, period, player_prior_attempts, player_prior_make_rate) are provided, so no adjustments can be made. The estimate remains at the base rate.

**Defensive context analyst:** 26%

> No measurements are provided, so the base rate for 3-pointers up to 24 ft (26.1%) is used. Without any information on shot distance, location, game clock, period, player history, or shot value, no adjustment to the base rate is justified.

**Shot probability aggregator:** 26%

> The shot is a 3-pointer within 24 feet, matching the base rate of 26.1%. The player has 71 prior attempts and a prior make rate of 41.1%, which is above the base rate but not significantly so, and the sample size is moderate—insufficient to justify a meaningful adjustment. The game clock (49 seconds), period (1), and home location (H) are not predictive of shot difficulty in this dataset. No other contextual or mechanical details are provided to alter the base rate. Therefore, the probability remains at the base rate of 26.1%.


## Multi-agent + CV

**Game context analyst:** 26%

> The shot is a 3-pointer within 24 feet, so the base rate is 26.1%. No measurements for shot distance, release height, defender proximity, shooter motion, jump height, or player history are provided. With no information to adjust the base rate, the probability remains at 26.1%.

**Player history analyst:** 28%

> The base rate for 3-pointers up to 24 ft is 26.1%. The player has a prior make rate of 41.1%, which is significantly above the base rate, suggesting higher skill. With 71 prior attempts, the prior make rate is reasonably stable. This increases the probability of make. The shot distance is not provided, but since the base rate is for 3-pointers up to 24 ft, and no other measurements contradict this, we assume the shot is in that category. No defensive or motion-related data is available to adjust for difficulty. Thus, the prior make rate lifts the base rate slightly to 28.5%.

**Shot mechanics analyst:** 27%

> The shot is a 3-pointer at 23 ft, so the base rate is 26.1%. The release height (1.544 bh) is moderately high, which helps the shot's trajectory and increases difficulty slightly less than average. The jump height (0.032 bh) is minimal, suggesting little vertical lift, which slightly reduces the shot's advantage. The shooter speed (0.161 bhps) is low, indicating little momentum, which may reduce shot consistency. No defender or player history data is available, so no adjustments for contest or prior performance are made. The small upward adjustment from base rate reflects the slightly favorable release height with minimal jump and low speed, resulting in a modest increase to 27.2%.

**Defensive context analyst:** 18%

> The shot is a 3-pointer within 24 ft (base rate 26.1%). The defender is very close (defender_distance_bh = 0.52, less than half a body length), actively closing in (defender_closing_bhps = 0.76), and has raised hands (defender_hand_up = 1.11), indicating strong contest. One defender is within 1 bh, increasing pressure. These defensive factors significantly increase shot difficulty, reducing the probability below base rate. The combination of tight defense and contest suggests a low chance of success, justifying a drop to 18%.

**Shot probability aggregator:** 22%

> The base rate for 3-pointers within 24 ft is 26.1%. The shot is contested: defender_distance_bh = 0.52 (very close), defender_closing_bhps = 0.76 (actively closing), and defender_hand_up = 1.11 (raised hands), indicating strong defensive pressure. One defender is within 1 bh, amplifying contest. These factors significantly increase difficulty, reducing the probability. While release_height_bh = 1.544 (moderately high) helps, jump_bh = 0.032 (minimal lift) and shooter_speed_bhps = 0.161 (low speed) reduce shot advantage. Player prior_make_rate = 0.411 is above base rate, but the defensive and mechanical factors dominate. The net effect is a downward adjustment from base rate, resulting in 21.5%.

## Every model's probability

| Model | No CV | + CV |
|---|---|---|
| XGBoost | 32% | 30% |
| Single LLM, 1 call | 28% | 29% |
| Single LLM, matched calls | 26% | 26% |
| Multi-agent | 26% | 22% |
| Logistic regression | 25% | – |
| Constant | 28% | – |

Base rate given to every LLM: 26%.
**Actual outcome:** made.

One shot shows how the systems reason; it says nothing about which model is better.
