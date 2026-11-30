# Worked example: one shot with and without CV features

Shot `nba:0022500233:189` (test split). Chosen by the rule fixed in `protocol.md`: the first selected shot ID in sorted order, whatever its outcome.

## Inputs

| Feature | Value | Seen by |
|---|---|---|
| `game_clock_seconds` | 541 | every model |
| `location` | H | every model |
| `period` | 2 | every model |
| `player_prior_attempts` | 78 | every model |
| `player_prior_make_rate` | 0.2625 | every model |
| `shot_distance` | 27 | every model |
| `shot_value` | 3 | every model |
| `defender_closing_bhps` | 0.895 | + CV models only |
| `defender_distance_bh` | 0.658 | + CV models only |
| `defender_hand_up` | 1.121 | + CV models only |
| `defenders_within_1bh` | 1.0 | + CV models only |
| `jump_bh` | 0.339 | + CV models only |
| `release_height_bh` | 1.287 | + CV models only |
| `shooter_speed_bhps` | 0.834 | + CV models only |

## Multi-agent, no CV

**Game context analyst:** 24%

> The shot is a 3-pointer at 25-27 feet, which has a base rate of 23.5%. The game clock (541 seconds) and period (2) are not indicative of shot difficulty in this context. The home venue (H) has no known effect on shot success rate in the provided data. No prior player statistics are available, so no adjustment based on player history is possible. Therefore, the probability remains at the base rate for this shot type.

**Player history analyst:** 24%

> The shot is a 3-pointer at 25-27 feet, which has a base rate of 23.5%. The player has 78 prior attempts and a prior make rate of 0.2625, which is slightly above the base rate but not significantly so. With no information on game clock, period, location, or shot outcome, no adjustments are warranted. The prior performance is consistent with the base rate, so the probability remains at 23.5%.

**Shot mechanics analyst:** 24%

> The shot is a 3-pointer at 27 feet, which falls within the 25-27 ft range. The base rate for this category is 23.5%. No other measurements (game_clock_seconds, location, period, player_prior_attempts, player_prior_make_rate) are provided, so no adjustments can be made. The probability remains at the base rate.

**Defensive context analyst:** 24%

> No measurements are provided, so the base rate for 3-pointers at 25-27 ft (23.5%) is used. Without any information on game clock, location, period, player history, or shot distance beyond the base rate category, no adjustment is justified.

**Shot probability aggregator:** 24%

> The shot is a 3-pointer at 27 feet, which falls within the 25-27 ft category with a base rate of 23.5%. The player has 78 prior attempts and a prior make rate of 0.2625, slightly above the base rate but not significantly so. The game clock (541 seconds), period (2), and home location (H) do not provide evidence of increased or decreased difficulty. No other measurements suggest a deviation from the base rate. Therefore, the probability remains at 23.5%.


## Multi-agent + CV

**Game context analyst:** 24%

> The shot is a 3-pointer from 25-27 ft, which has a base rate of 23.5% in the dataset. No measurements are provided that would indicate a change in difficulty (e.g., defender proximity, contest, release height, shooter speed, jump height, or player history). The game clock (541 seconds), location (H), and period (2) are not predictive of shot outcome in this context. Without any evidence to adjust the base rate, the probability remains at 23.5%.

**Player history analyst:** 24%

> The shot is a 3-pointer at 25-27 ft, so the base rate is 23.5%. The player has 78 prior attempts and a prior make rate of 26.25%, which is slightly above the base rate but not significantly so. With no other measurements (e.g., shot distance, release height, defender presence, jump height, speed, or game context) provided, there is insufficient evidence to adjust the base rate. Therefore, the probability remains at the base rate of 23.5%.

**Shot mechanics analyst:** 24%

> The shot is a 3-pointer at 27 feet, which falls in the 25-27 ft range with a base rate of 23.5%. The jump height (0.339 bh) is modest, suggesting limited elevation, which slightly reduces shot difficulty. The release height (1.287 bh) is above the shooter's standing height, providing a slight advantage in arc and visibility. Shooter speed (0.834 bhps) indicates moderate movement, which may slightly increase difficulty due to reduced stability. No defender or player history data is provided, so no adjustments for contest or prior performance are made. With no evidence to increase or decrease the base rate significantly, the probability remains at 23.5%.

**Defensive context analyst:** 18%

> The shot is a 3-pointer from 25-27 ft (base rate 23.5%). The defender is very close (distance 0.66 bh, less than one body length) and closing in rapidly (0.89 bhps), increasing defensive pressure. The defender has raised arms (hand_up 1.12), indicating active contest. One defender is within 1 bh, confirming tight defense. These factors collectively make the shot significantly harder, reducing the probability below the base rate. The adjustment reflects high defensive pressure, leading to a 18.2% make probability.

**Shot probability aggregator:** 18%

> The shot is a 3-pointer from 27 feet, falling in the 25-27 ft range with a base rate of 23.5%. The defender is within 0.66 bh (less than one body length) and closing in at 0.89 bhps, indicating strong defensive pressure. The defender has raised arms (hand_up = 1.12), confirming active contest, and there is one defender within 1 bh, reinforcing tight defense. These defensive factors significantly increase shot difficulty, justifying a downward adjustment from the base rate. The shooter's jump height (0.34 bh) is modest, and release height (1.29 bh) is only slightly above standing height, offering minimal mechanical advantage. Shooter speed (0.83 bhps) adds minor instability. No player history or game clock effects are strong enough to offset the defensive pressure. Thus, the probability is adjusted to 18.2%.

## Every model's probability

| Model | No CV | + CV |
|---|---|---|
| XGBoost | 19% | 20% |
| Single LLM, 1 call | 24% | 21% |
| Single LLM, matched calls | 24% | 22% |
| Multi-agent | 24% | 18% |
| Logistic regression | 20% | – |
| Constant | 28% | – |

Base rate given to every LLM: 24%.
**Actual outcome:** made.

One shot shows how the systems reason; it says nothing about which model is better.
