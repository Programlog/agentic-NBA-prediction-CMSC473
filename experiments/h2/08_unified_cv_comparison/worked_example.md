# Worked example: one test shot, end to end

Shot `nba:0022500233:242` (game `0022500233`, test split). Picked by the rule fixed in `protocol.md`: the first selected shot ID, whatever its outcome.

## What every LLM sees

| Feature | Value |
|---|---|
| `ball_rise_bhps` | 3.502 |
| `defender_closing_bhps` | 1.001 |
| `defender_distance_bh` | 0.317 |
| `defender_hand_up` | 1.388 |
| `defender_in_front` | 1 |
| `defenders_within_1bh` | 1 |
| `game_clock_seconds` | 364 |
| `jump_bh` | 0.156 |
| `location` | H |
| `period` | 2 |
| `player_prior_attempts` | 107 |
| `player_prior_make_rate` | 0.376 |
| `release_height_bh` | 1.45 |
| `shooter_speed_bhps` | 1.095 |
| `shot_distance` | 17 |
| `shot_value` | 2 |

## Multi-agent system (`llm_multi`)

**Game context analyst:** 55%

> The shot is a 2-pointer with 364 seconds remaining in the second period, indicating a relatively early-game, low-pressure situation. The location (home) may slightly favor the shooter, but no other measurements are available to assess shot difficulty. Without data on shot distance, release height, defender proximity, shooter motion, or prior performance, the estimate defaults to a baseline probability reflecting average NBA 2-point field goal success rates in non-high-pressure contexts. The absence of any specific indicators of difficulty or advantage leads to a moderate estimate of 0.55.

**Player history analyst:** 38%

> The player's prior make rate of 0.376, based on 107 previous attempts, is the only available information. Without any shot-specific details (e.g., distance, release height, defender proximity, or game context), the best estimate of the shot's success probability at release is the player's historical performance. This reflects the baseline likelihood of making a shot given the player's past tendencies.

**Shot mechanics analyst:** 78%

> The shot is from 17 feet, a mid-range distance with moderate difficulty. The release height of 1.45 bh is above average, providing a favorable arc and reduced defender interference. The ball rise speed of 3.5 bhps indicates a strong upward launch, aiding trajectory. The jump height of 0.156 bh suggests a modest elevation, but not a full jump shot. Shooter speed of 1.095 bhps indicates moderate movement, which may slightly reduce consistency. No defender data is available, so no defensive pressure is factored in. Overall, the shot has favorable release mechanics and height, leading to a moderate-to-high make probability.

**Defensive context analyst:** 32%

> The defender is very close (0.316 bh distance), in front of the shooter, and closing in (1.001 bhps), indicating strong defensive pressure. The defender has raised hands (1.388), suggesting active contest. With one defender within 1 bh and all indicators pointing to a high-pressure defensive situation, the shot is significantly hindered. These factors collectively reduce the likelihood of a made shot, leading to a low p_make estimate.

**Shot probability aggregator:** 42%

> The shot is from 17 feet, a mid-range distance with moderate difficulty. The release height of 1.45 bh is favorable, providing a good arc and reduced defender interference. The ball rise speed of 3.5 bhps indicates a strong upward launch, which aids trajectory. However, the shooter's jump height is modest (0.156 bh), and shooter speed (1.095 bhps) suggests moderate movement, which may reduce consistency. Defensively, the nearest opponent is very close (0.316 bh), in front, closing in (1.001 bhps), and has raised hands (1.388), indicating active contest. With one defender within 1 bh, the defensive pressure is high. The player's prior make rate (0.376) is below average, and the game clock (364 seconds) suggests a low-pressure context, but the shot mechanics and defensive factors dominate. The combination of strong defensive pressure and below-average player history reduces the probability, resulting in a moderate estimate of 0.42.

## Every model's probability for this shot

| Model | P(make) |
|---|---|
| Constant (training make rate) | 28% |
| Logistic regression | 29% |
| XGBoost baseline | 29% |
| XGBoost + boxes | 25% |
| Single LLM, 1 call | 52% |
| Single LLM, same calls as multi-agent | 41% |
| Multi-agent LLM | 42% |

**Actual outcome:** made.

One shot shows how the system reasons; it says nothing about which model is better.
