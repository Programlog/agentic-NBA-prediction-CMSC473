# Case studies (descriptive)

Selection rules fixed in `protocol.md`: on the shots every model predicted, the 3 shots with the largest change in squared error for each contrast below, and the 3 with the widest spread between the four specialists. These are individual examples, not statistical findings.

### Adding CV helped the multi-agent system most

| Shot | Made? | Multi-agent | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500241:279` | no | 44% | 21% | -0.145 |
| `nba:0022500236:476` | no | 38% | 21% | -0.101 |
| `nba:0022500246:459` | yes | 15% | 21% | -0.098 |

### Adding CV hurt the multi-agent system most

| Shot | Made? | Multi-agent | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500236:287` | yes | 38% | 18% | +0.289 |
| `nba:0022500255:352` | yes | 38% | 21% | +0.241 |
| `nba:0022500243:423` | yes | 38% | 21% | +0.241 |

### Adding CV helped XGBoost most

| Shot | Made? | XGBoost | XGBoost + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500260:275` | yes | 31% | 42% | -0.139 |
| `nba:0022500235:458` | yes | 19% | 28% | -0.135 |
| `nba:0022500240:301` | yes | 20% | 28% | -0.128 |

### Adding CV hurt XGBoost most

| Shot | Made? | XGBoost | XGBoost + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500262:158` | yes | 29% | 18% | +0.177 |
| `nba:0022500256:377` | yes | 30% | 19% | +0.164 |
| `nba:0022500259:26` | yes | 22% | 13% | +0.143 |

### XGBoost + CV beat the multi-agent + CV system most

| Shot | Made? | XGBoost + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500255:352` | yes | 46% | 21% | -0.330 |
| `nba:0022500241:369` | yes | 31% | 14% | -0.265 |
| `nba:0022500236:287` | yes | 34% | 18% | -0.236 |

### The multi-agent + CV system beat XGBoost + CV most

| Shot | Made? | XGBoost + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500235:579` | yes | 18% | 31% | -0.204 |
| `nba:0022500235:599` | yes | 16% | 28% | -0.177 |
| `nba:0022500259:26` | yes | 13% | 21% | -0.132 |

### Multi-agent beat the matched single LLM most (with CV)

| Shot | Made? | Single LLM + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500235:579` | yes | 23% | 31% | -0.118 |
| `nba:0022500243:351` | no | 38% | 21% | -0.102 |
| `nba:0022500241:279` | no | 38% | 21% | -0.102 |

### The matched single LLM beat multi-agent most (with CV)

| Shot | Made? | Single LLM + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500262:23` | yes | 47% | 32% | -0.181 |
| `nba:0022500247:191` | yes | 46% | 32% | -0.171 |
| `nba:0022500236:287` | yes | 29% | 18% | -0.168 |

### Specialists disagreed most (multi-agent + CV)

**`nba:0022500243:351`** (made: no; spread 25 points; aggregator 21%; base rate 44%)

- Game context analyst: 44%. The shot is a 2-pointer within 0-9 feet, matching the base rate of 43.5%. No other measurements are provided, so no adjustments can be made. The game clock (580 seconds), period (3), and away location (A) are not suffici…
- Player history analyst: 44%. The shot is a 2-pointer within 0-9 feet, so the base rate is 43.5%. The player has 66 prior attempts and a prior make rate of 30.9%, which is below the base rate. However, with 66 attempts, the prior make rate is reasona…
- Shot mechanics analyst: 46%. The shot is a 2-pointer within 0-9 ft (base rate 43.5%). The release height (1.62 bh) is above the shooter's standing height (1.0 bh), indicating a high arc, which generally increases shot difficulty slightly but improve…
- Defensive context analyst: 21%. The shot is a 2-pointer within 0-9 ft (base rate 43.5%). However, the defender is extremely close (defender_distance_bh = 0.077, ~1/13 of a body length), with two defenders within 1 bh, and the nearest defender is closin…
- Shot probability aggregator: 21%. The shot is a 2-pointer within 0-9 feet, so the base rate is 43.5%. However, defensive context strongly reduces the probability: the nearest defender is extremely close (0.077 bh, ~1/13 of a body length), with two defend…

**`nba:0022500241:279`** (made: no; spread 25 points; aggregator 21%; base rate 44%)

- Game context analyst: 44%. The shot is a 2-pointer within 0-9 feet, matching the base rate of 43.5%. No other measurements (e.g., defender proximity, release height, shooter speed, jump height, prior performance, game clock, or location) are provi…
- Player history analyst: 44%. The shot is a 2-pointer within 0-9 feet, so the base rate is 43.5%. The player has 71 prior attempts and a prior make rate of 39.7%, which is slightly below the base rate but not significantly so. With no other measureme…
- Shot mechanics analyst: 46%. The shot is a 2-pointer within 0-9 ft (base rate 43.5%). The release height (1.50 bh) is elevated above the shooter's standing height, reducing defender interference and increasing shot difficulty from the rim, which sli…
- Defensive context analyst: 21%. The shot is a 2-pointer within 0-9 ft (base rate 43.5%). However, the defender is extremely close (defender_distance_bh = 0.178, ~1/6 of a body length), closing rapidly (defender_closing_bhps = 1.08), and has raised hand…
- Shot probability aggregator: 21%. The shot is a 2-pointer within 0-9 feet, with a base rate of 43.5%. However, the defender is extremely close (defender_distance_bh = 0.178, ~1/6 body length), closing rapidly (defender_closing_bhps = 1.08), and has raise…

**`nba:0022500236:287`** (made: yes; spread 23 points; aggregator 18%; base rate 38%)

- Game context analyst: 38%. The shot is a 2-pointer at 10-15 ft, matching the base rate of 38.1%. No measurements for shot_distance, release_height_bh, jump_bh, defender variables, shooter_speed_bhps, player_prior_attempts, or player_prior_make_rat…
- Player history analyst: 38%. The shot is a 2-pointer at 10-15 ft, so the base rate is 38.1%. The player has 58 prior attempts and a prior make rate of 25%, which is below the base rate. However, with 58 attempts, the prior make rate is reasonably st…
- Shot mechanics analyst: 41%. The shot is a 2-pointer at 13 ft, falling within the 10-15 ft range, so the base rate is 38.1%. The release height (1.79 bh) is elevated, which reduces the defender's contest and increases shot difficulty for the defende…
- Defensive context analyst: 18%. The shot is a 2-pointer from 10-15 ft (base rate 38.1%). However, the defender is extremely close (defender_distance_bh = 0.149, ~1/7 of a body length), closing rapidly (defender_closing_bhps = 1.48), and has raised hand…
- Shot probability aggregator: 18%. The shot is a 2-pointer from 13 ft, matching the base rate of 38.1%. However, defensive context strongly reduces the probability: the nearest defender is extremely close (0.149 bh, ~1/7 body length), closing rapidly (1.4…

