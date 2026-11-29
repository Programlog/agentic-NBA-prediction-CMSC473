# Case studies (descriptive)

Selection rules fixed in `protocol.md`: on the shots every model predicted, the 3 shots with the largest change in squared error for each contrast below, and the 3 with the widest spread between the four specialists. These are individual examples, not statistical findings.

### Adding CV helped the multi-agent system most

| Shot | Made? | Multi-agent | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500216:556` | yes | 18% | 24% | -0.099 |
| `nba:0022500044:17` | no | 38% | 24% | -0.088 |
| `nba:0022500218:150` | no | 38% | 24% | -0.088 |

### Adding CV hurt the multi-agent system most

| Shot | Made? | Multi-agent | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500208:11` | yes | 29% | 18% | +0.170 |
| `nba:0022500044:102` | yes | 26% | 18% | +0.126 |
| `nba:0022500225:383` | yes | 30% | 22% | +0.117 |

### Adding CV helped XGBoost most

| Shot | Made? | XGBoost | XGBoost + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500047:608` | yes | 22% | 30% | -0.125 |
| `nba:0022500044:17` | no | 39% | 20% | -0.113 |
| `nba:0022500216:286` | yes | 20% | 27% | -0.108 |

### Adding CV hurt XGBoost most

| Shot | Made? | XGBoost | XGBoost + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500207:351` | yes | 41% | 23% | +0.239 |
| `nba:0022500209:56` | yes | 46% | 35% | +0.134 |
| `nba:0022500214:31` | yes | 23% | 16% | +0.115 |

### XGBoost + CV beat the multi-agent + CV system most

| Shot | Made? | XGBoost + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500223:228` | yes | 48% | 31% | -0.201 |
| `nba:0022500208:11` | yes | 30% | 18% | -0.178 |
| `nba:0022500039:154` | yes | 30% | 22% | -0.129 |

### The multi-agent + CV system beat XGBoost + CV most

| Shot | Made? | XGBoost + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500223:9` | yes | 31% | 44% | -0.157 |
| `nba:0022500214:31` | yes | 16% | 25% | -0.148 |
| `nba:0022500226:360` | yes | 27% | 36% | -0.130 |

### Multi-agent beat the matched single LLM most (with CV)

| Shot | Made? | Single LLM + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500207:111` | no | 46% | 32% | -0.111 |
| `nba:0022500220:131` | no | 41% | 34% | -0.054 |
| `nba:0022500218:150` | no | 32% | 24% | -0.048 |

### The matched single LLM beat multi-agent most (with CV)

| Shot | Made? | Single LLM + CV | Multi-agent + CV | Squared-error change |
|---|---|---|---|---|
| `nba:0022500223:228` | yes | 38% | 31% | -0.092 |
| `nba:0022500212:183` | yes | 45% | 38% | -0.084 |
| `nba:0022500208:11` | yes | 23% | 18% | -0.081 |

### Specialists disagreed most (multi-agent + CV)

**`nba:0022500207:111`** (made: no; spread 18 points; aggregator 32%; base rate 44%)

- Game context analyst: 44%. The shot is a 2-pointer within 0-9 feet, matching the base rate of 43.5%. No other measurements (e.g., defender proximity, release height, shooter speed, jump height, prior performance, game clock, or location) are provi…
- Player history analyst: 44%. The shot is a 2-pointer within 0-9 feet, so the base rate is 43.5%. The player has 71 prior attempts and a prior make rate of 42.47%, which is slightly below the base rate but not significantly so. With no other measurem…
- Shot mechanics analyst: 46%. The shot is a 2-pointer from 8 feet (base rate 43.5%). The release height (1.71 bh) is elevated, reducing defender interference and increasing shot difficulty slightly less than average. The jump height (0.085 bh) is min…
- Defensive context analyst: 28%. The shot is a 2-pointer within 0-9 ft (base rate 43.5%). However, the defender is very close (defender_distance_bh = 0.31, ~1/3 body length), actively contesting (defender_hand_up = 1.22), and two defenders are within 1…
- Shot probability aggregator: 32%. The shot is a 2-pointer from 8 feet, with a base rate of 43.5%. However, the defender is extremely close (0.31 bh, ~1/3 body length), with raised hands (1.22), and two defenders are within 1 bh, indicating intense contes…

**`nba:0022500223:228`** (made: yes; spread 18 points; aggregator 31%; base rate 44%)

- Game context analyst: 44%. The shot is a 2-pointer within 0-9 feet, matching the base rate of 43.5%. No measurements for shot distance, release height, defender presence, shooter motion, jump height, or player history are provided. Without any inf…
- Player history analyst: 44%. The shot is a 2-pointer within 0-9 feet, so the base rate is 43.5%. The player has 24 prior attempts and a prior make rate of 30.8%, which is below the base rate. However, with only 24 attempts, the prior make rate is no…
- Shot mechanics analyst: 46%. The shot is a 2-pointer within 0-9 ft (base rate 43.5%). The release height (1.74 bh) is elevated, which increases difficulty slightly but is still within typical range for a jump shot. The jump height (0.07 bh) is minim…
- Defensive context analyst: 28%. The shot is a 2-pointer within 0-9 ft (base rate 43.5%). However, the defender is extremely close (defender_distance_bh = 0.405, ~0.4 body lengths), closing rapidly (defender_closing_bhps = 1.20), and has raised hands (d…
- Shot probability aggregator: 31%. The base rate for a 2-pointer within 0-9 feet is 43.5%. However, defensive context strongly reduces this probability: the nearest defender is extremely close (0.405 bh), closing rapidly (1.20 bhps), and has raised hands…

**`nba:0022500220:131`** (made: no; spread 18 points; aggregator 34%; base rate 38%)

- Game context analyst: 38%. The shot is a 2-pointer at 10-15 ft, matching the base rate of 38.1%. No measurements for shot distance, release height, defender presence, shooter motion, or player history are provided, so no adjustment from the base r…
- Player history analyst: 42%. The base rate for 2-pointers at 10-15 ft is 38.1%. The player has a high prior make rate (70.6%) based on 15 previous attempts, suggesting consistent shooting ability. This increases the likelihood of make. No other meas…
- Shot mechanics analyst: 41%. The shot is a 2-pointer at 14 ft, which has a base rate of 38.1%. The release height (1.73 bh) is elevated, reducing defender interference and increasing shot difficulty slightly less than average, which adds ~2.5% to th…
- Defensive context analyst: 24%. The shot is a 2-pointer at 10-15 ft (base rate 38.1%). The defender is extremely close (distance 0.22 bh, ~1/4 body length), within 1 bh, and closing in rapidly (0.69 bhps), indicating strong pressure. The defender's han…
- Shot probability aggregator: 34%. The base rate for 2-pointers at 10-15 ft is 38.1%. The defender is extremely close (0.22 bh) and closing rapidly (0.69 bhps), indicating high contest pressure, which significantly reduces shot quality. Although the defen…

