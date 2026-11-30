"""Experiment 11 prompts: experiment 10's cv prompt plus additions only.

Every call in both conditions: 10's cv instructions, then definitions of the 4 prior-season
features, then 10's (09's) training base-rate anchor, unchanged.
Calls whose inputs include the shooter's name (ps_name: the single LLM, the Player History
analyst and the aggregator) add one sentence naming the shooter. The name is never sent as a
JSON field, so a ps_name prompt differs from the ps prompt only by that sentence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared import local, prompts10  # noqa: E402

NAME, PS = local("features").NAME, local("features").PS

PROMPT_VERSION = {"ps": "h1-cv-ps-anchored-v1", "ps_name": "h1-cv-ps-name-anchored-v1"}
base_rate = prompts10.base_rate
_audit = json.loads((Path(__file__).resolve().parent / "data_audit.json").read_text())
K_ZONE, K_OVERALL = _audit["k"]["zone"], _audit["k"]["overall"]

PS_DEFINITIONS = {
    "ps_zone_attempts": (
        "The shooter's field goal attempts in the 2024-25 NBA regular season in this shot's court "
        "zone (the NBA shot-chart zone: restricted area, paint, mid-range, left corner 3, right "
        "corner 3 or above-the-break 3); 0 means no 2024-25 attempts there, for example a rookie."
    ),
    "ps_zone_make_rate": (
        "The shooter's 2024-25 regular-season field goal percentage in this shot's zone, as a "
        f"fraction, shrunk toward the 2024-25 league rate for that zone: (makes + {K_ZONE} x "
        f"league rate) / (attempts + {K_ZONE}); it equals the league rate when attempts are 0. "
        "It counts every shot type in the zone, not only jump shots."
    ),
    "ps_overall_attempts": (
        "The shooter's field goal attempts in the whole 2024-25 regular season, all zones; 0 means "
        "no 2024-25 attempts."
    ),
    "ps_overall_make_rate": (
        "The shooter's 2024-25 regular-season field goal percentage over all zones, as a "
        f"fraction, shrunk toward the 2024-25 league rate: (makes + {K_OVERALL} x league rate) / "
        f"(attempts + {K_OVERALL}); it equals the league rate when attempts are 0. It counts "
        "every shot type, so it is higher than a typical jump-shot make rate."
    ),
}
if set(PS_DEFINITIONS) != PS:
    raise ValueError("Every prior-season feature needs a definition")

PS_TEXT = (
    " Prior-season measurements come from the 2024-25 NBA regular season, before this season: "
    + "; ".join(f"{k}: {v}" for k, v in sorted(PS_DEFINITIONS.items()))
    + "."
)
NAME_SENTENCE = (
    " The shooter is {name}. You may use what you know about this player's shooting ability "
    "from before the 2025–26 season."
)
BASE_TEXT = prompts10.BASE_INSTRUCTIONS["cv"]


def instructions(features: dict, inputs: dict) -> str:
    """Instructions for one call. ``features``: the whole shot (for the anchor); ``inputs``: what
    this call is shown. The name sentence is added only if the inputs include the name."""
    text = BASE_TEXT + PS_TEXT + prompts10.anchor_text(features)
    if inputs.get(NAME):
        text += NAME_SENTENCE.format(name=inputs[NAME])
    return text


def without_name(inputs: dict) -> dict:
    """The JSON inputs a call is sent: the name travels only in the sentence."""
    return {k: v for k, v in inputs.items() if k != NAME}
