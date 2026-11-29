"""Experiment 09 prompts: experiment 08's box-feature prompts plus a training base rate.

Idea 1, anchoring: every call (single analyst, matched single analyst, every specialist and the
aggregator) is told the make rate of similar training shots and asked to start from it.

Idea 2, adjustments: in ``multi_delta`` each specialist reports the base rate plus the adjustment
its own evidence justifies, and the aggregator is given each adjustment in points and asked to
add them to the base rate instead of averaging the specialists' probabilities.

Everything else is experiment 08's: the 16 features and their definitions
(``agents.BOX_INSTRUCTIONS``), the four-specialist split (``agents.FOUR_AGENT_LAYOUT``), the
role names and the JSON output.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from nba_shots.agents import BOX_INSTRUCTIONS

PROMPT_VERSION = "h1-boxes-anchored-v1"
BASE_RATES = json.loads((Path(__file__).resolve().parent / "base_rates.json").read_text())


def base_rate(features: dict) -> dict:
    """The training base-rate group for this shot (overall rate if distance is unknown)."""
    distance, value = features.get("shot_distance"), features.get("shot_value")
    if distance is not None and value is not None and not math.isnan(distance):
        for cell in BASE_RATES["cells"]:
            if cell["shot_value"] == value and cell["min_ft"] <= distance <= cell["max_ft"]:
                return cell
    return {"label": "all jump shots", "make_rate": BASE_RATES["make_rate"]}


def _pct(rate: float) -> str:
    return f"{100 * rate:.1f}%"


def anchor_text(features: dict) -> str:
    cell = base_rate(features)
    table = "; ".join(f"{c['label']} {_pct(c['make_rate'])}" for c in BASE_RATES["cells"])
    return (
        " Base rates: in this dataset's training games, "
        f"{_pct(BASE_RATES['make_rate'])} of {BASE_RATES['shots']} comparable shots "
        "(unblocked NBA jump shots, 2025-26) were made; by shot value and distance: "
        f"{table}. This shot's base rate ({cell['label']}) is {_pct(cell['make_rate'])}. "
        "Start from this base rate and move up or down only as far as the measurements you are "
        "given justify; if they tell you little, stay close to it."
    )


SPECIALIST_DELTA = (
    " You see only part of this shot; other analysts judge the rest. Report p_make as the base "
    "rate plus the adjustment that your measurements alone justify, and begin the rationale with "
    "that adjustment in percentage points (for example '-5 points: ...')."
)

AGGREGATOR_DELTA = (
    " previous_assessments holds one assessment per specialist. Each specialist judged a "
    "separate part of the shot, and adjustment_points is its p_make minus the base rate, in "
    "percentage points. Build your estimate as the base rate plus these adjustments: they come "
    "from separate evidence, so do not average the specialists' probabilities. Shrink an "
    "adjustment that rests on weak or noisy evidence, and do not count the same evidence twice."
)


def instructions(features: dict, *, kind: str = "plain") -> str:
    """Instructions for one call. ``kind``: plain, specialist_delta or aggregator_delta.

    ``features`` are the full shot's features (the base rate uses its shot value and distance),
    even for a specialist that is shown only part of them.
    """
    extra = {
        "plain": "",
        "specialist_delta": SPECIALIST_DELTA,
        "aggregator_delta": AGGREGATOR_DELTA,
    }
    return BOX_INSTRUCTIONS + anchor_text(features) + extra[kind]


def with_adjustments(opinions: list[dict], features: dict) -> list[dict]:
    """Add each specialist's adjustment from the base rate, in points, for the aggregator."""
    rate = base_rate(features)["make_rate"]
    return [{**o, "adjustment_points": round(100 * (o["p_make"] - rate), 1)} for o in opinions]
