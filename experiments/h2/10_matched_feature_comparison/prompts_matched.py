"""Experiment 10 prompts: experiment 09's anchored prompts, reduced by deletion only.

cv:       09's text without the definitions of the two post-release box features
          (``ball_rise_bhps``, ``defender_in_front``).
tabular:  the cv text without the sentence that explains the box measurements and without the
          remaining box definitions.

Nothing is reworded or added, so the tabular and cv prompts differ only in the CV content. The
training base-rate anchor (by shot value and distance, both traditional) is 09's, unchanged.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from features import CV, FEATURES

from nba_shots.agents import BOX_FEATURE_DEFINITIONS, BOX_INSTRUCTIONS

_spec = importlib.util.spec_from_file_location(
    "prompts09", Path(__file__).resolve().parents[1] / "09_anchored_multi_agent/prompts.py"
)
prompts09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prompts09)

PROMPT_VERSION = {"cv": "h1-cv-prerelease-anchored-v1", "tabular": "h1-tabular-anchored-v1"}
BASE_RATES = prompts09.BASE_RATES
base_rate = prompts09.base_rate
anchor_text = prompts09.anchor_text

BOX_SENTENCE = (
    "Measurements ending in _bh or _bhps, and the defender measurements, come from 2D broadcast "
    "tracking boxes: they are image-based stand-ins in units of the shooter's standing box "
    "height (bh), not physical heights, distances or speeds. "
)


def _definitions(names) -> str:
    return "; ".join(f"{name}: {BOX_FEATURE_DEFINITIONS[name]}" for name in sorted(names))


_ALL = _definitions(BOX_FEATURE_DEFINITIONS)
if BOX_SENTENCE not in BOX_INSTRUCTIONS or _ALL not in BOX_INSTRUCTIONS:
    raise ValueError("09's instructions changed; experiment 10's prompts must be rebuilt")

BASE_INSTRUCTIONS = {
    "cv": BOX_INSTRUCTIONS.replace(_ALL, _definitions(FEATURES["cv"])),
    "tabular": BOX_INSTRUCTIONS.replace(BOX_SENTENCE, "").replace(
        _ALL, _definitions(FEATURES["tabular"])
    ),
}
if not CV <= set(BOX_FEATURE_DEFINITIONS):
    raise ValueError("Every CV feature needs a definition")


def instructions(features: dict, condition: str) -> str:
    """Instructions for one call; ``features`` are the shot's features (for the anchor)."""
    return BASE_INSTRUCTIONS[condition] + anchor_text(features)
