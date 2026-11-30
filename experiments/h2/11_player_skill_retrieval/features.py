"""Experiment 11: the predictor sets, built from experiment 10's ``cv`` set.

  ps       10's cv set (7 traditional + 7 pre-release box features) + 4 prior-season features
  ps_name  ps + the shooter's name (LLMs only; XGBoost cannot use a name meaningfully)

The four specialists are 10's cv layout; only the Player History analyst gains inputs (the 4
prior-season features, and the name in ps_name). The single LLM and the aggregator see the whole
set.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared import features10, local  # noqa: E402

from nba_shots.common import HISTORY_FEATURES  # noqa: E402

BASE = features10.FEATURES["cv"]
CV = features10.CV
POST_RELEASE = features10.POST_RELEASE
PS = frozenset(local("player_skill").PS_FEATURES)
NAME = "player_name"
FEATURES = {"ps": BASE | PS, "ps_name": BASE | PS | {NAME}}
HISTORY_ROLE = "Player history analyst"

LAYOUTS = {
    condition: [
        (role, keys | (allowed - BASE) if role == HISTORY_ROLE else keys)
        for role, keys in features10.LAYOUTS["cv"]
    ]
    for condition, allowed in FEATURES.items()
}

_history = dict(LAYOUTS["ps_name"])[HISTORY_ROLE]
if (
    len(BASE) != 14
    or len(PS) != 4
    or BASE & PS
    or NAME in BASE | PS
    or FEATURES["ps_name"] - FEATURES["ps"] != {NAME}
    or _history != HISTORY_FEATURES | PS | {NAME}
    or dict(LAYOUTS["ps"])[HISTORY_ROLE] != HISTORY_FEATURES | PS
    or any(
        keys != dict(features10.LAYOUTS["cv"])[role]
        for condition in LAYOUTS
        for role, keys in LAYOUTS[condition]
        if role != HISTORY_ROLE
    )
    or any(
        frozenset().union(*(k for _, k in LAYOUTS[c])) != FEATURES[c]
        or sum(len(k) for _, k in LAYOUTS[c]) != len(FEATURES[c])
        for c in LAYOUTS
    )
    or POST_RELEASE & FEATURES["ps_name"]
):
    raise ValueError("Experiment 11's feature sets or layouts are not as specified")

# Supervised models: experiment 10's design (H1 D0 settings, no shot-chart fields) with the box
# features, and the same plus the prior-season features.
SUPERVISED_CONFIG = {
    **features10.SUPERVISED_CONFIG,
    "extra_features": sorted(CV),
}
SUPERVISED_CONFIG_PS = {**SUPERVISED_CONFIG, "extra_features": sorted(CV) + sorted(PS)}


def restrict(features: dict, condition: str) -> dict:
    """The shot's inputs for one condition; refuses anything outside the ps_name set."""
    if set(features) - FEATURES["ps_name"]:
        raise ValueError(f"Unexpected features: {sorted(set(features) - FEATURES['ps_name'])}")
    return {k: v for k, v in features.items() if k in FEATURES[condition]}
