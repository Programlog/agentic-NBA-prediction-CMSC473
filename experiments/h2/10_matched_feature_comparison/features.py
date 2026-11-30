"""Experiment 10: the exact predictor sets, shared by the supervised models and the LLMs.

Two feature conditions, each given identically to XGBoost, logistic regression and the LLMs:

  tabular  7 traditional features: the shot's distance and value, period, game clock, home or
           away, and the shooter's earlier-date attempts and make rate.
  cv       the same 7 plus the 7 box features measured at or before release.

XGBoost in H1 and 08/09 also saw shot-chart fields (court x/y, shot type, zone, area); here those
are removed from XGBoost rather than added to the LLMs, so the supervised models see no more
predictor information than the LLMs do.

Two of H1's nine box features are left out because they are computed from frames after the
release (``basketevent.clip_features``): ``ball_rise_bhps`` (the ball's climb over the next
0.16 s) and ``defender_in_front`` (which side the basket is on, judged from the ball's sideways
flight over the same frames).
"""

from __future__ import annotations

from nba_shots.agents import FOUR_AGENT_LAYOUT
from nba_shots.common import BOX_FEATURES, H1_LLM_FEATURES, HISTORY_FEATURES

TRADITIONAL = (
    frozenset({"shot_distance", "game_clock_seconds", "period", "shot_value", "location"})
    | HISTORY_FEATURES
)
POST_RELEASE = frozenset({"ball_rise_bhps", "defender_in_front"})
CV = frozenset(BOX_FEATURES) - POST_RELEASE
FEATURES = {"tabular": TRADITIONAL, "cv": TRADITIONAL | CV}

if (
    TRADITIONAL & CV
    or len(TRADITIONAL) != 7
    or len(CV) != 7
    or not POST_RELEASE <= BOX_FEATURES
    or FEATURES["cv"] | POST_RELEASE != H1_LLM_FEATURES
):
    raise ValueError("Experiment 10's feature sets must split the 08/09 LLM features")

# Supervised models: H1's design D0 (population, hyperparameters, preprocessing) with only the
# traditional features; the CV model adds the 7 box features through models.py's
# ``xgboost_boxes`` path (``extra_features`` restricts it to the subset).
SUPERVISED_CONFIG = {
    "numeric_features": ["shot_distance", "game_clock_seconds", "period", "shot_value"],
    "categorical_features": ["location"],
    "include_player_history": True,
    "shot_families": ["jump"],
    "exclude_blocked": True,
    "extra_features": sorted(CV),
    "xgboost": {"max_depth": 2, "min_child_weight": 50, "n_estimators": 200},
}


def supervised_features(model: str) -> set[str]:
    """Input columns of a supervised model, as models.feature_columns builds them."""
    base = set(SUPERVISED_CONFIG["numeric_features"]) | set(
        SUPERVISED_CONFIG["categorical_features"]
    )
    if SUPERVISED_CONFIG["include_player_history"]:
        base |= HISTORY_FEATURES
    if model == "xgboost_boxes":
        return base | CV
    if model == "xgboost_boxes_h1_nine":  # exploratory: all nine H1 box features
        return base | BOX_FEATURES
    return base


# Specialists: 09's four roles, each seeing the part of its 09 inputs allowed in the condition.
# Without CV the defensive analyst has no input (no traditional defensive measurement exists for
# 2025-26); every specialist is still called in both conditions, so the architecture and the
# 5-call budget are the same everywhere.
LAYOUTS = {
    condition: [(role, frozenset(keys) & allowed) for role, keys in FOUR_AGENT_LAYOUT]
    for condition, allowed in FEATURES.items()
}


def restrict(features: dict, condition: str) -> dict:
    """The shot's features for one feature condition; refuses anything unexpected."""
    if set(features) - H1_LLM_FEATURES:
        raise ValueError(f"Unexpected features: {sorted(set(features) - H1_LLM_FEATURES)}")
    allowed = FEATURES[condition]
    return {k: v for k, v in features.items() if k in allowed}
