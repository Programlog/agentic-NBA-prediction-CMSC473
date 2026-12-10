"""Shared contracts for data, configuration and experiment artifacts.

Every pipeline stage imports its constants from here, so this module is the single place that
defines what a model or an LLM agent is allowed to see:

- ``DEFAULT_CONFIG``: split fractions, base features and XGBoost settings. Files in ``configs/``
  are *partial overrides* of it, applied by ``load_config``.
- Feature allowlists: ``TABULAR_FEATURES``, ``HISTORY_FEATURES``, ``SHOT_CHART_FEATURES``,
  ``CV_FEATURES`` (YOLO pose) and ``BOX_FEATURES`` (BasketEvent boxes). Adding a feature means
  adding it to exactly one of these sets.
- ``ALLOWED_FEATURES``: the LLM feature set. Each member needs a definition in
  ``agents.FEATURE_DEFINITIONS``; keep shot-chart and box features out of it.
- ``PREDICTION_COLUMNS``: the columns every prediction CSV must carry.

Usage::

    from nba_shots.common import load_config, write_json
    config = load_config("configs/basketevent_h1_final.json")  # validated, defaults filled in
    write_json("artifacts/run/config.json", config)
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

DEFAULT_CONFIG = {
    "seed": 42,
    "train_fraction": 0.7,
    "validation_fraction": 0.15,
    "numeric_features": [
        "shot_distance",
        "defender_distance",
        "game_clock_seconds",
        "shot_clock",
        "period",
        "dribbles",
        "touch_time",
        "shot_value",
    ],
    "categorical_features": ["location"],
    "include_player_history": False,
    "shot_families": None,  # e.g. ["jump"]: train and score only these shots (BasketEvent)
    "extra_features": None,  # e.g. ["defender_distance_bh"]: a subset of the box or pose set
    "exclude_blocked": False,  # drop blocked shots (BasketEvent): a block can shape the release
    "xgboost": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5,
        "n_jobs": 4,
    },
}
TABULAR_FEATURES = frozenset(DEFAULT_CONFIG["numeric_features"] + ["location"])
HISTORY_FEATURES = frozenset({"player_prior_attempts", "player_prior_make_rate"})
# NBA shot chart descriptors (type, zone, court position) kept for BasketEvent shots. They are
# model inputs only, outside ALLOWED_FEATURES, so the LLM prompts keep their feature set.
SHOT_CHART_FEATURES = frozenset(
    {"action_type", "shot_family", "shot_zone", "shot_area", "loc_x", "loc_y"}
)
SHOT_FAMILIES = ("dunk", "layup", "hook", "floater", "jump")
CV_FEATURES = frozenset(
    {
        "elbow_angle_deg",
        "wrist_height_torso",
        "defender_distance_torso",
        "defender_wrist_height_torso",
    }
)
# BasketEvent player/ball boxes at release, in units of the shooter's standing box height (bh)
# so that camera zoom cancels out. Available for every labeled clip, with or without video.
BOX_FEATURES = frozenset(
    {
        "release_height_bh",
        "jump_bh",
        "ball_rise_bhps",
        "shooter_speed_bhps",
        "defender_distance_bh",
        "defenders_within_1bh",
        "defender_closing_bhps",
        "defender_in_front",
        "defender_hand_up",
    }
)
EXTRA_FEATURES = {"cv": CV_FEATURES, "boxes": BOX_FEATURES}
# Features the LLM agents may see; every one needs a definition in agents.FEATURE_DEFINITIONS,
# which is embedded in every prompt. Box features, like shot chart features, stay out of it so
# the H2 prompts do not change; the LLMs see them only through the opt-in H1_LLM_FEATURES below.
ALLOWED_FEATURES = TABULAR_FEATURES | HISTORY_FEATURES | CV_FEATURES
# Opt-in LLM feature set for the H1 BasketEvent cohort (`predict-llm --feature-set boxes`): the
# tabular features that cohort actually measures (defender distance, shot clock, dribbles and touch
# time are always empty on 2025-26 data, so they are left out rather than shown as null), player
# history, and the nine box features. Kept separate so the default H2 prompts do not change.
H1_LLM_BASE_FEATURES = frozenset(
    {"shot_distance", "game_clock_seconds", "period", "shot_value", "location"}
)
H1_LLM_FEATURES = H1_LLM_BASE_FEATURES | HISTORY_FEATURES | BOX_FEATURES
PREDICTION_COLUMNS = ["shot_id", "game_id", "cohort", "split", "model", "y_true", "p_make"]


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string, for artifact timestamps."""
    return datetime.now(timezone.utc).isoformat()


def sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file, read in 1 MiB blocks.

    Used to pin inputs (datasets, feature tables, models) so later stages can detect a changed file.
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: str | Path, value) -> None:
    """Write ``value`` as indented JSON, creating parent directories.

    ``allow_nan=False`` makes a NaN or infinity raise instead of producing invalid JSON.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_config(path: str | Path | None = None) -> dict:
    """Return a validated experiment configuration.

    Args:
        path: Optional JSON file of overrides. Top-level keys replace the defaults, except
            ``xgboost``, whose keys are merged into the default hyperparameters.

    Raises:
        ValueError: On unknown keys, invalid split fractions, duplicate or non-allowlisted
            features, or an unknown shot family. Failing early keeps a typo from silently
            changing an experiment.
    """
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        updates = json.loads(Path(path).read_text())
        unknown = set(updates) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        xgb = {**cfg["xgboost"], **updates.get("xgboost", {})}
        cfg.update(updates)
        cfg["xgboost"] = xgb
    train, val = cfg["train_fraction"], cfg["validation_fraction"]
    if not (0 < train < 1 and 0 < val < 1 and train + val < 1):
        raise ValueError("Split fractions must leave nonempty train, validation and test portions")
    features = cfg["numeric_features"] + cfg["categorical_features"]
    if len(features) != len(set(features)) or not features:
        raise ValueError("Features must be nonempty and unique")
    if set(features) - TABULAR_FEATURES - SHOT_CHART_FEATURES:
        raise ValueError("Base configuration may contain only approved tabular features")
    extra = cfg["extra_features"]
    if extra is not None and (not extra or set(extra) - CV_FEATURES - BOX_FEATURES):
        raise ValueError("extra_features must be null or a nonempty subset of one extra set")
    families = cfg["shot_families"]
    if families is not None and (not families or set(families) - set(SHOT_FAMILIES)):
        raise ValueError(f"shot_families must be null or a nonempty subset of {SHOT_FAMILIES}")
    return cfg


def environment() -> dict:
    """Describe the software environment for run provenance.

    Returns Python and platform versions, installed versions of the key packages, and the git commit
    plus a dirty flag (``git_commit`` is ``None`` outside a checkout).
    """
    packages = {}
    for name in [
        "nba-shots",
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "ultralytics",
        "crewai",
        "litellm",
        "matplotlib",
    ]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "git_commit": proc.stdout.strip() or None,
        "git_dirty": bool(status.stdout.strip()),
    }
