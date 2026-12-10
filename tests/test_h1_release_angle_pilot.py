"""Unit tests for the pure helpers of scripts/h1_release_angle_pilot.py.

No network, video or frozen data is used.
"""

import numpy as np
import pytest

from scripts import h1_release_angle_pilot as angle_pilot


def test_shooter_key_finds_the_entity_with_a_shot_event():
    action = next(iter(angle_pilot.be.SHOT_ACTIONS))
    clip = {"ball": {}, "p1": {"event": {"actionType": "rebound"}}, "p2": {"event": {}}}
    clip["p3"] = {"event": {"actionType": action}}
    assert angle_pilot.shooter_key(clip) == "p3"


def test_angle_is_upward_positive_and_corrects_foreshortening():
    pos = {0: np.array([0.0, 10.0]), 1: np.array([10.0, 0.0])}
    assert angle_pilot.angle(pos, 0, 1, cos_phi=1.0) == pytest.approx(45.0)
    # A horizontal distance shrunk by the camera (cos_phi < 1) is stretched back.
    assert angle_pilot.angle(pos, 0, 1, cos_phi=0.5) == pytest.approx(26.565, abs=1e-3)
    # Image y grows downward, so a falling ball has a negative angle.
    assert angle_pilot.angle(pos, 1, 0, cos_phi=1.0) == pytest.approx(-45.0)


def test_angle_is_nan_for_missing_positions():
    pos = {0: np.array([0.0, 0.0]), 1: np.array([np.nan, 1.0])}
    assert np.isnan(angle_pilot.angle(pos, 0, 1, 1.0))


def test_angle_pilot_verdict_requires_100_shots():
    assert angle_pilot.verdict(99, True).startswith("inconclusive")
    assert angle_pilot.verdict(100, True) == "pass"
    assert angle_pilot.verdict(100, False) == "fail"
