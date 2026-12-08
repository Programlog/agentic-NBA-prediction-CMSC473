"""Unit tests for SportVU tracking-based shot feature extraction.

Checks release-frame selection, defender distances, possession features,
pre-release feature isolation, and deduplication of overlapping tracking
events using synthetic player and ball timelines.

Usage:
    uv run --all-extras python -m pytest tests/test_sportvu_ceiling.py -q
"""

import numpy as np
import pytest

from scripts import sportvu_ceiling as sv

SHOOTER, MATE, OPP1, OPP2 = 1, 2, 3, 4
N, SHOT = 200, 120  # frames; the shot leaves the hands after frame SHOT


def synthetic_timeline(seed=0):
    """Shooter standing 20 ft from the left hoop; holds the ball, then it flies to the hoop."""
    rng = np.random.default_rng(seed)
    clock = 700 - np.arange(N) * 0.04
    ball = np.zeros((N, 3))
    shooter = np.array([25.0, 25.0])
    for t in range(N):
        if t <= SHOT:
            ball[t] = [shooter[0] + 0.5, shooter[1], 4.0 + (2.0 if t > SHOT - 10 else 0.0)]
        else:
            k = t - SHOT
            ball[t] = [shooter[0] - 1.0 * k, shooter[1], 7.0 + 0.8 * k - 0.02 * k * k]
    # two dribbles early in the possession
    for t in (SHOT - 60, SHOT - 40):
        ball[t, 2] = 1.0
    xy = np.full((N, 4, 2), np.nan)
    xy[:, 0] = shooter + rng.normal(0, 0.05, (N, 2))
    xy[:, 1] = [40.0, 10.0]
    xy[:, 2] = shooter + [3.0, 0.0]
    xy[:, 3] = shooter + [8.0, 4.0]
    return {
        "clock": clock,
        "ball": ball,
        "xy": xy,
        "index": {SHOOTER: 0, MATE: 1, OPP1: 2, OPP2: 3},
        "team": {SHOOTER: 10, MATE: 10, OPP1: 20, OPP2: 20},
    }


def test_release_is_the_last_hold_before_the_flight():
    tl = synthetic_timeline()
    chart_t = float(tl["clock"][SHOT]) - 2.5  # the chart time lags the shot
    r = sv.release(tl, SHOOTER, chart_t)
    # The rule keeps the last frame with the ball within 3 ft, which can be a few frames after
    # the ball leaves the hand (the addendum's caveat on release height).
    assert r is not None and SHOT <= r <= SHOT + 3


def test_features_read_only_frames_up_to_release():
    tl = synthetic_timeline()
    r = SHOT
    base = sv.features(tl, SHOOTER, r)
    assert set(base) == set(sv.S_ALL)
    assert base["sv_def_ft"] == pytest.approx(3.0, abs=0.3)
    assert base["sv_second_def_ft"] == pytest.approx(np.hypot(8, 4), abs=0.3)
    assert base["sv_dribbles3"] == 2.0 and base["sv_catch_and_shoot3"] == 0.0
    scrambled = {**tl, "ball": tl["ball"].copy(), "xy": tl["xy"].copy()}
    rng = np.random.default_rng(1)
    scrambled["ball"][r + 1 :] = rng.uniform(0, 90, scrambled["ball"][r + 1 :].shape)
    scrambled["xy"][r + 1 :] = rng.uniform(0, 90, scrambled["xy"][r + 1 :].shape)
    assert sv.features(scrambled, SHOOTER, r) == pytest.approx(base, nan_ok=True)


def test_timeline_merges_overlapping_events_once():
    def moment(clock, x):
        players = [[10, SHOOTER, x, 25.0, 0.0]] + [[20, 100 + i, 50.0, 25.0, 0.0] for i in range(9)]
        return [1, 0, clock, 24.0, None, [[-1, -1, x, 25.0, 5.0], *players]]

    game = {
        "events": [
            {"moments": [moment(700.00, 10.0), moment(699.96, 11.0)]},
            {"moments": [moment(699.96, 99.0), moment(699.92, 12.0)]},  # overlap kept once
        ]
    }
    tl = sv.timeline(game)[1]
    assert tl["clock"].tolist() == [700.0, 699.96, 699.92]
    assert tl["ball"][:, 0].tolist() == [10.0, 11.0, 12.0]
