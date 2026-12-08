"""Unit tests for H1 pre-release tracking and possession features.

Uses synthetic player and ball trajectories to verify feature isolation
from post-release frames, three-second possession-window boundaries,
dribble counting, and catch-and-shoot classification.

Usage:
    uv run --all-extras python -m pytest tests/test_h1_tracking.py -q
"""

import numpy as np
import pytest

from nba_shots import basketevent as be
from scripts import h1_tracking as tr
from tests.test_h1_round4 import RELEASE, shot_clip


def tracks(clip):
    shooter = be.steady_causal(be.boxes(clip["p1"]))
    ball = be.boxes(clip["ball"])
    others = [
        (be.steady_causal(be.boxes(clip[k])), clip[k]["jersey_color"] == "red")
        for k in ["p2", "p3", "p4", "p5"]
    ]
    return shooter, ball, others


def scramble(track, rows, seed=0):
    out = track.copy()
    out[rows] = np.random.default_rng(seed).uniform(0, 500, out[rows].shape)
    return out


def test_tracking_features_ignore_frames_after_release():
    shooter, ball, others = tracks(shot_clip())
    base = tr.tracking_features(shooter, ball, others, RELEASE)
    assert set(base) == set(tr.TRACKING)
    after = slice(RELEASE + 1, None)
    again = tr.tracking_features(
        scramble(shooter, after),
        scramble(ball, after),
        [(scramble(t, after), o) for t, o in others],
        RELEASE,
    )
    assert again == pytest.approx(base, nan_ok=True)


def test_window_possession_reads_only_the_three_seconds_before_release():
    clip = shot_clip(frames=160, release=120)
    shooter, ball, _ = tracks(clip)
    base = tr.window_possession(shooter, ball, 120)
    assert base["touch_s3"] <= tr.BACK / be.FPS
    early = slice(0, 120 - tr.BACK)  # frames before the window
    late = slice(121, None)  # frames after release
    for rows in (early, late):
        again = tr.window_possession(scramble(shooter, rows), scramble(ball, rows), 120)
        assert again == base
    assert set(base) == set(tr.SAFE_POSSESSION)


def test_dribbles_are_counted():
    frames, r = 60, 50
    shooter = np.array([[100.0, 100.0, 40.0, 100.0]] * frames)
    ball = np.array([[115.0, 120.0, 10.0, 10.0]] * frames)
    for start in (10, 25):  # two bounces below mid-height, each coming back up
        ball[start : start + 5, 1] = 185.0
    out = tr.window_possession(shooter, ball, r)
    assert out["box_dribbles3"] == 2.0
    assert out["catch_and_shoot3"] == 0.0
