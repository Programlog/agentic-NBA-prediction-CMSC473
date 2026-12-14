"""Unit tests for the parameterized release threshold in scripts/h1_round1_release_rules.py."""

import numpy as np

from nba_shots import basketevent as be
from scripts import h1_round1_release_rules as r1r


def test_release_respects_top_margin_and_matches_basketevent_default():
    shooter = np.array([[100.0, 200.0, 40.0, 100.0]] * 12)
    # Ball center at y=180 is 0.20 bh above shooter box top (200).
    ball = np.array(
        [[110.0, 180.0, 10.0, 10.0]] * 5 + [[110.0, 180.0 - 10.0 * i, 10.0, 10.0] for i in range(7)]
    )

    assert r1r.release(shooter, ball, be.HAND_REACH) == be.release_frame(shooter, ball) == 5
    assert r1r.release(shooter, ball, 0.15) is None
    assert r1r.release(shooter, ball, 0.0) is None
