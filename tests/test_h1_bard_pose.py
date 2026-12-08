"""Unit tests for H1 broadcast-video pose extraction and shot-event linking.

Checks pose-feature consistency, defender identification, release detection,
coarse ball-motion scanning, reproducible processing order, and clip coverage
using synthetic detections and shot-event records.

Usage:
    uv run --all-extras python -m pytest tests/test_h1_bard_pose.py -q
"""

import numpy as np
import pandas as pd

from scripts import h1_bard_pose as bp
from scripts import h1_bard_pose_colab as colab
from scripts import h1_pose_round as pose_round


def _person(kp, box=(0, 0, 100, 300), lab=(100, 128, 128)):
    return {"box": list(box), "kp": np.asarray(kp, dtype=float).tolist(), "lab": list(lab)}


def _standing(dx=0.0, dy=0.0, wrist_up=True):
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    pts = {
        5: (40, 100),
        6: (60, 100),
        7: (35, 70),
        8: (65, 130),
        9: (35, 40) if wrist_up else (35, 160),
        10: (65, 160),
        11: (42, 180),
        12: (58, 180),
        13: (42, 240),
        14: (58, 240),
        15: (42, 300),
        16: (58, 300),
    }
    for i, (x, y) in pts.items():
        kp[i, :2] = (x + dx, y + dy)
    return kp


def test_pose_features_match_pose_round():
    rng = np.random.default_rng(0)
    for _ in range(50):
        kp = np.column_stack([rng.uniform(0, 500, (17, 2)), rng.uniform(0, 1, 17)])
        a, b = colab.pose_features(kp.tolist()), pose_round.pose_features(kp.tolist())
        for name in colab.POSE:
            assert np.isclose(a[name], b[name], equal_nan=True)


def test_defence_features_use_torso_units_and_colour():
    shooter = _person(_standing())
    torso = 80.0  # shoulder mid y 100 to hip mid y 180
    near = _person(_standing(dx=60), lab=(200, 128, 128))  # other team, 0.75 torso away
    mate = _person(_standing(dx=30), lab=(105, 128, 128))  # same colour: teammate
    far = _person(_standing(dx=400, wrist_up=True), lab=(200, 128, 128))
    out = colab.defence_features(shooter, [near, mate, far])
    assert np.isclose(out["def_nearest_torso"], 60 / torso)
    assert out["def_within_1_torso"] == 1
    assert out["def_hand_above_shoulder"] == 1  # near defender's wrist at y 40 < 100
    low = _person(_standing(dx=60, wrist_up=False), lab=(200, 128, 128))
    assert colab.defence_features(shooter, [low, far])["def_hand_above_shoulder"] == 0
    none = colab.defence_features(shooter, [mate])
    assert np.isnan(none["def_nearest_torso"]) and none["def_within_1_torso"] == 0


def _det(ball_xy, kp, width=20):
    x, y = ball_xy
    return {
        "people": [{"box": [0, 0, 100, 300], "kp": kp.tolist()}],
        "ball": [x - width / 2, y - width / 2, x + width / 2, y + width / 2, 0.9],
    }


def test_release_scan_first_confirmed_with_two_frame_lookahead():
    kp = _standing()
    held = _det((35, 40), kp)  # ball on the raised wrist
    flight = [_det((35, 40 - 30 * k), kp) for k in (1, 2, 3, 4)]  # rising, above shoulders
    scan = colab.ReleaseScan()
    fed = 0
    for det in [held, held, *flight]:
        fed += 1
        if scan.feed(det):
            break
    assert scan.release[0] == 2  # first frame the ball left the hand
    assert fed - 1 - scan.release[0] == colab.LOOKAHEAD  # no frame beyond r + 2 was fed


def test_release_scan_rejects_ball_below_shoulders():
    kp = _standing(wrist_up=False)
    held = _det((35, 160), kp)
    low = [_det((35 + 40 * k, 170), kp) for k in (1, 2, 3, 4)]  # a pass at waist height
    scan = colab.ReleaseScan()
    assert not any(scan.feed(d) for d in [held, *low])


def test_processing_order_is_seeded_and_capped():
    rows = pd.DataFrame(
        {
            "shot_id": [f"nba:g{g}:{i}" for g in range(3) for i in range(100)],
            "GAME_ID": [f"g{g}" for g in range(3) for _ in range(100)],
        }
    )
    a, b = bp.processing_order(rows), bp.processing_order(rows.sample(frac=1, random_state=1))
    assert a.shot_id.tolist() == b.shot_id.tolist()  # input order does not matter
    assert a.groupby("GAME_ID").size().max() == bp.PER_GAME_CAP
    assert a.seq.tolist() == list(range(len(a)))


def test_link_game_direct_next_event_and_coverage():
    plays = pd.DataFrame(
        {
            "actionId": range(1, 9),
            "actionNumber": [10, 11, 12, 13, 14, 20, 21, 22],
            "period": [1, 1, 1, 1, 1, 1, 1, 2],
            "clock": [
                "PT10M00.00S",
                "PT09M58.00S",
                "PT09M00.00S",
                "PT08M58.00S",
                "PT08M57.00S",
                "PT07M00.00S",
                "PT06M30.00S",
                "PT11M00.00S",
            ],
        }
    )
    shots = pd.DataFrame(
        {
            "shot_id": ["s10", "s12", "s20", "s21"],
            "GAME_EVENT_ID": [10, 12, 20, 21],
            "PERIOD": [1, 1, 1, 1],
            "MINUTES_REMAINING": [10, 9, 7, 6],
            "SECONDS_REMAINING": [0, 0, 0, 30],
            "ACTION_TYPE": ["Jump Shot", "Layup Shot", "Pullup Jump Shot", "Jump Shot"],
        }
    )
    clips = pd.DataFrame({"anchor_event": [10, 14, 22], "clip_id": ["c10", "c14", "c22"]})
    out = bp.link_game(shots, plays, clips).set_index("shot_id")
    assert out.loc["s10", "link"] == "direct"
    assert out.loc["s12", "link"] == "next_event" and out.loc["s12", "link_steps"] == 2
    assert out.loc["s20", "link"] == "none"  # 21 has no clip; 22 is in the next period
    assert out.loc["s21", "link"] == "none"
    assert not out.loc["s10", "covers_earlier_fga"]  # s12 is 60 s later
    assert out.loc["s12", "jump"] == False  # noqa: E712


def test_coverage_counts_only_earlier_fga_within_window():
    plays = pd.DataFrame(
        {
            "actionId": [1, 2, 3, 4],
            "actionNumber": [10, 11, 12, 13],
            "period": [1, 1, 1, 1],
            "clock": ["PT10M00.00S", "PT09M55.00S", "PT09M54.00S", "PT09M30.00S"],
        }
    )
    shots = pd.DataFrame(
        {
            "shot_id": ["a", "b", "c"],
            "GAME_EVENT_ID": [10, 11, 13],
            "PERIOD": [1, 1, 1],
            "MINUTES_REMAINING": [10, 9, 9],
            "SECONDS_REMAINING": [0, 55, 30],
            "ACTION_TYPE": ["Jump Shot"] * 3,
        }
    )
    clips = pd.DataFrame({"anchor_event": [10, 11, 13], "clip_id": ["ca", "cb", "cc"]})
    out = bp.link_game(shots, plays, clips).set_index("shot_id")
    assert not out.loc["a", "covers_earlier_fga"]  # b comes after a: does not exclude a
    assert out.loc["b", "covers_earlier_fga"]  # a is 5 s earlier
    assert not out.loc["c", "covers_earlier_fga"]  # b is 25 s earlier, outside 12.5 s


def test_coarse_scan_fires_on_a_rising_ball_only():
    def ball(x, y, w=12):
        return [x - w / 2, y - w / 2, x + w / 2, y + w / 2, 0.5]

    scan = colab.CoarseScan()
    assert not scan.feed(ball(100, 300))
    assert not scan.feed(ball(104, 305))  # falling / flat: no
    assert not scan.feed(None)
    assert not scan.feed(ball(100, 280))  # previous frame had no ball
    assert scan.feed(ball(102, 262))  # rose 18 px >= one width (12)
    jump = colab.CoarseScan()
    jump.feed(ball(100, 300))
    assert not jump.feed(ball(400, 200))  # a different object far away
