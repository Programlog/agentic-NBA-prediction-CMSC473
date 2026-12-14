"""Unit tests for pure helpers in scripts/h1_box_error_round.py."""

import numpy as np
import pandas as pd

from scripts import h1_box_error_round as ber


def _clip_with_rise(shooter_traj, ball_traj, extra_players=None):
    clip = {
        "p1": {"jersey_color": "white", "trajectory": shooter_traj},
        "ball": {"trajectory": ball_traj},
    }
    if extra_players:
        clip.update(extra_players)
    return clip


def test_release_g1_requires_ball_to_clear_box_top():
    shooter = np.array([[100.0, 200.0, 40.0, 100.0]] * 12)
    # Ball rises 0.35 bh from y=250 -> y=215: passes normal release, fails G1 (never < y=200).
    ball_low = np.array(
        [[110.0, 250.0, 10.0, 10.0]] * 5 + [[110.0, 250.0 - 9.0 * i, 10.0, 10.0] for i in range(7)]
    )
    assert ber.release_g1(shooter, ball_low) is None

    # Ball rises from y=220 -> y=160 (< 200): passes G1 at last held frame (7).
    ball_high = np.array(
        [[110.0, 220.0, 10.0, 10.0]] * 5 + [[110.0, 220.0 - 10.0 * i, 10.0, 10.0] for i in range(7)]
    )
    assert ber.release_g1(shooter, ball_high) == 7


def test_iou_and_duplicates_detect_overlapping_opponent_boxes():
    assert ber.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert ber.iou([0, 0, 10, 10], [20, 20, 10, 10]) == 0.0

    shooter_traj = [[100.0, 200.0, 40.0, 100.0]] * 15
    ball_traj = [[110.0, 220.0, 10.0, 10.0]] * 10 + [
        [110.0, 220.0 - 15.0 * i, 10.0, 10.0] for i in range(5)
    ]
    clip = _clip_with_rise(
        shooter_traj,
        ball_traj,
        extra_players={
            "dup_opp": {"jersey_color": "blue", "trajectory": [[102.0, 202.0, 40.0, 100.0]] * 15},
            "far_opp": {"jersey_color": "blue", "trajectory": [[300.0, 200.0, 40.0, 100.0]] * 15},
            "teammate": {"jersey_color": "white", "trajectory": [[102.0, 202.0, 40.0, 100.0]] * 15},
        },
    )
    assert ber.duplicates(clip, "p1") == ["dup_opp"]


def test_bad_scale_and_make_features_g3_blank_corrupted_boxes():
    # Box height is 40 px (< MIN_PX = 50), so G3 flags bad scale and blanks box features.
    shooter_traj = [[100.0, 200.0, 40.0, 40.0]] * 25
    ball_traj = [[110.0, 210.0, 10.0, 10.0]] * 16 + [
        [110.0, 210.0 - 8.0 * i, 10.0, 10.0] for i in range(9)
    ]
    clip = _clip_with_rise(shooter_traj, ball_traj)
    assert ber.bad_scale(clip, "p1", 16) is True  # height 40 < MIN_PX (50)

    fn = ber.make_features(g2=False, g3=True)
    out = fn(clip, "p1")
    assert out["box_status"] == "ok"
    assert np.isnan(out["release_height_bh"])


def test_better_compares_common_shots_against_one_se():
    rows = []
    for g in range(6):
        for s in range(4):
            sid = f"s_{g}_{s}"
            y = s % 2
            rows.append(
                {
                    "shot_id": sid,
                    "game_id": f"g{g}",
                    "cohort": "c",
                    "split": "cv",
                    "model": "xgboost_boxes",
                    "y_true": y,
                    "p_make": 0.5,
                }
            )
    old = pd.DataFrame(rows)
    new = old.copy()
    p_good = np.where(new["game_id"].isin(["g0", "g1", "g2"]), 0.95, 0.80)
    new["p_make"] = np.where(new["y_true"] == 1, p_good, 1.0 - p_good)
    comp, se, improved = ber.better(new, old)
    assert comp["brier_delta_candidate_minus_baseline"] < 0
    assert se > 0
    assert improved is True
