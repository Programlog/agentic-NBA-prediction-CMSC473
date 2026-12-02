"""Exercise H1 pose measurements and checks for the paired follow-up analysis."""

import numpy as np
import pandas as pd
import pytest

from scripts import h1_pose_round as pr


def person(conf=0.9):
    """A standing person facing the camera, right arm straight up, legs straight."""
    kp = np.zeros((17, 3))
    kp[:, 2] = conf
    kp[5], kp[6] = [90, 100, conf], [110, 100, conf]  # shoulders
    kp[7], kp[8] = [90, 130, conf], [110, 70, conf]  # left elbow down, right elbow up
    kp[9], kp[10] = [90, 160, conf], [110, 40, conf]  # left wrist down, right wrist up
    kp[11], kp[12] = [92, 150, conf], [108, 150, conf]  # hips, torso = 50
    kp[13], kp[14] = [92, 200, conf], [108, 200, conf]  # knees
    kp[15], kp[16] = [92, 250, conf], [108, 250, conf]  # ankles
    return kp


def test_pose_features_on_a_known_person():
    f = pr.pose_features(person().tolist())
    assert f["pose_elbow_angle"] == pytest.approx(180)  # right arm, the higher wrist
    assert f["pose_wrist_above_shoulder"] == pytest.approx(60 / 50)
    assert f["pose_elbow_above_shoulder"] == pytest.approx(30 / 50)
    assert f["pose_release_height"] == pytest.approx(210 / 50)
    assert f["pose_knee_angle"] == pytest.approx(180)


def test_bent_elbow_and_missing_keypoints():
    kp = person()
    kp[10] = [140, 70, 0.9]  # right wrist level with the elbow, out to the side: 90 degrees
    kp[9, 1] = 200  # left wrist lower still, so the right arm stays the shooting arm
    assert pr.pose_features(kp.tolist())["pose_elbow_angle"] == pytest.approx(90)
    kp[15:17, 2] = 0.1  # ankles not visible
    f = pr.pose_features(kp.tolist())
    assert np.isnan(f["pose_release_height"]) and np.isnan(f["pose_knee_angle"])
    assert all(np.isnan(v) for v in pr.pose_features(None).values())


def test_low_confidence_person_gives_blank_features():
    assert all(np.isnan(v) for v in pr.pose_features(person(conf=0.2).tolist()).values())


def test_bonferroni_interval_is_wider_than_paired_comparison():
    from nba_shots.evaluation import paired_comparison

    rng = np.random.default_rng(0)
    rows = pd.DataFrame(
        {
            "shot_id": [f"s{i}" for i in range(200)],
            "game_id": rng.integers(0, 12, 200).astype(str),
            "y_true": rng.integers(0, 2, 200),
        }
    )
    base = rows.assign(model="base", p_make=rng.uniform(0.2, 0.4, 200))
    cand = rows.assign(model="cand", p_make=rng.uniform(0.2, 0.4, 200))
    both = pd.concat([base, cand])
    ours = pr.models_paired(both)
    ref = paired_comparison(both.assign(cohort="c", split="cv", status="ok"), "base", "cand")
    lo, hi = ref["brier_delta_95pct_interval"]
    assert ours[0] <= lo and ours[1] >= hi  # the 97.5% interval is wider
