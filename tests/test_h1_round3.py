"""Exercise H1 round-three tuning, feature quality checks, and split boundaries."""

import numpy as np
import pandas as pd
import pytest

from scripts import h1_round3 as r3


def clip(frames=40, ball_gaps=(), shooter_height=100.0):
    shooter = [[100.0, 100.0, 40.0, shooter_height] for _ in range(frames)]
    ball = [None if i in ball_gaps else [110.0, 110.0, 10.0, 10.0] for i in range(frames)]
    return {
        "p1": {"trajectory": shooter, "event": {"actionType": "Made Shot"}},
        "ball": {"trajectory": ball},
    }


def test_quality_features_use_frames_up_to_release_only():
    r = 30
    full = r3.quality_features(clip(), "p1", r)
    assert full == {
        "q_ball_frames": 1.0,
        "q_shooter_frames": 1.0,
        "q_unit_ratio": 1.0,
        "q_shooter_px": 100.0,
    }
    # Gaps after the release frame must not change anything.
    after = r3.quality_features(clip(ball_gaps=range(r + 1, 40)), "p1", r)
    assert after == full
    before = r3.quality_features(clip(ball_gaps=[r - 1, r - 2]), "p1", r)
    assert before["q_ball_frames"] == pytest.approx(6 / 8)


def test_add_splits_blanks_the_other_shot_value():
    table = pd.DataFrame({"release_height_bh": [1.0, 2.0], "defender_distance_bh": [0.5, 0.7]})
    out = r3.add_splits(table, pd.Series([2, 3]))
    assert out["release_height_bh_2pt"].tolist()[0] == 1.0
    assert np.isnan(out["release_height_bh_2pt"].tolist()[1])
    assert out["defender_distance_bh_3pt"].tolist()[1] == 0.7
    assert np.isnan(out["defender_distance_bh_3pt"].tolist()[0])
    assert table.columns.tolist() == ["release_height_bh", "defender_distance_bh"]


def test_shooter_key_requires_exactly_one_shooter():
    assert r3.shooter_key(clip()) == "p1"
    two = {**clip(), "p2": {"trajectory": [], "event": {"actionType": "Missed Shot"}}}
    with pytest.raises(ValueError):
        r3.shooter_key(two)


def test_round_uses_pre_release_boxes_and_fixed_grid():
    assert not set(r3.BOXES_SEVEN) & r3.POST_RELEASE
    assert len(r3.BOXES_SEVEN) == 7 and len(r3.GRID) == 27
    # Ties go to the earlier, more constrained setting.
    assert r3.GRID[0] == {"max_depth": 2, "min_child_weight": 10, "n_estimators": 100}


def test_final_refuses_a_second_test_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(r3, "REPORT", tmp_path)
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="scored once"):
        r3.final()
