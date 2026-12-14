"""Unit tests for E1/E2/E3 feature logic and reporting in scripts/h1_round1.py."""

import numpy as np
import pandas as pd

from scripts import h1_round1 as r1


def test_release_e1_enforces_stricter_top_margin():
    shooter = np.array([[100.0, 200.0, 40.0, 100.0]] * 12)
    # Ball center at y=180 is 0.20 bh above shooter top (200); rejected by TOP=0.15.
    ball_too_high = np.array(
        [[110.0, 180.0, 10.0, 10.0]] * 5 + [[110.0, 180.0 - 10.0 * i, 10.0, 10.0] for i in range(7)]
    )
    assert r1.release_e1(shooter, ball_too_high) is None

    # Ball center at y=195 is 0.05 bh above top (< 0.15) and rises -> detected at frame 6.
    ball_valid = np.array(
        [[110.0, 195.0, 10.0, 10.0]] * 5 + [[110.0, 195.0 - 10.0 * i, 10.0, 10.0] for i in range(7)]
    )
    assert r1.release_e1(shooter, ball_valid) == 6


def test_features_e2_uses_median_over_release_neighbors():
    shooter_traj = [[100.0, 200.0, 40.0, 100.0]] * 25
    # Ball rises smoothly across release and its immediate neighbors.
    ball_traj = (
        [[110.0, 205.0, 10.0, 10.0]] * 15
        + [
            [110.0, 195.0, 10.0, 10.0],
            [110.0, 185.0, 10.0, 10.0],
            [110.0, 170.0, 10.0, 10.0],
            [110.0, 155.0, 10.0, 10.0],
            [110.0, 140.0, 10.0, 10.0],
        ]
        + [[110.0, 125.0, 10.0, 10.0]] * 5
    )
    clip = {
        "p1": {"jersey_color": "white", "trajectory": shooter_traj},
        "ball": {"trajectory": ball_traj},
    }
    out = r1.features_e2(clip, "p1")
    assert out["box_status"] == "ok"
    assert np.isfinite(out["release_height_bh"])


def test_add_player_relative_excludes_same_day_and_requires_five_prior_shots(tmp_path):
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    shots = pd.DataFrame(
        {
            "shot_id": [f"s{i}" for i in range(7)],
            "player_id": ["p1"] * 7,
            "game_date": ["2025-11-01"] * 5 + ["2025-11-02"] * 2,
        }
    )
    boxes = pd.DataFrame(
        {"shot_id": [f"s{i}" for i in range(7)], "release_height_bh": [1.0] * 5 + [1.4, 1.6]}
    )
    shots.to_parquet(cohort / "shots.parquet", index=False)
    boxes.to_parquet(cohort / "box_features.parquet", index=False)

    out_path = r1.add_player_relative(cohort)
    out = pd.read_parquet(out_path).set_index("shot_id")
    assert out.loc["s0":"s4", r1.NEW].isna().all()
    assert np.isclose(out.loc["s5", r1.NEW], 0.4)
    assert np.isclose(out.loc["s6", r1.NEW], 0.6)


def test_record_appends_summary_row():
    r1.summary.clear()
    h1 = {
        "n_shots": 10,
        "brier_delta_candidate_minus_baseline": -0.002,
        "brier_delta_95pct_interval": [-0.004, -0.0005],
    }
    r1.record("D0", h1)
    assert len(r1.summary) == 1
    assert r1.summary[0]["step"] == "D0"
    r1.summary.clear()
