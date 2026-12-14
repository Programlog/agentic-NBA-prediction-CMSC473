"""Unit tests for round-2 posture features and comparison helpers in scripts/h1_round2.py."""

import numpy as np
import pandas as pd

from scripts import h1_round2 as r2


def test_features_r2_computes_extension_peak_delta_and_lean():
    # Shooter rises to peak at frame 14 and extends to 130 px at release (frame 16).
    shooter_traj = []
    for k in range(25):
        if k == 14:
            shooter_traj.append([100.0, 175.0, 40.0, 110.0])  # feet_y = 285 (peak)
        elif k == 16:
            shooter_traj.append([100.0, 160.0, 40.0, 130.0])  # feet_y = 290, extension = 1.3
        else:
            shooter_traj.append([100.0, 200.0, 40.0, 100.0])  # feet_y = 300, h = 100
    ball_traj = [[110.0, 180.0, 10.0, 10.0]] * 17 + [
        [110.0 + 10.0 * i, 180.0 - 15.0 * i, 10.0, 10.0] for i in range(1, 9)
    ]
    clip = {
        "p1": {"jersey_color": "white", "trajectory": shooter_traj},
        "ball": {"trajectory": ball_traj},
    }
    out = r2.features_r2(clip, "p1")
    assert out["box_status"] == "ok"
    assert np.isclose(out[r2.F1], 1.3)
    assert np.isclose(out[r2.F2], (16 - 14) / r2.be.FPS)
    assert np.isfinite(out[r2.F3])


def test_better_and_record_track_round2_gains():
    r2.rows.clear()
    rows = []
    for g in range(6):
        for s in range(4):
            y = s % 2
            rows.append(
                {
                    "shot_id": f"s_{g}_{s}",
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
    new["p_make"] = np.where(new["y_true"] == 1, 0.9, 0.1)
    vs, se, ok = r2.better(new, old)
    assert ok is True
    r2.record("R1", vs, vs=vs, se=se, kept=ok)
    assert len(r2.rows) == 1 and r2.rows[0]["kept"] is True
    r2.rows.clear()
