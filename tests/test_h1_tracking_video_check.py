"""Unit tests for scripts/h1_tracking_video_check.py."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from scripts import h1_tracking_video_check as tvc


def test_read_frames_and_sheet_render_expected_grid(tmp_path):
    video_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 120))
    for _ in range(10):
        writer.write(np.full((120, 160, 3), 80, dtype=np.uint8))
    writer.release()

    got = tvc.read_frames(video_path, [0, 5, 8])
    assert set(got) == {0, 5, 8}

    shooter = np.array([[40.0, 20.0, 30.0, 60.0]] * 10)
    grid = tvc.sheet(video_path, shooter, r=8)
    assert grid.shape[1] == tvc.COLS * tvc.TILE
    assert grid.shape[0] % tvc.TILE == 0


def test_sheets_refuses_nonempty_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tvc, "WORK", tmp_path)
    out = tmp_path / "sheets"
    out.mkdir()
    (out / "existing.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        tvc.sheets()


def test_compare_computes_agreement_and_writes_summary(tmp_path, monkeypatch):
    work = tmp_path / "work"
    report = tmp_path / "report"
    work.mkdir()
    report.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tvc, "WORK", work)
    monkeypatch.setattr(tvc, "REPORT", report)

    refs = {
        "S01": {"catch_and_shoot": "yes", "dribbles": "0"},
        "S02": {"catch_and_shoot": "no", "dribbles": "2"},
        "S03": {"catch_and_shoot": "yes", "dribbles": "0"},
        "S04": {"catch_and_shoot": "no", "dribbles": "3+"},
    }
    key = {f"S0{i}": f"shot_{i}" for i in range(1, 5)}
    (report / "references.json").write_text(json.dumps(refs))
    (work / "sealed_key.json").write_text(json.dumps(key))

    artifacts = tmp_path / "artifacts" / "h1_tracking"
    artifacts.mkdir(parents=True)
    pd.DataFrame(
        {
            "shot_id": [f"shot_{i}" for i in range(1, 5)],
            "catch_and_shoot3": [1, 0, 1, 0],
            "box_dribbles3": [0, 2, 0, 3],
            "touch_s3": [0.4, 1.5, 0.3, 2.2],
        }
    ).to_parquet(artifacts / "tracking_safe.parquet", index=False)

    tvc.compare()
    summary = json.loads((report / "summary.json").read_text())
    assert summary["pass"] is True
    assert summary["catch_and_shoot"]["agreement"] == pytest.approx(1.0)
    assert summary["dribbles"]["within_1"] == pytest.approx(1.0)
    assert (report / "comparison.csv").exists()
