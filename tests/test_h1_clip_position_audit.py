"""Unit tests for the release-position buckets in scripts/h1_clip_position_audit.py."""

import pandas as pd

from scripts import h1_clip_position_audit as audit


def test_bucket_splits_release_frames_at_20_and_start():
    frames = pd.Series([0, 19, 20, audit.START - 1, audit.START, 500])
    labels = audit.bucket(frames).astype(str).tolist()
    middle = f"20-{audit.START - 1}"
    assert labels == ["r<20", "r<20", middle, middle, f">={audit.START}", f">={audit.START}"]


def test_bucket_keeps_missing_release_frames_missing():
    assert audit.bucket(pd.Series([None], dtype=float)).isna().all()
