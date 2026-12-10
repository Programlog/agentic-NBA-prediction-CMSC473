"""Unit tests for the clip sampling and placeholder fingerprint in scripts/h1_bard_feasibility.py.

The script imports its sibling ``h1_nsva_pose`` by bare name (it is run as a file), so the
scripts folder is put on ``sys.path`` before importing it.
"""

import hashlib
import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def feasibility():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("scripts.h1_bard_feasibility")
    finally:
        sys.path.remove(str(SCRIPTS))


def test_sample_draws_ten_shot_clips_reproducibly(feasibility):
    table = pd.DataFrame({"clip_id": [f"c{i:02}" for i in range(30)], "n_shots": [0, 1] * 15})
    first = feasibility.sample(table)
    assert first == feasibility.sample(table)
    assert len(first) == 10 and first == sorted(first)
    assert set(first) <= set(table.loc[table.n_shots > 0, "clip_id"])


def test_fingerprint_flags_placeholder_by_size(feasibility, tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0" * feasibility.PLACEHOLDER_BYTES)
    assert feasibility.fingerprint(clip)["placeholder"] is True


def test_fingerprint_reports_bytes_and_md5_for_real_clip(feasibility, tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"real video bytes")
    result = feasibility.fingerprint(clip)
    assert result == {
        "bytes": 16,
        "md5": hashlib.md5(b"real video bytes").hexdigest(),
        "placeholder": False,
    }
