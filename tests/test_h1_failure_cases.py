"""Unit tests for the pure helpers of scripts/h1_failure_cases.py.

No network, video or frozen data is used.
"""

import pandas as pd
import pytest

from scripts import h1_failure_cases as failures


def test_wide_pivots_box_and_base_predictions_per_shot():
    long = pd.DataFrame(
        {
            "shot_id": ["s", "s"],
            "game_id": ["g", "g"],
            "y_true": [1, 1],
            "model": [failures.BOX, failures.BASE],
            "p_make": [0.7, 0.4],
        }
    )
    table = failures.wide(long)
    assert table.columns.tolist() == ["shot_id", "game_id", "y_true", "p_box", "p_base"]
    assert table.iloc[0][["p_box", "p_base"]].tolist() == [0.7, 0.4]


def slice_row(**overrides):
    row = {
        "shot_distance": 12.0,
        "shot_value": 2,
        "low_release": False,
        "box_missing": False,
        "action_type": "Pullup Jump Shot",
    }
    return pd.Series({**row, **overrides})


def test_slice_name_buckets_distance_release_and_shot_type():
    names = failures.slice_name(slice_row())
    assert names == {
        "2 vs 3": "2-pointer",
        "distance": "10-16 ft",
        "release height": "0.9 bh or higher",
        "box features": "all present",
        "shot type": "Pullup",
    }


def test_slice_name_three_pointer_and_other_flags():
    names = failures.slice_name(
        slice_row(shot_value=3, low_release=True, box_missing=True, action_type="Hook Shot")
    )
    assert names["distance"] == "3-pointer"
    assert names["release height"] == "below 0.9 bh"
    assert names["box features"] == "some missing"
    assert names["shot type"] == "other"


@pytest.mark.parametrize(
    ("distance", "action", "bucket", "kind"),
    [
        (5, "Jump Shot", "under 10 ft", "Jump Shot"),
        (18, "Step Back Jump Shot", "16 ft to the line", "Step Back"),
    ],
)
def test_slice_name_other_buckets(distance, action, bucket, kind):
    names = failures.slice_name(slice_row(shot_distance=distance, action_type=action))
    assert (names["distance"], names["shot type"]) == (bucket, kind)
