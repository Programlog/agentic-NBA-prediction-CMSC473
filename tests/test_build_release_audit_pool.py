"""Unit tests for the pure helpers of scripts/build_release_audit_pool.py.

No network, video or frozen data is used.
"""

import pytest

from scripts import build_release_audit_pool as pool


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Nikola Jokić", "nikolajokic"),
        ("Shai Gilgeous-Alexander", "shaigilgeousalexander"),
        ("De'Aaron Fox Jr.", "deaaronfoxjr"),
        (None, "none"),
    ],
)
def test_normalize_name_strips_accents_case_and_punctuation(raw, expected):
    assert pool.normalize_name(raw) == expected
