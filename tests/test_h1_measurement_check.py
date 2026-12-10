"""Unit tests for the pure helpers of scripts/h1_measurement_check.py.

No network, video or frozen data is used.
"""

import numpy as np
import pandas as pd
import pytest

from scripts import h1_measurement_check as measure


def test_measurement_iou_of_identical_disjoint_and_half_overlapping_boxes():
    assert measure.iou([0, 0, 2, 2], [0, 0, 2, 2]) == pytest.approx(1.0)
    assert measure.iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0
    assert measure.iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(2 / 6)


def test_measurement_iou_of_degenerate_boxes_is_zero():
    assert measure.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_spearman_ci_brackets_a_perfect_rank_correlation():
    a = np.arange(30, dtype=float)
    rho, lo, hi = measure.spearman_ci(a, a * 2, reps=50)
    assert rho == pytest.approx(1.0)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_agreement_reports_missing_columns_as_not_run():
    assert measure.agreement(pd.DataFrame({"a": [1]}), "a", "b") == {
        "measured": 0,
        "verdict": "not run",
    }


def test_agreement_is_inconclusive_below_100_shots():
    table = pd.DataFrame({"a": range(50), "b": range(50)})
    assert measure.agreement(table, "a", "b")["verdict"].startswith("inconclusive")


def test_agreement_passes_strong_and_fails_absent_correlation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    strong = pd.DataFrame({"a": x, "b": x + rng.normal(scale=0.1, size=200)})
    noise = pd.DataFrame({"a": x, "b": rng.normal(size=200)})
    assert measure.agreement(strong, "a", "b")["verdict"] == "pass"
    assert measure.agreement(noise, "a", "b")["verdict"] == "fail"
