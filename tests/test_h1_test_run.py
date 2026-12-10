"""Unit tests for the pure helpers of scripts/h1_test_run.py.

No network, video or frozen data is used.
"""

import json

import pandas as pd
import pytest

from scripts import h1_test_run as test_run


def test_scores_per_model_brier_auc_and_counts():
    predictions = pd.DataFrame(
        {
            "model": ["m"] * 4,
            "game_id": ["a", "a", "b", "b"],
            "y_true": [0, 1, 0, 1],
            "p_make": [0.2, 0.8, 0.4, 0.6],
        }
    )
    result = test_run.scores(predictions)["m"]
    assert result["brier"] == pytest.approx((0.04 + 0.04 + 0.16 + 0.16) / 4)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert (result["shots"], result["games"]) == (4, 2)


def test_averaged_takes_mean_probability_across_seeds():
    base = {"shot_id": "s", "game_id": "g", "cohort": "c", "split": "test", "model": "m"}
    seeds = [pd.DataFrame([{**base, "y_true": 1, "p_make": p}]) for p in (0.2, 0.4, 0.9)]
    result = test_run.averaged(seeds)
    assert len(result) == 1 and result["p_make"].iloc[0] == pytest.approx(0.5)


def test_scores_output_is_json_serializable():
    predictions = pd.DataFrame(
        {"model": ["m", "m"], "game_id": ["a", "b"], "y_true": [0, 1], "p_make": [0.3, 0.7]}
    )
    json.dumps(test_run.scores(predictions))
