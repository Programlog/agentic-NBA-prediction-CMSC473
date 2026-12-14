"""Unit tests for pure aggregation and comparison helpers in scripts/h1_box_error_seeds.py."""

import pandas as pd
import pytest

from scripts import h1_box_error_seeds as bes


def _seed_predictions(p_base: float, p_box_offset: float) -> pd.DataFrame:
    rows = []
    for g in range(4):
        for s in range(2):
            sid = f"s_{g}_{s}"
            y = s
            for model, p in [
                ("xgboost", p_base),
                (
                    "xgboost_boxes",
                    max(0.0, min(1.0, p_base + (p_box_offset if y == 1 else -p_box_offset))),
                ),
            ]:
                rows.append(
                    {
                        "shot_id": sid,
                        "game_id": f"g{g}",
                        "cohort": "c",
                        "split": "cv",
                        "model": model,
                        "y_true": y,
                        "p_make": p,
                        "status": "ok",
                    }
                )
    return pd.DataFrame(rows)


def test_average_computes_per_shot_mean_across_seeds():
    s1 = _seed_predictions(0.4, 0.1)
    s2 = _seed_predictions(0.6, 0.1)
    avg = bes.average([s1, s2])
    xgb = avg.loc[avg["model"].eq("xgboost"), "p_make"]
    assert xgb.tolist() == pytest.approx([0.5] * len(xgb))


def test_gain_and_h1_return_expected_signs_and_tuples():
    old = _seed_predictions(0.5, 0.0)
    new = _seed_predictions(0.5, 0.25)
    g, lo, hi, se = bes.gain(new, old)
    assert g > 0
    assert lo <= g <= hi
    assert se >= 0

    delta, dlo, dhi = bes.h1(new)
    assert delta < 0
    assert dlo <= delta <= dhi
