"""Experiment 09: base-rate table (training shots only) and the fixed shot selections.

    uv run --frozen --all-extras python experiments/h2/09_anchored_multi_agent/prepare.py

Writes, next to this file:
  base_rates.json          make rates of H1 training jump shots by shot value and distance
  selection_validation.csv 200 H1 validation shots (hash sampler, seed 42)
  selection_test.csv       400 H1 test shots that experiment 08 did not use (same sampler)

Only the training split's outcomes are read (for the base rates). The selections use shot IDs
and game IDs only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nba_shots.agents import select_evaluation_rows

HERE = Path(__file__).resolve().parent
COHORT = Path("data/processed/basketevent_cohort_rebuild/shots.parquet")
H1_PREDICTIONS = {
    "validation": Path("reports/basketevent_h1_test/validation_predictions_seed_mean.csv"),
    "test": Path("reports/basketevent_h1_test/test_predictions_seed_mean.csv"),
}
USED_BY_08 = HERE.parent / "08_unified_cv_comparison/results/selection.csv"
SIZES = {"validation": 200, "test": 400}
SEED = 42

# Groups of features the LLMs see (shot value, shot distance in feet). Chosen so every group has
# at least 300 training shots; the 39 two-pointers from 22+ ft join the 16+ ft group.
CELLS = [
    (2, 0, 9, "2-pointers, 0-9 ft"),
    (2, 10, 15, "2-pointers, 10-15 ft"),
    (2, 16, 99, "2-pointers, 16 ft or more"),
    (3, 0, 24, "3-pointers, up to 24 ft"),
    (3, 25, 27, "3-pointers, 25-27 ft"),
    (3, 28, 99, "3-pointers, 28 ft or more"),
]


def h1_population(shots: pd.DataFrame) -> pd.DataFrame:
    """The H1 population: unblocked jump shots (1,546 test, 1,284 validation shots)."""
    return shots.loc[shots.shot_family.eq("jump") & ~shots.blocked.astype(bool)]


def base_rates(train: pd.DataFrame) -> dict:
    cells = []
    for value, low, high, label in CELLS:
        rows = train.loc[
            train.shot_value.eq(value) & train.shot_distance.between(low, high, inclusive="both")
        ]
        cells.append(
            {
                "shot_value": value,
                "min_ft": low,
                "max_ft": high,
                "label": label,
                "shots": int(len(rows)),
                "make_rate": round(float(rows.y_true.mean()), 3),
            }
        )
    if sum(c["shots"] for c in cells) != len(train):
        raise ValueError("The base-rate groups must cover every training shot exactly once")
    return {
        "source": "H1 training split, unblocked jump shots, basketevent_cohort_rebuild",
        "shots": int(len(train)),
        "make_rate": round(float(train.y_true.mean()), 3),
        "cells": cells,
    }


def main() -> None:
    shots = h1_population(pd.read_parquet(COHORT))
    train = shots.loc[shots.split.eq("train")]
    (HERE / "base_rates.json").write_text(json.dumps(base_rates(train), indent=2) + "\n")

    used = set(pd.read_csv(USED_BY_08, dtype={"shot_id": str}).shot_id)
    for split, size in SIZES.items():
        eligible = set(pd.read_csv(H1_PREDICTIONS[split], dtype={"shot_id": str}).shot_id)
        rows = shots.loc[shots.split.eq(split) & shots.shot_id.isin(eligible)]
        if len(rows) != len(eligible):
            raise ValueError(f"{split}: the H1 population does not match the saved predictions")
        if split == "test":
            rows = rows.loc[~rows.shot_id.isin(used)]  # fresh: never shown to an LLM
        selected = select_evaluation_rows(rows, split, size, seed=SEED)
        selected[["shot_id", "game_id"]].to_csv(HERE / f"selection_{split}.csv", index=False)
        print(f"{split}: {len(selected)} shots in {selected.game_id.nunique()} games")


if __name__ == "__main__":
    main()
