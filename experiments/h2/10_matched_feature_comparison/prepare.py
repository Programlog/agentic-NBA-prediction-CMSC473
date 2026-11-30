"""Experiment 10: fixed shot selections and data-integrity checks (shot and game IDs only).

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/10_matched_feature_comparison/prepare.py

Writes next to this file:
  selection_validation.csv  experiment 09's 200 validation shots (so 09's cached cv calls are
                            reused only where the messages are identical)
  selection_test.csv        500 H1 test shots never shown to an LLM (not in 08's or 09's
                            selections), hash sampler, seed 42
  integrity.json            the checks below, with their results

Checks: unique shot IDs; every game in exactly one split; splits in date order; selected shots in
the H1 population and their split; player history equal to a fresh earlier-dates-only
recomputation; the base rates equal to a recomputation from training shots only. Only training
outcomes are read (for the base-rate check) plus outcomes already in the cohort's history columns.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from nba_shots.agents import select_evaluation_rows
from nba_shots.data import add_player_history

HERE = Path(__file__).resolve().parent
H2 = HERE.parent
COHORT = Path("data/processed/basketevent_cohort_rebuild/shots.parquet")
H1_TEST = Path("reports/basketevent_h1_test/test_predictions_seed_mean.csv")
USED = [
    H2 / "08_unified_cv_comparison/results/selection.csv",
    H2 / "09_anchored_multi_agent/selection_test.csv",
]
VALIDATION_FROM_09 = H2 / "09_anchored_multi_agent/selection_validation.csv"
TEST_SHOTS, SEED = 500, 42


def load_09_prepare():
    spec = importlib.util.spec_from_file_location(
        "prepare09", H2 / "09_anchored_multi_agent/prepare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def integrity(shots: pd.DataFrame, population: pd.DataFrame, selections: dict) -> dict:
    checks = {}
    checks["unique_shot_ids"] = bool(not shots.shot_id.duplicated().any())
    checks["each_game_in_one_split"] = bool(shots.groupby("game_id").split.nunique().max() == 1)
    dates = shots.groupby("split").game_date.agg(["min", "max"])
    checks["splits_in_date_order"] = bool(
        dates.loc["train", "max"] < dates.loc["validation", "min"]
        and dates.loc["validation", "max"] < dates.loc["test", "min"]
    )
    for split, sel in selections.items():
        rows = population.set_index("shot_id").reindex(sel.shot_id)
        checks[f"{split}_in_h1_population"] = bool(rows.split.notna().all())
        checks[f"{split}_all_in_split"] = bool(rows.split.eq(split).all())
        checks[f"{split}_games_match"] = bool(
            (rows.game_id.to_numpy() == sel.game_id.to_numpy()).all()
        )
    fresh = add_player_history(
        shots.drop(columns=["player_prior_attempts", "player_prior_make_rate"])
    )
    fresh = fresh.set_index("shot_id").loc[shots.shot_id]
    checks["player_history_earlier_dates_only"] = bool(
        np.array_equal(
            fresh.player_prior_attempts.to_numpy(), shots.player_prior_attempts.to_numpy()
        )
        and np.allclose(
            fresh.player_prior_make_rate.to_numpy(), shots.player_prior_make_rate.to_numpy()
        )
    )
    prep09 = load_09_prepare()
    train = population.loc[population.split.eq("train")]
    stored = json.loads((H2 / "09_anchored_multi_agent/base_rates.json").read_text())
    checks["base_rates_from_training_only"] = prep09.base_rates(train) == stored
    overlap = set(selections["test"].shot_id) & set().union(
        *(set(pd.read_csv(p, dtype=str).shot_id) for p in USED)
    )
    checks["test_shots_never_shown_to_an_llm"] = not overlap
    return checks


def main() -> None:
    shots = pd.read_parquet(COHORT)
    population = shots.loc[shots.shot_family.eq("jump") & ~shots.blocked.astype(bool)]

    shutil.copyfile(VALIDATION_FROM_09, HERE / "selection_validation.csv")
    validation = pd.read_csv(HERE / "selection_validation.csv", dtype=str)

    eligible = set(pd.read_csv(H1_TEST, dtype={"shot_id": str}).shot_id)
    used = set().union(*(set(pd.read_csv(p, dtype=str).shot_id) for p in USED))
    rows = population.loc[population.split.eq("test") & population.shot_id.isin(eligible)]
    if len(rows) != len(eligible):
        raise ValueError("The H1 test population does not match the saved H1 predictions")
    fresh = rows.loc[~rows.shot_id.isin(used)]
    test = select_evaluation_rows(fresh, "test", TEST_SHOTS, seed=SEED)
    test[["shot_id", "game_id"]].to_csv(HERE / "selection_test.csv", index=False)
    test = pd.read_csv(HERE / "selection_test.csv", dtype=str)

    checks = integrity(shots, population, {"validation": validation, "test": test})
    report = {
        "h1_test_shots": len(rows),
        "shown_to_an_llm_in_08_or_09": len(rows) - len(fresh),
        "fresh_test_shots_available": len(fresh),
        "validation": {"shots": len(validation), "games": int(validation.game_id.nunique())},
        "test": {"shots": len(test), "games": int(test.game_id.nunique())},
        "checks": checks,
    }
    (HERE / "integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("An integrity check failed")


if __name__ == "__main__":
    main()
