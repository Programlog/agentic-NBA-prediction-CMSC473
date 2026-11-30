"""Experiment 11: shot selections and integrity checks (shot and game IDs; no outcomes read).

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/11_player_skill_retrieval/prepare.py

Writes next to this file:
  selection_validation.csv  experiment 09/10's 200 validation shots (pipeline check only)
  selection_test.csv        every H1 test shot not in 08's, 09's or 10's selections (446 expected)
  integrity.json            the checks below and prior-season coverage of each selection
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
H2 = HERE.parent
sys.path.insert(0, str(HERE))

import player_skill as ps  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild/shots.parquet")
H1_TEST = Path("reports/basketevent_h1_test/test_predictions_seed_mean.csv")
EARLIER = {
    "08": H2 / "08_unified_cv_comparison/results/selection.csv",
    "09_test": H2 / "09_anchored_multi_agent/selection_test.csv",
    "09_validation": H2 / "09_anchored_multi_agent/selection_validation.csv",
    "10_test": H2 / "10_matched_feature_comparison/selection_test.csv",
    "10_validation": H2 / "10_matched_feature_comparison/selection_validation.csv",
}
VALIDATION_FROM_10 = EARLIER["10_validation"]
EXPECTED_TEST = 446


def fresh_test_ids() -> list[str]:
    """H1 test shot IDs minus every shot an earlier experiment (08-10) selected."""
    h1 = set(pd.read_csv(H1_TEST, dtype={"shot_id": str}).shot_id)
    used = set().union(*(set(pd.read_csv(p, dtype=str).shot_id) for p in EARLIER.values()))
    return sorted(h1 - used)


def main() -> None:
    shots = pd.read_parquet(COHORT)
    shots["player_id"] = shots.player_id.astype(str)
    population = shots.loc[shots.shot_family.eq("jump") & ~shots.blocked.astype(bool)]

    shutil.copyfile(VALIDATION_FROM_10, HERE / "selection_validation.csv")
    ids = fresh_test_ids()
    test = population.set_index("shot_id").loc[ids, ["game_id"]].reset_index()
    test[["shot_id", "game_id"]].to_csv(HERE / "selection_test.csv", index=False)

    table, league, k = ps.load()
    selections = {
        split: pd.read_csv(HERE / f"selection_{split}.csv", dtype=str)
        for split in ("validation", "test")
    }
    checks, coverage = {}, {}
    for split, sel in selections.items():
        rows = population.set_index("shot_id").reindex(sel.shot_id)
        checks[f"{split}_in_h1_population"] = bool(rows.split.notna().all())
        checks[f"{split}_all_in_split"] = bool(rows.split.eq(split).all())
        checks[f"{split}_games_match"] = bool(
            (rows.game_id.astype(str).to_numpy() == sel.game_id.to_numpy()).all()
        )
        f = ps.shot_features(rows.reset_index(), table, league, k)
        names = rows.player_id.map(table.set_index("player_id").player_name)
        checks[f"{split}_prior_season_features_complete"] = bool(
            f[ps.PS_FEATURES].notna().all().all()
        )
        checks[f"{split}_names_resolved"] = bool(names.notna().all())
        coverage[split] = {
            "shots": len(sel),
            "games": int(sel.game_id.nunique()),
            "players": int(rows.player_id.nunique()),
            "shots_without_prior_season": int((~f.ps_has_prior_season).sum()),
            "players_without_prior_season": int(
                rows.player_id[~f.ps_has_prior_season.to_numpy()].nunique()
            ),
            "shots_with_zero_zone_attempts": int(f.ps_zone_attempts.eq(0).sum()),
            "zone_attempts_buckets": {
                "0": int(f.ps_zone_attempts.eq(0).sum()),
                "1-99": int(f.ps_zone_attempts.between(1, 99).sum()),
                "100+": int(f.ps_zone_attempts.ge(100).sum()),
            },
        }
    test_ids = set(selections["test"].shot_id)
    for name, path in EARLIER.items():
        checks[f"test_disjoint_from_{name}"] = not test_ids & set(
            pd.read_csv(path, dtype=str).shot_id
        )
    checks["test_count_is_446"] = len(test_ids) == EXPECTED_TEST
    checks["validation_is_10s"] = selections["validation"].equals(
        pd.read_csv(VALIDATION_FROM_10, dtype=str)
    )
    report = {"coverage": coverage, "checks": checks}
    (HERE / "integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("An integrity check failed")


if __name__ == "__main__":
    main()
