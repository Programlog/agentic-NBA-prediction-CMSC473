"""Experiment 10: supervised models on exactly the LLMs' features (no shot-chart fields).

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/10_matched_feature_comparison/fit_supervised.py --split validation
    ... --split test --final

Fits H1's design D0 (models.train_baselines: constant, logistic regression, XGBoost, and XGBoost
with the box features) on the 152 training games only, for H1's six seeds, using the feature
lists in features.py. Fitting happens once (artifacts/h2_10_supervised/seed_*); each split's
selected shots are then scored and the six seeds' probabilities averaged, as in H1.

An exploratory extra, ``xgboost_boxes_h1_nine``, is the same XGBoost with all nine H1 box features
(including the two computed after release), fit the same way in artifacts/h2_10_supervised_h1nine.

Writes results/supervised_<split>_predictions.csv and results/supervised_<split>_timing.json.
Fit time is measured by train_baselines (fit plus scoring the 1,284 validation shots); prediction
time is measured here on the selected shots, on this laptop's CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from features import BOX_FEATURES, SUPERVISED_CONFIG, supervised_features  # noqa: E402

from nba_shots.common import load_config  # noqa: E402
from nba_shots.models import merge_extra, train_baselines  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild")
FITS = Path("artifacts/h2_10_supervised")
FITS_NINE = Path("artifacts/h2_10_supervised_h1nine")
SEEDS = [42, 1, 2, 3, 4, 5]  # H1's six seeds
MODELS = ["constant", "logistic_regression", "xgboost", "xgboost_boxes"]
NINE = "xgboost_boxes_h1_nine"  # exploratory
CONFIG_PATH = HERE / "supervised_config.json"
TRAINING_SHOTS = 6442


def config(nine: bool = False) -> dict:
    CONFIG_PATH.write_text(json.dumps(SUPERVISED_CONFIG, indent=2) + "\n")
    cfg = load_config(CONFIG_PATH)
    return {**cfg, "extra_features": None} if nine else cfg


def check_inputs(name: str, saved: dict) -> None:
    """The fitted pipeline uses exactly the condition's features, and no box column otherwise."""
    if set(saved["features"]) != supervised_features(name):
        raise ValueError(f"{name} was fit on {sorted(saved['features'])}")
    columns = saved["pipeline"].named_steps["preprocess"].get_feature_names_out()
    box_columns = [c for c in columns if any(f in c for f in BOX_FEATURES)]
    if (name in ("xgboost_boxes", NINE)) != bool(box_columns):
        raise ValueError(f"{name}: unexpected box columns {box_columns}")


def fit_all() -> dict:
    timing = {}
    for root, nine in [(FITS, False), (FITS_NINE, True)]:
        base = config(nine)
        for seed in SEEDS:
            run = root / f"seed_{seed}"
            if not (run / "run.json").exists():
                train_baselines(
                    COHORT / "shots.parquet",
                    run,
                    {**base, "seed": seed},
                    COHORT / "box_features.parquet",
                )
            meta = json.loads((run / "run.json").read_text())
            for name in ["xgboost_boxes"] if nine else MODELS:
                timing.setdefault(NINE if nine else name, []).append(
                    meta["models"][name]["runtime_seconds"]
                )
                if meta["models"][name]["fit_rows"] != TRAINING_SHOTS:
                    raise ValueError("Models must be fit on the 6,442 H1 training shots only")
    return timing


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="required for --split test")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final")

    fit_seconds = fit_all()
    selection = pd.read_csv(HERE / f"selection_{args.split}.csv", dtype=str)
    shots, _ = merge_extra(
        pd.read_parquet(COHORT / "shots.parquet"), COHORT / "box_features.parquet"
    )
    rows = selection[["shot_id"]].merge(shots, on="shot_id", validate="one_to_one")
    if not rows.split.eq(args.split).all():
        raise ValueError("Selected shots are not all in the requested split")

    frames, predict_seconds = [], {}
    jobs = [(name, FITS, name) for name in MODELS] + [(NINE, FITS_NINE, "xgboost_boxes")]
    for seed in SEEDS:
        for name, root, file in jobs:
            saved = joblib.load(root / f"seed_{seed}" / f"{file}.joblib")
            check_inputs(name, saved)
            tick = time.perf_counter()
            p = saved["pipeline"].predict_proba(rows[saved["features"]])[:, 1]
            predict_seconds.setdefault(name, []).append(time.perf_counter() - tick)
            frames.append(
                pd.DataFrame(
                    {
                        "shot_id": rows.shot_id,
                        "game_id": rows.game_id.astype(str),
                        "cohort": rows.cohort,
                        "split": args.split,
                        "model": name,
                        "y_true": rows.y_true,
                        "p_make": p,
                    }
                )
            )
    keys = ["shot_id", "game_id", "cohort", "split", "model", "y_true"]
    mean = pd.concat(frames).groupby(keys, as_index=False, sort=False)["p_make"].mean()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    mean.to_csv(out / f"supervised_{args.split}_predictions.csv", index=False)
    timing = {
        name: {
            "features": sorted(supervised_features(name)),
            "fit_seconds_per_seed_mean": sum(fit_seconds[name]) / len(SEEDS),
            "predict_seconds_per_shot": sum(predict_seconds[name]) / len(SEEDS) / len(rows),
            "seeds": SEEDS,
            "hardware": "laptop CPU (Intel i5-8250U), single process",
        }
        for name in [*MODELS, NINE]
    }
    (out / f"supervised_{args.split}_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(((mean.p_make - mean.y_true) ** 2).groupby(mean.model).mean().round(4))


if __name__ == "__main__":
    main()
