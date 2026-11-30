"""Experiment 11: supervised models with and without prior-season skill.

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/11_player_skill_retrieval/fit_supervised.py --split validation
    ... --split test --final

Experiment 10's design (H1 D0 settings, no shot-chart fields), fit on the 6,442 training shots,
six seeds averaged:
  constant, xgboost_cv (10's XGBoost + CV, refit), xgboost_cv_ps (+ the 4 prior-season features),
  logistic_regression_cv_ps.
Before scoring, the refit xgboost_cv must reproduce experiment 10's saved predictions for 10's own
validation and test selections, or this stops. Writes results/supervised_<split>_predictions.csv
and results/supervised_<split>_timing.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from shared import TEN, local  # noqa: E402

from nba_shots import models  # noqa: E402
from nba_shots.common import BOX_FEATURES, EXTRA_FEATURES, load_config  # noqa: E402

ps = local("player_skill")
features = local("features")

COHORT = Path("data/processed/basketevent_cohort_rebuild")
SEEDS = [42, 1, 2, 3, 4, 5]
TRAINING_SHOTS = 6442
# name: (estimator kind in models.make_pipeline, config, feature set kind)
MODELS = {
    "constant": ("constant", features.SUPERVISED_CONFIG, None),
    "xgboost_cv": ("xgboost_boxes", features.SUPERVISED_CONFIG, "boxes"),
    "xgboost_cv_ps": ("xgboost_boxes", features.SUPERVISED_CONFIG_PS, "boxes"),
    "logistic_regression_cv_ps": ("logistic_regression", features.SUPERVISED_CONFIG_PS, "boxes"),
}


def allow_prior_season() -> None:
    """Let models.feature_columns accept the ps columns in this process only (opt-in)."""
    EXTRA_FEATURES["boxes"] = EXTRA_FEATURES["boxes"] | features.PS
    models.ALLOWED_FEATURES = models.ALLOWED_FEATURES | features.PS


def config(raw: dict) -> dict:
    """load_config on 10's config, then this model's extra features (load_config's allowlist
    does not know the ps columns, which stay opt-in to experiment 11)."""
    path = HERE / "results" / "_config.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(features.SUPERVISED_CONFIG, indent=2))
    try:
        return {**load_config(path), "extra_features": list(raw["extra_features"])}
    finally:
        path.unlink()


def cohort() -> pd.DataFrame:
    shots = pd.read_parquet(COHORT / "shots.parquet")
    shots["player_id"] = shots.player_id.astype(str)
    boxes = pd.read_parquet(COHORT / "box_features.parquet")[["shot_id", *sorted(BOX_FEATURES)]]
    shots = shots.merge(boxes, on="shot_id", how="left", validate="one_to_one")
    table, league, k = ps.load()
    extra = ps.shot_features(shots, table, league, k).drop(columns="ps_has_prior_season")
    shots = shots.merge(extra, on="shot_id", how="left", validate="one_to_one")
    models.validate_splits(shots)
    return models.select_shots(shots, config(features.SUPERVISED_CONFIG))


def fit_all(shots: pd.DataFrame) -> tuple[dict, dict]:
    allow_prior_season()
    train = shots.loc[shots.split.eq("train")]
    if len(train) != TRAINING_SHOTS:
        raise ValueError("Models must be fit on the 6,442 H1 training shots only")
    fitted, seconds = {}, {}
    for name, (kind, raw, extra) in MODELS.items():
        for seed in SEEDS:
            cfg = {**config(raw), "seed": seed}
            numeric, categorical = models.feature_columns(cfg, extra)
            cols = numeric + categorical
            expected = features.FEATURES["ps"] if "ps" in name else features.BASE
            if name != "constant" and set(cols) != set(expected):
                raise ValueError(f"{name} would use {sorted(cols)}")
            tick = time.perf_counter()
            pipe = models.make_pipeline(kind, cfg, extra).fit(train[cols], train.y_true)
            seconds.setdefault(name, []).append(time.perf_counter() - tick)
            fitted[(name, seed)] = (pipe, cols)
    return fitted, seconds


def predict(fitted: dict, rows: pd.DataFrame, split: str) -> tuple[pd.DataFrame, dict]:
    frames, seconds = [], {}
    # Seed-major order, as experiment 10 averaged: the float32 sums then match it exactly.
    order = sorted(fitted, key=lambda key: (SEEDS.index(key[1]), list(MODELS).index(key[0])))
    for name, seed in order:
        pipe, cols = fitted[(name, seed)]
        tick = time.perf_counter()
        # float64 before averaging, as in 10 (whose mixed-model frame was float64).
        p = pipe.predict_proba(rows[cols])[:, 1].astype(float)
        seconds.setdefault(name, []).append((time.perf_counter() - tick) / len(rows))
        frames.append(
            pd.DataFrame(
                {
                    "shot_id": rows.shot_id,
                    "game_id": rows.game_id.astype(str),
                    "cohort": rows.cohort,
                    "split": split,
                    "model": name,
                    "y_true": rows.y_true,
                    "p_make": p,
                }
            )
        )
    keys = ["shot_id", "game_id", "cohort", "split", "model", "y_true"]
    return pd.concat(frames).groupby(keys, as_index=False, sort=False)["p_make"].mean(), seconds


def check_against_ten(fitted: dict, shots: pd.DataFrame) -> dict:
    """The refit xgboost_cv must reproduce 10's saved xgboost_boxes predictions."""
    result = {}
    for split in ("validation", "test"):
        saved = pd.read_csv(
            TEN / "results" / f"supervised_{split}_predictions.csv", dtype={"shot_id": str}
        )
        saved = saved[saved.model.eq("xgboost_boxes")].set_index("shot_id").p_make
        rows = shots.set_index("shot_id").loc[saved.index].reset_index()
        mine, _ = predict({k: v for k, v in fitted.items() if k[0] == "xgboost_cv"}, rows, split)
        diff = float(np.abs(mine.set_index("shot_id").p_make.loc[saved.index] - saved).max())
        result[split] = {"shots": len(saved), "max_abs_difference": diff}
        if diff > 1e-9:
            raise ValueError(f"xgboost_cv does not reproduce experiment 10 ({split}): {diff}")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="required for --split test")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final")

    shots = cohort()
    fitted, fit_seconds = fit_all(shots)
    reproduction = check_against_ten(fitted, shots)
    selection = pd.read_csv(HERE / f"selection_{args.split}.csv", dtype=str)
    rows = selection[["shot_id"]].merge(shots, on="shot_id", validate="one_to_one")
    if len(rows) != len(selection) or not rows.split.eq(args.split).all():
        raise ValueError("Selected shots are not all in the requested split")
    mean, predict_seconds = predict(fitted, rows, args.split)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    mean.to_csv(out / f"supervised_{args.split}_predictions.csv", index=False)
    timing = {
        "reproduces_experiment_10_xgboost_cv": reproduction,
        **{
            name: {
                "features": sorted(fitted[(name, 42)][1]),
                "fit_seconds_per_seed_mean": float(np.mean(fit_seconds[name])),
                "predict_seconds_per_shot": float(np.mean(predict_seconds[name])),
                "seeds": SEEDS,
                "hardware": "laptop CPU (Intel i5-8250U), single process",
            }
            for name in MODELS
        },
    }
    (out / f"supervised_{args.split}_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print("reproduces experiment 10:", reproduction)
    print(((mean.p_make - mean.y_true) ** 2).groupby(mean.model).mean().round(4))


if __name__ == "__main__":
    main()
