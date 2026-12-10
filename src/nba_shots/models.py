"""Tabular baselines (constant, logistic regression, XGBoost) plus an extra-feature model.

All preprocessing (median imputation with missing-value indicators, scaling, one-hot encoding)
lives inside each scikit-learn pipeline, so it is fit on training rows only.

Entry points:

- ``train_baselines``: fit on the train split, score validation (``nba-shots train``).
- ``cross_validate``: date-blocked folds over train+validation (``nba-shots cross-validate``).
- ``evaluate_run``: score saved models on validation, or on test with ``final=True``.

Passing a pose or box feature table (``--cv``) adds ``xgboost_cv`` or ``xgboost_boxes``, scored
on exactly the same shots as the other models so comparisons stay paired.

Usage::

    uv run nba-shots train --shots data/processed/kaggle/shots.parquet --output artifacts/run1
    uv run nba-shots cross-validate --shots cohort/shots.parquet --cv cohort/boxes.parquet
        --output artifacts/cv1 --forward
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .common import (
    ALLOWED_FEATURES,
    BOX_FEATURES,
    EXTRA_FEATURES,
    HISTORY_FEATURES,
    SHOT_CHART_FEATURES,
    environment,
    sha256,
    utc_now,
    write_json,
)
from .data import validate_shots
from .evaluation import write_scores


def feature_columns(config: dict, extra: str | None = None) -> tuple[list[str], list[str]]:
    """Return ``(numeric, categorical)`` feature names for a model.

    Args:
        config: Validated configuration (see ``common.load_config``).
        extra: ``None`` for tabular models, or ``"cv"``/``"boxes"`` to append that feature set
            (or the ``extra_features`` subset named in the config).

    Raises ValueError if the result is empty, duplicated or outside the pre-release allowlist.
    """
    numeric = list(config["numeric_features"])
    categorical = list(config["categorical_features"])
    if config["include_player_history"]:
        numeric += sorted(HISTORY_FEATURES)
    if extra:
        chosen = config.get("extra_features") or EXTRA_FEATURES[extra]
        if set(chosen) - EXTRA_FEATURES[extra]:
            raise ValueError(f"extra_features must come from the {extra} set")
        numeric += sorted(chosen)
    features = numeric + categorical
    allowed = ALLOWED_FEATURES | SHOT_CHART_FEATURES | BOX_FEATURES
    if not features or len(set(features)) != len(features) or set(features) - allowed:
        raise ValueError("Features must be unique members of the pre-release allowlist")
    return numeric, categorical


def make_pipeline(model: str, config: dict, extra: str | None = None) -> Pipeline:
    """Build an unfitted preprocessing + estimator pipeline.

    ``model`` is ``constant``, ``logistic_regression``, ``xgboost`` or ``xgboost_<extra>``; any
    other name raises ValueError. Columns not named by ``feature_columns`` are dropped.
    """
    numeric, categorical = feature_columns(config, extra)
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))
    ]
    if model == "logistic_regression":
        numeric_steps.append(("scale", StandardScaler()))
    preprocessing = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        ),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )
    if model == "constant":
        estimator = DummyClassifier(strategy="prior", random_state=config["seed"])
    elif model == "logistic_regression":
        estimator = LogisticRegression(max_iter=2000, random_state=config["seed"])
    elif model == "xgboost" or model.removeprefix("xgboost_") in EXTRA_FEATURES:
        estimator = XGBClassifier(
            **config["xgboost"],
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=config["seed"],
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    return Pipeline([("preprocess", preprocessing), ("model", estimator)])


def validate_splits(shots: pd.DataFrame) -> None:
    """Check that a prepared table has three nonempty, strictly chronological splits.

    No game or date may appear in more than one split. Raises ValueError otherwise.
    """
    validate_shots(shots)
    if "split" not in shots or not shots["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Prepared data must have train/validation/test assignments")
    if set(shots["split"]) != {"train", "validation", "test"}:
        raise ValueError("All three partitions must be nonempty")
    for key in ["game_id", "game_date"]:
        if shots.groupby(key)["split"].nunique().gt(1).any():
            raise ValueError(f"A {key} crosses partition boundaries")
    dates = {
        s: shots.loc[shots["split"].eq(s), "game_date"] for s in ["train", "validation", "test"]
    }
    if not (
        dates["train"].max() < dates["validation"].min()
        and dates["validation"].max() < dates["test"].min()
    ):
        raise ValueError("Splits must be strictly chronological")


def select_shots(shots: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Keep the configured shot families and drop blocked shots if asked, after splitting, so
    games keep their split."""
    families = config.get("shot_families")
    if families:
        if "shot_family" not in shots:
            raise ValueError("shot_families needs a cohort with shot_family; re-run preparation")
        shots = shots.loc[shots["shot_family"].isin(families)]
    if config.get("exclude_blocked"):
        if "blocked" not in shots:
            raise ValueError("exclude_blocked needs a cohort with blocked; re-run preparation")
        shots = shots.loc[~shots["blocked"]]
    return shots


def merge_extra(shots: pd.DataFrame, cv_path: str | Path) -> tuple[pd.DataFrame, str]:
    """Join a pose or box feature table that covers the entire registered cohort."""
    cv = pd.read_parquet(cv_path)
    if "shot_id" not in cv or cv["shot_id"].duplicated().any():
        raise ValueError("CV table requires unique shot IDs")
    if set(shots["shot_id"]) != set(cv["shot_id"]):
        raise ValueError("CV table must cover the entire registered cohort, including failures")
    kind = extra_kind(cv)
    merged = shots.merge(
        cv[["shot_id", *sorted(EXTRA_FEATURES[kind])]],
        on="shot_id",
        how="left",
        validate="one_to_one",
    )
    return merged, kind


def date_folds(shots: pd.DataFrame, folds: int) -> pd.Series:
    """Fold per shot: contiguous blocks of whole dates, so no game or day is split."""
    dates = np.sort(shots["game_date"].unique())
    if folds < 2 or len(dates) < folds:
        raise ValueError("Cross-validation needs at least two folds and a date per fold")
    block = {d: k for k, part in enumerate(np.array_split(dates, folds)) for d in part}
    return shots["game_date"].map(block)


def extra_kind(table: pd.DataFrame) -> str:
    """Which extra feature set (pose or detection boxes) a feature table provides."""
    kinds = [kind for kind, names in EXTRA_FEATURES.items() if names <= set(table)]
    if len(kinds) != 1:
        expected = {kind: sorted(names) for kind, names in EXTRA_FEATURES.items()}
        raise ValueError(f"Feature table must contain exactly one feature set: {expected}")
    return kinds[0]


def prediction_frame(rows: pd.DataFrame, model: str, probabilities) -> pd.DataFrame:
    """Return predictions for ``rows`` in the shared prediction schema (``PREDICTION_COLUMNS``).

    Every row gets ``model``, ``p_make`` and ``status="ok"``.
    """
    result = rows[["shot_id", "game_id", "cohort", "split", "y_true"]].copy()
    result["model"] = model
    result["p_make"] = np.asarray(probabilities, dtype=float)
    result["status"] = "ok"
    return result


def train_baselines(
    shots_path: str | Path, output_dir: str | Path, config: dict, cv_path: str | Path | None = None
) -> list[dict]:
    """Fit every baseline on training shots and score the validation split.

    Writes one ``<model>.joblib`` per model, ``validation_predictions.csv``, metrics and calibration
    plots, and ``run.json`` (config, environment and input hashes) to a new, empty ``output_dir``.
    The test split is never scored here.

    Returns:
        The validation metrics, one dict per model (see ``evaluation.score_predictions``).
    """
    shots_path, output_dir = Path(shots_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Run directory is not empty: {output_dir}; choose a new run")
    output_dir.mkdir(parents=True, exist_ok=True)
    shots = pd.read_parquet(shots_path)
    validate_splits(shots)
    models = ["constant", "logistic_regression", "xgboost"]
    if cv_path:
        shots, kind = merge_extra(shots, cv_path)
        models.append(f"xgboost_{kind}")
    shots = select_shots(shots, config)
    train = shots.loc[shots["split"].eq("train")]
    validation = shots.loc[shots["split"].eq("validation")]
    if train["y_true"].nunique() != 2:
        raise ValueError("Training data must contain both makes and misses")
    started = utc_now()
    metadata = {
        "started_at": started,
        "config": config,
        "environment": environment(),
        "shots_path": str(shots_path.resolve()),
        "shots_sha256": sha256(shots_path),
        "cv_path": str(Path(cv_path).resolve()) if cv_path else None,
        "cv_sha256": sha256(cv_path) if cv_path else None,
        "evaluation_split": "validation",
        "models": {},
    }
    predictions = []
    for name in models:
        tick = time.perf_counter()
        extra = name.removeprefix("xgboost_") if name.startswith("xgboost_") else None
        numeric, categorical = feature_columns(config, extra)
        features = numeric + categorical
        if missing := set(features) - set(shots):
            raise ValueError(f"Missing prepared features: {sorted(missing)}")
        pipeline = make_pipeline(name, config, extra)
        pipeline.fit(train[features], train["y_true"])
        p = pipeline.predict_proba(validation[features])[:, 1]
        joblib.dump(
            {"pipeline": pipeline, "features": features, "name": name},
            output_dir / f"{name}.joblib",
        )
        predictions.append(prediction_frame(validation, name, p))
        metadata["models"][name] = {
            "features": features,
            "fit_rows": len(train),
            "validation_rows": len(validation),
            "runtime_seconds": time.perf_counter() - tick,
        }
    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    metrics = write_scores(all_predictions, output_dir)
    metadata["completed_at"] = utc_now()
    write_json(output_dir / "run.json", metadata)
    return metrics


def cross_validate(
    shots_path: str | Path,
    output_dir: str | Path,
    config: dict,
    cv_path: str | Path | None = None,
    folds: int = 5,
    forward: bool = False,
) -> list[dict]:
    """Score every training and validation shot once, each by models fit on the other date
    blocks; the test split is never read. Predictions carry split "cv" for paired comparison.

    forward fits each block only on earlier blocks, so no model sees a later game; the first
    block then has nothing to learn from and is not scored.
    """
    shots_path, output_dir = Path(shots_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Run directory is not empty: {output_dir}; choose a new run")
    output_dir.mkdir(parents=True, exist_ok=True)
    shots = pd.read_parquet(shots_path)
    validate_splits(shots)
    models = ["constant", "logistic_regression", "xgboost"]
    if cv_path:
        shots, kind = merge_extra(shots, cv_path)
        models.append(f"xgboost_{kind}")
    shots = select_shots(shots, config)
    pool = shots.loc[shots["split"].isin(["train", "validation"])].assign(split="cv")
    pool["fold"] = date_folds(pool, folds)
    metadata = {
        "started_at": utc_now(),
        "config": config,
        "environment": environment(),
        "shots_path": str(shots_path.resolve()),
        "shots_sha256": sha256(shots_path),
        "cv_path": str(Path(cv_path).resolve()) if cv_path else None,
        "cv_sha256": sha256(cv_path) if cv_path else None,
        "evaluation_split": "cv",
        "forward": forward,
        "folds": [
            {
                "fold": k,
                "date_min": rows["game_date"].min(),
                "date_max": rows["game_date"].max(),
                "games": int(rows["game_id"].nunique()),
                "shots": len(rows),
            }
            for k, rows in pool.groupby("fold")
        ],
        "models": {},
    }
    predictions = []
    for name in models:
        extra = name.removeprefix("xgboost_") if name.startswith("xgboost_") else None
        numeric, categorical = feature_columns(config, extra)
        features = numeric + categorical
        for k in range(1 if forward else 0, folds):
            fit = pool.loc[pool["fold"].lt(k) if forward else pool["fold"].ne(k)]
            held = pool.loc[pool["fold"].eq(k)]
            pipeline = make_pipeline(name, config, extra).fit(fit[features], fit["y_true"])
            predictions.append(
                prediction_frame(held, name, pipeline.predict_proba(held[features])[:, 1])
            )
        metadata["models"][name] = {"features": features}
    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions.to_csv(output_dir / "cv_predictions.csv", index=False)
    metrics = write_scores(all_predictions, output_dir, prefix="cv")
    metadata["completed_at"] = utc_now()
    write_json(output_dir / "run.json", metadata)
    return metrics


def evaluate_run(
    run_dir: str | Path, shots_path: str | Path, split="validation", final=False
) -> list[dict]:
    """Score the saved models of ``run_dir`` on one split without refitting.

    Refuses ``split="test"`` unless ``final`` is set, and refuses data or feature files whose
    SHA-256 differs from the one recorded at training time.

    Returns:
        Metrics per model; predictions and metrics are also written into ``run_dir``.
    """
    import json

    run_dir, shots_path = Path(run_dir), Path(shots_path)
    if split == "test" and not final:
        raise ValueError("Test evaluation requires --final after feature/prompt freeze")
    if split not in {"validation", "test"}:
        raise ValueError("Evaluate validation or test only")
    metadata = json.loads((run_dir / "run.json").read_text())
    if sha256(shots_path) != metadata["shots_sha256"]:
        raise ValueError("Prepared data changed since training; use the original dataset")
    shots = pd.read_parquet(shots_path)
    validate_splits(shots)
    if metadata["cv_path"]:
        cv_path = Path(metadata["cv_path"])
        if sha256(cv_path) != metadata["cv_sha256"]:
            raise ValueError("CV features changed since training")
        cv = pd.read_parquet(cv_path)
        names = sorted(EXTRA_FEATURES[extra_kind(cv)])
        shots = shots.merge(
            cv[["shot_id", *names]], on="shot_id", how="left", validate="one_to_one"
        )
    rows = select_shots(shots, metadata["config"]).loc[lambda s: s["split"].eq(split)]
    outputs = []
    for name in metadata["models"]:
        artifact = joblib.load(run_dir / f"{name}.joblib")
        p = artifact["pipeline"].predict_proba(rows[artifact["features"]])[:, 1]
        outputs.append(prediction_frame(rows, name, p))
    predictions = pd.concat(outputs, ignore_index=True)
    predictions.to_csv(run_dir / f"{split}_predictions.csv", index=False)
    metrics = write_scores(predictions, run_dir, prefix=split)
    write_json(
        run_dir / f"{split}_evaluation.json",
        {
            "evaluated_at": utc_now(),
            "split": split,
            "final": final,
            "shots_sha256": sha256(shots_path),
        },
    )
    return metrics
