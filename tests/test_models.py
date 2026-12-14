"""Unit tests for feature selection, pipeline construction, splitting, CV, and evaluation."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from nba_shots.common import BOX_FEATURES, CV_FEATURES, load_config
from nba_shots.data import assign_splits, normalize_kaggle, prepare_csv
from nba_shots.models import (
    cross_validate,
    date_folds,
    evaluate_run,
    extra_kind,
    feature_columns,
    make_pipeline,
    merge_extra,
    prediction_frame,
    select_shots,
    train_baselines,
    validate_splits,
)


def _prepared_frame(raw_shots):
    frame, _ = normalize_kaggle(raw_shots)
    frame, _ = assign_splits(frame)
    return frame


def test_preprocessor_is_fit_only_on_training_data(raw_shots):
    frame = _prepared_frame(raw_shots)
    cfg = load_config()
    training = frame.loc[frame.split.eq("train")]
    pipeline = make_pipeline("logistic_regression", cfg)
    pipeline.fit(training, training.y_true)
    statistics = (
        pipeline.named_steps["preprocess"]
        .named_transformers_["numeric"]
        .named_steps["impute"]
        .statistics_.copy()
    )
    held_out = frame.loc[frame.split.eq("validation")].copy()
    held_out["shot_distance"] = 100000
    pipeline.predict_proba(held_out)
    np.testing.assert_array_equal(
        statistics,
        pipeline.named_steps["preprocess"]
        .named_transformers_["numeric"]
        .named_steps["impute"]
        .statistics_,
    )
    assert statistics[0] == training.shot_distance.median()


def test_feature_columns_supports_history_extra_and_rejects_disallowed():
    cfg = load_config()
    cfg["include_player_history"] = True
    numeric, categorical = feature_columns(cfg, extra="cv")
    assert "player_prior_make_rate" in numeric
    assert CV_FEATURES <= set(numeric)
    assert categorical == ["location"]

    cfg["extra_features"] = ["release_height_bh"]
    box_num, _ = feature_columns(cfg, extra="boxes")
    assert "release_height_bh" in box_num
    assert "jump_bh" not in box_num

    with pytest.raises(ValueError, match="from the cv set"):
        feature_columns(cfg, extra="cv")

    bad_cfg = load_config()
    bad_cfg["extra_features"] = None
    bad_cfg["numeric_features"].append("y_true")
    with pytest.raises(ValueError, match="pre-release allowlist"):
        feature_columns(bad_cfg)


def test_make_pipeline_constructs_supported_models_and_rejects_unknown():
    cfg = load_config()
    logreg = make_pipeline("logistic_regression", cfg)
    transformers = {name: t for name, t, _ in logreg.named_steps["preprocess"].transformers}
    assert "scale" in dict(transformers["numeric"].steps)

    for name, extra in [
        ("constant", None),
        ("xgboost", None),
        ("xgboost_cv", "cv"),
        ("xgboost_boxes", "boxes"),
    ]:
        pipe = make_pipeline(name, cfg, extra=extra)
        by_name = {k: t for k, t, _ in pipe.named_steps["preprocess"].transformers}
        assert "scale" not in dict(by_name["numeric"].steps)

    with pytest.raises(ValueError, match="Unknown model"):
        make_pipeline("random_forest", cfg)


def test_validate_splits_rejects_boundary_crossings_and_bad_order(raw_shots):
    valid = _prepared_frame(raw_shots)
    validate_splits(valid)

    bad_label = valid.copy()
    bad_label.loc[0, "split"] = "holdout"
    with pytest.raises(ValueError, match="train/validation/test"):
        validate_splits(bad_label)

    missing_part = valid.loc[valid.split.ne("test")].copy()
    with pytest.raises(ValueError, match="nonempty"):
        validate_splits(missing_part)

    cross_game = valid.copy()
    train_row = cross_game.loc[cross_game.split.eq("train")].iloc[0]
    val_idx = cross_game.index[cross_game.split.eq("validation")][0]
    cross_game.loc[val_idx, ["game_id", "game_date"]] = [
        train_row["game_id"],
        train_row["game_date"],
    ]
    with pytest.raises(ValueError, match="game_id crosses"):
        validate_splits(cross_game)

    cross_date = valid.copy()
    train_date = cross_date.loc[cross_date.split.eq("train"), "game_date"].iloc[0]
    val_gid = cross_date.loc[cross_date.split.eq("validation"), "game_id"].iloc[0]
    cross_date.loc[cross_date.game_id.eq(val_gid), "game_date"] = train_date
    with pytest.raises(ValueError, match="game_date crosses"):
        validate_splits(cross_date)

    reversed_dates = valid.copy()
    reversed_dates["split"] = reversed_dates["split"].replace({"train": "test", "test": "train"})
    with pytest.raises(ValueError, match="strictly chronological"):
        validate_splits(reversed_dates)


def test_select_shots_filters_families_and_blocked_shots():
    shots = pd.DataFrame(
        {
            "shot_id": ["s1", "s2", "s3"],
            "shot_family": ["jump", "layup", "jump"],
            "blocked": [False, False, True],
        }
    )
    cfg = load_config()
    cfg["shot_families"] = ["jump"]
    cfg["exclude_blocked"] = True
    kept = select_shots(shots, cfg)
    assert kept["shot_id"].tolist() == ["s1"]

    with pytest.raises(ValueError, match="shot_family"):
        select_shots(shots.drop(columns=["shot_family"]), cfg)
    with pytest.raises(ValueError, match="blocked"):
        select_shots(shots.drop(columns=["blocked"]), cfg)


def test_extra_kind_and_merge_extra_validate_schema_and_coverage(raw_shots, tmp_path):
    frame = _prepared_frame(raw_shots)
    cv_df = pd.DataFrame({"shot_id": frame["shot_id"]})
    for col in sorted(CV_FEATURES):
        cv_df[col] = 1.0
    assert extra_kind(cv_df) == "cv"

    both_df = cv_df.copy()
    for col in sorted(BOX_FEATURES):
        both_df[col] = 0.5
    with pytest.raises(ValueError, match="exactly one feature set"):
        extra_kind(both_df)

    cv_path = tmp_path / "cv.parquet"
    cv_df.to_parquet(cv_path, index=False)
    merged, kind = merge_extra(frame, cv_path)
    assert kind == "cv"
    assert len(merged) == len(frame)
    assert CV_FEATURES <= set(merged)

    incomplete_path = tmp_path / "incomplete.parquet"
    cv_df.iloc[:-1].to_parquet(incomplete_path, index=False)
    with pytest.raises(ValueError, match="entire registered cohort"):
        merge_extra(frame, incomplete_path)

    dup_path = tmp_path / "dup.parquet"
    pd.concat([cv_df, cv_df.iloc[:1]], ignore_index=True).to_parquet(dup_path, index=False)
    with pytest.raises(ValueError, match="unique shot IDs"):
        merge_extra(frame, dup_path)


def test_date_folds_keeps_dates_together_and_validates_fold_count():
    shots = pd.DataFrame(
        {
            "game_date": ["2014-11-01", "2014-11-01", "2014-11-02", "2014-11-03", "2014-11-04"],
        }
    )
    folds = date_folds(shots, folds=2)
    assert folds.iloc[0] == folds.iloc[1]
    assert set(folds) == {0, 1}

    with pytest.raises(ValueError, match="at least two folds"):
        date_folds(shots, folds=1)
    with pytest.raises(ValueError, match="at least two folds"):
        date_folds(shots, folds=5)


def test_prediction_frame_builds_standard_schema():
    rows = pd.DataFrame(
        {
            "shot_id": ["s1", "s2"],
            "game_id": ["g1", "g2"],
            "cohort": ["c", "c"],
            "split": ["validation", "validation"],
            "y_true": [1, 0],
        }
    )
    pred = prediction_frame(rows, "xgboost", [0.6, 0.4])
    assert list(pred.columns) == [
        "shot_id",
        "game_id",
        "cohort",
        "split",
        "y_true",
        "model",
        "p_make",
        "status",
    ]
    assert pred["model"].eq("xgboost").all()
    assert pred["status"].eq("ok").all()
    assert np.allclose(pred["p_make"], [0.6, 0.4])


def test_train_baselines_rejects_nonempty_dir_and_single_class_train(raw_shots, tmp_path):
    csv = tmp_path / "source.csv"
    raw_shots.to_csv(csv, index=False)
    cfg = load_config()
    cfg["xgboost"]["n_estimators"] = 5
    shots_path = prepare_csv(csv, tmp_path / "prepared", cfg)

    nonempty = tmp_path / "used"
    nonempty.mkdir()
    (nonempty / "marker.txt").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        train_baselines(shots_path, nonempty, cfg)

    one_class = pd.read_parquet(shots_path)
    one_class.loc[one_class["split"].eq("train"), "y_true"] = 0
    one_class_path = tmp_path / "one_class.parquet"
    one_class.to_parquet(one_class_path, index=False)
    with pytest.raises(ValueError, match="both makes and misses"):
        train_baselines(one_class_path, tmp_path / "run_bad", cfg)


def test_train_baselines_saves_validation_predictions_and_model_artifacts(raw_shots, tmp_path):
    csv = tmp_path / "source.csv"
    raw_shots.to_csv(csv, index=False)
    cfg = load_config()
    cfg["xgboost"]["n_estimators"] = 5
    shots_path = prepare_csv(csv, tmp_path / "prepared", cfg)
    output = tmp_path / "run"

    metrics = train_baselines(shots_path, output, cfg)
    assert len(metrics) == 3
    assert not (output / "test_predictions.csv").exists()

    val_preds = pd.read_csv(output / "validation_predictions.csv")
    data = pd.read_parquet(shots_path)
    assert set(val_preds.shot_id) == set(data.loc[data.split.eq("validation"), "shot_id"])
    assert (
        val_preds.loc[val_preds.model.eq("constant"), "p_make"]
        .eq(data.loc[data.split.eq("train"), "y_true"].mean())
        .all()
    )
    artifact = joblib.load(output / "xgboost.joblib")
    assert "y_true" not in artifact["features"]
    assert json.loads((output / "run.json").read_text())["shots_sha256"]


def test_cross_validate_scores_dev_pool_and_skips_first_fold_in_forward_mode(raw_shots, tmp_path):
    csv = tmp_path / "source.csv"
    raw_shots.to_csv(csv, index=False)
    cfg = load_config()
    cfg["xgboost"]["n_estimators"] = 5
    shots_path = prepare_csv(csv, tmp_path / "prepared", cfg)
    data = pd.read_parquet(shots_path)
    dev_pool = data.loc[data["split"].isin(["train", "validation"])]

    cv_dir = tmp_path / "cv_standard"
    metrics = cross_validate(shots_path, cv_dir, cfg, folds=3, forward=False)
    assert len(metrics) == 3
    cv_preds = pd.read_csv(cv_dir / "cv_predictions.csv")
    assert cv_preds["split"].eq("cv").all()
    assert set(cv_preds["shot_id"]) == set(dev_pool["shot_id"])

    fwd_dir = tmp_path / "cv_forward"
    cross_validate(shots_path, fwd_dir, cfg, folds=3, forward=True)
    fwd_preds = pd.read_csv(fwd_dir / "cv_predictions.csv")
    assert len(fwd_preds) < len(cv_preds)


def test_evaluate_run_enforces_final_flag_and_input_hashes(raw_shots, tmp_path):
    csv = tmp_path / "source.csv"
    raw_shots.to_csv(csv, index=False)
    cfg = load_config()
    cfg["xgboost"]["n_estimators"] = 5
    shots_path = prepare_csv(csv, tmp_path / "prepared", cfg)
    run_dir = tmp_path / "run"
    train_baselines(shots_path, run_dir, cfg)

    first = pd.read_csv(run_dir / "validation_predictions.csv")
    evaluate_run(run_dir, shots_path, split="validation")
    second = pd.read_csv(run_dir / "validation_predictions.csv")
    pd.testing.assert_frame_equal(first, second)

    with pytest.raises(ValueError, match="requires --final"):
        evaluate_run(run_dir, shots_path, split="test")
    with pytest.raises(ValueError, match="validation or test only"):
        evaluate_run(run_dir, shots_path, split="cv")

    test_metrics = evaluate_run(run_dir, shots_path, split="test", final=True)
    assert len(test_metrics) == 3
    assert (run_dir / "test_predictions.csv").exists()

    altered = pd.read_parquet(shots_path).copy()
    altered["shot_distance"] = altered["shot_distance"] + 1.0
    altered.to_parquet(shots_path, index=False)
    with pytest.raises(ValueError, match="Prepared data changed"):
        evaluate_run(run_dir, shots_path, split="validation")
