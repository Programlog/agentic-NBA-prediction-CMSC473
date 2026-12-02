"""Exercise the installed CLI with synthetic data from outside the checkout."""

import json
import subprocess
import sys

import pandas as pd


def test_baseline_cli_accepts_local_csv_and_scores_validation(raw_shots, tmp_path):
    source = tmp_path / "shot logs.csv"
    output = tmp_path / "baseline run"
    config = tmp_path / "config.json"
    raw_shots.to_csv(source, index=False)
    config.write_text(json.dumps({"xgboost": {"n_estimators": 5}}), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nba_shots",
            "baseline",
            "--input",
            source,
            "--output",
            output,
            "--config",
            config,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    metrics = json.loads(result.stdout)
    assert {row["model"] for row in metrics} == {"constant", "logistic_regression", "xgboost"}
    shots = pd.read_parquet(output / "prepared" / "shots.parquet")
    predictions = pd.read_csv(output / "models" / "validation_predictions.csv")
    assert set(predictions.shot_id) == set(shots.loc[shots.split.eq("validation"), "shot_id"])
    assert not (output / "models" / "test_predictions.csv").exists()
