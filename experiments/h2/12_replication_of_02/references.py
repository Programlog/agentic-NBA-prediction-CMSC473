"""Experiment 12: the frozen day-1 reference models (constant, logistic regression, XGBoost).

    PYTHONPATH=src uv run --frozen python experiments/h2/12_replication_of_02/references.py check

``check`` scores 02's 100 test shots with ``artifacts/day1/models`` (no refitting) and compares
them with 02's saved predictions, writing ``reference_check.json``. On this laptop the constant
and logistic regression reproduce 02 exactly; XGBoost does not (fit on Windows, 02's on an Apple
M2), and the user chose to use this rebuild as a reference with a declared deviation.
``predict(shot_ids)`` scores any shots for the analysis; it never fits anything.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DAY1 = Path("artifacts/day1")
MODELS = ["constant", "logistic_regression", "xgboost"]
PREDICTIONS_02 = HERE.parent / "02_final_test_100/report/predictions.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict(shot_ids, shots_path: Path = DAY1 / "prepared/shots.parquet") -> pd.DataFrame:
    """Frozen day-1 probabilities for the given shots (long format, with outcomes)."""
    shots = pd.read_parquet(shots_path).set_index("shot_id")
    rows = shots.loc[list(shot_ids)].reset_index()
    frames = []
    for name in MODELS:
        saved = joblib.load(DAY1 / "models" / f"{name}.joblib")
        p = saved["pipeline"].predict_proba(rows[saved["features"]])[:, 1].astype(float)
        frames.append(
            rows[["shot_id", "game_id", "cohort", "split", "y_true"]].assign(
                model=name, p_make=p, status="ok"
            )
        )
    return pd.concat(frames, ignore_index=True)


def check() -> dict:
    p02 = pd.read_csv(PREDICTIONS_02, dtype={"shot_id": str, "game_id": str})
    ids = p02.loc[p02.model.eq("xgboost"), "shot_id"].tolist()
    mine = predict(ids).set_index(["model", "shot_id"]).p_make
    result = {
        "shots": len(ids),
        "models_sha256": {m: sha256(DAY1 / "models" / f"{m}.joblib") for m in MODELS},
        "prepared_shots_sha256": sha256(DAY1 / "prepared/shots.parquet"),
        "platform": sys.platform,
    }
    for m in MODELS:
        ref = p02[p02.model.eq(m)].set_index("shot_id").p_make
        d = np.abs(mine.loc[m].loc[ref.index].to_numpy() - ref.to_numpy())
        result[m] = {
            "max_abs_difference": float(d.max()),
            "mean_abs_difference": float(d.mean()),
            "reproduces_02": bool(d.max() < 1e-9),
        }
    result["decision"] = (
        "XGBoost does not reproduce 02 (02 was fit on an Apple M2; this rebuild on Windows with "
        "the same data hash and library versions). Used as the reference anyway, by the user's "
        "choice (option 3), as a declared deviation; constant and logistic regression reproduce."
    )
    (HERE / "reference_check.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        raise SystemExit("usage: references.py check")
    print(json.dumps(check(), indent=2))
