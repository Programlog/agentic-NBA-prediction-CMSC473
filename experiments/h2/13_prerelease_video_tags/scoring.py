"""Forward-fit baselines and learn a regularized correction for each tag arm."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from tagging import SCHEMA

from nba_shots.common import DEFAULT_CONFIG
from nba_shots.data import add_player_history
from nba_shots.evaluation import paired_comparison, score_predictions
from nba_shots.models import make_pipeline, prediction_frame

CONFIG = {
    **DEFAULT_CONFIG,
    "numeric_features": ["shot_distance", "game_clock_seconds", "period", "shot_value"],
    "categorical_features": ["location"],
    "include_player_history": True,
    "xgboost": {
        **DEFAULT_CONFIG["xgboost"],
        "max_depth": 2,
        "min_child_weight": 50,
        "n_estimators": 200,
    },
}
HISTORY = ["player_prior_attempts", "player_prior_make_rate"]
BASELINES = ("xgboost", "xgboost_calibrated")
AVAILABILITY = "clip_availability"


def training_history(train):
    return add_player_history(train.drop(columns=HISTORY, errors="ignore"))


def heldout_history(rows, train):
    if rows.game_date.min() <= train.game_date.max():
        raise ValueError("Scored games must follow all training games")
    totals = train.groupby("player_id").y_true.agg(["size", "sum"])
    result = rows.copy()
    result[HISTORY[0]] = rows.player_id.map(totals["size"]).fillna(0)
    result[HISTORY[1]] = (rows.player_id.map(totals["sum"]).fillna(0) + 1) / (
        result[HISTORY[0]] + 2
    )
    return result


def logits(probabilities):
    return logit(np.clip(probabilities, 1e-6, 1 - 1e-6))


def tag_matrix(rows, arm, tags):
    if arm == AVAILABILITY:
        return np.array(
            [[tags[shot]["status"] in {"tagged", "frame_error"}] for shot in rows.shot_id],
            dtype=float,
        )
    return np.array(
        [
            [
                tags.get(shot, {}).get(arm, {}).get(field) == candidate
                for field, values in SCHEMA.items()
                for candidate in values
                if candidate != "unknown"
            ]
            for shot in rows.shot_id
        ],
        dtype=float,
    )


def fit_correction(p, x, y):
    known = x.any(axis=1)
    if not known.any():
        return np.zeros(x.shape[1])
    offset, x, y = logits(p[known]), x[known], y[known]

    def loss(coef):
        z = offset + x @ coef
        value = np.mean(np.logaddexp(0, z) - y * z) + 0.01 * np.sum(coef**2)
        gradient = x.T @ (expit(z) - y) / len(y) + 0.02 * coef
        return value, gradient

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Tag correction failed: {fit.message}")
    return fit.x


def apply_correction(p, x, coefficients):
    result = np.asarray(p).copy()
    known = x.any(axis=1)
    result[known] = expit(logits(p[known]) + x[known] @ coefficients)
    return result


def fit(shots, selected, tags, *, include_availability=False):
    train = training_history(shots.loc[shots.split.eq("train")])
    pipeline = partial(make_pipeline, "xgboost", CONFIG)
    oof = []
    for date in sorted(train.game_date.unique())[2:]:
        earlier = train[train.game_date < date]
        heldout = train[train.game_date == date].copy()
        model = pipeline().fit(earlier, earlier.y_true)
        heldout["raw"] = model.predict_proba(heldout)[:, 1]
        oof.append(heldout)
    oof = pd.concat(oof)
    calibrator = LogisticRegression(C=1e6).fit(logits(oof.raw.to_numpy())[:, None], oof.y_true)
    adjustment = oof[oof.shot_id.isin(set(selected.query("split == 'train'").shot_id))]
    if len(adjustment) != len(selected.query("split == 'train'")):
        raise ValueError("Forward predictions missing for a selected training shot")
    p = calibrator.predict_proba(logits(adjustment.raw.to_numpy())[:, None])[:, 1]
    arms = ("single", "multi", AVAILABILITY) if include_availability else ("single", "multi")
    coefficients = {
        arm: fit_correction(p, tag_matrix(adjustment, arm, tags), adjustment.y_true.to_numpy())
        for arm in arms
    }
    return pipeline().fit(train, train.y_true), calibrator, coefficients


def evaluate(shots, selected, tags, models):
    baseline, calibrator, coefficients = models
    rows = heldout_history(
        shots[shots.shot_id.isin(selected.shot_id)], shots[shots.split.eq("train")]
    )
    if len(rows) != len(selected) or rows.split.nunique() != 1:
        raise ValueError("Missing shots or mixed evaluation splits")
    raw = baseline.predict_proba(rows)[:, 1]
    p = calibrator.predict_proba(logits(raw)[:, None])[:, 1]
    predictions = pd.concat(
        [
            prediction_frame(rows, "xgboost", raw),
            prediction_frame(rows, "xgboost_calibrated", p),
            *(
                prediction_frame(rows, arm, apply_correction(p, tag_matrix(rows, arm, tags), coefs))
                for arm, coefs in coefficients.items()
            ),
        ]
    )
    return (
        predictions,
        score_predictions(predictions),
        [
            paired_comparison(predictions, comparison, "multi", repetitions=10_000, seed=42)
            for comparison in (*BASELINES, "single")
        ],
    )


def pilot_gate(metrics, coverage):
    brier = {row["model"]: row["brier_score"] for row in metrics}
    return min(coverage.values()) >= 0.70 and all(
        brier[baseline] - brier["multi"] >= 0.002 for baseline in BASELINES
    )
