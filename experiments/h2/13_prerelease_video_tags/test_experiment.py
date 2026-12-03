"""Tests for outcome isolation, frame boundaries, scoring and budgeted resume."""

import json
from types import SimpleNamespace

import frames
import numpy as np
import pandas as pd
import pytest
import run
import scoring
import tagging
from cohort import sha256


def test_sheet_ignores_future_frames(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"placeholder")
    source = np.zeros((60, 32, 64, 3), dtype=np.uint8)
    requested = []
    monkeypatch.setattr(frames, "frame_metadata", lambda _: (25, len(source)))

    def read(_, indices):
        requested.extend(indices)
        return source[indices].copy()

    monkeypatch.setattr(frames, "read_frames", read)
    review = {
        "status": "verified",
        "clip_sha256": sha256(clip),
        "release_frame": 30,
        "overlay_boxes": [[0, 0, 5, 4]],
        "crop": [0, 0, 64, 32],
    }
    first, indices = frames.inference_sheet(clip, review)
    source[31:] = 255
    source[:31, :4, :5] = 255
    second, _ = frames.inference_sheet(clip, review)
    assert first == second
    assert len(indices) == 8 and max(requested) == 30
    clip.write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash-matched"):
        frames.inference_sheet(clip, review)


def test_heldout_history_ignores_heldout_outcomes():
    train = pd.DataFrame({"game_date": [1, 2], "player_id": ["a", "a"], "y_true": [0, 1]})
    other = pd.DataFrame({"game_date": [3, 4], "player_id": ["a", "a"], "y_true": [0, 1]})
    got = scoring.heldout_history(other, train)
    flipped = scoring.heldout_history(other.assign(y_true=1 - other.y_true), train)
    assert got[scoring.HISTORY].equals(flipped[scoring.HISTORY])
    assert got.player_prior_attempts.tolist() == [2, 2]


def test_availability_adjustment_uses_review_status_only():
    rows = pd.DataFrame({"shot_id": ["tagged", "frame_error", "unusable", "pending"]})
    records = {
        "tagged": {"status": "tagged"},
        "frame_error": {"status": "frame_error"},
        "unusable": {"status": "unusable"},
        "pending": {"status": "review_pending"},
    }
    matrix = scoring.tag_matrix(rows, scoring.AVAILABILITY, records)
    np.testing.assert_array_equal(matrix, [[1], [1], [0], [0]])

    baseline = np.full(len(rows), 0.4)
    outcomes = np.array([1, 1, 0, 1])
    coefficients = scoring.fit_correction(baseline, matrix, outcomes)
    flipped = scoring.fit_correction(baseline, matrix, np.array([1, 1, 1, 0]))
    np.testing.assert_array_equal(coefficients, flipped)
    adjusted = scoring.apply_correction(baseline, matrix, coefficients)
    assert adjusted[0] == adjusted[1] > baseline[0]
    np.testing.assert_array_equal(adjusted[2:], baseline[2:])


def test_cached_conditions_budget_and_fallback(tmp_path, monkeypatch):
    requests = []

    def respond(**kwargs):
        requests.append(kwargs)
        fields = kwargs["response_format"]["json_schema"]["schema"]["properties"]
        result = {key: "unknown" for key in fields}
        if len(requests) == 1:
            result["setup"] = "pull_up"
        contents = json.dumps(result) if len(requests) != 2 else "invalid"
        return SimpleNamespace(
            model=tagging.MODEL,
            usage=SimpleNamespace(prompt_tokens=350, completion_tokens=20),
            choices=[SimpleNamespace(message=SimpleNamespace(content=contents))],
        )

    api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=respond)))
    client = tagging.VisionClient(tmp_path, api)

    def invoke(image):
        return tagging.conditions(
            lambda role, fields, prior=None: client.call(image, role, fields, prior)
        )

    results = invoke(b"fixture")
    assert results["multi"]["setup"] == "pull_up"
    assert results["multi"]["closes_lane"] == "unknown"
    assert results["single"]["setup"] == "unknown"
    assert len(requests) == client.status()["calls"] == 4
    assert client.status()["response_models"] == {tagging.MODEL: 4}
    assert all(r["model"] == "gpt-6-luna" and r["reasoning_effort"] == "none" for r in requests)
    assert invoke(b"fixture") == results
    assert len(requests) == 4
    monkeypatch.setattr(tagging, "LIMIT", tagging.RESERVE)
    with pytest.raises(tagging.BudgetStop):
        invoke(b"new")
    assert len(requests) == 4
    p = np.array([0.37])
    assert np.array_equal(scoring.apply_correction(p, np.zeros((1, 2)), np.ones(2)), p)


def test_no_final_when_pilot_fails(tmp_path, monkeypatch):
    paths = tmp_path / "lock.json"
    monkeypatch.setattr(run, "LOCK", paths)
    with pytest.raises(ValueError, match="valid final lock"):
        run.ensure_final(tmp_path)
    metrics = [
        {"model": model, "brier_score": value}
        for model, value in (("multi", 0.20), ("xgboost", 0.205), ("xgboost_calibrated", 0.201))
    ]
    assert not scoring.pilot_gate(metrics, {"multi": 1, "single": 1})


def test_fixture_fit_and_score():
    seeds = np.random.default_rng(42)
    records = []
    for game in range(8):
        for shot in range(24):
            records.append(
                {
                    "shot_id": f"{game}:{shot}",
                    "game_id": str(game),
                    "game_date": game,
                    "cohort": "fixture",
                    "split": "train" if game < 6 else "validation",
                    "player_id": str(shot % 6),
                    "shot_distance": int(seeds.integers(7, 30)),
                    "game_clock_seconds": 300,
                    "period": 2,
                    "shot_value": 2,
                    "location": "home",
                    "y_true": int(shot % 2 == 0),
                }
            )
    shots = pd.DataFrame(records)
    train = shots[shots.game_date.between(2, 5)]
    validation = shots[shots.split.eq("validation")]
    tags = {
        row.shot_id: {
            "multi": {"balance": "stable" if row.y_true else "off_balance"},
            "single": {"balance": "stable"},
        }
        for row in pd.concat([train, validation]).itertuples()
        if row.Index % 12 != 0
    }
    models = scoring.fit(shots, train, tags)
    predictions, metrics, effects = scoring.evaluate(shots, validation, tags, models)
    assert len(metrics) == 4 and len(effects) == 3
    assert all(metric["n_total"] == len(validation) for metric in metrics)
    assert effects[1]["brier_delta_candidate_minus_baseline"] < 0
    fallback = predictions[predictions.shot_id.eq("6:0")].set_index("model").p_make
    assert fallback["multi"] == fallback["single"] == fallback["xgboost_calibrated"]


def test_permission_error_does_not_poison_resume(tmp_path):
    class PermissionError(RuntimeError):
        status_code = 403

    def rejected(**_):
        raise PermissionError()

    api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=rejected)))
    client = tagging.VisionClient(tmp_path, api)
    with pytest.raises(tagging.BudgetStop, match="403"):
        client.call(b"image", "test", ("balance",))
    api.chat.completions.create = lambda **_: SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"balance":"stable"}'))],
    )
    assert client.call(b"image", "test", ("balance",)) == {"balance": "stable"}
    assert client.status()["calls"] == 2


def test_luna_charge_is_rounded_up():
    assert tagging.request_charge(SimpleNamespace(prompt_tokens=101, completion_tokens=20)) == 23


def test_incremental_tagging_leaves_pending_reviews_out(tmp_path, monkeypatch):
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: None)
    monkeypatch.setattr(run, "API_CACHE", tmp_path / "api")
    review_path, tags_path = run.frame_paths(tmp_path, "train")
    review_path.write_text(json.dumps({"ready": {"status": "unusable", "reason": "missing_clip"}}))
    selected = pd.DataFrame({"shot_id": ["ready", "pending"]})

    with pytest.raises(ValueError, match="1 release reviews"):
        run.tag_split(tmp_path, selected, "train")
    run.tag_split(tmp_path, selected, "train", reviewed_only=True)
    assert set(json.loads(tags_path.read_text())) == {"ready"}
    with pytest.raises(ValueError, match="Incomplete train"):
        run.read_tags(tmp_path, selected, "train")
    exploratory = run.read_tags(tmp_path, selected, "train", exploratory=True)
    assert exploratory == {
        "ready": {"status": "unusable", "reason": "missing_clip"},
        "pending": {"status": "review_pending"},
    }
    tags_path.write_text("{}")
    with pytest.raises(ValueError, match="Inconsistent train"):
        run.read_tags(tmp_path, selected, "train", exploratory=True)
