"""Tests for saved experiment artifact and provenance consistency.

Checks prediction and trace identity, token accounting, runtime tolerances and cache provenance.

Run from the repository root:
    uv run --extra vision python -m pytest tests/test_experiment_validation.py -q
"""

import csv
import json
from pathlib import Path

import pytest

from nba_shots.experiment_validation import (
    ValidationError,
    _check_original_costs,
    validate_artifacts,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Serialize fixture rows using the first row as the column schema."""
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def make_run(tmp_path):
    """Create a minimal saved experiment with consistent prediction and usage artifacts."""
    (tmp_path / "experiment.json").write_text(
        json.dumps(
            {
                "spec": {
                    "shot_ids": ["s1"],
                    "conditions": {
                        "llm_single": 1,
                    },
                }
            }
        )
    )

    pred = {
        "shot_id": "s1",
        "model": "llm_single",
        "status": "ok",
        "cached": "False",
        "p_make": "0.4",
        "calls": "1",
        "prompt_tokens": "100",
        "completion_tokens": "20",
        "runtime_seconds": "4.0",
    }

    _write_csv(
        tmp_path / "predictions.csv",
        [pred],
    )

    _write_csv(
        tmp_path / "usage_by_condition.csv",
        [
            {
                "condition": "llm_single",
                "shots_attempted": 1,
                "shots_succeeded": 1,
                "shots_failed": 0,
                "coverage": 1,
                "cache_hits": 0,
                "calls_this_run": 1,
                "prompt_tokens_this_run": 100,
                "completion_tokens_this_run": 20,
                "runtime_seconds_this_run": 4.0,
            }
        ],
    )

    trace = {
        "shot_id": "s1",
        "condition": "llm_single",
        "calls": [
            {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "runtime_seconds": 3.5,
            }
        ],
        "result": {
            "status": "ok",
            "p_make": 0.4,
            "calls": 1,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "runtime_seconds": 4.0,
        },
    }

    (tmp_path / "traces.jsonl").write_text(json.dumps(trace) + "\n")

    return pred, trace


def test_valid_run_counts_tokens_and_calls(tmp_path):
    # Establish the expected totals for a consistent single-shot fixture.
    make_run(tmp_path)

    result = validate_artifacts(tmp_path)

    assert result["valid"] is True
    assert result["shots"] == 1
    assert result["conditions"] == 1
    assert result["calls"] == 1
    assert result["prompt_tokens"] == 100
    assert result["completion_tokens"] == 20


def test_rejects_missing_condition_prediction(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "experiment.json"
    data = json.loads(path.read_text())

    data["spec"]["conditions"]["llm_multi"] = 4
    path.write_text(json.dumps(data))

    with pytest.raises(
        ValidationError,
        match="coverage",
    ):
        validate_artifacts(tmp_path)


def test_rejects_incorrect_prediction_token_count(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "predictions.csv"

    with path.open() as stream:
        pred = next(csv.DictReader(stream))

    pred["prompt_tokens"] = "99"

    _write_csv(path, [pred])

    with pytest.raises(
        ValidationError,
        match="prompt_tokens",
    ):
        validate_artifacts(tmp_path)


def test_rejects_incorrect_usage_total(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "usage_by_condition.csv"

    with path.open() as stream:
        row = next(csv.DictReader(stream))

    row["calls_this_run"] = "2"

    _write_csv(path, [row])

    with pytest.raises(
        ValidationError,
        match="calls_this_run",
    ):
        validate_artifacts(tmp_path)


def test_rejects_duplicate_trace_entries_from_repeated_runs(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "traces.jsonl"
    trace = path.read_text()
    path.write_text(trace + trace)

    with pytest.raises(
        ValidationError,
        match="duplicate",
    ):
        validate_artifacts(tmp_path)


def test_rejects_invalid_probability(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "predictions.csv"

    with path.open() as stream:
        pred = next(csv.DictReader(stream))

    pred["p_make"] = "1.5"
    _write_csv(path, [pred])

    with pytest.raises(
        ValidationError,
        match="probability",
    ):
        validate_artifacts(tmp_path)


def test_allows_framework_overhead_in_runtime(tmp_path):
    make_run(tmp_path)

    assert validate_artifacts(tmp_path)["valid"] is True


def test_rejects_impossible_runtime(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "traces.jsonl"
    trace = json.loads(path.read_text())

    trace["calls"][0]["runtime_seconds"] = 5.0

    path.write_text(json.dumps(trace) + "\n")

    with pytest.raises(
        ValidationError,
        match="runtime exceeds",
    ):
        validate_artifacts(tmp_path)


def test_rejects_disagreement_about_cache_status(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "traces.jsonl"
    trace = json.loads(path.read_text(encoding="utf-8"))

    trace["result"]["cached"] = True

    path.write_text(
        json.dumps(trace) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValidationError,
        match="cached flag disagrees",
    ):
        validate_artifacts(tmp_path)


def test_rejects_trace_result_identity_mismatch(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "traces.jsonl"
    trace = json.loads(path.read_text(encoding="utf-8"))

    trace["result"]["model"] = "another_arm"

    path.write_text(
        json.dumps(trace) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValidationError,
        match="trace model identity differs",
    ):
        validate_artifacts(tmp_path)


def test_rejects_false_fresh_original_usage(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "predictions.csv"

    with path.open(encoding="utf-8") as stream:
        pred = next(csv.DictReader(stream))

    pred.update(
        {
            "original_cost_provenance": "fresh_trace",
            "original_calls": "1",
            "original_prompt_tokens": "999",
            "original_completion_tokens": "20",
            "original_runtime_seconds": "4.0",
        }
    )

    _write_csv(path, [pred])

    with pytest.raises(
        ValidationError,
        match="original cost original_prompt_tokens",
    ):
        validate_artifacts(tmp_path)


def test_rejects_unknown_original_cost_with_fabricated_tokens(tmp_path):
    make_run(tmp_path)

    path = tmp_path / "predictions.csv"

    with path.open(encoding="utf-8") as stream:
        pred = next(csv.DictReader(stream))

    pred.update(
        {
            "original_cost_provenance": "unknown",
            "original_calls": "",
            "original_prompt_tokens": "100",
            "original_completion_tokens": "",
            "original_runtime_seconds": "",
        }
    )

    _write_csv(path, [pred])

    with pytest.raises(
        ValidationError,
        match="unknown original costs must be blank",
    ):
        validate_artifacts(tmp_path)


def test_rejects_fresh_inference_exceeding_call_budget(tmp_path):
    make_run(tmp_path)

    # The single-agent condition permits only one call,
    # but the recorded run contains two.
    trace_path = tmp_path / "traces.jsonl"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))

    trace["calls"].append(dict(trace["calls"][0]))
    trace["result"]["calls"] = 2
    trace["result"]["prompt_tokens"] = 200
    trace["result"]["completion_tokens"] = 40
    trace["result"]["runtime_seconds"] = 7.5

    trace_path.write_text(
        json.dumps(trace) + "\n",
        encoding="utf-8",
    )

    # Keep the prediction CSV consistent with the trace.
    pred_path = tmp_path / "predictions.csv"

    with pred_path.open(newline="", encoding="utf-8") as stream:
        pred = next(csv.DictReader(stream))

    pred["calls"] = "2"
    pred["prompt_tokens"] = "200"
    pred["completion_tokens"] = "40"
    pred["runtime_seconds"] = "7.5"

    _write_csv(pred_path, [pred])

    # Keep aggregate accounting correct as well.
    usage_path = tmp_path / "usage_by_condition.csv"

    with usage_path.open(newline="", encoding="utf-8") as stream:
        usage = next(csv.DictReader(stream))

    usage["calls_this_run"] = "2"
    usage["prompt_tokens_this_run"] = "200"
    usage["completion_tokens_this_run"] = "40"
    usage["runtime_seconds_this_run"] = "7.5"

    _write_csv(usage_path, [usage])

    # Everything agrees about the number of calls.
    # The only violation is exceeding the allowed budget.
    with pytest.raises(ValidationError, match="call budget exceeded"):
        validate_artifacts(tmp_path)


def test_rejects_successful_fresh_prediction_without_calls(tmp_path):
    make_run(tmp_path)

    trace_path = tmp_path / "traces.jsonl"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))

    trace["calls"] = []
    trace["result"]["calls"] = 0
    trace["result"]["prompt_tokens"] = 0
    trace["result"]["completion_tokens"] = 0

    trace_path.write_text(
        json.dumps(trace) + "\n",
        encoding="utf-8",
    )

    pred_path = tmp_path / "predictions.csv"
    with pred_path.open(newline="", encoding="utf-8") as stream:
        pred = next(csv.DictReader(stream))

    pred["calls"] = "0"
    pred["prompt_tokens"] = "0"
    pred["completion_tokens"] = "0"
    _write_csv(pred_path, [pred])

    usage_path = tmp_path / "usage_by_condition.csv"
    with usage_path.open(newline="", encoding="utf-8") as stream:
        usage = next(csv.DictReader(stream))

    usage["calls_this_run"] = "0"
    usage["prompt_tokens_this_run"] = "0"
    usage["completion_tokens_this_run"] = "0"
    _write_csv(usage_path, [usage])

    with pytest.raises(
        ValidationError,
        match="successful fresh prediction has no LLM calls",
    ):
        validate_artifacts(tmp_path)


# ---------------------------------------------------------------------------------------------
# Unit tests for the original-cost and version-2 cache provenance checks.
# ---------------------------------------------------------------------------------------------

CACHE_KEY = "a" * 64
SPEC = {
    "model": "m",
    "model_digest": "d",
    "prompt_version": "v",
    "implementation_sha256": "i",
}


def cost_row(provenance, **overrides):
    row = {
        "original_cost_provenance": provenance,
        "original_calls": "1",
        "original_prompt_tokens": "10",
        "original_completion_tokens": "5",
        "original_runtime_seconds": "2.0",
        "calls": "1",
        "prompt_tokens": "10",
        "completion_tokens": "5",
        "runtime_seconds": "2.0",
        "cache_key_sha256": CACHE_KEY,
        "p_make": "0.4",
    }
    return {**row, **overrides}


def write_cache(folder, **overrides):
    value = {
        "schema_version": 2,
        "cache_key_sha256": CACHE_KEY,
        "identity": {"shot_id": "s", "condition": "llm_single", **SPEC},
        "assessment": {"p_make": 0.4},
        "original_usage": {
            "calls": 1,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "runtime_seconds": 2.0,
        },
    }
    value.update(overrides)
    (folder / "cache").mkdir(exist_ok=True)
    (folder / "cache" / f"{CACHE_KEY}.json").write_text(json.dumps(value))


def check_costs(folder, row, cached):
    _check_original_costs(
        folder, SPEC, "s", "llm_single", row, cached=cached, status="ok", budget=1
    )


def test_original_costs_fresh_trace_must_equal_current_costs(tmp_path):
    check_costs(tmp_path, cost_row("fresh_trace"), cached=False)
    with pytest.raises(ValidationError, match="original cost original_prompt_tokens"):
        check_costs(tmp_path, cost_row("fresh_trace", original_prompt_tokens="11"), cached=False)


def test_original_costs_unknown_must_be_blank(tmp_path):
    blank = {name: "" for name in ["original_calls", "original_prompt_tokens"]}
    blank |= {"original_completion_tokens": "", "original_runtime_seconds": ""}
    check_costs(tmp_path, cost_row("unknown", **blank), cached=True)
    with pytest.raises(ValidationError, match="must be blank"):
        check_costs(tmp_path, cost_row("unknown"), cached=True)


def test_original_costs_reject_unknown_label_and_mismatched_cache_state(tmp_path):
    with pytest.raises(ValidationError, match="unknown original cost provenance"):
        check_costs(tmp_path, cost_row("guess"), cached=False)
    with pytest.raises(ValidationError, match="fresh result has cache provenance"):
        check_costs(tmp_path, cost_row("cache_v2"), cached=False)
    with pytest.raises(ValidationError, match="cached result has fresh provenance"):
        check_costs(tmp_path, cost_row("fresh_trace"), cached=True)


def test_cache_v2_accepts_matching_cache_file(tmp_path):
    write_cache(tmp_path)
    check_costs(tmp_path, cost_row("cache_v2"), cached=True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"schema_version": 1}, "schema/key"),
        ({"identity": {"shot_id": "other", "condition": "llm_single", **SPEC}}, "identity"),
        ({"assessment": {"p_make": 0.9}}, "cache probability"),
        ({"original_usage": {"calls": 1}}, "missing original cache measurement"),
    ],
)
def test_cache_v2_rejects_inconsistent_cache_file(tmp_path, overrides, message):
    write_cache(tmp_path, **overrides)
    with pytest.raises(ValidationError, match=message):
        check_costs(tmp_path, cost_row("cache_v2"), cached=True)


def test_cache_v2_rejects_bad_key_and_missing_file(tmp_path):
    with pytest.raises(ValidationError, match="invalid cache key"):
        check_costs(tmp_path, cost_row("cache_v2", cache_key_sha256="XYZ"), cached=True)
    with pytest.raises(ValidationError, match="missing cache provenance file"):
        check_costs(tmp_path, cost_row("cache_v2"), cached=True)


def test_cache_v2_rejects_original_calls_over_budget(tmp_path):
    write_cache(
        tmp_path,
        original_usage={
            "calls": 2,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "runtime_seconds": 2.0,
        },
    )
    with pytest.raises(ValidationError, match="original call budget exceeded"):
        check_costs(tmp_path, cost_row("cache_v2", original_calls="2"), cached=True)
