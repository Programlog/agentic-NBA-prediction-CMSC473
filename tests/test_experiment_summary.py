"""Regression tests for strict, cache-aware LLM run summaries.

Checks report generation, registered prediction coverage, cache cost provenance and
acceptance gating.

Run from the repository root:
    uv run --extra vision python -m pytest tests/test_experiment_summary.py -q
"""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from nba_shots.experiment_summary import (
    condition_summary,
    prediction_provenance,
    summarize_experiment,
    summary_markdown,
)


def make_experiment(tmp_path, *, failed=False, cached=False):
    """Create saved experiment artifacts with optional failed or cached predictions."""
    run = tmp_path / "run"
    run.mkdir()

    shots = ["shot-a", "shot-b"]
    conditions = ["llm_single", "llm_multi"]

    spec = {
        "model": "local-test-model",
        "model_digest": "test-digest",
        "prompt_version": "test-v1",
        "split": "validation",
        "shot_ids": shots,
        "conditions": {condition: 1 for condition in conditions},
    }

    (run / "experiment.json").write_text(
        json.dumps({"spec": spec}),
        encoding="utf-8",
    )

    selection = pd.DataFrame(
        [
            {
                "shot_id": shot,
                "game_id": f"game-{i + 1}",
                "cohort": "test_cohort",
                "split": "validation",
            }
            for i, shot in enumerate(shots)
        ]
    )

    selection.to_csv(
        run / "selection.csv",
        index=False,
    )

    predictions = []
    traces = []

    for shot_number, shot in enumerate(shots):
        for condition in conditions:
            is_failed = failed and shot == "shot-b" and condition == "llm_multi"

            is_cached = cached and shot == "shot-a" and condition == "llm_single"

            call_count = 0 if is_cached else 1
            prompt_tokens = 0 if is_cached else 100
            completion_tokens = 0 if is_cached else 20

            record = {
                "shot_id": shot,
                "game_id": f"game-{shot_number + 1}",
                "cohort": "test_cohort",
                "split": "validation",
                "y_true": shot_number,
                "model": condition,
                "p_make": (None if is_failed else 0.3 + shot_number * 0.4),
                "status": ("error" if is_failed else "ok"),
                "error": ("Synthetic failure" if is_failed else None),
                "cached": is_cached,
                "calls": call_count,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "runtime_seconds": (0.01 if is_cached else 2.5),
            }

            predictions.append(record)

            calls = []

            if call_count:
                calls.append(
                    {
                        "status": ("error" if is_failed else "ok"),
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "runtime_seconds": 2.0,
                    }
                )

            traces.append(
                {
                    "shot_id": shot,
                    "condition": condition,
                    "timestamp": "2026-11-13T00:00:00Z",
                    "calls": calls,
                    "result": record,
                }
            )

    pd.DataFrame(predictions).to_csv(
        run / "predictions.csv",
        index=False,
    )

    with (run / "traces.jsonl").open("w", encoding="utf-8") as stream:
        for trace in traces:
            stream.write(json.dumps(trace) + "\n")

    usage_rows = []

    for condition in conditions:
        rows = [record for record in predictions if record["model"] == condition]

        attempted = len(rows)

        succeeded = sum(record["status"] == "ok" for record in rows)

        usage_rows.append(
            {
                "condition": condition,
                "shots_attempted": attempted,
                "shots_succeeded": succeeded,
                "shots_failed": attempted - succeeded,
                "coverage": succeeded / attempted,
                "cache_hits": sum(record["cached"] for record in rows),
                "calls_this_run": sum(record["calls"] for record in rows),
                "prompt_tokens_this_run": sum(record["prompt_tokens"] for record in rows),
                "completion_tokens_this_run": sum(record["completion_tokens"] for record in rows),
                "runtime_seconds_this_run": sum(record["runtime_seconds"] for record in rows),
            }
        )

    pd.DataFrame(usage_rows).to_csv(
        run / "usage_by_condition.csv",
        index=False,
    )

    return run


def test_creates_all_summary_outputs(tmp_path):
    # Generate reports from saved artifacts rather than invoking model inference.
    run = make_experiment(tmp_path)
    output = tmp_path / "summary"

    result = summarize_experiment(
        run,
        output,
    )

    assert result["conditions"] == 2
    assert result["shots"] == 2
    assert result["games"] == 2
    assert result["strict_validation_passed"] is True

    for filename in (
        "experiment_summary.csv",
        "experiment_summary.json",
        "experiment_summary.md",
        "cost_provenance.csv",
    ):
        assert (output / filename).exists()

    table = pd.read_csv(output / "experiment_summary.csv")

    assert set(table["condition"]) == {
        "llm_single",
        "llm_multi",
    }

    assert (table["shots_attempted"] == 2).all()
    assert (table["shots_succeeded"] == 2).all()
    assert (table["coverage"] == 1.0).all()
    assert (table["calls_this_run"] == 2).all()
    assert (table["total_tokens_this_run"] == 240).all()


def test_failures_are_included_in_coverage(tmp_path):
    run = make_experiment(
        tmp_path,
        failed=True,
    )

    summarize_experiment(
        run,
        tmp_path / "summary",
    )

    table = pd.read_csv(tmp_path / "summary" / "experiment_summary.csv")

    multi = table.loc[table["condition"].eq("llm_multi")].iloc[0]

    assert multi["shots_attempted"] == 2
    assert multi["shots_succeeded"] == 1
    assert multi["shots_failed"] == 1
    assert multi["coverage"] == 0.5


def test_cached_predictions_use_zero_current_calls(tmp_path):
    run = make_experiment(
        tmp_path,
        cached=True,
    )

    summarize_experiment(
        run,
        tmp_path / "summary",
    )

    table = pd.read_csv(tmp_path / "summary" / "experiment_summary.csv")

    single = table.loc[table["condition"].eq("llm_single")].iloc[0]

    assert single["cache_hits"] == 1
    assert single["calls_this_run"] == 1
    assert single["prompt_tokens_this_run"] == 100
    assert single["completion_tokens_this_run"] == 20

    markdown = (tmp_path / "summary" / "experiment_summary.md").read_text(encoding="utf-8")

    assert "Cache hits are not free original inference" in markdown


def test_rejects_trace_token_mismatch(tmp_path):
    run = make_experiment(tmp_path)
    path = run / "traces.jsonl"

    traces = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    traces[0]["calls"][0]["prompt_tokens"] = 999

    path.write_text(
        "\n".join(json.dumps(t) for t in traces) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="prompt_tokens",
    ):
        summarize_experiment(
            run,
            tmp_path / "summary",
        )


def test_rejects_missing_registered_prediction(tmp_path):
    run = make_experiment(tmp_path)
    path = run / "predictions.csv"

    frame = pd.read_csv(path)
    frame.iloc[:-1].to_csv(
        path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="coverage differs",
    ):
        summarize_experiment(
            run,
            tmp_path / "summary",
        )


def test_rejects_duplicate_traces(tmp_path):
    run = make_experiment(tmp_path)
    path = run / "traces.jsonl"

    lines = path.read_text(encoding="utf-8").splitlines()

    with path.open(
        "a",
        encoding="utf-8",
    ) as stream:
        stream.write(lines[0] + "\n")

    with pytest.raises(
        ValueError,
        match="duplicate shot/condition",
    ):
        summarize_experiment(
            run,
            tmp_path / "summary",
        )


def test_refuses_to_overwrite_existing_summary(tmp_path):
    run = make_experiment(tmp_path)
    output = tmp_path / "summary"

    summarize_experiment(run, output)

    with pytest.raises(
        ValueError,
        match="not empty",
    ):
        summarize_experiment(run, output)


def test_cached_cost_provenance_is_explicitly_unknown(tmp_path):
    run = make_experiment(
        tmp_path,
        cached=True,
    )

    output = tmp_path / "summary"
    summarize_experiment(run, output)

    ledger = pd.read_csv(output / "cost_provenance.csv")

    cached_row = ledger.loc[
        ledger["shot_id"].eq("shot-a") & ledger["condition"].eq("llm_single")
    ].iloc[0]

    assert cached_row["cost_provenance"] == "cached_original_unknown"

    assert cached_row["calls_this_run"] == 0
    assert cached_row["prompt_tokens_this_run"] == 0
    assert pd.isna(cached_row["original_calls_verified"])
    assert pd.isna(cached_row["original_prompt_tokens_verified"])

    summary = pd.read_csv(output / "experiment_summary.csv")

    single = summary.loc[summary["condition"].eq("llm_single")].iloc[0]

    assert single["unknown_original_costs"] == 1
    assert not bool(single["original_cost_complete"])
    assert pd.isna(single["verified_original_tokens"])


def test_fresh_inference_has_verified_cost_records(tmp_path):
    run = make_experiment(tmp_path)
    output = tmp_path / "summary"

    result = summarize_experiment(
        run,
        output,
    )

    assert result["strict_validation_passed"] is True

    ledger = pd.read_csv(output / "cost_provenance.csv")

    assert (ledger["cost_provenance"] == "fresh_trace").all()

    assert (ledger["original_calls_verified"] == 1).all()

    assert (ledger["original_prompt_tokens_verified"] == 100).all()

    assert (ledger["original_completion_tokens_verified"] == 20).all()

    summary = pd.read_csv(output / "experiment_summary.csv")

    assert summary["original_cost_complete"].all()

    assert (summary["verified_original_tokens"] == 240).all()


def test_rejects_inconsistent_usage_summary(tmp_path):
    run = make_experiment(tmp_path)
    path = run / "usage_by_condition.csv"

    usage = pd.read_csv(path)
    usage.loc[0, "calls_this_run"] = 999

    usage.to_csv(
        path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="calls_this_run",
    ):
        summarize_experiment(
            run,
            tmp_path / "summary",
        )


def test_v2_fresh_original_costs_are_reported(tmp_path):
    run = make_experiment(tmp_path)
    path = run / "predictions.csv"

    predictions = pd.read_csv(path)

    predictions["original_cost_provenance"] = "fresh_trace"
    predictions["original_calls"] = predictions["calls"]
    predictions["original_prompt_tokens"] = predictions["prompt_tokens"]
    predictions["original_completion_tokens"] = predictions["completion_tokens"]
    predictions["original_runtime_seconds"] = predictions["runtime_seconds"]

    predictions.to_csv(
        path,
        index=False,
    )

    summarize_experiment(
        run,
        tmp_path / "summary",
    )

    ledger = pd.read_csv(tmp_path / "summary" / "cost_provenance.csv")

    assert ledger["original_calls_verified"].sum() == 4

    assert ledger["original_prompt_tokens_verified"].sum() == 400

    table = pd.read_csv(tmp_path / "summary" / "experiment_summary.csv")

    assert (table["verified_original_tokens"].eq(240)).all()


def test_acceptance_gate_allows_accepted_experiment(tmp_path, monkeypatch):
    run = make_experiment(tmp_path)
    output = tmp_path / "accepted_report"
    calls = []

    def fake_accept(run_dir, expected_shots=None, expected_games=None):
        calls.append((run_dir, expected_shots, expected_games))
        return {"accepted": True}

    monkeypatch.setattr(
        "nba_shots.experiment_summary.accept_experiment",
        fake_accept,
    )

    result = summarize_experiment(
        run,
        output,
        require_accepted=True,
        expected_shots=2,
        expected_games=2,
    )

    assert calls == [(run, 2, 2)]
    assert result["strict_validation_passed"] is True
    assert (output / "experiment_summary.json").exists()
    assert (output / "cost_provenance.csv").exists()


def test_acceptance_gate_rejects_before_writing(tmp_path, monkeypatch):
    from nba_shots.experiment_validation import ValidationError

    run = make_experiment(tmp_path)
    output = tmp_path / "rejected_report"

    def fake_accept(run_dir, expected_shots=None, expected_games=None):
        raise ValidationError("Experiment failed acceptance")

    monkeypatch.setattr(
        "nba_shots.experiment_summary.accept_experiment",
        fake_accept,
    )

    with pytest.raises(ValidationError, match="failed acceptance"):
        summarize_experiment(
            run,
            output,
            require_accepted=True,
            expected_shots=2,
            expected_games=2,
        )

    assert not output.exists()


def test_legacy_reporting_does_not_require_acceptance(tmp_path, monkeypatch):
    run = make_experiment(tmp_path)
    output = tmp_path / "legacy_report"

    def unexpected_acceptance(*args, **kwargs):
        raise AssertionError("Acceptance should be opt-in")

    monkeypatch.setattr(
        "nba_shots.experiment_summary.accept_experiment",
        unexpected_acceptance,
    )

    result = summarize_experiment(run, output)

    assert result["strict_validation_passed"] is True
    assert (output / "experiment_summary.json").exists()


def test_summary_cli_forwards_acceptance_options(monkeypatch, capsys):
    import sys

    from nba_shots import experiment_summary

    captured = {}

    def fake_summary(run_dir, output, **kwargs):
        captured["run_dir"] = run_dir
        captured["output"] = output
        captured.update(kwargs)
        return {"strict_validation_passed": True}

    monkeypatch.setattr(
        experiment_summary,
        "summarize_experiment",
        fake_summary,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment_summary",
            "--run",
            "input_run",
            "--output",
            "output_report",
            "--require-accepted",
            "--shots",
            "30",
            "--games",
            "10",
        ],
    )

    experiment_summary.main()

    assert str(captured["run_dir"]) == "input_run"
    assert str(captured["output"]) == "output_report"
    assert captured["require_accepted"] is True
    assert captured["expected_shots"] == 30
    assert captured["expected_games"] == 10

    assert json.loads(capsys.readouterr().out) == {"strict_validation_passed": True}


def test_summary_cli_rejects_counts_without_acceptance(monkeypatch, capsys):
    import sys

    from nba_shots import experiment_summary

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment_summary",
            "--run",
            "input_run",
            "--output",
            "output_report",
            "--shots",
            "30",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        experiment_summary.main()

    assert exc.value.code == 2
    assert "--shots and --games require --require-accepted" in (capsys.readouterr().err)


# ---------------------------------------------------------------------------------------------
# Unit tests for the per-prediction, per-condition and Markdown helpers.
# ---------------------------------------------------------------------------------------------


def prediction_row(**overrides):
    values = {
        "shot_id": "s1",
        "game_id": "g1",
        "cohort": "c",
        "split": "validation",
        "model": "llm_single",
        "status": "ok",
        "cached": False,
        "calls": 1,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "runtime_seconds": 2.0,
    }
    return SimpleNamespace(**{**values, **overrides})


SELECTED = pd.Series({"game_id": "g1", "cohort": "c", "split": "validation"})


def matching_trace(**result):
    calls = [{"prompt_tokens": 10, "completion_tokens": 5}]
    return {"result": {"status": "ok", "runtime_seconds": 2.0, **result}, "calls": calls}


def test_prediction_provenance_records_fresh_trace_costs():
    record = prediction_provenance(prediction_row(), SELECTED, matching_trace())
    assert record["cost_provenance"] == "fresh_trace"
    assert record["original_calls_verified"] == 1
    assert record["original_prompt_tokens_verified"] == 10
    assert record["original_runtime_seconds_verified"] == 2.0


def test_prediction_provenance_marks_cached_original_cost_unknown():
    row = prediction_row(cached=True, calls=0, prompt_tokens=0, completion_tokens=0)
    trace = {"result": {"status": "ok", "runtime_seconds": 2.0}, "calls": []}
    record = prediction_provenance(row, SELECTED, trace)
    assert record["cost_provenance"] == "cached_original_unknown"
    assert record["original_calls_verified"] is None


@pytest.mark.parametrize(
    ("row", "trace", "message"),
    [
        (prediction_row(game_id="other"), matching_trace(), "metadata differs"),
        (prediction_row(status="error"), matching_trace(), "disagrees with prediction"),
        (prediction_row(calls=2), matching_trace(), "call count"),
        (prediction_row(prompt_tokens=11), matching_trace(), "prompt_tokens differs"),
        (prediction_row(runtime_seconds=9.0), matching_trace(), "runtime differs"),
    ],
)
def test_prediction_provenance_rejects_disagreements(row, trace, message):
    with pytest.raises(ValueError, match=message):
        prediction_provenance(row, SELECTED, trace)


def test_condition_summary_totals_costs_for_one_condition():
    predictions = pd.DataFrame(
        {
            "model": ["a", "a", "b"],
            "cohort": "c",
            "split": "validation",
            "calls": [1, 2, 7],
            "prompt_tokens": [10, 20, 70],
            "completion_tokens": [1, 2, 7],
            "runtime_seconds": [1.0, 2.0, 7.0],
        }
    )
    provenance = pd.DataFrame(
        {
            "condition": ["a", "a", "b"],
            "cohort": "c",
            "split": "validation",
            "cached": [False, True, False],
            "original_prompt_tokens_verified": [10, None, 70],
            "original_completion_tokens_verified": [1, None, 7],
        }
    )
    metric = {
        "model": "a",
        "cohort": "c",
        "split": "validation",
        "n_total": 2,
        "n_scored": 2,
        "n_failed": 0,
        "coverage": 1.0,
        "brier_score": 0.2,
        "log_loss": 0.6,
        "roc_auc": None,
        "accuracy": 0.5,
    }
    summary = condition_summary(metric, predictions, provenance)
    assert (summary["calls_this_run"], summary["total_tokens_this_run"]) == (3, 33)
    assert summary["runtime_seconds_this_run"] == pytest.approx(3.0)
    assert (summary["cache_hits"], summary["fresh_predictions"]) == (1, 1)
    assert summary["original_cost_complete"] is False
    assert summary["verified_original_tokens"] is None
    assert summary["unknown_original_costs"] == 1


def test_summary_markdown_has_one_table_row_per_condition():
    audit = {
        "model": "m",
        "prompt_version": "v1",
        "split": "validation",
        "registered_shots": 4,
        "games": 2,
    }
    item = {
        "condition": "llm_single",
        "shots_succeeded": 3,
        "shots_attempted": 4,
        "brier_score": 0.21234,
        "log_loss": None,
        "calls_this_run": 4,
        "total_tokens_this_run": 100,
        "runtime_seconds_this_run": 12.34,
    }
    lines = summary_markdown(audit, [item])
    assert "Registered shots: 4" in lines
    assert "| llm_single | 3 / 4 | 0.2123 | N/A | 4 | 100 | 12.3 |" in lines
