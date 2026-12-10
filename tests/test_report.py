"""Validate report generation from saved shot prediction artifacts."""

import json

import pandas as pd
import pytest

from nba_shots.evaluation import write_scores
from nba_shots.report import (
    align_to_selection,
    comparison_lines,
    create_report,
    metrics_table,
    outcome_audit,
    outcome_lines,
    success_mask,
)


def test_report_requires_explicit_common_selection(tmp_path):
    a = pd.DataFrame(
        {
            "shot_id": ["a", "b", "c"],
            "game_id": ["1", "2", "3"],
            "cohort": "recent",
            "split": "validation",
            "y_true": [0, 1, 0],
            "model": "xgboost",
            "p_make": [0.4, 0.6, 0.5],
        }
    )
    b = a.iloc[:2].copy()
    b["model"] = "llm_single"
    combined = pd.concat([a, b])
    with pytest.raises(ValueError, match="different evaluation shots"):
        create_report(combined, tmp_path, write_scores)
    selection = b[["cohort", "split", "shot_id"]]
    result = create_report(combined, tmp_path, write_scores, selection)
    assert all(m["n_total"] == 2 for m in result["metrics"])
    assert (tmp_path / "report.md").is_file()


def report_predictions():
    """Four games and eight shots shared by two LLM conditions."""
    rows = []

    for model in ("llm_single", "llm_multi"):
        for i in range(8):
            y_true = i % 2

            rows.append(
                {
                    "shot_id": f"shot-{i}",
                    "game_id": f"game-{i // 2}",
                    "cohort": "kaggle_test",
                    "split": "validation",
                    "model": model,
                    "y_true": y_true,
                    "p_make": (0.3 if y_true == 0 else 0.7)
                    if model == "llm_multi"
                    else (0.4 if y_true == 0 else 0.6),
                    "status": "ok",
                }
            )

    return pd.DataFrame(rows)


def test_report_writes_complete_paired_comparison(tmp_path):
    frame = report_predictions()

    create_report(frame, tmp_path, write_scores)

    report = (tmp_path / "report.md").read_text()
    comparisons = json.loads((tmp_path / "paired_comparisons.json").read_text())

    assert "llm_single 8/8 (100.0%)" in report
    assert "llm_multi 8/8 (100.0%)" in report
    assert "Common-success cohort: 8 / 8" in report

    assert len(comparisons) == 1
    comparison = comparisons[0]

    assert comparison["n_attempted"] == 8
    assert comparison["n_common_success"] == 8
    assert comparison["n_games"] == 4
    assert comparison["baseline_coverage"] == 1.0
    assert comparison["candidate_coverage"] == 1.0


def test_report_preserves_coverage_with_different_failures(tmp_path):
    frame = report_predictions()

    frame.loc[
        frame.model.eq("llm_single") & frame.shot_id.eq("shot-0"),
        ["status", "p_make"],
    ] = ["error", float("nan")]

    frame.loc[
        frame.model.eq("llm_multi") & frame.shot_id.eq("shot-1"),
        ["status", "p_make"],
    ] = ["error", float("nan")]

    create_report(frame, tmp_path, write_scores)

    report = (tmp_path / "report.md").read_text()
    comparisons = json.loads((tmp_path / "paired_comparisons.json").read_text())

    assert "llm_single 7/8 (87.5%)" in report
    assert "llm_multi 7/8 (87.5%)" in report
    assert "Common-success cohort: 6 / 8" in report

    assert len(comparisons) == 1
    comparison = comparisons[0]

    assert comparison["n_common_success"] == 6
    assert comparison["n_excluded_from_pairing"] == 2
    assert comparison["baseline_coverage"] == 0.875
    assert comparison["candidate_coverage"] == 0.875


def test_report_shows_coverage_when_no_common_success(tmp_path):
    frame = report_predictions()

    frame.loc[
        frame.model.eq("llm_multi"),
        ["status", "p_make"],
    ] = ["error", float("nan")]

    create_report(frame, tmp_path, write_scores)

    report = (tmp_path / "report.md").read_text()
    comparisons = json.loads((tmp_path / "paired_comparisons.json").read_text())

    assert "llm_single 8/8 (100.0%)" in report
    assert "llm_multi 0/8 (0.0%)" in report
    assert "No commonly successful shots" in report
    assert comparisons == []


def test_report_shows_coverage_with_insufficient_games(tmp_path):
    frame = report_predictions()

    frame = frame.loc[frame["game_id"].eq("game-0")].copy()

    create_report(frame, tmp_path, write_scores)

    report = (tmp_path / "report.md").read_text()
    comparisons = json.loads((tmp_path / "paired_comparisons.json").read_text())

    assert "llm_single 2/2 (100.0%)" in report
    assert "llm_multi 2/2 (100.0%)" in report
    assert "At least two held-out games" in report
    assert comparisons == []


def test_report_audits_both_shot_outcomes(tmp_path):
    frame = report_predictions()

    create_report(frame, tmp_path, write_scores)

    audits = json.loads((tmp_path / "outcome_audit.json").read_text(encoding="utf-8"))
    report = (tmp_path / "report.md").read_text(encoding="utf-8")

    assert len(audits) == 1

    audit = audits[0]
    assert audit["total_shots"] == 8
    assert audit["made_shots"] == 4
    assert audit["missed_shots"] == 4
    assert audit["make_rate"] == 0.5
    assert audit["both_outcomes_present"] is True

    assert "Unique shots: 8" in report
    assert "Made shots: 4" in report
    assert "Missed shots: 4" in report
    assert "Make rate: 50.0%" in report
    assert "Only one shot outcome is represented" not in report


def test_report_warns_when_only_made_shots_are_present(tmp_path):
    frame = report_predictions()
    frame = frame.loc[frame["shot_id"].isin(["shot-1", "shot-3"])].copy()

    create_report(frame, tmp_path, write_scores)

    audits = json.loads((tmp_path / "outcome_audit.json").read_text(encoding="utf-8"))
    report = (tmp_path / "report.md").read_text(encoding="utf-8")

    assert len(audits) == 1

    audit = audits[0]
    assert audit["total_shots"] == 2
    assert audit["made_shots"] == 2
    assert audit["missed_shots"] == 0
    assert audit["make_rate"] == 1.0
    assert audit["both_outcomes_present"] is False

    assert "Make rate: 100.0%" in report
    assert "Only one shot outcome is represented" in report
    assert "ROC-AUC is undefined" in report


# ---------------------------------------------------------------------------------------------
# Unit tests for the report helpers.
# ---------------------------------------------------------------------------------------------


def two_model_rows():
    rows = []
    for model in ("xgboost", "llm_single"):
        for shot, y in [("a", 0), ("b", 1), ("b2", 1)]:
            rows.append(
                {
                    "shot_id": shot,
                    "game_id": "1",
                    "cohort": "c",
                    "split": "validation",
                    "model": model,
                    "y_true": y,
                    "p_make": 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_align_without_selection_returns_matching_predictions_unchanged():
    rows = two_model_rows()
    assert align_to_selection(rows, None).equals(rows)


def test_align_restricts_rows_to_selection():
    selection = pd.DataFrame({"cohort": ["c"], "split": ["validation"], "shot_id": ["a"]})
    aligned = align_to_selection(two_model_rows(), selection)
    assert set(aligned.shot_id) == {"a"} and len(aligned) == 2


def test_align_rejects_duplicate_selection_rows():
    selection = pd.DataFrame(
        {"cohort": ["c"] * 2, "split": ["validation"] * 2, "shot_id": ["a"] * 2}
    )
    with pytest.raises(ValueError, match="unique cohort/split/shot_id"):
        align_to_selection(two_model_rows(), selection)


def test_align_rejects_selection_without_keys():
    with pytest.raises(ValueError, match="unique cohort/split/shot_id"):
        align_to_selection(two_model_rows(), pd.DataFrame({"shot_id": ["a"]}))


def test_align_rejects_selected_shot_without_predictions():
    selection = pd.DataFrame(
        {"cohort": ["c", "c"], "split": ["validation"] * 2, "shot_id": ["a", "missing"]}
    )
    with pytest.raises(ValueError, match="no predictions"):
        align_to_selection(two_model_rows(), selection)


def test_outcome_audit_counts_each_shot_once():
    audit = outcome_audit("c", "validation", two_model_rows())
    assert audit["total_shots"] == 3
    assert (audit["made_shots"], audit["missed_shots"]) == (2, 1)
    assert audit["make_rate"] == pytest.approx(2 / 3)
    assert audit["both_outcomes_present"] is True


def test_outcome_lines_warn_only_with_one_class():
    audit = outcome_audit("c", "validation", two_model_rows())
    assert not any("Warning" in line for line in outcome_lines(audit))
    one_class = {**audit, "missed_shots": 0, "both_outcomes_present": False}
    assert any("Warning" in line for line in outcome_lines(one_class))


def test_metrics_table_formats_values_and_filters_by_group():
    metrics = [
        {
            "cohort": "c",
            "split": "validation",
            "model": "m",
            "n_scored": 2,
            "n_total": 3,
            "brier_score": 0.25,
            "log_loss": 0.69315,
            "roc_auc": None,
            "accuracy": 0.5,
        },
        {"cohort": "other", "split": "validation", "model": "skip"},
    ]
    lines = metrics_table(metrics, "c", "validation")
    assert len(lines) == 3
    assert lines[2] == "| m | 2 / 3 | 0.25000 | 0.69315 | undefined | 0.50000 |"


def test_success_mask_without_status_counts_every_row():
    assert success_mask(pd.DataFrame({"x": [1, 2]})).tolist() == [True, True]


def test_success_mask_uses_status_column():
    frame = pd.DataFrame({"status": ["ok", "error"]})
    assert success_mask(frame).tolist() == [True, False]


def test_comparison_lines_skip_pairs_that_are_absent():
    lines, results = comparison_lines(two_model_rows(), "c", "validation")
    assert lines == [] and results == []


def test_comparison_lines_report_reason_when_comparison_fails():
    rows = two_model_rows().replace({"llm_single": "llm_multi", "xgboost": "llm_single"})
    lines, results = comparison_lines(rows, "c", "validation")
    assert results == []
    assert lines[0].startswith("- Prediction coverage: llm_single 3/3")
    assert "comparison unavailable" in lines[1]
