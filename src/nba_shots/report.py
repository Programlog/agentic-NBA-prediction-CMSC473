"""Build a cohort-separated Markdown report from saved prediction files.

``create_report`` (``nba-shots report``) aligns every model to the same shots (optionally to an
explicit ``--selection``), scores them, and writes ``report.md`` with an outcome audit, a metrics
table and paired Brier comparisons for the standard model pairs. Failed predictions are counted
in coverage, never dropped silently.

Usage::

    uv run nba-shots report --predictions run1/validation_predictions.csv llm/predictions.csv
        --selection selection.csv --output reports/val
"""

from pathlib import Path

import pandas as pd

from .common import utc_now, write_json
from .evaluation import paired_common_success_comparison

# Model pairs compared in every report when both models are present (baseline, candidate).
COMPARISON_PAIRS = [
    ("xgboost", "xgboost_cv"),
    ("xgboost", "xgboost_boxes"),
    ("llm_single", "llm_multi"),
    ("llm_single_budget", "llm_multi"),
    ("llm_single_decomposed", "llm_multi"),
    ("llm_single_ensemble", "llm_multi"),
]

SELECTION_KEYS = ["cohort", "split", "shot_id"]

INTERPRETATION_LIMITS = [
    "## Interpretation limits",
    "",
    "- Validation results are development evidence, not final test results.",
    "- Kaggle and recent-video scores cannot establish a CV improvement across datasets.",
    "- A bootstrap interval spanning zero does not establish an improvement.",
    "- Review clip availability, pose failures, game count and player coverage before "
    "generalizing a video-cohort result.",
    "",
]


def align_to_selection(predictions: pd.DataFrame, selection: pd.DataFrame | None) -> pd.DataFrame:
    """Restrict predictions to an explicit selection and check every model covers the same shots.

    Without a selection the predictions are returned unchanged, but models must still have been
    scored on identical shots within each cohort/split. Raises ValueError if the selection has
    duplicate or missing keys, if models cover different shots, or if a selected shot has no
    prediction at all.
    """
    if selection is not None:
        if not set(SELECTION_KEYS) <= set(selection) or selection.duplicated(SELECTION_KEYS).any():
            raise ValueError("Selection requires unique cohort/split/shot_id rows")

        predictions = predictions.merge(
            selection[SELECTION_KEYS], on=SELECTION_KEYS, how="inner", validate="many_to_one"
        )

    for _, group in predictions.groupby(["cohort", "split"]):
        expected = set(group.shot_id)

        for _, model_rows in group.groupby("model"):
            if set(model_rows.shot_id) != expected:
                raise ValueError("Models have different evaluation shots; use --selection to align")

    if selection is not None:
        actual = set(predictions[SELECTION_KEYS].itertuples(index=False, name=None))
        wanted = set(selection[SELECTION_KEYS].itertuples(index=False, name=None))

        if actual != wanted:
            raise ValueError("Some selected evaluation shots have no predictions")

    return predictions


def outcome_audit(cohort: str, split: str, rows: pd.DataFrame) -> dict:
    """Count made and missed shots once per shot (not once per model) for one cohort/split."""
    unique_shots = rows.drop_duplicates(subset=["shot_id"])
    made = int(unique_shots["y_true"].eq(1).sum())
    missed = int(unique_shots["y_true"].eq(0).sum())
    total = len(unique_shots)
    return {
        "cohort": cohort,
        "split": split,
        "total_shots": total,
        "made_shots": made,
        "missed_shots": missed,
        "make_rate": made / total,
        "both_outcomes_present": made > 0 and missed > 0,
    }


def outcome_lines(audit: dict) -> list[str]:
    """Markdown section header and outcome composition, warning when one class is absent."""
    both_classes = audit["both_outcomes_present"]
    return [
        f"## {audit['cohort']} / {audit['split']}",
        "",
        "### Shot outcome composition",
        "",
        f"- Unique shots: {audit['total_shots']}",
        f"- Made shots: {audit['made_shots']}",
        f"- Missed shots: {audit['missed_shots']}",
        f"- Make rate: {audit['make_rate']:.1%}",
        f"- Both outcome classes present: {'yes' if both_classes else 'no'}",
        "",
        *(
            [
                "**Warning:** Only one shot outcome is represented. "
                "ROC-AUC is undefined, and this sample cannot evaluate "
                "discrimination between made and missed shots.",
                "",
            ]
            if not both_classes
            else []
        ),
    ]


def metrics_table(metrics: list[dict], cohort: str, split: str) -> list[str]:
    """Markdown table of the scored metrics for one cohort/split ("undefined" for None)."""
    lines = [
        "| Model | Scored / total | Brier | Log loss | ROC-AUC | Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        if (m["cohort"], m["split"]) != (cohort, split):
            continue

        values = [
            "undefined" if m[k] is None else f"{m[k]:.5f}"
            for k in ["brier_score", "log_loss", "roc_auc", "accuracy"]
        ]

        lines.append(
            f"| {m['model']} | {m['n_scored']} / {m['n_total']} | " + " | ".join(values) + " |"
        )
    return lines


def success_mask(rows: pd.DataFrame) -> pd.Series:
    """True for successful predictions; every row counts as a success without a status column."""
    return rows["status"].eq("ok") if "status" in rows else pd.Series(True, index=rows.index)


def comparison_lines(rows: pd.DataFrame, cohort: str, split: str) -> tuple[list[str], list[dict]]:
    """Coverage and paired Brier comparison lines for each ``COMPARISON_PAIRS`` pair present.

    Coverage is always reported. When the comparison itself cannot run (for example, too few
    games), the reason is written into the report instead of failing the whole report.

    Returns:
        ``(markdown_lines, comparison_results)``.
    """
    lines, comparisons = [], []
    for base, candidate in COMPARISON_PAIRS:
        if not {base, candidate} <= set(rows.model):
            continue
        base_ok = success_mask(rows.loc[rows["model"].eq(base)])
        candidate_ok = success_mask(rows.loc[rows["model"].eq(candidate)])

        # Always report coverage, even if comparison cannot proceed.
        lines.append(
            f"- Prediction coverage: "
            f"{base} {int(base_ok.sum())}/{len(base_ok)} "
            f"({base_ok.mean():.1%}); "
            f"{candidate} {int(candidate_ok.sum())}/{len(candidate_ok)} "
            f"({candidate_ok.mean():.1%})."
        )

        try:
            result = paired_common_success_comparison(rows, base, candidate)
        except ValueError as error:
            lines.append(f"- {candidate} versus {base}: comparison unavailable: {error}.")
            continue

        comparisons.append({"cohort": cohort, "split": split, **result})
        lo, hi = result["brier_delta_95pct_interval"]
        lines.append(
            f"- Common-success cohort: "
            f"{result['n_common_success']} / "
            f"{result['n_attempted']} attempted shots."
        )
        lines.append(
            f"- {candidate} \u2212 {base}: Brier difference "
            f"{result['brier_delta_candidate_minus_baseline']:.5f}, "
            f"95% game-bootstrap interval [{lo:.5f}, {hi:.5f}]."
        )
    return lines, comparisons


def create_report(predictions: pd.DataFrame, output, scorer, selection=None) -> dict:
    """Score aligned predictions and write ``report.md`` plus JSON audits to ``output``.

    Args:
        predictions: Rows in the shared prediction schema, possibly from several files.
        output: Report directory (created if needed).
        scorer: ``evaluation.write_scores``-compatible function; injected so tests can fake it.
        selection: Optional DataFrame of ``cohort``/``split``/``shot_id`` rows to report on.

    Writes ``report.md``, ``predictions.csv``, ``paired_comparisons.json``,
    ``outcome_audit.json``, ``selection_audit.json`` and the scorer's metric files.

    Returns:
        ``{"report": <path to report.md>, "metrics": <scorer output>}``.
    """
    original_rows = len(predictions)
    predictions = align_to_selection(predictions, selection)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    metrics = scorer(predictions, output, prefix="combined")

    predictions.to_csv(output / "predictions.csv", index=False)

    lines = [
        "# NBA shot probability experiments",
        "",
        f"Generated: {utc_now()}",
        "",
        "Results below are separated by dataset and partition. Lower Brier score and log "
        "loss are better; inspect reliability diagrams separately for calibration.",
        "",
    ]

    comparisons = []
    outcome_audits = []

    for (cohort, split), rows in predictions.groupby(["cohort", "split"]):
        audit = outcome_audit(cohort, split, rows)
        outcome_audits.append(audit)
        pair_lines, pair_results = comparison_lines(rows, cohort, split)
        comparisons.extend(pair_results)
        lines += [
            *outcome_lines(audit),
            *metrics_table(metrics, cohort, split),
            "",
            *pair_lines,
            "",
            "Metrics with incomplete coverage describe successful predictions only. "
            "Paired comparisons require matching attempted shot IDs and use only "
            "shots where both models succeeded. Coverage is reported separately; "
            "common-success results may be biased when failures are not random.",
            "",
        ]

    lines += INTERPRETATION_LIMITS

    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")

    write_json(output / "paired_comparisons.json", comparisons)
    write_json(output / "outcome_audit.json", outcome_audits)

    write_json(
        output / "selection_audit.json",
        {
            "input_prediction_rows": original_rows,
            "reported_prediction_rows": len(predictions),
            "explicit_selection": selection is not None,
        },
    )

    return {
        "report": str(output / "report.md"),
        "metrics": metrics,
    }
