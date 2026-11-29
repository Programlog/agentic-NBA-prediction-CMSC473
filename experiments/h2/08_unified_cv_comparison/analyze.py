"""Experiment 08 analysis: seven models on the same H1 shots, as fixed in protocol.md.

    python experiments/h2/08_unified_cv_comparison/analyze.py RUN OUT

RUN is the predict-llm output directory (artifacts/h2_08_unified_test_200). OUT must be new or
empty. The four H1 models are read from their saved six-seed averaged predictions for the same
split and restricted to the LLM run's selected shots; nothing is refit or rescored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from nba_shots.agents import prompt_features
from nba_shots.common import BOX_FEATURES, H1_LLM_FEATURES, PREDICTION_COLUMNS, sha256
from nba_shots.evaluation import paired_common_success_comparison, score_predictions

COHORT = Path("data/processed/basketevent_cohort_rebuild")
H1 = {
    "test": Path("reports/basketevent_h1_test/test_predictions_seed_mean.csv"),
    "validation": Path("reports/basketevent_h1_test/validation_predictions_seed_mean.csv"),
}
LLMS = ["llm_single", "llm_single_budget", "llm_multi"]
H1_MODELS = ["constant", "logistic_regression", "xgboost", "xgboost_boxes"]
MODELS = H1_MODELS + LLMS
PRIMARY = ("llm_single_budget", "llm_multi")
SECONDARY = [
    ("xgboost_boxes", "llm_multi"),
    ("xgboost", "llm_multi"),
    ("llm_single", "llm_multi"),
    ("xgboost", "xgboost_boxes"),
]
SPECIALISTS = [
    "Game context analyst",
    "Player history analyst",
    "Shot mechanics analyst",
    "Defensive context analyst",
]


def load(run: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    spec = json.loads((run / "experiment.json").read_text())
    selection = pd.read_csv(run / "selection.csv", dtype=str)
    llm = pd.read_csv(run / "predictions.csv", dtype={"shot_id": str, "game_id": str})
    if set(llm.model) != set(LLMS) or len(llm) != len(selection) * len(LLMS):
        raise ValueError("The LLM run must hold every condition for every selected shot")
    if set(llm.shot_id) != set(selection.shot_id) != set(spec["spec"]["shot_ids"]):
        raise ValueError("LLM predictions do not match the registered selection")
    split = spec["spec"]["split"]
    h1 = pd.read_csv(H1[split], dtype={"shot_id": str, "game_id": str})
    h1 = h1[h1.shot_id.isin(selection.shot_id) & h1.model.isin(H1_MODELS)].assign(status="ok")
    if len(h1) != len(selection) * len(H1_MODELS):
        raise ValueError("Saved H1 predictions do not cover every selected shot")
    truth = llm.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]]
    check = h1.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]]
    if not truth.sort_index().equals(check.sort_index()):
        raise ValueError("H1 and LLM files disagree on labels or games")
    columns = [*PREDICTION_COLUMNS, "status"]
    combined = pd.concat([h1[columns], llm[[*columns, "error"]]], ignore_index=True)
    combined["model"] = pd.Categorical(combined.model, MODELS, ordered=True)
    combined = combined.sort_values(["model", "shot_id"]).reset_index(drop=True)
    combined["model"] = combined.model.astype(str)
    return combined, spec, selection


def metrics(rows: pd.DataFrame) -> list[dict]:
    scored = {s["model"]: s for s in score_predictions(rows)}
    out = []
    for model in MODELS:
        part = rows[rows.model.eq(model)]
        ok = part[part.status.eq("ok")]
        s = scored[model]
        out.append(
            {
                "model": model,
                "shots": len(part),
                "succeeded": len(ok),
                "coverage": s["coverage"],
                "brier": s["brier_score"],
                "log_loss": s["log_loss"],
                "roc_auc": s["roc_auc"],
                "accuracy": s["accuracy"],
                "mean_p_make": float(ok.p_make.mean()) if len(ok) else None,
                "make_rate": float(ok.y_true.mean()) if len(ok) else None,
            }
        )
    return out


def prompt_inputs(run_spec: dict, selection: pd.DataFrame) -> dict:
    """The exact features each LLM saw, rebuilt from the cohort the run hashed."""
    shots, boxes = COHORT / "shots.parquet", COHORT / "box_features.parquet"
    if (sha256(shots), sha256(boxes)) != (run_spec["shots_sha256"], run_spec["cv_sha256"]):
        raise ValueError(f"{COHORT} is not the cohort the run used")
    table = pd.read_parquet(shots).merge(
        pd.read_parquet(boxes)[["shot_id", *sorted(BOX_FEATURES)]], on="shot_id"
    )
    table = table[table.shot_id.isin(selection.shot_id)]
    return {r["shot_id"]: prompt_features(r, H1_LLM_FEATURES) for r in table.to_dict("records")}


def verdict(interval: list[float]) -> str:
    lo, hi = interval
    if hi < 0:
        return "improves"
    if lo > 0:
        return "worse"
    return "no detectable difference"


def read_traces(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def call_records(run: Path, inputs: dict) -> list[dict]:
    """One record per shot and condition: each call's role, probability and rationale.

    A resumed run logs cached results with no calls and archives earlier traces under
    execution_history/, so the calls behind each final answer are taken from the execution that
    made them: the latest trace that made fresh calls with the same cache key.
    """
    fresh = {}
    history = sorted(run.glob("execution_history/*/traces.jsonl"))
    earlier = [t for path in history for t in read_traces(path)]
    for trace in sorted(earlier, key=lambda t: t["timestamp"]) + read_traces(run / "traces.jsonl"):
        key = trace["result"]["cache_key_sha256"]
        if trace["calls"]:
            fresh[(trace["shot_id"], trace["condition"], key)] = trace["calls"]
    records = []
    for trace in read_traces(run / "traces.jsonl"):
        result = trace["result"]
        made = fresh.get((trace["shot_id"], trace["condition"], result["cache_key_sha256"]), [])
        calls = []
        for i, call in enumerate(made, 1):
            calls.append(
                {
                    "call": i,
                    "role": call.get("role"),
                    "status": call.get("status"),
                    "p_make": call.get("p_make"),
                    "rationale": call.get("rationale"),
                    "error": call.get("error"),
                    "prompt_tokens": call.get("prompt_tokens"),
                    "completion_tokens": call.get("completion_tokens"),
                    "runtime_seconds": call.get("runtime_seconds"),
                    "cost_usd": call.get("cost_usd"),
                    "provider": call.get("provider"),
                }
            )
        features = inputs.get(trace["shot_id"])
        records.append(
            {
                "shot_id": trace["shot_id"],
                "condition": trace["condition"],
                "status": result["status"],
                "p_make": result["p_make"],
                "error": result.get("error"),
                "cached": result.get("cached"),
                "features": features,
                "calls": calls,
            }
        )
    return records


def worked_example(first: str, rows: pd.DataFrame, records: list[dict], split: str) -> str:
    shot = rows[rows.shot_id.eq(first)]
    made = int(shot.y_true.iloc[0])
    prob = shot.set_index("model").p_make
    multi = next(r for r in records if r["shot_id"] == first and r["condition"] == "llm_multi")
    single = {r["condition"]: r for r in records if r["shot_id"] == first}
    features = multi["features"] or next(
        (r["features"] for r in single.values() if r["features"]), {}
    )

    def pct(p) -> str:
        return "failed" if p is None or pd.isna(p) else f"{100 * p:.0f}%"

    lines = [
        "# Worked example: one test shot, end to end",
        "",
        f"Shot `{first}` (game `{shot.game_id.iloc[0]}`, {split} split). Picked by the rule "
        "fixed in `protocol.md`: the first selected shot ID, whatever its outcome.",
        "",
        "## What every LLM sees",
        "",
        "| Feature | Value |",
        "|---|---|",
    ]
    for key, value in features.items():
        shown = (
            "null (missing)"
            if value is None
            else (f"{value:.3f}".rstrip("0").rstrip(".") if isinstance(value, float) else value)
        )
        lines.append(f"| `{key}` | {shown} |")
    lines += ["", "## Multi-agent system (`llm_multi`)", ""]
    for call in multi["calls"]:
        role = call["role"] or "unknown role"
        lines += [
            f"**{role}:** {pct(call['p_make'])}",
            "",
            f"> {call['rationale'] or call['error'] or 'no rationale recorded'}",
            "",
        ]
    lines += [
        "## Every model's probability for this shot",
        "",
        "| Model | P(make) |",
        "|---|---|",
    ]
    names = {
        "constant": "Constant (training make rate)",
        "logistic_regression": "Logistic regression",
        "xgboost": "XGBoost baseline",
        "xgboost_boxes": "XGBoost + boxes",
        "llm_single": "Single LLM, 1 call",
        "llm_single_budget": "Single LLM, same calls as multi-agent",
        "llm_multi": "Multi-agent LLM",
    }
    for model in MODELS:
        lines.append(f"| {names[model]} | {pct(prob.get(model))} |")
    lines += [
        "",
        f"**Actual outcome:** {'made' if made else 'missed'}.",
        "",
        "One shot shows how the system reasons; it says nothing about which model is better.",
        "",
    ]
    return "\n".join(lines)


def main(run: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    rows, spec, selection = load(run)
    split = spec["spec"]["split"]

    ok = rows.status.eq("ok")
    every_ok = ok.groupby(rows.shot_id).all()
    common_ids = set(every_ok[every_ok].index)
    common = rows[rows.shot_id.isin(common_ids)]

    comparisons = {}
    for baseline, candidate in [PRIMARY, *SECONDARY]:
        res = paired_common_success_comparison(rows, baseline, candidate)
        res["verdict"] = verdict(res["brier_delta_95pct_interval"])
        comparisons[f"{candidate} - {baseline}"] = res

    records = call_records(run, prompt_inputs(spec["spec"], selection))
    # Every execution of the run, oldest first: archived ones, then the latest.
    executions = sorted(
        run.glob("execution_history/*/usage_by_condition.csv"), key=lambda p: p.stat().st_mtime
    ) + [run / "usage_by_condition.csv"]
    usage_by_execution = [
        {
            "execution": str(path.parent.relative_to(run)).replace("\\", "/"),
            "usage": pd.read_csv(path).to_dict("records"),
        }
        for path in executions
    ]
    provenance_path = run.parent / f"{run.name}_provenance.txt"
    # Kept as ordered lines: the runner appends one block per attempt, so keys repeat.
    provenance = (
        [line for line in provenance_path.read_text().splitlines() if "=" in line]
        if provenance_path.exists()
        else None
    )
    run_spec = spec["spec"]
    by_condition = {}
    for r in records:
        t = by_condition.setdefault(
            r["condition"],
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "runtime_seconds": 0.0,
                "cost_usd": 0.0,
            },
        )
        for c in r["calls"]:
            t["calls"] += 1
            t["prompt_tokens"] += c["prompt_tokens"] or 0
            t["completion_tokens"] += c["completion_tokens"] or 0
            t["runtime_seconds"] += c["runtime_seconds"] or 0
            t["cost_usd"] += c["cost_usd"] or 0
    calls_per_shot = (
        rows[rows.model.isin(LLMS)]
        .merge(
            pd.read_csv(run / "predictions.csv", dtype={"shot_id": str})[
                ["shot_id", "model", "calls", "original_calls"]
            ],
            on=["shot_id", "model"],
        )
        .pivot(index="shot_id", columns="model", values="original_calls")
    )
    budget_matched = bool(
        (calls_per_shot["llm_single_budget"] == calls_per_shot["llm_multi"]).all()
    )

    experiment = {
        "protocol": "experiments/h2/08_unified_cv_comparison/protocol.md",
        "run_directory": str(run).replace("\\", "/"),
        "model": run_spec["model"],
        "model_digest": run_spec["model_digest"],
        "prompt_version": run_spec["prompt_version"],
        "feature_set": run_spec.get("feature_set"),
        "agent_layout": run_spec.get("agent_layout"),
        "split": split,
        "seed": run_spec["seed"],
        "sampling_method": run_spec["sampling_method"],
        "conditions": run_spec["conditions"],
        "hashes": {
            "shots_sha256": run_spec["shots_sha256"],
            "box_features_sha256": run_spec["cv_sha256"],
            "eligible_shots_sha256": run_spec.get("eligible_shots_sha256"),
            "agents_py_sha256": run_spec["implementation_sha256"],
        },
        "provenance": provenance,
        "environment": spec.get("environment"),
        "started_at": spec.get("started_at"),
        "usage_by_execution": usage_by_execution,
        "usage_from_traces": by_condition,
        "budget_matched_every_shot": budget_matched,
        "calls_per_shot": {
            m: {str(k): int(v) for k, v in calls_per_shot[m].value_counts().items()} for m in LLMS
        },
    }

    multi_calls = [r for r in records if r["condition"] == "llm_multi"]
    roles_seen = {}
    for r in multi_calls:
        for c in r["calls"][:-1]:
            roles_seen[c["role"]] = roles_seen.get(c["role"], 0) + 1
    # Descriptive, added after the test run: average probability each multi-agent role gave.
    role_probs = {}
    for r in multi_calls:
        for c in r["calls"]:
            if c["p_make"] is not None:
                role_probs.setdefault(c["role"], []).append(c["p_make"])
    mean_p_by_role = {role: round(sum(ps) / len(ps), 4) for role, ps in role_probs.items()}
    missing_features = {}
    for r in multi_calls:
        for k, v in (r["features"] or {}).items():
            if v is None:
                missing_features[k] = missing_features.get(k, 0) + 1

    summary = {
        "protocol": experiment["protocol"],
        "split": split,
        "shots": len(selection),
        "games": int(selection.game_id.nunique()),
        "shots_every_model_succeeded": len(common_ids),
        "metrics_common_shots": metrics(common),
        "metrics_all_attempted": metrics(rows),
        "primary": f"{PRIMARY[1]} - {PRIMARY[0]}",
        "comparisons": comparisons,
        "failures": rows.loc[~ok, ["shot_id", "model", "error"]].to_dict("records"),
        "specialist_calls": roles_seen,
        "multi_agent_mean_p_make_by_role": mean_p_by_role,
        "missing_inputs_null_in_prompt": missing_features,
        "budget_matched_every_shot": budget_matched,
    }

    rows.to_csv(out / "predictions.csv", index=False)
    selection.to_csv(out / "selection.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    (out / "experiment.json").write_text(json.dumps(experiment, indent=2, default=float) + "\n")
    with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")
    first = sorted(selection.shot_id)[0]
    (out.parent / f"worked_example{'' if split == 'test' else '_' + split}.md").write_text(
        worked_example(first, rows, records, split), encoding="utf-8"
    )

    table = pd.DataFrame(summary["metrics_common_shots"]).set_index("model")
    print(table.round(4).to_string())
    for name, res in comparisons.items():
        lo, hi = res["brier_delta_95pct_interval"]
        print(
            f"{name}: {res['brier_delta_candidate_minus_baseline']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            f" {res['verdict']} (n={res['n_common_success']}/{res['n_attempted']})"
        )
    print("budget matched on every shot:", budget_matched)
    print("failures:", len(summary["failures"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
