"""Experiment 09 analysis: anchored LLM conditions and the saved H1 models on the same shots.

    python experiments/h2/09_anchored_multi_agent/analyze.py RUN SPLIT OUT

RUN is a run_experiments.py output directory, SPLIT is validation or test, OUT must be new or
empty. The H1 models are read from their saved six-seed averaged predictions for that split and
restricted to the selected shots; nothing is refit or rescored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from nba_shots.evaluation import paired_common_success_comparison, score_predictions

HERE = Path(__file__).resolve().parent
H1 = {
    "test": Path("reports/basketevent_h1_test/test_predictions_seed_mean.csv"),
    "validation": Path("reports/basketevent_h1_test/validation_predictions_seed_mean.csv"),
}
H1_MODELS = ["constant", "logistic_regression", "xgboost", "xgboost_boxes"]
LLM_ORDER = ["llm_single", "llm_single_budget", "llm_multi_anchor", "llm_multi_delta"]
MULTI = ["llm_multi_anchor", "llm_multi_delta"]


def verdict(interval: list[float]) -> str:
    lo, hi = interval
    return "improves" if hi < 0 else "worse" if lo > 0 else "no detectable difference"


def load(run: Path, split: str) -> tuple[pd.DataFrame, list[dict], list[str]]:
    selection = pd.read_csv(HERE / f"selection_{split}.csv", dtype=str)
    records = {}
    for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (r["condition"], r["shot_id"])
        if key not in records or records[key]["status"] != "ok":  # a retry replaces a failure
            records[key] = r
    records = list(records.values())
    llms = [c for c in LLM_ORDER if any(r["condition"] == c for r in records)]
    for c in llms:
        shots = {r["shot_id"] for r in records if r["condition"] == c}
        if shots != set(selection.shot_id):
            raise ValueError(f"{c}: predictions do not cover exactly the selected shots")
    llm = pd.DataFrame(
        {
            "shot_id": r["shot_id"],
            "game_id": r["game_id"],
            "cohort": "basketevent_2025_26",
            "split": split,
            "model": r["condition"],
            "y_true": r["y_true"],
            "p_make": r["p_make"],
            "status": r["status"],
        }
        for r in records
    )
    h1 = pd.read_csv(H1[split], dtype={"shot_id": str, "game_id": str})
    h1 = h1[h1.shot_id.isin(selection.shot_id) & h1.model.isin(H1_MODELS)].assign(status="ok")
    if len(h1) != len(selection) * len(H1_MODELS):
        raise ValueError("Saved H1 predictions do not cover every selected shot")
    truth = llm.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]]
    check = h1.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]]
    if not truth.sort_index().equals(check.sort_index()):
        raise ValueError("H1 and LLM files disagree on labels or games")
    rows = pd.concat([h1[llm.columns], llm], ignore_index=True)
    order = {m: i for i, m in enumerate(H1_MODELS + llms)}
    rows = rows.sort_values(
        ["model", "shot_id"], key=lambda s: s.map(order) if s.name == "model" else s
    )
    return rows.reset_index(drop=True), records, H1_MODELS + llms


def metrics(rows: pd.DataFrame, models: list[str]) -> list[dict]:
    scored = {s["model"]: s for s in score_predictions(rows)}
    out = []
    for model in models:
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


def comparisons_for(models: list[str]) -> list[tuple[str, str]]:
    """(baseline, candidate) pairs; the first is the primary comparison on the test split."""
    multis = [m for m in MULTI if m in models]
    pairs = []
    for m in multis:
        pairs += [("llm_single_budget", m), ("llm_single", m), ("xgboost_boxes", m), ("xgboost", m)]
    if len(multis) == 2:
        pairs.append(("llm_multi_anchor", "llm_multi_delta"))
    pairs.append(("xgboost_boxes", "llm_single_budget"))
    return pairs


def main(run: Path, split: str, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    rows, records, models = load(run, split)

    ok = rows.status.eq("ok")
    every_ok = ok.groupby(rows.shot_id).all()
    common = rows[rows.shot_id.isin(set(every_ok[every_ok].index))]
    comparisons = {}
    for baseline, candidate in comparisons_for(models):
        res = paired_common_success_comparison(rows, baseline, candidate)
        res["verdict"] = verdict(res["brier_delta_95pct_interval"])
        comparisons[f"{candidate} - {baseline}"] = res

    role_means = {}
    for r in records:
        if r["condition"] in MULTI and r["status"] == "ok":
            for c in r["calls"]:
                role_means.setdefault(r["condition"], {}).setdefault(c["role"], []).append(
                    c["p_make"]
                )
    role_means = {
        cond: {role: round(sum(v) / len(v), 4) for role, v in roles.items()}
        for cond, roles in role_means.items()
    }
    executions = [
        json.loads(line)
        for line in (run / "executions.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    summary = {
        "protocol": "experiments/h2/09_anchored_multi_agent/protocol.md",
        "split": split,
        "shots": int(rows.shot_id.nunique()),
        "games": int(rows.game_id.nunique()),
        "shots_every_model_succeeded": int(every_ok.sum()),
        "metrics_common_shots": metrics(common, models),
        "metrics_all_attempted": metrics(rows, models),
        "comparisons": comparisons,
        "failures": rows.loc[~ok, ["shot_id", "model"]].to_dict("records"),
        "mean_p_make_by_role": role_means,
        "mean_base_rate": round(sum(r["base_rate"] for r in records) / len(records), 4),
        "executions": executions,
    }
    rows.to_csv(out / "predictions.csv", index=False)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for r in sorted(records, key=lambda r: (LLM_ORDER.index(r["condition"]), r["shot_id"])):
            stream.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    table = pd.DataFrame(summary["metrics_common_shots"]).set_index("model")
    print(table.round(4).to_string())
    for name, c in comparisons.items():
        lo, hi = c["brier_delta_95pct_interval"]
        delta = c["brier_delta_candidate_minus_baseline"]
        print(f"{name}: {delta:+.4f} [{lo:+.4f}, {hi:+.4f}] {c['verdict']}")
    print("mean P(make) by role:", json.dumps(role_means, indent=1))
    print("failures:", len(summary["failures"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
