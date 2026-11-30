"""Experiment 11 analysis, as fixed in protocol.md.

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/11_player_skill_retrieval/analyze.py RUN SPLIT OUT

RUN is a run_experiments.py output folder, SPLIT validation or test, OUT a new or empty folder.
Supervised predictions come from results/supervised_<split>_predictions.csv (fit_supervised.py).
Writes predictions.csv, predictions.jsonl, selection.csv, summary.json and worked_example.md.
Statistics reuse experiment 10's functions (game bootstrap, metrics, paired comparison).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from shared import analyze10 as a10  # noqa: E402
from shared import local  # noqa: E402

features = local("features")
runner = local("run_experiments")

SUPERVISED = ["constant", "logistic_regression_cv_ps", "xgboost_cv", "xgboost_cv_ps"]
LLMS = list(runner.CONDITIONS)
AVERAGED = {"llm_multi_ps": "llm_multi_ps_avg", "llm_multi_ps_name": "llm_multi_ps_name_avg"}
MODELS = SUPERVISED + LLMS
NAMES = {
    "constant": "Constant",
    "logistic_regression_cv_ps": "Logistic regression + CV + PS",
    "xgboost_cv": "XGBoost + CV",
    "xgboost_cv_ps": "XGBoost + CV + PS",
    "llm_single_budget_ps": "Single LLM + PS",
    "llm_multi_ps": "Multi-agent + PS",
    "llm_single_budget_ps_name": "Single LLM + PS + name",
    "llm_multi_ps_name": "Multi-agent + PS + name",
    "llm_multi_ps_avg": "Multi-agent + PS, plain average",
    "llm_multi_ps_name_avg": "Multi-agent + PS + name, plain average",
}
# (baseline, candidate): the primary family, Bonferroni across 5.
PRIMARY = [
    ("xgboost_cv", "xgboost_cv_ps"),
    ("llm_single_budget_ps_name", "llm_multi_ps_name"),
    ("xgboost_cv_ps", "llm_multi_ps_name"),
    ("xgboost_cv_ps", "llm_single_budget_ps_name"),
    ("llm_multi_ps", "llm_multi_ps_name"),
]
SECONDARY = [
    ("llm_single_budget_ps", "llm_multi_ps"),
    ("xgboost_cv_ps", "llm_multi_ps"),
    ("xgboost_cv_ps", "llm_single_budget_ps"),
    ("llm_single_budget_ps", "llm_single_budget_ps_name"),
    ("llm_multi_ps", "llm_multi_ps_avg"),
    ("llm_multi_ps_name", "llm_multi_ps_name_avg"),
    ("llm_single_budget_ps", "llm_multi_ps_avg"),
    ("llm_single_budget_ps_name", "llm_multi_ps_name_avg"),
    ("xgboost_cv_ps", "llm_multi_ps_name_avg"),
]
ALPHA = 0.05
BUCKETS = [("0", 0, 0), ("1-99", 1, 99), ("100+", 100, 10**9)]


def logit_average(ps: list[float]) -> float:
    """The plain aggregator: mean of the specialists' log-odds (clipped to [0.01, 0.99])."""
    p = np.clip(np.asarray(ps, float), 0.01, 0.99)
    z = np.log(p / (1 - p)).mean()
    return float(1 / (1 + math.exp(-z)))


def load(run: Path, split: str) -> tuple[pd.DataFrame, list[dict]]:
    selection = pd.read_csv(HERE / f"selection_{split}.csv", dtype=str)
    records = {}
    for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (r["condition"], r["shot_id"])
        if key not in records or records[key]["status"] != "ok":  # a retry replaces a failure
            records[key] = r
    records = list(records.values())
    for model in LLMS:
        if {r["shot_id"] for r in records if r["condition"] == model} != set(selection.shot_id):
            raise ValueError(f"{model}: predictions do not cover exactly the selected shots")
    for r in records:
        if set(r["shown_features"]) != features.FEATURES[r["feature_condition"]]:
            raise ValueError(f"{r['condition']} {r['shot_id']}: wrong features")
        if r["status"] == "ok" and len(r["calls"]) != runner.CALLS_PER_SHOT:
            raise ValueError(f"{r['condition']} {r['shot_id']}: {len(r['calls'])} calls")
    llm = []
    for r in records:
        base = {"shot_id": r["shot_id"], "game_id": r["game_id"], "y_true": r["y_true"]}
        llm.append({**base, "model": r["condition"], "p_make": r["p_make"], "status": r["status"]})
        if r["condition"] in AVERAGED:
            ok = r["status"] == "ok"
            p = logit_average([c["p_make"] for c in r["calls"][:4]]) if ok else None
            llm.append(
                {**base, "model": AVERAGED[r["condition"]], "p_make": p, "status": r["status"]}
            )
    llm = pd.DataFrame(llm)
    sup = pd.read_csv(
        HERE / "results" / f"supervised_{split}_predictions.csv",
        dtype={"shot_id": str, "game_id": str},
    )
    sup = sup[["shot_id", "game_id", "model", "y_true", "p_make"]].assign(status="ok")
    if set(sup.shot_id) != set(selection.shot_id) or set(sup.model) != set(SUPERVISED):
        raise ValueError("Supervised predictions do not cover the selection")
    truth = llm.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]].sort_index()
    check = sup.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]].sort_index()
    if not truth.equals(check):
        raise ValueError("Supervised and LLM files disagree on labels or games")
    rows = pd.concat([sup, llm], ignore_index=True)
    order = [*MODELS, *AVERAGED.values()]
    rows["model"] = pd.Categorical(rows.model, order, ordered=True)
    rows = rows.sort_values(["model", "shot_id"]).reset_index(drop=True)
    rows["model"] = rows.model.astype(str)
    return rows, records


def llm_costs(records: list[dict]) -> dict:
    """Per condition as if run alone: every call counts, cached or not."""
    out = {}
    for model in LLMS:
        recs = [r for r in records if r["condition"] == model and r["status"] == "ok"]
        per = lambda key: [sum((u.get(key) or 0) for u in r["call_usage"]) for r in recs]  # noqa: E731
        calls = [len(r["call_usage"]) for r in recs]
        out[model] = {
            "shots": len(recs),
            "calls_per_shot_counts": {str(k): calls.count(k) for k in sorted(set(calls))},
            "prompt_tokens_per_shot": float(np.mean(per("prompt_tokens"))),
            "completion_tokens_per_shot": float(np.mean(per("completion_tokens"))),
            "cost_usd_per_shot": float(np.mean(per("cost_usd"))),
            "latency_seconds_per_shot": float(np.mean(per("runtime_seconds"))),
        }
    return out


def spend(run: Path) -> dict:
    lines = (run / "cache.jsonl").read_text(encoding="utf-8").splitlines()
    usage = [json.loads(x)["usage"] for x in lines]
    return {
        "new_calls": len(usage),
        "cost_usd": round(sum(u.get("cost_usd") or 0 for u in usage), 4),
        "providers": sorted({str(u.get("provider")) for u in usage}),
    }


def roles(records: list[dict]) -> dict:
    """Mean and SD of P(make) by role, and how often the aggregator copies one specialist."""
    out = {}
    for cond in AVERAGED:
        recs = [r for r in records if r["condition"] == cond and r["status"] == "ok"]
        by = {}
        for r in recs:
            for c in r["calls"]:
                by.setdefault(c["role"], []).append(c["p_make"])
        copies = [
            any(abs(r["calls"][4]["p_make"] - c["p_make"]) < 1e-9 for c in r["calls"][:4])
            for r in recs
        ]
        near_base = [abs(r["calls"][4]["p_make"] - r["base_rate"]) <= 0.005 for r in recs]
        out[cond] = {
            "mean_p_make": {k: round(float(np.mean(v)), 4) for k, v in by.items()},
            "sd_p_make": {k: round(float(np.std(v)), 4) for k, v in by.items()},
            "plain_average_mean": round(
                float(
                    np.mean([logit_average([c["p_make"] for c in r["calls"][:4]]) for r in recs])
                ),
                4,
            ),
            "mean_base_rate": round(float(np.mean([r["base_rate"] for r in recs])), 4),
            "aggregator_copies_a_specialist": round(float(np.mean(copies)), 4),
            "aggregator_within_half_point_of_base_rate": round(float(np.mean(near_base)), 4),
        }
    return out


def buckets(table: pd.DataFrame, attempts: pd.Series, models: list[str]) -> dict:
    out = {}
    for label, lo, hi in BUCKETS:
        t = table[attempts.reindex(table.index).between(lo, hi)]
        out[label] = {"shots": len(t), "make_rate": float(t.y_true.mean()) if len(t) else None}
        for m in models:
            ok = t[m].notna()
            out[label][m] = float(((t[m][ok] - t.y_true[ok]) ** 2).mean()) if ok.any() else None
    return out


def pct(p) -> str:
    return "–" if p is None or (isinstance(p, float) and math.isnan(p)) else f"{100 * p:.1f}%"


def worked_example(table: pd.DataFrame, records: list[dict], rows: dict, split: str) -> str:
    by = {(r["condition"], r["shot_id"]): r for r in records}
    shot = next(s for s in sorted(table.index) if rows[s]["ps_zone_attempts"] >= 100)
    inputs = runner.shot_inputs(rows[shot])
    row = table.loc[shot]
    lines = [
        "# Worked example: one shot with prior-season skill, with and without the name",
        "",
        f"Shot `{shot}` ({split} split). Chosen by the rule fixed in `protocol.md`: the first "
        "selected shot ID in sorted order whose shooter has 100+ prior-season zone attempts, "
        "whatever its outcome.",
        "",
        "## Inputs",
        "",
        "| Input | Value | Seen by |",
        "|---|---|---|",
    ]
    for k in sorted(inputs):
        v = inputs[k]
        v = "null" if v is None else (round(v, 4) if isinstance(v, float) else v)
        seen = (
            "name conditions only (the Player History analyst, the aggregator, the single LLM)"
            if k == features.NAME
            else "every model except XGBoost + CV"
            if k in features.PS
            else "every model"
        )
        lines.append(f"| `{k}` | {v} | {seen} |")
    for model, title in [
        ("llm_multi_ps", "Multi-agent + PS"),
        ("llm_multi_ps_name", "Multi-agent + PS + name"),
        ("llm_single_budget_ps", "Single LLM + PS (5 calls)"),
        ("llm_single_budget_ps_name", "Single LLM + PS + name (5 calls)"),
    ]:
        rec = by[(model, shot)]
        lines += ["", f"## {title}", ""]
        calls = rec["calls"] if "multi" in model else rec["calls"][-1:]
        if "single" in model:
            lines.append(
                f"Five calls: {', '.join(pct(c['p_make']) for c in rec['calls'])}. Final call:"
            )
            lines.append("")
        for c in calls:
            lines += [f"**{c['role']}:** {pct(c['p_make'])}", "", f"> {c['rationale'].strip()}", ""]
    lines += ["## Every model's probability", "", "| Model | P(make) |", "|---|---|"]
    for m in [*MODELS, *AVERAGED.values()]:
        lines.append(f"| {NAMES[m]} | {pct(row[m])} |")
    lines += [
        "",
        f"Base rate given to every LLM: {pct(by[('llm_multi_ps', shot)]['base_rate'])}.",
        f"**Actual outcome:** {'made' if row.y_true else 'missed'}.",
        "",
        "One shot shows how the systems reason; it says nothing about which model is better.",
        "",
    ]
    return "\n".join(lines)


def main(run: Path, split: str, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    rows, records = load(run, split)
    table = a10.wide(rows)
    every = [*MODELS, *AVERAGED.values()]
    common = rows[rows.shot_id.isin(table.dropna(subset=MODELS).index)]
    adjusted = 1 - ALPHA / len(PRIMARY)
    levels = (0.95, adjusted)

    primary = []
    for baseline, candidate in PRIMARY:
        res = a10.compare(table, baseline, candidate, levels)
        res["verdict_95"] = a10.verdict(res["interval_0.9500"])
        res["verdict_bonferroni"] = a10.verdict(res[f"interval_{adjusted:.4f}"])
        primary.append(res)
    secondary = []
    for baseline, candidate in SECONDARY:
        res = a10.compare(table, baseline, candidate, (0.95,))
        res["verdict_95"] = a10.verdict(res["interval_0.9500"])
        secondary.append(res)

    shot_rows = {r["shot_id"]: r for r in runner.load_rows(split)}
    attempts = pd.Series({s: r["ps_zone_attempts"] for s, r in shot_rows.items()})
    summary = {
        "protocol": "experiments/h2/11_player_skill_retrieval/protocol.md",
        "split": split,
        "shots": int(table.shape[0]),
        "games": int(table.game_id.nunique()),
        "make_rate": float(table.y_true.mean()),
        "shots_every_model_succeeded": int(table.dropna(subset=MODELS).shape[0]),
        "metrics_common_shots": [a10.metrics(common, m) for m in every],
        "metrics_all_attempted": [a10.metrics(rows, m) for m in every],
        "primary_family": {"comparisons": len(PRIMARY), "bonferroni_level": adjusted},
        "primary": primary,
        "secondary": secondary,
        "brier_by_prior_season_zone_attempts": buckets(table, attempts, every),
        "roles": roles(records),
        "failures": rows.loc[~rows.status.eq("ok"), ["shot_id", "model"]].to_dict("records"),
        "llm_costs": llm_costs(records),
        "supervised_timing": json.loads(
            (HERE / "results" / f"supervised_{split}_timing.json").read_text()
        ),
        "spend_this_run": spend(run),
        "executions": [json.loads(x) for x in (run / "executions.jsonl").read_text().splitlines()],
    }
    rows.to_csv(out / "predictions.csv", index=False)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for r in sorted(records, key=lambda r: (LLMS.index(r["condition"]), r["shot_id"])):
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copyfile(HERE / f"selection_{split}.csv", out / "selection.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "worked_example.md").write_text(
        worked_example(table, records, shot_rows, split), encoding="utf-8"
    )

    show = pd.DataFrame(summary["metrics_common_shots"]).set_index("model")
    cols = ["succeeded", "brier", "log_loss", "roc_auc", "accuracy", "mean_p_make", "ece"]
    print(show[cols].round(4).to_string())
    for res in primary:
        lo, hi = res["interval_0.9500"]
        alo, ahi = res[f"interval_{adjusted:.4f}"]
        print(
            f"{res['candidate']} - {res['baseline']}: {res['estimate']:+.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] adj [{alo:+.4f}, {ahi:+.4f}] {res['verdict_bonferroni']}"
        )
    for res in secondary:
        lo, hi = res["interval_0.9500"]
        print(
            f"(secondary) {res['candidate']} - {res['baseline']}: {res['estimate']:+.4f} "
            f"[{lo:+.4f}, {hi:+.4f}]"
        )
    print(json.dumps(summary["roles"], indent=1))
    print(json.dumps(summary["brier_by_prior_season_zone_attempts"], indent=1)[:2500])
    print(json.dumps(summary["llm_costs"], indent=1))
    print("spend:", summary["spend_this_run"], "failures:", len(summary["failures"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
