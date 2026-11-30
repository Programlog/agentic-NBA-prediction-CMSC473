"""Experiment 10 analysis: ten models on the same shots, as fixed in protocol.md.

    PYTHONPATH=src python experiments/h2/10_matched_feature_comparison/analyze.py RUN SPLIT OUT

RUN is a run_experiments.py output directory, SPLIT validation or test, OUT a new or empty folder.
The supervised predictions come from results/supervised_<split>_predictions.csv (fit_supervised.py).
Writes predictions.csv, predictions.jsonl, summary.json, failure_cases.md and worked_example.md.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from features import CV, FEATURES, TRADITIONAL  # noqa: E402

SUPERVISED = ["constant", "logistic_regression", "xgboost", "xgboost_boxes"]
NINE = "xgboost_boxes_h1_nine"  # exploratory: all nine H1 box features, two of them post-release
LLMS = [
    "llm_single_tab",
    "llm_single_cv",
    "llm_single_budget_tab",
    "llm_single_budget_cv",
    "llm_multi_tab",
    "llm_multi_cv",
]
MODELS = SUPERVISED + LLMS
NAMES = {
    "constant": "Constant",
    "logistic_regression": "Logistic regression",
    "xgboost": "XGBoost",
    "xgboost_boxes": "XGBoost + CV",
    "llm_single_tab": "Single LLM, 1 call",
    "llm_single_cv": "Single LLM, 1 call + CV",
    "llm_single_budget_tab": "Single LLM",
    "llm_single_budget_cv": "Single LLM + CV",
    "llm_multi_tab": "Multi-agent",
    "llm_multi_cv": "Multi-agent + CV",
    NINE: "XGBoost + H1's nine box features",
}
# (baseline, candidate). The primary family, fixed in protocol.md: 9 comparisons, Bonferroni.
PRIMARY = [
    ("xgboost", "xgboost_boxes"),
    ("llm_single_budget_tab", "llm_single_budget_cv"),
    ("llm_multi_tab", "llm_multi_cv"),
    ("llm_single_budget_tab", "llm_multi_tab"),
    ("llm_single_budget_cv", "llm_multi_cv"),
    ("xgboost", "llm_multi_tab"),
    ("xgboost_boxes", "llm_multi_cv"),
    ("xgboost", "llm_single_budget_tab"),
    ("xgboost_boxes", "llm_single_budget_cv"),
]
# Exploratory: does the CV effect differ between architectures? (CV effect of A) - (of B).
CV_PAIRS = {
    "xgboost": ("xgboost", "xgboost_boxes"),
    "single": ("llm_single_budget_tab", "llm_single_budget_cv"),
    "multi": ("llm_multi_tab", "llm_multi_cv"),
}
INTERACTIONS = [("xgboost", "single"), ("xgboost", "multi"), ("single", "multi")]
EXPLORATORY = [
    ("llm_single_tab", "llm_single_cv"),
    ("xgboost", "logistic_regression"),
    ("xgboost_boxes", NINE),
]
ALPHA, REPS, SEED = 0.05, 1000, 42


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def game_bootstrap(values, games, levels=(0.95,), reps=REPS, seed=SEED) -> dict:
    """Mean of a per-shot contrast with whole-game bootstrap intervals.

    Same resampling as ``evaluation.paired_comparison`` (per-game sums and sizes, the same
    generator and seed), so for a plain Brier difference it returns the same 95% interval.
    """
    frame = pd.DataFrame({"game": np.asarray(games), "v": np.asarray(values, dtype=float)})
    grouped = frame.groupby("game")["v"]
    sums, sizes = grouped.sum().to_numpy(), grouped.size().to_numpy()
    if len(sums) < 2:
        raise ValueError("At least two games are needed for a game bootstrap")
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(reps, len(sums)))
    samples = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    out = {"estimate": float(frame.v.mean()), "n_shots": len(frame), "n_games": len(sums)}
    for level in levels:
        lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])
        out[f"interval_{level:.4f}"] = [float(lo), float(hi)]
    return out


def verdict(interval) -> str:
    lo, hi = interval
    return "improves" if hi < 0 else "worse" if lo > 0 else "no detectable difference"


def ece(y, p, bins=10) -> float:
    """Expected calibration error with equal-width probability bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return float(
        sum(
            abs(p[edges == b].mean() - y[edges == b].mean()) * (edges == b).mean()
            for b in range(bins)
            if (edges == b).any()
        )
    )


def calibration_line(y, p) -> dict:
    """Intercept and slope of a logistic fit of the outcome on logit(p) (ideal: 0 and 1)."""
    from sklearn.linear_model import LogisticRegression

    x = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    if np.ptp(x) == 0:
        return {"intercept": None, "slope": None}
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(x, np.asarray(y))
    return {"intercept": float(fit.intercept_[0]), "slope": float(fit.coef_[0][0])}


def metrics(rows: pd.DataFrame, model: str) -> dict:
    part = rows[rows.model.eq(model)]
    ok = part[part.status.eq("ok")]
    y, p = ok.y_true.to_numpy(), ok.p_make.to_numpy(float)
    return {
        "model": model,
        "shots": len(part),
        "succeeded": len(ok),
        "failed": int((~part.status.eq("ok")).sum()),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "mean_p_make": float(p.mean()),
        "make_rate": float(y.mean()),
        "ece": ece(y, p),
        "calibration": calibration_line(y, p),
    }


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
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
        shots = {r["shot_id"] for r in records if r["condition"] == model}
        if shots != set(selection.shot_id):
            raise ValueError(f"{model}: predictions do not cover exactly the selected shots")
    for r in records:
        if set(r["shown_features"]) != FEATURES[r["feature_condition"]]:
            raise ValueError(
                f"{r['condition']} {r['shot_id']}: wrong features {r['shown_features']}"
            )
    llm = pd.DataFrame(
        {
            "shot_id": r["shot_id"],
            "game_id": r["game_id"],
            "model": r["condition"],
            "y_true": r["y_true"],
            "p_make": r["p_make"],
            "status": r["status"],
        }
        for r in records
    )
    sup = pd.read_csv(
        HERE / "results" / f"supervised_{split}_predictions.csv",
        dtype={"shot_id": str, "game_id": str},
    )
    sup = sup[["shot_id", "game_id", "model", "y_true", "p_make"]].assign(status="ok")
    if set(sup.shot_id) != set(selection.shot_id) or set(sup.model) != {*SUPERVISED, NINE}:
        raise ValueError("Supervised predictions do not cover the selection")
    truth = llm.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]].sort_index()
    check = sup.drop_duplicates("shot_id").set_index("shot_id")[["y_true", "game_id"]].sort_index()
    if not truth.equals(check):
        raise ValueError("Supervised and LLM files disagree on labels or games")
    rows = pd.concat([sup, llm], ignore_index=True)
    rows["model"] = pd.Categorical(rows.model, [*MODELS, NINE], ordered=True)
    rows = rows.sort_values(["model", "shot_id"]).reset_index(drop=True)
    rows["model"] = rows.model.astype(str)
    return rows, records


def wide(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per shot: each model's probability (NaN where it failed), outcome and game."""
    ok = rows[rows.status.eq("ok")]
    table = ok.pivot(index="shot_id", columns="model", values="p_make")
    meta = rows.drop_duplicates("shot_id").set_index("shot_id")[["game_id", "y_true"]]
    return meta.join(table)


def compare(table: pd.DataFrame, baseline: str, candidate: str, levels) -> dict:
    both = table[[baseline, candidate]].notna().all(axis=1)
    t = table[both]
    delta = (t[candidate] - t.y_true) ** 2 - (t[baseline] - t.y_true) ** 2
    res = game_bootstrap(delta, t.game_id, levels)
    res.update(baseline=baseline, candidate=candidate, excluded_failed=int((~both).sum()))
    return res


def interaction(table: pd.DataFrame, a: str, b: str, levels) -> dict:
    (a0, a1), (b0, b1) = CV_PAIRS[a], CV_PAIRS[b]
    cols = [a0, a1, b0, b1]
    t = table[table[cols].notna().all(axis=1)]
    sq = {c: (t[c] - t.y_true) ** 2 for c in cols}
    contrast = (sq[a1] - sq[a0]) - (sq[b1] - sq[b0])
    res = game_bootstrap(contrast, t.game_id, levels)
    res.update(first=a, second=b, meaning=f"CV effect on {a} minus CV effect on {b}")
    return res


# ---------------------------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------------------------
def llm_costs(records: list[dict]) -> dict:
    """Per condition, as if run on its own: every call counts, cached or not."""
    out = {}
    for model in LLMS:
        recs = [r for r in records if r["condition"] == model and r["status"] == "ok"]
        calls = [len(r["call_usage"]) for r in recs]
        per = lambda key: [sum((u.get(key) or 0) for u in r["call_usage"]) for r in recs]  # noqa: E731
        out[model] = {
            "shots": len(recs),
            "calls_per_shot_mean": float(np.mean(calls)),
            "calls_per_shot_counts": {str(k): calls.count(k) for k in sorted(set(calls))},
            "prompt_tokens_per_shot": float(np.mean(per("prompt_tokens"))),
            "completion_tokens_per_shot": float(np.mean(per("completion_tokens"))),
            "cost_usd_per_shot": float(np.mean(per("cost_usd"))),
            "latency_seconds_per_shot": float(np.mean(per("runtime_seconds"))),
            "latency_note": "sum of the shot's sequential call times (API round trips)",
        }
    return out


def spend(run: Path) -> dict:
    fresh = seeded = 0
    cost = 0.0
    for line in (run / "cache.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("seeded_from"):
            seeded += 1
        else:
            fresh += 1
            cost += e["usage"].get("cost_usd") or 0.0
    return {"new_calls": fresh, "reused_09_calls_available": seeded, "cost_usd": round(cost, 4)}


# ---------------------------------------------------------------------------------------------
# Case studies (descriptive)
# ---------------------------------------------------------------------------------------------
def pct(p) -> str:
    return "–" if p is None or (isinstance(p, float) and math.isnan(p)) else f"{100 * p:.0f}%"


def case_tables(table: pd.DataFrame, records: list[dict], k: int = 3) -> str:
    t = table.dropna(subset=MODELS).copy()
    sq = {m: (t[m] - t.y_true) ** 2 for m in MODELS}
    by = {(r["condition"], r["shot_id"]): r for r in records}
    rules = [
        (
            "Adding CV helped the multi-agent system most",
            sq["llm_multi_cv"] - sq["llm_multi_tab"],
            True,
            ["llm_multi_tab", "llm_multi_cv"],
        ),
        (
            "Adding CV hurt the multi-agent system most",
            sq["llm_multi_cv"] - sq["llm_multi_tab"],
            False,
            ["llm_multi_tab", "llm_multi_cv"],
        ),
        (
            "Adding CV helped XGBoost most",
            sq["xgboost_boxes"] - sq["xgboost"],
            True,
            ["xgboost", "xgboost_boxes"],
        ),
        (
            "Adding CV hurt XGBoost most",
            sq["xgboost_boxes"] - sq["xgboost"],
            False,
            ["xgboost", "xgboost_boxes"],
        ),
        (
            "XGBoost + CV beat the multi-agent + CV system most",
            sq["xgboost_boxes"] - sq["llm_multi_cv"],
            True,
            ["xgboost_boxes", "llm_multi_cv"],
        ),
        (
            "The multi-agent + CV system beat XGBoost + CV most",
            sq["llm_multi_cv"] - sq["xgboost_boxes"],
            True,
            ["xgboost_boxes", "llm_multi_cv"],
        ),
        (
            "Multi-agent beat the matched single LLM most (with CV)",
            sq["llm_multi_cv"] - sq["llm_single_budget_cv"],
            True,
            ["llm_single_budget_cv", "llm_multi_cv"],
        ),
        (
            "The matched single LLM beat multi-agent most (with CV)",
            sq["llm_single_budget_cv"] - sq["llm_multi_cv"],
            True,
            ["llm_single_budget_cv", "llm_multi_cv"],
        ),
    ]
    lines = []
    for title, score, smallest, cols in rules:
        chosen = score.sort_values(ascending=smallest).head(k).index
        lines += [
            f"### {title}",
            "",
            "| Shot | Made? | " + " | ".join(NAMES[c] for c in cols) + " | Squared-error change |",
            "|---|---|" + "---|" * len(cols) + "---|",
        ]
        for s in chosen:
            row = t.loc[s]
            lines.append(
                f"| `{s}` | {'yes' if row.y_true else 'no'} | "
                + " | ".join(pct(row[c]) for c in cols)
                + f" | {score[s]:+.3f} |"
            )
        lines.append("")
    # Specialist disagreement in the multi-agent + CV system.
    spread = {}
    for s in t.index:
        calls = by[("llm_multi_cv", s)]["calls"][:-1]
        ps = [c["p_make"] for c in calls]
        spread[s] = max(ps) - min(ps) if ps else 0.0
    spread = pd.Series(spread).sort_values(ascending=False)
    lines += ["### Specialists disagreed most (multi-agent + CV)", ""]
    for s in spread.head(k).index:
        rec = by[("llm_multi_cv", s)]
        lines.append(
            f"**`{s}`** (made: {'yes' if rec['y_true'] else 'no'}; "
            f"spread {100 * spread[s]:.0f} points; aggregator {pct(rec['p_make'])}; "
            f"base rate {pct(rec['base_rate'])})"
        )
        lines.append("")
        for c in rec["calls"]:
            lines.append(f"- {c['role']}: {pct(c['p_make'])}. {c['rationale'][:220].strip()}…")
        lines.append("")
    return "\n".join(lines), float(spread.mean())


def worked_example(table: pd.DataFrame, records: list[dict], features: dict, split: str) -> str:
    shot = sorted(table.index)[0]
    by = {(r["condition"], r["shot_id"]): r for r in records}
    row = table.loc[shot]
    lines = [
        "# Worked example: one shot with and without CV features",
        "",
        f"Shot `{shot}` ({split} split). Chosen by the rule fixed in `protocol.md`: the first "
        "selected shot ID in sorted order, whatever its outcome.",
        "",
        "## Inputs",
        "",
        "| Feature | Value | Seen by |",
        "|---|---|---|",
    ]
    for k in sorted(TRADITIONAL):
        lines.append(f"| `{k}` | {features[k]} | every model |")
    for k in sorted(CV):
        v = features.get(k)
        lines.append(f"| `{k}` | {'null' if v is None else round(v, 3)} | + CV models only |")
    for model, title in [
        ("llm_multi_tab", "Multi-agent, no CV"),
        ("llm_multi_cv", "Multi-agent + CV"),
    ]:
        rec = by[(model, shot)]
        lines += ["", f"## {title}", ""]
        for c in rec["calls"]:
            lines += [f"**{c['role']}:** {pct(c['p_make'])}", "", f"> {c['rationale'].strip()}", ""]
    lines += ["## Every model's probability", "", "| Model | No CV | + CV |", "|---|---|---|"]
    for a, b, name in [
        ("xgboost", "xgboost_boxes", "XGBoost"),
        ("llm_single_tab", "llm_single_cv", "Single LLM, 1 call"),
        ("llm_single_budget_tab", "llm_single_budget_cv", "Single LLM, matched calls"),
        ("llm_multi_tab", "llm_multi_cv", "Multi-agent"),
    ]:
        lines.append(f"| {name} | {pct(row[a])} | {pct(row[b])} |")
    lines += [
        f"| Logistic regression | {pct(row['logistic_regression'])} | – |",
        f"| Constant | {pct(row['constant'])} | – |",
        "",
        f"Base rate given to every LLM: {pct(by[('llm_multi_tab', shot)]['base_rate'])}.",
        f"**Actual outcome:** {'made' if row.y_true else 'missed'}.",
        "",
        "One shot shows how the systems reason; it says nothing about which model is better.",
        "",
    ]
    return "\n".join(lines)


def shot_features(shot_id: str) -> dict:
    from nba_shots.agents import prompt_features
    from nba_shots.common import H1_LLM_FEATURES

    cohort = Path("data/processed/basketevent_cohort_rebuild")
    shots = pd.read_parquet(cohort / "shots.parquet")
    boxes = pd.read_parquet(cohort / "box_features.parquet")[["shot_id", *sorted(CV)]]
    row = shots.merge(boxes, on="shot_id").set_index("shot_id").loc[shot_id].to_dict()
    return prompt_features(row, H1_LLM_FEATURES)


# ---------------------------------------------------------------------------------------------
def main(run: Path, split: str, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    rows, records = load(run, split)
    table = wide(rows)
    common = rows[rows.shot_id.isin(table.dropna(subset=MODELS).index)]
    adjusted = 1 - ALPHA / len(PRIMARY)
    levels = (0.95, adjusted)

    primary = []
    for baseline, candidate in PRIMARY:
        res = compare(table, baseline, candidate, levels)
        res["verdict_95"] = verdict(res["interval_0.9500"])
        res["verdict_bonferroni"] = verdict(res[f"interval_{adjusted:.4f}"])
        primary.append(res)
    exploratory = [
        {**interaction(table, a, b, (0.95,)), "kind": "interaction"} for a, b in INTERACTIONS
    ] + [{**compare(table, a, b, (0.95,)), "kind": "pair"} for a, b in EXPLORATORY]
    for res in exploratory:
        res["verdict_95"] = verdict(res["interval_0.9500"])

    timing = json.loads((HERE / "results" / f"supervised_{split}_timing.json").read_text())
    cases, mean_spread = case_tables(table, records)
    roles = {}
    for r in records:
        if r["condition"] in ("llm_multi_tab", "llm_multi_cv") and r["status"] == "ok":
            for c in r["calls"]:
                roles.setdefault(r["condition"], {}).setdefault(c["role"], []).append(c["p_make"])
    summary = {
        "protocol": "experiments/h2/10_matched_feature_comparison/protocol.md",
        "split": split,
        "shots": int(table.shape[0]),
        "games": int(table.game_id.nunique()),
        "make_rate": float(table.y_true.mean()),
        "shots_every_model_succeeded": int(table.dropna(subset=MODELS).shape[0]),
        "metrics_common_shots": [metrics(common, m) for m in MODELS],
        "metrics_all_attempted": [metrics(rows, m) for m in MODELS],
        "metrics_exploratory_nine_box_xgboost": metrics(common, NINE),
        "primary_family": {"comparisons": len(PRIMARY), "bonferroni_level": adjusted},
        "primary": primary,
        "exploratory": exploratory,
        "failures": rows.loc[~rows.status.eq("ok"), ["shot_id", "model"]].to_dict("records"),
        "llm_costs": llm_costs(records),
        "supervised_timing": timing,
        "spend_this_run": spend(run),
        "mean_p_make_by_role": {
            cond: {role: round(float(np.mean(v)), 4) for role, v in rs.items()}
            for cond, rs in roles.items()
        },
        "multi_cv_mean_specialist_spread": mean_spread,
        "executions": [json.loads(x) for x in (run / "executions.jsonl").read_text().splitlines()],
    }
    rows.to_csv(out / "predictions.csv", index=False)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for r in sorted(records, key=lambda r: (LLMS.index(r["condition"]), r["shot_id"])):
            stream.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "failure_cases.md").write_text(
        "# Case studies (descriptive)\n\nSelection rules fixed in `protocol.md`: on the shots "
        "every model predicted, the 3 shots with the largest change in squared error for each "
        "contrast below, and the 3 with the widest spread between the four specialists. These "
        "are individual examples, not statistical findings.\n\n" + cases + "\n",
        encoding="utf-8",
    )
    first = sorted(table.index)[0]
    (out / "worked_example.md").write_text(
        worked_example(table, records, shot_features(first), split), encoding="utf-8"
    )

    show = pd.DataFrame(summary["metrics_common_shots"]).set_index("model")
    print(
        show[["succeeded", "brier", "log_loss", "roc_auc", "accuracy", "mean_p_make", "ece"]]
        .round(4)
        .to_string()
    )
    for res in primary:
        lo, hi = res["interval_0.9500"]
        alo, ahi = res[f"interval_{adjusted:.4f}"]
        print(
            f"{res['candidate']} - {res['baseline']}: {res['estimate']:+.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] adj [{alo:+.4f}, {ahi:+.4f}] {res['verdict_bonferroni']}"
        )
    for res in exploratory:
        lo, hi = res["interval_0.9500"]
        name = res.get("meaning") or f"{res['candidate']} - {res['baseline']}"
        print(f"(exploratory) {name}: {res['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(json.dumps(summary["llm_costs"], indent=1)[:1500])
    print("spend:", summary["spend_this_run"], "failures:", len(summary["failures"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
