"""Descriptive failure analysis of the LLM conditions in experiments 02 and 12.

    PYTHONPATH=src uv run --frozen python experiments/h2/12_replication_of_02/failure_analysis.py

Reads only saved predictions (02's ``report/predictions.csv`` and 12's
``results/predictions.csv``) and the hash-checked prepared Kaggle data for shot distance, defender
distance and shot clock. Makes no LLM calls and changes no committed numbers. Writes
``failure_analysis.md`` next to this file.

``scripts/h2_matched_analysis.py`` (feature/hypothesis2-evaluation) does not fit these inputs: it
accepts the validation split only and compares each LLM with XGBoost, without feature breakdowns.
This script reuses its idea (per-shot squared errors, the worst cases) on the test predictions.
Everything here is descriptive: no intervals, no tests, no decision.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from selection import SHOTS, load_shots  # noqa: E402  (checks 02's data hash)

PREDICTIONS = {
    "02": ROOT / "experiments/h2/02_final_test_100/report/predictions.csv",
    "12": HERE / "results/predictions.csv",
}
LLMS = ["llm_single", "llm_single_budget", "llm_multi"]
SHARED = ["xgboost", "llm_single_budget", "llm_multi"]
NAMES = {
    "xgboost": "XGBoost",
    "llm_single": "Single LLM, 1 call",
    "llm_single_budget": "Single LLM, 3 calls",
    "llm_multi": "Multi-agent, 3 calls",
}
FEATURES = ["shot_distance", "defender_distance", "shot_clock", "shot_value"]
BINS = {
    "shot_distance": (
        [0, 5, 10, 16, 23, np.inf],
        ["<5 ft", "5–10 ft", "10–16 ft", "16–23 ft", "≥23 ft"],
    ),
    "defender_distance": ([0, 2, 4, 6, np.inf], ["<2 ft", "2–4 ft", "4–6 ft", "≥6 ft"]),
    "shot_clock": ([0, 5, 10, 18, np.inf], ["<5 s", "5–10 s", "10–18 s", "≥18 s"]),
}
TOP = 10


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(out)


def load() -> pd.DataFrame:
    shots = pd.read_parquet(SHOTS, columns=["shot_id", "y_true", *FEATURES])
    load_shots()  # raises unless the prepared data is 02's
    frames = []
    for exp, path in PREDICTIONS.items():
        p = pd.read_csv(path, dtype={"shot_id": str, "game_id": str})
        p = p.loc[
            p.model.isin(["xgboost", *LLMS]),
            ["shot_id", "game_id", "model", "y_true", "p_make", "status"],
        ]
        frames.append(p.assign(experiment=exp))
    rows = pd.concat(frames, ignore_index=True)
    if not rows.status.eq("ok").all():
        raise ValueError("Unexpected failed predictions; they must be reported, not dropped")
    merged = rows.merge(
        shots, on="shot_id", how="left", suffixes=("", "_data"), validate="many_to_one"
    )
    if merged.y_true_data.isna().any() or not merged.y_true.eq(merged.y_true_data).all():
        raise ValueError("Predictions and prepared data disagree about shots or outcomes")
    merged["sq_error"] = (merged.p_make - merged.y_true) ** 2
    return merged.drop(columns="y_true_data")


def worst(rows: pd.DataFrame) -> list[str]:
    out = []
    xgb = rows.loc[rows.model.eq("xgboost"), ["experiment", "shot_id", "p_make"]].rename(
        columns={"p_make": "p_xgb"}
    )
    for exp in PREDICTIONS:
        for model in LLMS:
            sub = rows.loc[rows.experiment.eq(exp) & rows.model.eq(model)]
            if sub.empty:
                continue
            top = sub.merge(xgb, on=["experiment", "shot_id"]).nlargest(TOP, "sq_error")
            made = int(top.y_true.sum())
            shown = pd.DataFrame(
                {
                    "Shot": "`" + top.shot_id + "`",
                    "Result": np.where(top.y_true.eq(1), "made", "missed"),
                    "LLM P(make)": top.p_make.map("{:.2f}".format),
                    "XGBoost P(make)": top.p_xgb.map("{:.2f}".format),
                    "Sq. error": top.sq_error.map("{:.3f}".format),
                    "Distance (ft)": top.shot_distance.map("{:.1f}".format),
                    "Defender (ft)": top.defender_distance.map("{:.1f}".format),
                    "Shot clock (s)": top.shot_clock.map(
                        lambda v: "missing" if pd.isna(v) else f"{v:.1f}"
                    ),
                    "Points": top.shot_value.astype(int),
                }
            )
            out += [
                f"### Experiment {exp}: {NAMES[model]} (`{model}`), {len(sub)} shots",
                "",
                f"Its {TOP} largest squared errors: {TOP - made} misses predicted as likely makes, "
                f"{made} makes predicted as likely misses.",
                "",
                table(shown),
                "",
            ]
    return out


def by_bin(rows: pd.DataFrame, feature: str) -> pd.DataFrame:
    edges, labels = BINS[feature]
    shared = rows.loc[rows.model.isin(SHARED)].copy()
    shared["bin"] = pd.cut(shared[feature], edges, labels=labels, right=False).astype(object)
    shared["bin"] = shared["bin"].fillna("missing")
    order = labels + (["missing"] if shared["bin"].eq("missing").any() else [])
    out = []
    for b in order:
        cell = shared.loc[shared["bin"].eq(b)]
        if cell.empty:
            continue
        one = cell.loc[cell.model.eq("llm_multi")]
        stats = {m: cell.loc[cell.model.eq(m)] for m in SHARED}
        row = {
            "Bin": b,
            "Shots (02 + 12)": len(one),
            "Make rate": f"{one.y_true.mean():.1%}",
        }
        for m in SHARED:
            row[f"Mean P, {NAMES[m]}"] = f"{stats[m].p_make.mean():.1%}"
        for m in SHARED:
            row[f"Brier, {NAMES[m]}"] = f"{stats[m].sq_error.mean():.3f}"
        delta = stats["llm_multi"].sq_error.mean() - stats["llm_single_budget"].sq_error.mean()
        row["Multi − single (3 calls)"] = f"{delta:+.3f}"
        out.append(row)
    return pd.DataFrame(out)


def overall(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for exp in PREDICTIONS:
        for m in ["xgboost", *LLMS]:
            sub = rows.loc[rows.experiment.eq(exp) & rows.model.eq(m)]
            if sub.empty:
                continue
            made, missed = sub.loc[sub.y_true.eq(1)], sub.loc[sub.y_true.eq(0)]
            miss_share = missed.sq_error.sum() / sub.sq_error.sum()
            out.append(
                {
                    "Experiment": exp,
                    "Model": NAMES[m],
                    "Shots": len(sub),
                    "Brier": f"{sub.sq_error.mean():.4f}",
                    "Mean P on makes": f"{made.p_make.mean():.1%}",
                    "Mean P on misses": f"{missed.p_make.mean():.1%}",
                    "Share of Brier from misses": f"{miss_share:.0%}",
                    "Misses given P ≥ 0.7": int(missed.p_make.ge(0.7).sum()),
                }
            )
    return pd.DataFrame(out)


def main() -> None:
    rows = load()
    n02 = rows.loc[rows.experiment.eq("02") & rows.model.eq("llm_multi")]
    n12 = rows.loc[rows.experiment.eq("12") & rows.model.eq("llm_multi")]
    clock_missing = int(pd.concat([n02, n12]).shot_clock.isna().sum())
    lines = [
        "# Experiments 02 and 12: where the LLMs fail (descriptive)",
        "",
        "Generated by [failure_analysis.py](failure_analysis.py) from the saved test predictions "
        "of",
        "[experiment 02](../02_final_test_100/report/predictions.csv) (100 shots, 50 games) and",
        "[experiment 12](results/predictions.csv) (544 shots, 136 games), joined to shot distance,",
        "defender distance and shot clock from 02's hash-checked prepared Kaggle data. No LLM "
        "calls",
        "were made and no committed number changed.",
        "",
        "**Descriptive only.** There are no intervals or tests here and nothing in this file was",
        "pre-registered; small bins are noisy. The pre-registered results are in",
        "[README.md](README.md) and [02's README](../02_final_test_100/README.md). XGBoost here is",
        "02's frozen model on 02's shots and the rebuilt day-1 model on 12's shots (12's "
        "deviation 4).",
        "",
        "## Summary",
        "",
        "- **The LLMs' costly errors are confident misses.** In both experiments, all 50 entries",
        "  in the worst-10 lists below (10 per LLM condition and experiment) are misses given a",
        "  high make probability. 68% are within 5 ft, the median closest defender is 1.9 ft, and",
        "  XGBoost gave the same shots a median of 0.48.",
        "- **The LLMs overpredict makes in every bin** of distance, defender distance and shot",
        "  clock, by 11–27 points. The largest gap is with a defender under 2 ft (3-call single",
        "  LLM: 70% predicted vs. 43% made). By distance the single LLM's gap is 16–22 points with",
        "  no clear trend.",
        "- **The LLMs lean heavily on defender distance**: their predictions fall from 70% to 54%",
        "  as the closest defender gets farther away, while the make rate barely changes (43%,",
        "  50%, 41%, 40%). Close defenders go with close shots, so this may reflect distance",
        "  rather than defence.",
        "- **Multi-agent's advantage is broad**: multi − single is negative in every bin, smallest",
        "  beyond 23 ft (−0.001). Multi-agent gives fewer misses a probability of 0.7 or more",
        "  (46 vs. 97 in 12, 5 vs. 21 in 02).",
        "",
        "## Overall: the errors are mostly confident misses",
        "",
        table(overall(rows)),
        "",
        "The LLMs separate makes from misses less than XGBoost (a gap of 4–10 points in mean",
        "probability vs. 8–12 for XGBoost) and put most of their Brier on misses (71–85% vs. about",
        "half for XGBoost). Multi-agent lowers its probabilities on makes and misses alike; "
        "because",
        "most shots are misses and the LLMs overpredict, that lowers its Brier, matching 12's",
        "calibration-shift diagnosis.",
        "",
        "## Patterns by shot distance, defender distance and shot clock",
        "",
        "Both experiments pooled (644 shots), for the three conditions they share. Brier is the",
        "mean squared error within the bin; the last column is multi-agent minus the 3-call single",
        "LLM (negative favours multi-agent).",
        "",
    ]
    for feature, title in [
        ("shot_distance", "Shot distance"),
        ("defender_distance", "Closest defender distance"),
        ("shot_clock", "Shot clock"),
    ]:
        lines += [f"### {title}", "", table(by_bin(rows, feature)), ""]
        if feature == "shot_clock":
            lines += [
                f"Shot clock is missing for {clock_missing} of the 644 shots (shown as its own "
                f"bin,",
                "not imputed).",
                "",
            ]
    lines += [
        "## The shots each LLM condition got most wrong",
        "",
        f"The {TOP} largest squared errors per condition and experiment, with XGBoost's",
        "prediction on the same shot for comparison.",
        "",
        *worst(rows),
    ]
    out = HERE / "failure_analysis.md"
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
