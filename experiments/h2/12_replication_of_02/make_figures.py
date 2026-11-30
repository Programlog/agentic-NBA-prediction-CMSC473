"""Experiment 12 figures from results/summary.json.

    PYTHONPATH=src uv run --frozen python \
        experiments/h2/12_replication_of_02/make_figures.py [RESULTS]

Writes RESULTS/figures/: brier_all_models.png, effect_intervals.png (02, 12 and pooled) and
mean_vs_actual.png. Blue = reference models, orange = LLMs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze import NAMES  # noqa: E402

COLOURS = {
    "constant": "#b8cde3",
    "logistic_regression": "#6f9fcf",
    "xgboost": "#2a6fb0",
    "llm_single_budget": "#f2b27a",
    "llm_multi": "#e0812b",
}


def main(results: Path) -> None:
    s = json.loads((results / "summary.json").read_text())
    figs = results / "figures"
    figs.mkdir(exist_ok=True)
    metrics = {m["model"]: m for m in s["metrics"]}
    models = list(metrics)
    tag = f"{s['shots']} test shots, {s['games']} games"

    fig, ax = plt.subplots(figsize=(9, 4))
    brier = [metrics[m]["brier"] for m in models]
    ax.barh(range(len(models)), brier, color=[COLOURS[m] for m in models])
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
    ax.invert_yaxis()
    for i, b in enumerate(brier):
        ax.text(b + 0.001, i, f"{b:.4f}", va="center", fontsize=8)
    ax.set_xlim(min(brier) - 0.02, max(brier) + 0.015)
    ax.set_xlabel("Brier score (lower is better; axis does not start at 0)")
    ax.set_title(f"Experiment 12: every model on the same shots ({tag})")
    fig.tight_layout()
    fig.savefig(figs / "brier_all_models.png", dpi=150)
    plt.close(fig)

    p = s["primary"]
    rows = [
        (
            "Experiment 02 (100 shots)",
            s["experiment_02"]["estimate"],
            s["experiment_02"]["interval_95"],
        ),
        (
            f"Experiment 12 ({s['shots']} shots)",
            p["brier_delta_candidate_minus_baseline"],
            p["brier_delta_95pct_interval"],
        ),
        (
            "Pooled 02 + 12 (fixed effect)",
            s["pooled_02_and_12"]["estimate"],
            s["pooled_02_and_12"]["interval_95"],
        ),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for i, (label, est, (lo, hi)) in enumerate(rows):
        colour = "black" if i < 2 else "#7a3d00"
        ax.plot([lo, hi], [i, i], color=colour, lw=3)
        ax.plot(est, i, "D" if i == 2 else "o", color=colour, ms=8)
        ax.text(hi + 0.001, i, f"{est:+.4f} [{lo:+.4f}, {hi:+.4f}]", va="center", fontsize=8)
    ax.axvline(0, color="red", lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Brier(multi-agent) − Brier(single LLM, same 3 calls); negative favours "
        "multi-agent\n95% game-bootstrap intervals (pooled: inverse-variance)"
    )
    ax.set_title("Primary effect: experiment 02, its replication, and both together")
    left = min(r[2][0] for r in rows) - 0.005
    right = max(r[2][1] for r in rows) + 0.03
    ax.set_xlim(left, right)
    fig.tight_layout()
    fig.savefig(figs / "effect_intervals.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    means = [metrics[m]["mean_p_make"] for m in models]
    ax.barh(range(len(models)), means, color=[COLOURS[m] for m in models])
    ax.axvline(s["make_rate"], color="red", lw=1, label=f"actual make rate {s['make_rate']:.1%}")
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
    ax.invert_yaxis()
    for i, m in enumerate(means):
        ax.text(m + 0.005, i, f"{m:.1%}", va="center", fontsize=8)
    ax.set_xlim(0, max(means) + 0.1)
    ax.set_xlabel("Mean predicted P(make)")
    ax.legend(loc="lower right")
    ax.set_title(f"Mean prediction vs actual ({tag})")
    fig.tight_layout()
    fig.savefig(figs / "mean_vs_actual.png", dpi=150)
    plt.close(fig)
    print("wrote", sorted(x.name for x in figs.iterdir()))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results")
