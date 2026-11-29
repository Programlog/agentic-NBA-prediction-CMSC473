"""Figures for experiment 09 from a results folder's summary.json (no model is run).

    python experiments/h2/09_anchored_multi_agent/make_figures.py RESULTS

Writes brier_all_models.png, paired_effects.png and mean_vs_actual.png into RESULTS/figures.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

NAMES = {
    "constant": "Constant",
    "logistic_regression": "Logistic regression",
    "xgboost": "XGBoost",
    "xgboost_boxes": "XGBoost + boxes",
    "llm_single": "Single LLM (1 call)",
    "llm_single_budget": "Single LLM (matched calls)",
    "llm_multi_anchor": "Multi-agent, anchored",
    "llm_multi_delta": "Multi-agent, adjustments",
}
LLMS = {"llm_single", "llm_single_budget", "llm_multi_anchor", "llm_multi_delta"}
# Reference categorical palette, slots 1 and 2 (validated pair); ink and grid tokens.
TABULAR, LLM = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK})
    return plt


def tidy(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def legend_handles(plt):
    from matplotlib.patches import Patch

    return [Patch(color=TABULAR, label="Tabular / XGBoost (H1)"), Patch(color=LLM, label="LLM")]


def main(results: Path) -> None:
    summary = json.loads((results / "summary.json").read_text())
    out = results / "figures"
    out.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str((out / ".matplotlib").resolve()))
    plt = setup()
    rows = summary["metrics_common_shots"]
    n = summary["shots_every_model_succeeded"]
    split = summary["split"]
    primary_name = next(iter(summary["comparisons"]))  # the first pair is the primary one

    # 1. Brier score, all seven models, best at the top.
    rows_sorted = sorted(rows, key=lambda r: r["brier"], reverse=True)
    fig, ax = plt.subplots(figsize=(6.4, 1.6 + 0.36 * len(rows)))
    labels = [NAMES[r["model"]] for r in rows_sorted]
    values = [r["brier"] for r in rows_sorted]
    colours = [LLM if r["model"] in LLMS else TABULAR for r in rows_sorted]
    ax.barh(labels, values, color=colours, height=0.6, edgecolor="white", linewidth=2)
    for y, v in enumerate(values):
        ax.text(v + 0.002, y, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_xlabel("Brier score (lower is better)")
    ax.set_title(f"All models on the same {n} H1 {split} shots", fontsize=10, loc="left")
    ax.legend(
        handles=legend_handles(plt),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        fontsize=8,
    )
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out / "brier_all_models.png", dpi=170)
    plt.close(fig)

    # 2. Paired Brier differences with 95% game-bootstrap intervals.
    comps = list(summary["comparisons"].items())[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 0.9 + 0.38 * len(comps)))
    for y, (name, res) in enumerate(comps):
        lo, hi = res["brier_delta_95pct_interval"]
        d = res["brier_delta_candidate_minus_baseline"]
        primary = name == primary_name and split == "test"
        colour = LLM if res["candidate"] in LLMS else TABULAR
        ax.plot([lo, hi], [y, y], color=colour, lw=2.5 if primary else 1.6, solid_capstyle="round")
        ax.plot(d, y, "o", color=colour, ms=8 if primary else 6, mec="white", mew=1.5)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels(
        [
            f"{NAMES[r['candidate']]} − {NAMES[r['baseline']]}"
            + (" (primary)" if name == primary_name and split == "test" else "")
            for name, r in comps
        ],
        fontsize=8,
    )
    ax.set_xlabel("Brier difference (negative = first model better)")
    ax.set_title("Paired comparisons, 95% game-bootstrap intervals", fontsize=10, loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out / "paired_effects.png", dpi=170)
    plt.close(fig)

    # 3. Mean predicted probability against the actual make rate.
    rate = rows[0]["make_rate"]
    rows_mean = sorted(rows, key=lambda r: r["mean_p_make"])
    fig, ax = plt.subplots(figsize=(6.4, 1.4 + 0.34 * len(rows)))
    for y, r in enumerate(rows_mean):
        colour = LLM if r["model"] in LLMS else TABULAR
        ax.plot([rate, r["mean_p_make"]], [y, y], color=GRID, lw=2, zorder=1)
        ax.plot(r["mean_p_make"], y, "o", color=colour, ms=8, mec="white", mew=1.5, zorder=2)
        ax.text(
            r["mean_p_make"] + 0.008,
            y,
            f"{100 * r['mean_p_make']:.0f}%",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.axvline(rate, color=INK, lw=1.2)
    ax.text(
        rate,
        len(rows_mean) - 0.4,
        f" actual make rate {100 * rate:.0f}%",
        fontsize=8,
        color=INK,
        va="bottom",
    )
    ax.set_yticks(range(len(rows_mean)))
    ax.set_yticklabels([NAMES[r["model"]] for r in rows_mean], fontsize=8)
    ax.set_xlim(0, max(0.5, max(r["mean_p_make"] for r in rows) + 0.08))
    ax.set_ylim(-0.6, len(rows_mean) + 0.2)
    ax.set_xlabel("Mean predicted make probability")
    ax.set_title("Average prediction vs. how often the shots went in", fontsize=10, loc="left")
    ax.legend(handles=legend_handles(plt), frameon=False, loc="lower right", fontsize=8)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out / "mean_vs_actual.png", dpi=170)
    plt.close(fig)
    for leftover in (out / ".matplotlib",):
        if leftover.exists():
            import shutil

            shutil.rmtree(leftover, ignore_errors=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
