"""Figures for experiment 10 from a results folder (no model is run).

    python experiments/h2/10_matched_feature_comparison/make_figures.py RESULTS

Writes into RESULTS/figures: brier_all_models, cv_effect_by_architecture, paired_effects,
reliability, mean_vs_actual, brier_vs_cost, brier_vs_latency (PNG).

Encoding: blue = supervised (H1 pipeline), orange = LLM; filled marks = + CV, open or light
marks = no CV. Every chart has one axis per measure and labels its values.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze import LLMS, MODELS, NAMES  # noqa: E402

SUP, LLM = "#2a78d6", "#eb6834"  # reference categorical palette, slots 1 and 2
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CV_MODELS = {"xgboost_boxes", "llm_single_cv", "llm_single_budget_cv", "llm_multi_cv"}


def colour(model: str) -> str:
    return LLM if model in LLMS else SUP


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK})
    return plt


def tidy(ax, axis="x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def legend(ax, plt, **kw):
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="s", ls="", color=SUP, ms=8, label="Supervised (H1 pipeline)"),
        Line2D([], [], marker="s", ls="", color=LLM, ms=8, label="LLM"),
        Line2D([], [], marker="o", ls="", color=MUTED, ms=7, label="+ CV features"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=7, label="no CV"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, **kw)


def point(ax, x, y, model, size=8, zorder=3):
    filled = model in CV_MODELS
    ax.plot(
        x,
        y,
        "o",
        ms=size,
        color=colour(model),
        mfc=colour(model) if filled else "white",
        mew=1.8,
        zorder=zorder,
    )


def label_column(ax, items) -> None:
    """Labels in a column right of the plot, spread out by value, with thin leader lines.

    ``items``: (label, x, y). Avoids overlapping labels whatever the values are.
    """
    items = sorted(items, key=lambda t: t[2])
    lo, hi = ax.get_ylim()
    ys = np.linspace(lo + 0.06 * (hi - lo), hi - 0.06 * (hi - lo), len(items))
    for (label, x, y), ty in zip(items, ys):
        ax.annotate(
            label,
            (x, y),
            xytext=(1.02, (ty - lo) / (hi - lo)),
            textcoords="axes fraction",
            fontsize=7.5,
            va="center",
            arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.8},
        )


def main(results: Path) -> None:
    summary = json.loads((results / "summary.json").read_text())
    preds = pd.read_csv(results / "predictions.csv", dtype={"shot_id": str})
    out = results / "figures"
    out.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str((out / ".matplotlib").resolve()))
    plt = setup()
    split, n = summary["split"], summary["shots_every_model_succeeded"]
    rows = {m["model"]: m for m in summary["metrics_common_shots"]}

    # 1. Brier score for every model, best at the top.
    order = sorted(MODELS, key=lambda m: rows[m]["brier"], reverse=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for y, m in enumerate(order):
        cv = m in CV_MODELS
        ax.barh(
            y,
            rows[m]["brier"],
            color=colour(m),
            alpha=1.0 if cv else 0.45,
            height=0.62,
            edgecolor="white",
            linewidth=2,
        )
        ax.text(rows[m]["brier"] + 0.001, y, f"{rows[m]['brier']:.4f}", va="center", fontsize=8)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    lo = min(r["brier"] for r in rows.values())
    ax.set_xlim(lo - 0.012, max(r["brier"] for r in rows.values()) + 0.006)
    ax.set_xlabel("Brier score (lower is better); axis starts above 0 to show differences")
    ax.set_title(f"All models on the same {n} H1 {split} shots", fontsize=10, loc="left")
    tidy(ax)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=SUP, label="Supervised"),
            Patch(color=LLM, label="LLM"),
            Patch(color=MUTED, alpha=1.0, label="+ CV (solid)"),
            Patch(color=MUTED, alpha=0.45, label="no CV (light)"),
        ],
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.13),
        ncol=4,
    )
    fig.tight_layout()
    fig.savefig(out / "brier_all_models.png", dpi=170)
    plt.close(fig)

    # 2. CV effect per architecture: no CV -> + CV.
    pairs = [
        ("XGBoost", "xgboost", "xgboost_boxes"),
        ("Single LLM, 1 call", "llm_single_tab", "llm_single_cv"),
        ("Single LLM (matched calls)", "llm_single_budget_tab", "llm_single_budget_cv"),
        ("Multi-agent LLM", "llm_multi_tab", "llm_multi_cv"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for y, (name, a, b) in enumerate(pairs[::-1]):
        ax.plot([rows[a]["brier"], rows[b]["brier"]], [y, y], color=GRID, lw=3, zorder=1)
        point(ax, rows[a]["brier"], y, a)
        point(ax, rows[b]["brier"], y, b)
        d = rows[b]["brier"] - rows[a]["brier"]
        ax.text(
            max(rows[a]["brier"], rows[b]["brier"]) + 0.0006,
            y,
            f"{d:+.4f}",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs[::-1]])
    ax.set_xlabel("Brier score (lower is better)")
    ax.set_title("Adding CV features: open = no CV, filled = + CV", fontsize=10, loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out / "cv_effect_by_architecture.png", dpi=170)
    plt.close(fig)

    # 3. Primary comparisons: thick = 95% interval, thin = Bonferroni-adjusted interval.
    level = summary["primary_family"]["bonferroni_level"]
    comps = summary["primary"][::-1]
    fig, ax = plt.subplots(figsize=(7.6, 0.9 + 0.42 * len(comps)))
    for y, c in enumerate(comps):
        col = colour(c["candidate"])
        alo, ahi = c[f"interval_{level:.4f}"]
        lo95, hi95 = c["interval_0.9500"]
        ax.plot([alo, ahi], [y, y], color=col, lw=1.2, solid_capstyle="round")
        ax.plot([lo95, hi95], [y, y], color=col, lw=3.2, solid_capstyle="round")
        ax.plot(c["estimate"], y, "o", color=col, ms=7, mec="white", mew=1.5)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(
        range(len(comps)),
        [f"{NAMES[c['candidate']]} − {NAMES[c['baseline']]}" for c in comps],
        fontsize=8,
    )
    ax.set_xlabel("Brier difference (negative = first model better)")
    ax.set_title(
        f"Primary comparisons: thick 95%, thin {100 * level:.2f}% (Bonferroni)",
        fontsize=10,
        loc="left",
    )
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out / "paired_effects.png", dpi=170)
    plt.close(fig)

    # 4. Reliability diagrams: 5 equal-count bins per model.
    ok = preds[preds.status.eq("ok") & preds.model.isin(MODELS)]
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, MODELS):
        part = ok[ok.model.eq(m)].sort_values("p_make")
        bins = [part.iloc[i] for i in np.array_split(np.arange(len(part)), 5)]
        xs = [b.p_make.mean() for b in bins]
        ys = [b.y_true.mean() for b in bins]
        ax.plot([0, 0.6], [0, 0.6], color=GRID, lw=1)
        ax.plot(xs, ys, "-", color=colour(m), lw=1.5)
        for x, y_ in zip(xs, ys):
            point(ax, x, y_, m, size=5)
        ax.set_title(NAMES[m], fontsize=8)
        ax.set_xlim(0, 0.6)
        ax.set_ylim(0, 0.6)
        tidy(ax, "both")
    for ax in axes[1]:
        ax.set_xlabel("Mean predicted", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share made", fontsize=8)
    fig.suptitle(
        f"Reliability on {split} shots (5 equal-count bins; diagonal = perfect)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=170)
    plt.close(fig)

    # 5. Mean prediction against the actual make rate.
    rate = summary["make_rate"]
    order = sorted(MODELS, key=lambda m: rows[m]["mean_p_make"])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for y, m in enumerate(order):
        ax.plot([rate, rows[m]["mean_p_make"]], [y, y], color=GRID, lw=2, zorder=1)
        point(ax, rows[m]["mean_p_make"], y, m)
        ax.text(
            rows[m]["mean_p_make"] + 0.004,
            y + 0.18,
            f"{100 * rows[m]['mean_p_make']:.1f}%",
            fontsize=7.5,
        )
    ax.axvline(rate, color=INK, lw=1.2)
    ax.text(rate, len(order) - 0.3, f" actual {100 * rate:.1f}%", fontsize=8, va="bottom")
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order], fontsize=8)
    ax.set_xlim(
        min(rate, *(r["mean_p_make"] for r in rows.values())) - 0.03,
        max(rate, *(r["mean_p_make"] for r in rows.values())) + 0.03,
    )
    ax.set_ylim(-0.6, len(order) + 0.4)
    ax.set_xlabel("Mean predicted make probability")
    ax.set_title("Average prediction vs. how often the shots went in", fontsize=10, loc="left")
    legend(ax, plt, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out / "mean_vs_actual.png", dpi=170)
    plt.close(fig)

    # 6. Brier vs. API cost per shot (LLMs); supervised models have no API cost (reference lines).
    costs = summary["llm_costs"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for m in LLMS:
        point(ax, costs[m]["cost_usd_per_shot"], rows[m]["brier"], m)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.4f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    left, right = ax.get_xlim()
    ax.set_xlim(left / 1.6, right * 1.25)
    for m in ("xgboost", "xgboost_boxes"):
        ax.axhline(rows[m]["brier"], color=SUP, lw=1, ls="-" if m == "xgboost_boxes" else "--")
        ax.text(
            right * 1.2,
            rows[m]["brier"],
            f"{NAMES[m]} (no API cost)",
            fontsize=7.5,
            color=SUP,
            va="bottom",
            ha="right",
        )
    ax.set_xlabel("API cost per shot, US$ (log scale)")
    label_column(ax, [(NAMES[m], costs[m]["cost_usd_per_shot"], rows[m]["brier"]) for m in LLMS])
    ax.set_ylabel("Brier score")
    ax.set_title("Prediction quality vs. inference cost", fontsize=10, loc="left")
    tidy(ax, "both")
    fig.tight_layout()
    fig.savefig(out / "brier_vs_cost.png", dpi=170)
    plt.close(fig)

    # 7. Brier vs. latency per shot (all models; log scale).
    timing = summary["supervised_timing"]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    placed = []
    for m in MODELS:
        x = (
            costs[m]["latency_seconds_per_shot"]
            if m in LLMS
            else timing[m]["predict_seconds_per_shot"]
        )
        point(ax, x, rows[m]["brier"], m)
        placed.append((NAMES[m], x, rows[m]["brier"]))
    ax.set_xscale("log")
    label_column(ax, placed)
    ax.set_xlabel("Seconds per shot (log scale): LLM = sum of its API calls; supervised = CPU")
    ax.set_ylabel("Brier score")
    ax.set_title("Prediction quality vs. inference latency", fontsize=10, loc="left")
    tidy(ax, "both")
    fig.tight_layout()
    fig.savefig(out / "brier_vs_latency.png", dpi=170)
    plt.close(fig)
    shutil.rmtree(out / ".matplotlib", ignore_errors=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
