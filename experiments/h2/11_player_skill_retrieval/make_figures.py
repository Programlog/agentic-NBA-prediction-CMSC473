"""Experiment 11 figures from an analyze.py output folder.

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/11_player_skill_retrieval/make_figures.py OUT

Writes OUT/figures/: brier_all_models.png, paired_effects.png, mean_vs_actual.png and
brier_by_prior_attempts.png. Blue = supervised, orange = LLM; hatched = uses the shooter's name;
grey = plain-average aggregator (secondary).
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

from shared import local  # noqa: E402

analyze = local("analyze")
NAMES = analyze.NAMES
BLUE, ORANGE, GREY = "#2a6fb0", "#e0812b", "#9a9a9a"


SHADES = {
    "constant": "#b8cde3",
    "logistic_regression_cv_ps": "#6f9fcf",
    "xgboost_cv": BLUE,
    "xgboost_cv_ps": "#123f6b",
    "llm_single_budget_ps": "#f2b27a",
    "llm_single_budget_ps_name": "#f2b27a",
    "llm_multi_ps": ORANGE,
    "llm_multi_ps_name": ORANGE,
}


def colour(model: str) -> str:
    return GREY if model.endswith("_avg") else SHADES[model]


def bars(ax, models, values):
    y = range(len(models))
    for i, m in enumerate(models):
        ax.barh(
            i, values[i], color=colour(m), hatch="//" if "name" in m else None, edgecolor="white"
        )
    ax.set_yticks(list(y), [NAMES[m] for m in models])
    ax.invert_yaxis()


def main(out: Path) -> None:
    s = json.loads((out / "summary.json").read_text())
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    metrics = {m["model"]: m for m in s["metrics_common_shots"]}
    models = [*analyze.MODELS, *analyze.AVERAGED.values()]
    tag = f"{s['split']}: {s['shots']} shots, {s['games']} games"

    fig, ax = plt.subplots(figsize=(10, 5))
    brier = [metrics[m]["brier"] for m in models]
    bars(ax, models, brier)
    lo = min(brier) - 0.004
    ax.set_xlim(lo, max(brier) + 0.002)
    for i, b in enumerate(brier):
        ax.text(b + 0.0002, i, f"{b:.4f}", va="center", fontsize=8)
    ax.set_xlabel("Brier score (lower is better; axis does not start at 0)")
    ax.set_title(f"Experiment 11, every model on the same shots ({tag})")
    fig.tight_layout()
    fig.savefig(figs / "brier_all_models.png", dpi=150)
    plt.close(fig)

    level = f"interval_{s['primary_family']['bonferroni_level']:.4f}"
    items = [(r, True) for r in s["primary"]] + [(r, False) for r in s["secondary"]]
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(items) + 1.8))
    for i, (r, primary) in enumerate(items):
        lo95, hi95 = r["interval_0.9500"]
        c = "black" if primary else GREY
        if primary:
            alo, ahi = r[level]
            ax.plot([alo, ahi], [i, i], color=c, lw=1, alpha=0.5)
        ax.plot([lo95, hi95], [i, i], color=c, lw=3)
        ax.plot(r["estimate"], i, "o", color=c)
    ax.axvline(0, color="red", lw=0.8)
    ax.set_yticks(
        range(len(items)),
        [
            f"{'' if p else '(secondary) '}{NAMES[r['candidate']]} − {NAMES[r['baseline']]}"
            for r, p in items
        ],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlabel(
        "Brier difference, candidate − baseline (negative = candidate better)\n"
        "thick: 95% game-bootstrap interval; thin: 99% (Bonferroni, primary only)"
    )
    ax.set_title(f"Paired comparisons ({tag})")
    fig.tight_layout()
    fig.savefig(figs / "paired_effects.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    means = [metrics[m]["mean_p_make"] for m in models]
    bars(ax, models, means)
    ax.axvline(s["make_rate"], color="red", lw=1, label=f"actual make rate {s['make_rate']:.1%}")
    ax.set_xlabel("Mean predicted P(make)")
    ax.legend(loc="lower right")
    ax.set_title(f"Mean prediction vs actual ({tag})")
    fig.tight_layout()
    fig.savefig(figs / "mean_vs_actual.png", dpi=150)
    plt.close(fig)

    b = s["brier_by_prior_season_zone_attempts"]
    labels = [k for k, _, _ in analyze.BUCKETS]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        xs = [i + (j - len(models) / 2) * width + width / 2 for i in range(len(labels))]
        ax.bar(
            xs,
            [b[k][m] for k in labels],
            width,
            color=colour(m),
            hatch="//" if "name" in m else None,
            edgecolor="white",
            label=NAMES[m],
        )
    ax.set_xticks(
        range(len(labels)),
        [f"{k} attempts\n({b[k]['shots']} shots, {b[k]['make_rate']:.0%} made)" for k in labels],
    )
    ax.set_ylabel("Brier score")
    ax.set_title(f"Brier by the shooter's 2024-25 attempts in the zone (descriptive; {tag})")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(figs / "brier_by_prior_attempts.png", dpi=150)
    plt.close(fig)
    print("wrote", sorted(p.name for p in figs.iterdir()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
