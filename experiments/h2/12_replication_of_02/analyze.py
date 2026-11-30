"""Experiment 12 analysis, as fixed in protocol.md. Run once, after the Colab run.

    PYTHONPATH=src uv run --frozen python experiments/h2/12_replication_of_02/analyze.py RUN_DIR

RUN_DIR is the unzipped ``final`` folder from Colab (cache/, attempts.jsonl, manifest.json).
Validates it strictly against the committed selection and the frozen hashes, adds outcomes and
the frozen day-1 reference models (scored here, never refit), and writes results/:
predictions.csv, summary.json and experiment.json.

Primary: Brier(llm_multi) - Brier(llm_single_budget) on common successful shots,
``evaluation.paired_common_success_comparison`` (02's function: 1,000 game resamples, seed 42).
Replicated if the 95% interval lies entirely below 0 (02's rule).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_frozen as frozen  # noqa: E402  (constants and the predictions writer; no LLM here)

from nba_shots.evaluation import paired_common_success_comparison  # noqa: E402

LLMS = ["llm_single_budget", "llm_multi"]
REFERENCES = ["constant", "logistic_regression", "xgboost"]
MODELS = REFERENCES + LLMS
NAMES = {
    "constant": "Constant (reference)",
    "logistic_regression": "Logistic regression (reference)",
    "xgboost": "XGBoost (reference, rebuilt)",
    "llm_single_budget": "Single LLM, 3 calls",
    "llm_multi": "Multi-agent, 3 calls",
}
REPS, SEED, Z = 1000, 42, 1.959963984540054
EFFECTS = [0.025, 0.013, 0.008]
COHORT, SPLIT = "kaggle_2014_15", "test"


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- statistics
def bootstrap(delta, games, reps: int = REPS, seed: int = SEED) -> dict:
    """Game bootstrap of a per-shot contrast, resampled exactly as evaluation.paired_comparison
    (per-game sums and sizes, one generator, seed 42), so the 95% interval matches it; also
    returns the bootstrap standard error (SD of the resampled means)."""
    frame = pd.DataFrame({"g": np.asarray(games), "d": np.asarray(delta, float)})
    grouped = frame.groupby("g")["d"]
    sums, sizes = grouped.sum().to_numpy(), grouped.size().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(reps, len(sums)))
    samples = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "estimate": float(frame.d.mean()),
        "interval_95": [float(lo), float(hi)],
        "se": float(samples.std(ddof=1)),
        "shots": len(frame),
        "games": len(sums),
    }


def wide(rows: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    ok = rows[rows.status.eq("ok")]
    table = ok.pivot(index="shot_id", columns="model", values="p_make")
    meta = rows.drop_duplicates("shot_id").set_index("shot_id")[["game_id", "y_true"]]
    return meta.join(table[[m for m in models if m in table]])


def contrast(table: pd.DataFrame, baseline: str, candidate: str, shift: bool = False) -> dict:
    """Brier(candidate) - Brier(baseline) on shots both predicted. With ``shift``, each model's
    predictions are first moved by (make rate - its mean prediction) and clipped to [0, 1]:
    02's exploratory calibration-shift diagnosis, which uses the outcomes."""
    t = table.dropna(subset=[baseline, candidate])
    a, b, y = t[baseline], t[candidate], t.y_true
    if shift:
        a = (a - a.mean() + y.mean()).clip(0, 1)
        b = (b - b.mean() + y.mean()).clip(0, 1)
    res = bootstrap((b - y) ** 2 - (a - y) ** 2, t.game_id)
    res.update(baseline=baseline, candidate=candidate, calibration_shift=shift)
    return res


def verdict(interval) -> str:
    lo, hi = interval
    return "improves" if hi < 0 else "hurts" if lo > 0 else "no detectable difference"


def pooled(estimates: list[tuple[float, float]]) -> dict:
    """Inverse-variance fixed-effect pool of (estimate, bootstrap SE) pairs."""
    w = np.array([1 / se**2 for _, se in estimates])
    e = np.array([est for est, _ in estimates])
    est, se = float((w * e).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
    return {
        "estimate": est,
        "se": se,
        "interval_95": [est - Z * se, est + Z * se],
        "weights": (w / w.sum()).tolist(),
    }


def power(effect: float, se: float) -> float:
    """Two-sided 5% test of a true effect of this size with this standard error."""
    from scipy.stats import norm

    return float(norm.cdf(effect / se - Z) + norm.cdf(-effect / se - Z))


def power_table(se_02: float, n: int, n_02: int = 100) -> list[dict]:
    """02's SE scaled by sqrt(n_02 / n) (shots), for the effects named in the protocol."""
    se = se_02 * math.sqrt(n_02 / n)
    return [
        {"effect": d, "n": n, "se": se, "power": power(d, se), "power_at_02_n": power(d, se_02)}
        for d in EFFECTS
    ]


def metrics(table: pd.DataFrame, model: str) -> dict:
    t = table.dropna(subset=[model])
    y, p = t.y_true.to_numpy(), t[model].to_numpy(float)
    return {
        "model": model,
        "shots": len(t),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "mean_p_make": float(p.mean()),
        "make_rate": float(y.mean()),
    }


# --------------------------------------------------------------------------- inputs
def experiment_02() -> pd.DataFrame:
    p = pd.read_csv(frozen.PREDICTIONS_02, dtype={"shot_id": str, "game_id": str})
    return p[["shot_id", "game_id", "cohort", "split", "model", "y_true", "p_make", "status"]]


def validate(run: Path, selection: list[str]) -> tuple[pd.DataFrame, dict]:
    """Strict checks on the Colab run; returns the LLM predictions (no outcomes) and manifest."""
    manifest = json.loads((run / "manifest.json").read_text())
    table = (
        frozen.write_predictions(run)
        if (run / "cache").exists()
        else pd.read_csv(run / "predictions.csv", dtype={"shot_id": str, "game_id": str})
    )
    problems = []
    if manifest["selection_sha256"] != frozen.selection_digest(HERE / "selection.csv"):
        problems.append("the run's selection is not the committed selection.csv")
    if manifest["agents_sha256"] != frozen.FROZEN_AGENTS_SHA256:
        problems.append("agents.py hash differs from 02's")
    if set(table.digest.dropna()) != {frozen.DIGEST_02}:
        problems.append(f"model digest(s) {sorted(set(table.digest.dropna()))} are not 02's")
    if set(table.agents_sha256.dropna()) != {frozen.FROZEN_AGENTS_SHA256}:
        problems.append("a record has a different agents.py hash")
    if set(table.shot_id) != set(selection):
        problems.append("predicted shots differ from the selection")
    for condition in LLMS:
        part = table[table.condition.eq(condition)]
        if set(part.shot_id) != set(selection) or part.shot_id.duplicated().any():
            problems.append(f"{condition}: not exactly one record per selected shot")
        ok = part[part.status.eq("ok")]
        if not ok.calls.eq(frozen.CALLS_PER_SHOT).all():
            problems.append(f"{condition}: a successful shot without exactly 3 calls")
    if problems:
        raise SystemExit("Validation failed:\n- " + "\n- ".join(problems))
    return table, manifest


def assemble(llm: pd.DataFrame, shots_path: Path) -> pd.DataFrame:
    """Long predictions for every model with outcomes: LLMs from Colab, references scored here."""
    import references

    refs = references.predict(llm.shot_id.unique(), shots_path)
    truth = refs.drop_duplicates("shot_id").set_index("shot_id")
    rows = llm.rename(columns={"condition": "model"}).assign(cohort=COHORT)
    rows["y_true"] = rows.shot_id.map(truth.y_true).astype(int)
    rows["game_id"] = rows.game_id.astype(str)
    cols = [
        "shot_id",
        "game_id",
        "cohort",
        "split",
        "model",
        "y_true",
        "p_make",
        "status",
        "calls",
        "prompt_tokens",
        "completion_tokens",
        "runtime_seconds",
    ]
    return pd.concat([refs, rows[cols]], ignore_index=True)


# --------------------------------------------------------------------------- analysis
def analyze(rows: pd.DataFrame, rows_02: pd.DataFrame) -> dict:
    primary = paired_common_success_comparison(
        rows[rows.model.isin(LLMS)], "llm_single_budget", "llm_multi", REPS, SEED
    )
    table = wide(rows, MODELS)
    mine = contrast(table, "llm_single_budget", "llm_multi")
    if not np.allclose(mine["interval_95"], primary["brier_delta_95pct_interval"]):
        raise AssertionError("the SE bootstrap must match paired_comparison's resampling")
    t02 = wide(rows_02, MODELS)
    effect_02 = contrast(t02, "llm_single_budget", "llm_multi")
    lo, hi = primary["brier_delta_95pct_interval"]
    n = len(table)
    return {
        "shots": n,
        "games": int(table.game_id.nunique()),
        "make_rate": float(table.y_true.mean()),
        "primary": {
            **primary,
            "bootstrap_se": mine["se"],
            "verdict": verdict((lo, hi)),
            "replicated": bool(hi < 0),
        },
        "experiment_02": effect_02,
        "pooled_02_and_12": pooled(
            [
                (effect_02["estimate"], effect_02["se"]),
                (primary["brier_delta_candidate_minus_baseline"], mine["se"]),
            ]
        ),
        "metrics": [metrics(table, m) for m in MODELS],
        "llm_vs_references": [contrast(table, ref, llm) for llm in LLMS for ref in REFERENCES],
        "calibration_shift": {
            "experiment_12": contrast(table, "llm_single_budget", "llm_multi", shift=True),
            "experiment_02": contrast(t02, "llm_single_budget", "llm_multi", shift=True),
        },
        "power": power_table(effect_02["se"], n),
        "failures": rows.loc[~rows.status.eq("ok"), ["shot_id", "model"]].to_dict("records"),
        "usage": {
            m: {
                k: float(rows.loc[rows.model.eq(m), k].sum())
                for k in ("calls", "prompt_tokens", "completion_tokens", "runtime_seconds")
            }
            for m in LLMS
        },
    }


def main(run: Path, shots_path: Path = Path("artifacts/day1/prepared/shots.parquet")) -> None:
    out = HERE / "results"
    if (out / "summary.json").exists():
        raise SystemExit("results/summary.json exists: the analysis is run once")
    selection = pd.read_csv(HERE / "selection.csv", dtype={"shot_id": str}).shot_id.tolist()
    llm, manifest = validate(run, selection)
    rows = assemble(llm, shots_path)
    summary = {
        "protocol": "experiments/h2/12_replication_of_02/protocol.md",
        **analyze(rows, experiment_02()),
    }
    out.mkdir(exist_ok=True)
    rows.to_csv(out / "predictions.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "experiment.json").write_text(
        json.dumps({k: manifest[k] for k in manifest if k != "problems"}, indent=2) + "\n"
    )
    p = summary["primary"]
    print(
        f"PRIMARY llm_multi - llm_single_budget: {p['brier_delta_candidate_minus_baseline']:+.4f} "
        f"95% {p['brier_delta_95pct_interval']}  -> "
        f"{'REPLICATED' if p['replicated'] else 'NOT REPLICATED'} ({p['verdict']})"
    )
    print("pooled 02 + 12:", summary["pooled_02_and_12"])
    print(pd.DataFrame(summary["metrics"]).set_index("model").round(4).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
