"""Experiment 12: selection, frozen hash, call budget and analysis. Synthetic data and fake
LLM clients only: no Ollama, no test outcomes from experiment 12."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
HERE = ROOT / "experiments/h2/12_replication_of_02"
sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import run_frozen  # noqa: E402
import selection  # noqa: E402


# --- selection ---------------------------------------------------------------------------------
def synthetic_pool(games=30, per_game=10):
    return pd.DataFrame(
        {
            "shot_id": [
                f"kaggle:002140{g:04d}:1:{s}" for g in range(games) for s in range(per_game)
            ],
            "game_id": [f"002140{g:04d}" for g in range(games) for _ in range(per_game)],
        }
    )


def test_any_n_is_a_prefix_of_one_fixed_ordering_without_outcomes():
    pool = synthetic_pool()
    order = selection.ordering(pool)
    assert len(order) == 30 * selection.MAX_PER_GAME
    for n in (1, 7, 30, 31, 95, len(order)):
        assert selection.select(order, n).shot_id.tolist() == order.shot_id.head(n).tolist()
    # Shuffling the input changes nothing; the first 30 rows cover all 30 games once.
    again = selection.ordering(pool.sample(frac=1, random_state=3))
    assert again.shot_id.tolist() == order.shot_id.tolist()
    assert order.head(30).game_id.nunique() == 30
    assert order.groupby("game_id").size().max() == selection.MAX_PER_GAME
    with pytest.raises(ValueError):
        selection.ordering(pool.assign(y_true=1))
    with pytest.raises(ValueError):
        selection.select(order, len(order) + 1)


def test_selection_digest_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.csv", tmp_path / "crlf.csv"
    lf.write_bytes(b"order,shot_id,game_id\n1,kaggle:a,g1\n2,kaggle:b,g2\n")
    crlf.write_bytes(lf.read_bytes().replace(b"\n", b"\r\n"))
    assert run_frozen.selection_digest(lf) == run_frozen.selection_digest(crlf)
    assert run_frozen.selection_digest(lf) == hashlib.sha256(b"kaggle:a\nkaggle:b").hexdigest()


def test_ordering_uses_02s_hash_ranks():
    assert selection.rank("game", "0021400001") == hashlib.sha256(b"42:game:0021400001").hexdigest()


def test_selection_is_disjoint_from_every_earlier_kaggle_test_selection():
    excluded = set(pd.read_csv(HERE / "exclusions.csv", dtype=str).shot_id)
    earlier = set().union(*selection.committed_kaggle_ids().values())
    assert len(excluded) == 1000 and excluded <= earlier
    pool_info = json.loads((HERE / "pool.json").read_text())
    assert pool_info["fresh_pool"] == {"shots": 16928, "games": 136}
    if (HERE / "selection.csv").exists():
        chosen = set(pd.read_csv(HERE / "selection.csv", dtype=str).shot_id)
        assert not chosen & earlier


# --- frozen code -------------------------------------------------------------------------------
def test_frozen_agents_hash_matches_02s_runner_and_commit():
    runner = (ROOT / "experiments/h2/02_final_test_100/run_llm_final.sh").read_text()
    assert f'FROZEN_AGENTS_SHA256="{run_frozen.FROZEN_AGENTS_SHA256}"' in runner
    blob = subprocess.run(
        ["git", "show", f"{run_frozen.FROZEN_COMMIT}:src/nba_shots/agents.py"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    assert hashlib.sha256(blob).hexdigest() == run_frozen.FROZEN_AGENTS_SHA256
    assert run_frozen.MODEL == "qwen3:4b-instruct" and run_frozen.SEED == 42
    assert run_frozen.DIGEST_02.startswith("0edcdef3")
    assert run_frozen.CONDITIONS == ("llm_single_budget", "llm_multi")


# --- fake LLM run ------------------------------------------------------------------------------
class FakeClient:
    digest = run_frozen.DIGEST_02

    def __init__(self):
        self.calls = []


class FakeAgents:
    """Stands in for 64ee854's agents.py: 3 calls per condition, as with history disabled."""

    PROMPT_VERSION = "release-v4-feature-semantics"

    def __init__(self, calls=3, fail_on=None):
        self.n, self.fail_on = calls, fail_on

    def prompt_features(self, row):
        return {k: row[k] for k in ("shot_distance", "period")}

    def call_budget(self, features, condition):
        return 3

    def crewai_assessment(self, client, role, f, prior):
        client.calls.append(
            {
                "messages": [role],
                "status": "ok",
                "p_make": 0.4,
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "runtime_seconds": 0.1,
            }
        )
        return {"p_make": 0.4, "rationale": "x"}

    def predict_condition(self, features, condition, assessor):
        if self.fail_on == condition:
            raise RuntimeError("timeout")
        for _ in range(self.n):
            assessor("role", features, [])
        return {"p_make": 0.3 if condition == "llm_multi" else 0.5, "rationale": "x"}


def fake_rows(n=6):
    return [
        {
            "shot_id": f"kaggle:00214000{i % 3}0:1:{i}",
            "game_id": f"00214000{i % 3}0",
            "split": "test",
            "shot_distance": 10.0 + i,
            "period": 1,
            "y_true": i % 2,
        }
        for i in range(n)
    ]


def test_runner_records_three_calls_per_condition_and_never_outcomes(tmp_path):
    counts = run_frozen.run_shots(FakeAgents(), FakeClient(), fake_rows(), tmp_path, show=False)
    assert counts == {**counts, "done": 12, "failed": 0, "fresh": 12}
    table = run_frozen.write_predictions(tmp_path)
    assert len(table) == 12 and table.calls.eq(3).all() and table.status.eq("ok").all()
    assert "y_true" not in (tmp_path / "attempts.jsonl").read_text()
    again = run_frozen.run_shots(FakeAgents(), FakeClient(), fake_rows(), tmp_path, show=False)
    assert again["fresh"] == 0 and again["done"] == 12  # resumed entirely from the cache


def test_runner_keeps_failures_and_wrong_budgets_visible(tmp_path):
    run_frozen.run_shots(
        FakeAgents(fail_on="llm_multi"), FakeClient(), fake_rows(2), tmp_path, show=False
    )
    table = run_frozen.write_predictions(tmp_path)
    assert table[table.condition.eq("llm_multi")].status.eq("error").all()
    other = tmp_path / "budget"
    run_frozen.run_shots(FakeAgents(calls=2), FakeClient(), fake_rows(2), other, show=False)
    bad = run_frozen.write_predictions(other)
    assert bad.status.eq("error").all() and bad.error.str.contains("budget").all()


# --- analysis ----------------------------------------------------------------------------------
def synthetic_long(n_games=40, per_game=4, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for s in range(per_game):
            y = int(rng.random() < 0.45)
            sid = f"kaggle:00214{g:05d}:1:{s}"
            for model, p in [
                ("constant", 0.45),
                ("logistic_regression", 0.4 + 0.1 * y),
                ("xgboost", 0.38 + 0.15 * y),
                ("llm_single_budget", 0.65 + 0.05 * y),
                ("llm_multi", 0.6 + 0.05 * y - shift),
            ]:
                rows.append(
                    {
                        "shot_id": sid,
                        "game_id": f"00214{g:05d}",
                        "cohort": "kaggle_2014_15",
                        "split": "test",
                        "model": model,
                        "y_true": y,
                        "p_make": float(np.clip(p + rng.normal(0, 0.05), 0.01, 0.99)),
                        "status": "ok",
                        "calls": 3,
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "runtime_seconds": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_analysis_runs_end_to_end_on_synthetic_predictions(tmp_path):
    rows, rows_02 = synthetic_long(shift=0.05), synthetic_long(25, 4, seed=1)
    s = analyze.analyze(rows, rows_02)
    assert s["shots"] == 160 and s["primary"]["replicated"] is True
    assert s["primary"]["verdict"] == "improves"
    pool = s["pooled_02_and_12"]
    assert pool["interval_95"][0] < pool["estimate"] < pool["interval_95"][1]
    assert {m["model"] for m in s["metrics"]} == set(analyze.MODELS)
    assert len(s["power"]) == 3 and all(0 < p["power"] <= 1 for p in s["power"])
    assert "experiment_12" in s["calibration_shift"]
    (tmp_path / "summary.json").write_text(json.dumps(s))
    import make_figures

    make_figures.main(tmp_path)
    assert {p.name for p in (tmp_path / "figures").iterdir()} == {
        "brier_all_models.png",
        "effect_intervals.png",
        "mean_vs_actual.png",
    }


def test_bootstrap_matches_02s_published_primary_result():
    rows_02 = analyze.experiment_02()
    effect = analyze.contrast(
        analyze.wide(rows_02, analyze.MODELS), "llm_single_budget", "llm_multi"
    )
    assert effect["estimate"] == pytest.approx(-0.0252, abs=5e-5)
    assert effect["interval_95"] == pytest.approx([-0.0441, -0.0073], abs=5e-5)


def test_pooling_and_power_by_hand():
    p = analyze.pooled([(-0.02, 0.01), (-0.01, 0.005)])
    # weights 100 and 400: (-2 - 4) / 500 = -0.012; SE = 1/sqrt(50000)
    assert p["estimate"] == pytest.approx(-0.012)
    assert p["se"] == pytest.approx(1 / np.sqrt(50000))
    assert analyze.power(0.0, 0.01) == pytest.approx(0.05, abs=1e-6)


def test_validation_rejects_a_run_with_the_wrong_call_count(tmp_path, monkeypatch):
    run = tmp_path / "final"
    rows = fake_rows(4)
    run_frozen.run_shots(FakeAgents(), FakeClient(), rows, run, show=False)
    sel = tmp_path / "exp"
    sel.mkdir()
    pd.DataFrame({"shot_id": [r["shot_id"] for r in rows]}).to_csv(
        sel / "selection.csv", index=False
    )
    monkeypatch.setattr(analyze, "HERE", sel)
    manifest = {
        "selection_sha256": run_frozen.selection_digest(sel / "selection.csv"),
        "agents_sha256": run_frozen.FROZEN_AGENTS_SHA256,
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    ids = [r["shot_id"] for r in rows]
    table, _ = analyze.validate(run, ids)
    assert len(table) == 8
    record = next((run / "cache").glob("*.json"))
    data = json.loads(record.read_text())
    record.write_text(json.dumps({**data, "calls": 2}))
    with pytest.raises(SystemExit, match="3 calls"):
        analyze.validate(run, ids)
