"""Experiment 10: feature parity, CV exclusion, leakage guards, budgets, spending cap, caching and
statistics. Fake assessors and clients only (no network, no cost)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nba_shots import agents
from nba_shots.common import BOX_FEATURES, H1_LLM_FEATURES, HISTORY_FEATURES
from nba_shots.evaluation import paired_comparison

ROOT = Path(__file__).parents[1]
HERE = ROOT / "experiments/h2/10_matched_feature_comparison"
sys.path.insert(0, str(HERE))


def load(name, path=HERE):
    spec = importlib.util.spec_from_file_location(f"h2_10_{name}", path / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


features = load("features")
prompts = load("prompts_matched")
runner = load("run_experiments")
analyze = load("analyze")

FULL = {
    "ball_rise_bhps": 3.5,
    "defender_closing_bhps": 1.0,
    "defender_distance_bh": 0.32,
    "defender_hand_up": 1.39,
    "defender_in_front": 1,
    "defenders_within_1bh": 1,
    "game_clock_seconds": 364,
    "jump_bh": None,
    "location": "H",
    "period": 2,
    "player_prior_attempts": 107,
    "player_prior_make_rate": 0.376,
    "release_height_bh": 1.45,
    "shooter_speed_bhps": 1.1,
    "shot_distance": 17,
    "shot_value": 2,
}
CV_WORDS = sorted(features.CV) + ["box", "_bh", "bhps", "tracking"]


# --- feature parity and CV exclusion -----------------------------------------------------------
def test_feature_sets_are_the_llm_features_split_into_traditional_and_prerelease_cv():
    assert (
        features.TRADITIONAL
        == {
            "shot_distance",
            "game_clock_seconds",
            "period",
            "shot_value",
            "location",
        }
        | HISTORY_FEATURES
    )
    assert features.CV == BOX_FEATURES - {"ball_rise_bhps", "defender_in_front"}
    assert features.FEATURES["cv"] | features.POST_RELEASE == H1_LLM_FEATURES
    assert not features.TRADITIONAL & features.CV


def test_supervised_and_llm_inputs_match_in_each_condition():
    assert features.supervised_features("xgboost") == features.FEATURES["tabular"]
    assert features.supervised_features("logistic_regression") == features.FEATURES["tabular"]
    assert features.supervised_features("xgboost_boxes") == features.FEATURES["cv"]
    assert set(features.restrict(FULL, "tabular")) == features.FEATURES["tabular"]
    assert set(features.restrict(FULL, "cv")) == features.FEATURES["cv"]
    with pytest.raises(ValueError):
        features.restrict({**FULL, "action_type": "Jump Shot"}, "cv")


def test_supervised_config_matches_h1_design_without_shot_chart_fields():
    h1 = json.loads((ROOT / "configs/basketevent_h1_final.json").read_text())
    cfg = features.SUPERVISED_CONFIG
    assert cfg["xgboost"] == h1["xgboost"]
    assert cfg["shot_families"] == h1["shot_families"] and cfg["exclude_blocked"]
    assert not {"loc_x", "loc_y", "action_type", "shot_zone", "shot_area"} & (
        set(cfg["numeric_features"]) | set(cfg["categorical_features"])
    )
    assert set(cfg["extra_features"]) == features.CV


def test_prompts_differ_only_by_deleting_cv_content():
    tab, cv = prompts.BASE_INSTRUCTIONS["tabular"], prompts.BASE_INSTRUCTIONS["cv"]
    assert not any(w in tab.lower() for w in CV_WORDS)
    assert not any(name in cv for name in features.POST_RELEASE)
    assert all(name in cv for name in features.CV)
    # Tabular = cv minus the box sentence and the box definitions; nothing else differs.
    stripped = cv.replace(prompts.BOX_SENTENCE, "")
    for name in features.CV:
        stripped = stripped.replace(f"{name}: {agents.BOX_FEATURE_DEFINITIONS[name]}; ", "")
        stripped = stripped.replace(f"; {name}: {agents.BOX_FEATURE_DEFINITIONS[name]}", "")
    assert stripped == tab
    anchor = prompts.anchor_text(FULL)
    assert prompts.instructions(FULL, "tabular") == tab + anchor
    assert not any(w in anchor.lower() for w in CV_WORDS)


@pytest.fixture
def calls(monkeypatch):
    log = []

    def fake(client, role, shown, previous, instructions):
        log.append({"role": role, "shown": dict(shown), "previous": previous, "text": instructions})
        return {"p_make": 0.3, "rationale": "fake"}

    monkeypatch.setattr(runner.agents, "crewai_assessment", fake)
    return log


@pytest.mark.parametrize("condition", list(runner.CONDITIONS))
def test_every_call_sees_only_its_conditions_features_and_budgets_match(calls, condition):
    result = runner.run_condition(condition, FULL, client=None)
    feature_condition, kind = runner.CONDITIONS[condition]
    allowed = features.FEATURES[feature_condition]
    assert len(result) == len(calls) == (1 if kind == "single" else 5)
    for c in calls:
        assert set(c["shown"]) <= allowed
        assert not features.POST_RELEASE & set(c["shown"])
        if feature_condition == "tabular":
            assert not any(w in json.dumps(c).lower() for w in CV_WORDS)
    if kind == "multi":
        roles = [c["role"] for c in calls]
        assert roles == [r for r, _ in agents.FOUR_AGENT_LAYOUT] + ["Shot probability aggregator"]
        assert set(calls[-1]["shown"]) == allowed


def test_missing_cv_values_reach_the_llm_as_null_and_specialists_are_never_skipped(calls):
    all_missing = {**FULL, **{k: None for k in features.CV}}
    runner.run_condition("llm_multi_cv", all_missing, client=None)
    assert len(calls) == 5 and calls[2]["shown"]["jump_bh"] is None
    calls.clear()
    runner.run_condition("llm_multi_tab", FULL, client=None)
    assert calls[3]["role"] == "Defensive context analyst" and calls[3]["shown"] == {}


def test_guard_refuses_identifiers_labels_post_release_and_cv_text_in_tabular():
    row = {"shot_id": "nba:1:2", "game_id": "0022500001", "player_id": 1630178}
    tab = runner.Guard(caller=None, row=row, feature_condition="tabular")
    cv = runner.Guard(caller=None, row=row, feature_condition="cv")
    for guard, text in [
        (tab, "game 0022500001"),
        (tab, "y_true is 1"),
        (cv, "ball_rise_bhps: 3"),
        (tab, "release_height_bh"),
        (tab, "tracking Box"),
    ]:
        with pytest.raises(RuntimeError, match="leaks"):
            guard.call([{"role": "user", "content": text}])


# --- data integrity ----------------------------------------------------------------------------
def test_integrity_report_and_selections():
    report = json.loads((HERE / "integrity.json").read_text())
    assert all(report["checks"].values()), report["checks"]
    val = pd.read_csv(HERE / "selection_validation.csv", dtype=str)
    test = pd.read_csv(HERE / "selection_test.csv", dtype=str)
    assert len(val) == 200 and len(test) == 500
    assert not val.shot_id.duplicated().any() and not test.shot_id.duplicated().any()
    assert not set(val.game_id) & set(test.game_id)
    used = set()
    for p in [
        "08_unified_cv_comparison/results/selection.csv",
        "09_anchored_multi_agent/selection_test.csv",
    ]:
        used |= set(pd.read_csv(ROOT / "experiments/h2" / p, dtype=str).shot_id)
    assert not used & set(test.shot_id)


def test_base_rates_ignore_non_training_outcomes():
    prep09 = load("prepare", ROOT / "experiments/h2/09_anchored_multi_agent")
    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {
            "shot_value": rng.choice([2, 3], 400),
            "shot_distance": rng.integers(0, 30, 400),
            "y_true": rng.integers(0, 2, 400),
        }
    )
    train.loc[train.shot_value.eq(3), "shot_distance"] += 22
    train.loc[train.shot_value.eq(2), "shot_distance"] %= 22
    assert prep09.base_rates(train)["shots"] == 400  # computed from what it is given: train only
    assert (
        "train" in open(HERE / "prepare.py").read()
        and "base_rates(train)" in open(HERE / "prepare.py").read()
    )


def test_supervised_predictions_cover_exactly_the_selection_with_valid_probabilities():
    path = HERE / "results/supervised_validation_predictions.csv"
    preds = pd.read_csv(path, dtype={"shot_id": str})
    sel = set(pd.read_csv(HERE / "selection_validation.csv", dtype=str).shot_id)
    for _, part in preds.groupby("model"):
        assert set(part.shot_id) == sel and len(part) == len(sel)
    assert preds.p_make.between(0, 1).all()


def test_outcomes_never_enter_prompt_features():
    row = {**FULL, "y_true": 1, "shot_id": "x", "game_id": "g", "player_id": 5, "action_type": "J"}
    shown = agents.prompt_features(row, H1_LLM_FEATURES)
    assert set(shown) == H1_LLM_FEATURES and "y_true" not in shown


# --- spending cap and caching ------------------------------------------------------------------
class FakeClient:
    digest, model = "fake", "fake"

    def __init__(self, cost=0.0004):
        self.cost, self.cost_usd, self.calls, self.n = cost, 0.0, [], 0

    def call(self, messages):
        self.n += 1
        self.cost_usd += self.cost
        self.calls.append(
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "cost_usd": self.cost,
                "runtime_seconds": 0.1,
                "provider": "fake",
            }
        )
        return {"p_make": 0.4, "rationale": "ok"}


def test_cache_reuses_identical_messages_and_survives_a_restart(tmp_path):
    run = tmp_path / "h2_10_run"
    run.mkdir()
    client = FakeClient()
    caller = runner.BudgetedCaller(run / "cache.jsonl", 1.0, client_factory=lambda: client)
    msg = [{"role": "user", "content": "a"}]
    assert caller.call(msg) == caller.call(msg) and client.n == 1
    restarted = runner.BudgetedCaller(run / "cache.jsonl", 1.0, client_factory=FakeClient)
    assert restarted.call(msg)["p_make"] == 0.4 and restarted.fresh_calls == 0
    assert restarted.local.last["cached"] is True


def test_spending_cap_counts_earlier_runs_and_calls_in_flight(tmp_path):
    earlier = tmp_path / "h2_10_earlier"
    earlier.mkdir()
    (earlier / "cache.jsonl").write_text(
        json.dumps({"key": "k", "result": {}, "usage": {"cost_usd": 0.9995}}) + "\n"
    )
    run = tmp_path / "h2_10_now"
    run.mkdir()
    caller = runner.BudgetedCaller(run / "cache.jsonl", 1.0, client_factory=FakeClient)
    assert caller.spent_before == pytest.approx(0.9995)
    with pytest.raises(runner.BudgetExceeded):  # 0.9995 + one $0.001 reserve > $1.00
        caller.call([{"role": "user", "content": "b"}])
    assert caller.fatal and caller.fresh_calls == 0
    roomy = runner.BudgetedCaller(run / "cache.jsonl", 1.01, client_factory=FakeClient)
    roomy.in_flight = 11  # 11 calls in flight reserve $0.011
    with pytest.raises(runner.BudgetExceeded):
        roomy.call([{"role": "user", "content": "c"}])


def test_outputs_must_live_where_the_cap_can_see_them(tmp_path):
    with pytest.raises(SystemExit):
        runner.main(["--split", "validation", "--output", str(tmp_path / "elsewhere")])


# --- statistics --------------------------------------------------------------------------------
def frame(n=60, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    games = np.repeat([f"g{i}" for i in range(n // 6)], 6)
    a, b = rng.uniform(0.1, 0.9, n), rng.uniform(0.1, 0.9, n)
    rows = []
    for name, p in [("base", a), ("cand", b)]:
        rows += [
            {
                "shot_id": f"s{i}",
                "game_id": games[i],
                "cohort": "c",
                "split": "test",
                "model": name,
                "y_true": int(y[i]),
                "p_make": float(p[i]),
            }
            for i in range(n)
        ]
    return pd.DataFrame(rows), y, games, a, b


def test_game_bootstrap_matches_the_repository_paired_comparison():
    preds, y, games, a, b = frame()
    ref = paired_comparison(preds, "base", "cand")
    mine = analyze.game_bootstrap((b - y) ** 2 - (a - y) ** 2, games)
    assert mine["estimate"] == pytest.approx(ref["brier_delta_candidate_minus_baseline"])
    assert mine["interval_0.9500"] == pytest.approx(ref["brier_delta_95pct_interval"])
    wider = analyze.game_bootstrap((b - y) ** 2 - (a - y) ** 2, games, levels=(0.95, 0.9944))
    assert wider["interval_0.9944"][0] <= mine["interval_0.9500"][0]


def test_verdicts_metrics_and_calibration():
    assert analyze.verdict([-0.02, -0.001]) == "improves"
    assert analyze.verdict([0.001, 0.02]) == "worse"
    assert analyze.verdict([-0.01, 0.01]) == "no detectable difference"
    y = np.array([0, 1, 0, 1])
    assert analyze.ece(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.0)
    assert analyze.ece(np.array([1, 1]), np.array([0.2, 0.2])) == pytest.approx(0.8)
    rows = pd.DataFrame(
        {"model": "m", "status": ["ok"] * 4, "y_true": y, "p_make": [0.2, 0.8, 0.3, 0.7]}
    )
    m = analyze.metrics(rows, "m")
    assert m["brier"] == pytest.approx(np.mean((np.array([0.2, 0.8, 0.3, 0.7]) - y) ** 2))
    assert m["roc_auc"] == 1.0 and m["accuracy"] == 1.0 and m["failed"] == 0


def test_interaction_is_a_difference_of_cv_effects():
    rng = np.random.default_rng(3)
    n = 48
    t = pd.DataFrame(
        {"game_id": np.repeat([f"g{i}" for i in range(8)], 6), "y_true": rng.integers(0, 2, n)}
    )
    for c in ["xgboost", "xgboost_boxes", "llm_single_budget_tab", "llm_single_budget_cv"]:
        t[c] = rng.uniform(0.1, 0.9, n)
    sq = {c: (t[c] - t.y_true) ** 2 for c in t.columns[2:]}
    expected = (
        (sq["xgboost_boxes"] - sq["xgboost"])
        - (sq["llm_single_budget_cv"] - sq["llm_single_budget_tab"])
    ).mean()
    assert analyze.interaction(t, "xgboost", "single", (0.95,))["estimate"] == pytest.approx(
        expected
    )


# --- earlier experiments are unchanged ---------------------------------------------------------
def test_experiment_09_prompts_and_layout_are_untouched():
    prompts09 = prompts.prompts09
    assert prompts09.instructions(FULL) == agents.BOX_INSTRUCTIONS + prompts09.anchor_text(FULL)
    assert prompts09.PROMPT_VERSION == "h1-boxes-anchored-v1"
    assert [r for r, _ in features.LAYOUTS["cv"]] == [r for r, _ in agents.FOUR_AGENT_LAYOUT]


def test_time_limit_reports_conditions_it_never_reached(tmp_path, monkeypatch):
    """Regression: a deadline passing during a condition's last shot must not exit as complete."""
    rows = [{**FULL, "shot_id": "nba:1:1", "game_id": "g1", "player_id": 9, "y_true": 1}]
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    pd.DataFrame(rows).to_parquet(cohort / "shots.parquet", index=False)
    pd.DataFrame([{key: rows[0][key] for key in ["shot_id", *BOX_FEATURES]}]).to_parquet(
        cohort / "box_features.parquet", index=False
    )
    monkeypatch.setattr(runner, "COHORT", cohort)
    monkeypatch.setattr(runner, "load_rows", lambda split: rows)
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(runner, "time", SimpleNamespace(time=lambda: clock.now))
    reached = []

    def slow(condition, feats, client):
        reached.append(condition)
        clock.now += 0.3
        return [{"role": "r", "p_make": 0.3, "rationale": "x"}]

    monkeypatch.setattr(runner, "run_condition", slow)
    out = tmp_path / "h2_10_deadline"
    args = ["--split", "validation", "--output", str(out), "--workers", "1", "--max-seconds", "0.1"]
    argv = [*args, "--conditions", "llm_single_tab", "llm_single_cv"]
    assert runner.main(argv) == 3
    lines = (out / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(x)["condition"] for x in lines] == ["llm_single_tab"]
    executions = [json.loads(x) for x in (out / "executions.jsonl").read_text().splitlines()]
    assert executions[-1]["unstarted_by_deadline"] == 1
    assert executions[-1]["fresh_calls_this_execution"] == 0
    assert executions[-1]["sha256"]["shots.parquet"] == runner.run09.sha256(
        cohort / "shots.parquet"
    )
    assert executions[-1]["sha256"]["box_features.parquet"] == runner.run09.sha256(
        cohort / "box_features.parquet"
    )

    assert runner.main(argv) == 0
    lines = (out / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(x)["condition"] for x in lines] == ["llm_single_tab", "llm_single_cv"]
    assert reached == ["llm_single_tab", "llm_single_cv"]
    executions = [json.loads(x) for x in (out / "executions.jsonl").read_text().splitlines()]
    assert executions[-1]["unstarted_by_deadline"] == 0
    assert executions[-1]["cost_usd_this_execution"] == 0
