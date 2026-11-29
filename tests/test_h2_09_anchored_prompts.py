"""Experiment 09's prompts and conditions, with a fake assessor (no network, no cost)."""

import importlib.util
import sys
from pathlib import Path

import pytest

from nba_shots import agents

HERE = Path(__file__).parents[1] / "experiments/h2/09_anchored_multi_agent"
sys.path.insert(0, str(HERE))


def load(name):
    spec = importlib.util.spec_from_file_location(f"h2_09_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prompts = load("prompts")
runner = load("run_experiments")

FEATURES = {
    "ball_rise_bhps": 3.5,
    "defender_closing_bhps": 1.0,
    "defender_distance_bh": 0.32,
    "defender_hand_up": 1.39,
    "defender_in_front": 1,
    "defenders_within_1bh": 1,
    "game_clock_seconds": 364,
    "jump_bh": 0.16,
    "location": "H",
    "period": 2,
    "player_prior_attempts": 107,
    "player_prior_make_rate": 0.376,
    "release_height_bh": 1.45,
    "shooter_speed_bhps": 1.1,
    "shot_distance": 17,
    "shot_value": 2,
}


def test_base_rate_groups_cover_every_training_shot_and_look_up_by_value_and_distance():
    cells = prompts.BASE_RATES["cells"]
    assert sum(c["shots"] for c in cells) == prompts.BASE_RATES["shots"]
    assert prompts.base_rate(FEATURES)["label"] == "2-pointers, 16 ft or more"
    assert prompts.base_rate({**FEATURES, "shot_value": 3, "shot_distance": 23})["min_ft"] == 0
    assert prompts.base_rate({**FEATURES, "shot_distance": None})["label"] == "all jump shots"


def test_instructions_extend_experiment_08_prompts_and_name_this_shots_base_rate():
    text = prompts.instructions(FEATURES)
    assert text.startswith(agents.BOX_INSTRUCTIONS)
    rate = prompts.base_rate(FEATURES)["make_rate"]
    assert f"This shot's base rate (2-pointers, 16 ft or more) is {100 * rate:.1f}%" in text
    assert prompts.SPECIALIST_DELTA in prompts.instructions(FEATURES, kind="specialist_delta")
    assert prompts.AGGREGATOR_DELTA in prompts.instructions(FEATURES, kind="aggregator_delta")


def test_adjustments_are_points_from_the_base_rate():
    rate = prompts.base_rate(FEATURES)["make_rate"]
    (out,) = prompts.with_adjustments(
        [{"role": "x", "p_make": rate + 0.05, "rationale": ""}], FEATURES
    )
    assert out["adjustment_points"] == 5.0


@pytest.fixture
def calls(monkeypatch):
    log = []

    def fake(client, role, shown, previous, instructions):
        log.append({"role": role, "shown": set(shown), "previous": previous, "text": instructions})
        return {"p_make": 0.3, "rationale": "fake"}

    monkeypatch.setattr(runner.agents, "crewai_assessment", fake)
    return log


@pytest.mark.parametrize(
    "condition, n",
    [("llm_single", 1), ("llm_single_budget", 5), ("llm_multi_anchor", 5), ("llm_multi_delta", 5)],
)
def test_call_budget_matches_experiment_08(calls, condition, n):
    result = runner.run_condition(condition, FEATURES, client=None)
    assert len(result) == len(calls) == n
    if condition != "llm_single":
        assert n == agents.call_budget(FEATURES, "llm_multi", "four")


def test_every_call_is_anchored_and_specialists_see_only_their_features(calls):
    runner.run_condition("llm_multi_anchor", FEATURES, client=None)
    assert all("This shot's base rate" in c["text"] for c in calls)
    for call, (role, keys) in zip(calls[:4], agents.FOUR_AGENT_LAYOUT):
        assert call["role"] == role and call["shown"] <= keys
    assert calls[-1]["shown"] == set(FEATURES) and len(calls[-1]["previous"]) == 4


def test_delta_aggregator_gets_adjustments_and_single_budget_sees_its_own_answers(calls):
    runner.run_condition("llm_multi_delta", FEATURES, client=None)
    assert all(prompts.SPECIALIST_DELTA in c["text"] for c in calls[:4])
    assert prompts.AGGREGATOR_DELTA in calls[-1]["text"]
    assert all("adjustment_points" in o for o in calls[-1]["previous"])
    calls.clear()
    runner.run_condition("llm_single_budget", FEATURES, client=None)
    assert [len(c["previous"]) for c in calls] == [0, 1, 2, 3, 4]
    assert calls[-1]["previous"][0] == {"p_make": 0.3, "rationale": "fake"}


def test_guard_refuses_prompts_with_identifiers():
    row = {"shot_id": "nba:1:2", "game_id": "0022500001", "player_id": 1630178}
    guard = runner.Guard(caller=None, row=row)
    with pytest.raises(RuntimeError, match="leaks"):
        guard.call([{"role": "user", "content": "game 0022500001"}])
