"""The opt-in H1 box profile: box features, four specialists, and matched call budgets."""

import json

import pandas as pd
import pytest

from nba_shots import agents
from nba_shots.common import ALLOWED_FEATURES, BOX_FEATURES, H1_LLM_FEATURES, HISTORY_FEATURES

FULL = {
    "shot_distance": 24,
    "game_clock_seconds": 300,
    "period": 2,
    "shot_value": 3,
    "location": "H",
    "player_prior_attempts": 40,
    "player_prior_make_rate": 0.41,
    "release_height_bh": 1.6,
    "jump_bh": 0.1,
    "ball_rise_bhps": 3.0,
    "shooter_speed_bhps": 0.8,
    "defender_distance_bh": 0.9,
    "defenders_within_1bh": 1.0,
    "defender_closing_bhps": 0.5,
    "defender_in_front": 1.0,
    "defender_hand_up": 1.3,
}
DEFENSE = BOX_FEATURES - agents.SHOOTER_BOX_FEATURES
NO_DEFENDER = {k: (None if k in DEFENSE else v) for k, v in FULL.items()}


def counting_assessor():
    calls = []

    def assess(role, features, previous):
        calls.append((role, dict(features), list(previous)))
        return {"p_make": 0.4, "rationale": role}

    return assess, calls


# ----- the opt-in flag ------------------------------------------------------------------------


def test_default_profile_is_the_frozen_h2_profile():
    default = agents.agent_profile()
    assert default["features"] == ALLOWED_FEATURES
    assert default["instructions"] is agents.INSTRUCTIONS
    assert default["prompt_version"] == agents.PROMPT_VERSION == "release-v4-feature-semantics"
    assert not BOX_FEATURES & ALLOWED_FEATURES


def test_box_profile_has_its_own_prompt_version_features_and_definitions():
    boxes = agents.agent_profile("boxes", "four")
    assert boxes["prompt_version"] == agents.BOX_PROMPT_VERSION != agents.PROMPT_VERSION
    assert boxes["features"] == H1_LLM_FEATURES
    for name in BOX_FEATURES:
        assert f"{name}: {agents.BOX_FEATURE_DEFINITIONS[name]}" in boxes["instructions"]
        assert name not in agents.INSTRUCTIONS
    # Always-empty 2025-26 fields are left out, not shown as null.
    for absent in ["defender_distance", "shot_clock", "dribbles", "touch_time"]:
        assert absent not in H1_LLM_FEATURES
        assert f"{absent}:" not in boxes["instructions"]


@pytest.mark.parametrize("pair", [("boxes", "three"), ("default", "four"), ("pose", "three")])
def test_mismatched_feature_set_and_layout_are_rejected(pair):
    with pytest.raises(ValueError):
        agents.agent_profile(*pair)


def test_box_prompt_features_keep_only_the_h1_features():
    row = {**FULL, "shot_id": "s", "y_true": 1, "defender_distance": None, "clip": "x.json"}
    row["jump_bh"] = float("nan")
    features = agents.prompt_features(row, H1_LLM_FEATURES)
    assert set(features) == H1_LLM_FEATURES
    assert features["jump_bh"] is None  # missing stays visible as null, never imputed


def test_feature_sets_cannot_leak_into_the_other_profile():
    assess, _ = counting_assessor()
    with pytest.raises(ValueError, match="allowlisted"):
        agents.predict_condition(
            {**FULL, "defender_distance": 3.0},
            "llm_multi",
            assess,
            feature_set="boxes",
            layout="four",
        )
    with pytest.raises(ValueError, match="allowlisted"):
        agents.predict_condition({"shot_distance": 10, "jump_bh": 0.1}, "llm_multi", assess)


# ----- the four-agent split -------------------------------------------------------------------


def test_four_specialists_split_the_features_without_overlap():
    groups = dict(agents.FOUR_AGENT_LAYOUT)
    assert list(groups) == [
        "Game context analyst",
        "Player history analyst",
        "Shot mechanics analyst",
        "Defensive context analyst",
    ]
    assert groups["Player history analyst"] == HISTORY_FEATURES
    assert groups["Shot mechanics analyst"] == {
        "shot_distance",
        "release_height_bh",
        "jump_bh",
        "ball_rise_bhps",
        "shooter_speed_bhps",
    }
    assert groups["Defensive context analyst"] == {
        "defender_distance_bh",
        "defenders_within_1bh",
        "defender_closing_bhps",
        "defender_in_front",
        "defender_hand_up",
    }
    seen = [k for _, subset in agents.specialist_inputs(FULL, "four") for k in subset]
    assert len(seen) == len(set(seen)) == len(FULL)


def test_specialist_without_any_known_input_is_skipped():
    roles = [role for role, _ in agents.specialist_inputs(NO_DEFENDER, "four")]
    assert "Defensive context analyst" not in roles and len(roles) == 3


def test_multi_agent_gives_each_specialist_only_its_features_and_the_aggregator_all():
    assess, calls = counting_assessor()
    agents.predict_condition(FULL, "llm_multi", assess, feature_set="boxes", layout="four")
    *specialists, aggregator = calls
    for role, features, previous in specialists:
        assert set(features) == dict(agents.FOUR_AGENT_LAYOUT)[role] and previous == []
    assert aggregator[0] == "Shot probability aggregator"
    assert aggregator[1] == FULL and len(aggregator[2]) == 4


# ----- budget matching ------------------------------------------------------------------------


@pytest.mark.parametrize("features", [FULL, NO_DEFENDER])
def test_budget_control_makes_exactly_as_many_calls_as_multi_agent(features):
    counts = {}
    for condition in ["llm_single", "llm_single_budget", "llm_multi"]:
        assess, calls = counting_assessor()
        agents.predict_condition(features, condition, assess, feature_set="boxes", layout="four")
        counts[condition] = len(calls)
        assert len(calls) == agents.call_budget(features, condition, "four")
        assert len(calls) <= agents.FOUR_AGENT_CONDITIONS[condition]
    assert counts["llm_single"] == 1
    assert counts["llm_single_budget"] == counts["llm_multi"]
    assert counts["llm_multi"] == (5 if features is FULL else 4)


def test_four_layout_registers_only_the_three_core_conditions():
    assert agents.registered_conditions(None, "four") == {
        "llm_single": 1,
        "llm_single_budget": 5,
        "llm_multi": 5,
    }
    with pytest.raises(ValueError):
        agents.registered_conditions(
            ["llm_single", "llm_single_budget", "llm_multi", "llm_single_ensemble"], "four"
        )
    assert agents.registered_conditions() == agents.CONDITIONS  # the H2 budgets are unchanged
    assert agents.CONDITIONS["llm_multi"] == 4


# ----- end to end, with a fake local model -----------------------------------------------------


def test_run_agents_box_profile_end_to_end(tmp_path, monkeypatch):
    rows = []
    for i, split in enumerate(["train"] * 2 + ["validation"] * 4 + ["test"] * 2):
        rows.append(
            {
                "shot_id": f"s{i}",
                "game_id": f"g{i}",
                "game_date": f"2025-11-0{i + 1}",
                "cohort": "basketevent_2025_26",
                "split": split,
                "y_true": i % 2,
                **{k: v for k, v in FULL.items() if k not in BOX_FEATURES},
                "defender_distance": None,
                "shot_clock": None,
            }
        )
    shots = pd.DataFrame(rows)
    boxes = pd.DataFrame(
        [{"shot_id": r["shot_id"], **{k: FULL[k] for k in BOX_FEATURES}} for r in rows]
    )
    boxes.loc[boxes.shot_id.eq("s3"), sorted(DEFENSE)] = float("nan")
    shots.to_parquet(tmp_path / "shots.parquet")
    boxes.to_parquet(tmp_path / "boxes.parquet")
    pd.DataFrame({"shot_id": ["s2", "s3", "s4"]}).to_csv(tmp_path / "eligible.csv", index=False)

    seen = []

    class FakeClient:
        def __init__(self, *args):
            self.calls, self.digest, self.seed, self.temperature = [], "digest", 42, 0.0

    def fake_assessment(client, role, features, previous, instructions):
        seen.append((role, set(features), instructions))
        client.calls.append(
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "status": "ok",
                "p_make": 0.3,
                "rationale": role,
            }
        )
        return {"p_make": 0.3, "rationale": role}

    monkeypatch.setattr(agents, "OllamaClient", FakeClient)
    monkeypatch.setattr(agents, "crewai_assessment", fake_assessment)
    out = tmp_path / "run"
    result = agents.run_agents(
        tmp_path / "shots.parquet",
        out,
        tmp_path / "boxes.parquet",
        limit=3,
        feature_set="boxes",
        agent_layout="four",
        eligible_shots=tmp_path / "eligible.csv",
    )
    spec = json.loads((out / "experiment.json").read_text())["spec"]
    assert spec["prompt_version"] == agents.BOX_PROMPT_VERSION
    assert spec["feature_set"] == "boxes" and spec["agent_layout"] == "four"
    assert spec["shot_ids"] == ["s2", "s3", "s4"]
    assert spec["conditions"] == agents.FOUR_AGENT_CONDITIONS
    assert all(instr == agents.BOX_INSTRUCTIONS for *_, instr in seen)
    assert all(features <= H1_LLM_FEATURES for _, features, _ in seen)

    preds = pd.read_csv(out / "predictions.csv")
    assert preds.status.eq("ok").all() and len(preds) == 9
    calls = preds.pivot(index="shot_id", columns="model", values="calls")
    assert (calls.llm_single_budget == calls.llm_multi).all()
    assert calls.loc["s3", "llm_multi"] == 4 and calls.loc["s2", "llm_multi"] == 5
    assert result["actual_calls_this_run"] == int(preds.calls.sum())

    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
    multi = next(t for t in traces if t["condition"] == "llm_multi")
    assert [c["role"] for c in multi["calls"]][-1] == "Shot probability aggregator"
