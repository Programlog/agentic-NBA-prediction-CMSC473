"""Experiment 11: prior-season data window, shrinkage, feature sets, name isolation, call budgets
and the fresh test set. Fake clients only (no network, no cost)."""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
HERE = ROOT / "experiments/h2/11_player_skill_retrieval"
sys.path.insert(0, str(HERE))

from shared import local  # noqa: E402

ps = local("player_skill")
features = local("features")
prompts = local("prompts_ps")
runner = local("run_experiments")
prepare = local("prepare")

ROW = {
    "shot_id": "nba:0022500999:1",
    "game_id": "0022500999",
    "player_id": "1234567",
    "y_true": 1,
    "shot_distance": 24.0,
    "game_clock_seconds": 300.0,
    "period": 2,
    "shot_value": 3,
    "location": "H",
    "player_prior_attempts": 40,
    "player_prior_make_rate": 0.4,
    "release_height_bh": 1.4,
    "jump_bh": 0.1,
    "shooter_speed_bhps": 0.8,
    "defender_distance_bh": 0.6,
    "defenders_within_1bh": 1,
    "defender_hand_up": 1.2,
    "defender_closing_bhps": 0.3,
    "ball_rise_bhps": 3.0,
    "defender_in_front": 1,
    "ps_zone_attempts": 250,
    "ps_zone_make_rate": 0.3712,
    "ps_overall_attempts": 900,
    "ps_overall_make_rate": 0.4655,
    "player_name": "Testy McShooter",
}


class Recorder:
    """Stands in for the budgeted caller: records every message list, answers 0.3."""

    def __init__(self):
        self.messages = []
        self.local = type("Local", (), {"last": {}})()

    def call(self, messages):
        self.messages.append(messages)
        return {"p_make": 0.3, "rationale": "ok"}


def run(condition, row=ROW):
    caller = Recorder()
    guard = runner.Guard(caller, row, runner.CONDITIONS[condition][0])
    calls = runner.run_condition(condition, runner.shot_inputs(row), guard)
    return calls, caller.messages


# --- no 2025-26 data ---------------------------------------------------------------------------
def test_prior_season_source_must_be_2024_25_regular_season_without_date_filters():
    raw = json.loads(ps.RAW.read_text()) if ps.RAW.exists() else None
    good = {
        "Season": "2024-25",
        "SeasonType": "Regular Season",
        "DistanceRange": "By Zone",
        "PerMode": "Totals",
        "DateFrom": "",
        "DateTo": "",
        "Month": 0,
        "LastNGames": 0,
    }
    ps.check_source({"parameters": good})
    for change in [
        {"Season": "2025-26"},
        {"SeasonType": "Playoffs"},
        {"DateFrom": "10/22/2025"},
        {"LastNGames": 5},
        {"Month": 1},
    ]:
        with pytest.raises(ValueError):
            ps.check_source({"parameters": {**good, **change}})
    if raw is not None:
        ps.check_source(raw)
    assert ps.SEASON_LAST_DAY < ps.COHORT_FIRST_DAY == date(2025, 10, 22)
    audit = json.loads(ps.AUDIT.read_text())
    assert audit["response_parameters"]["Season"] == "2024-25"
    assert audit["request"]["season"] == "2024-25"


def test_k_is_chosen_on_training_shots_only():
    table = pd.read_csv(ps.TABLE, dtype={"player_id": str})
    shots = pd.DataFrame(
        {
            "shot_id": ["a"],
            "player_id": [table.player_id[0]],
            "shot_zone": ["Mid-Range"],
            "split": ["validation"],
            "y_true": [1],
        }
    )
    with pytest.raises(ValueError):
        ps.choose_k(shots, table, {z: 0.4 for z in [*ps.ZONES, "overall"]})


# --- shrinkage ---------------------------------------------------------------------------------
def test_shrinkage_matches_a_hand_computed_example():
    # 30 of 80 with k = 400 toward a 35% league rate: (30 + 140) / 480 = 0.354166...
    assert ps.shrink(30, 80, 0.35, 400) == pytest.approx(170 / 480)
    assert ps.shrink(0, 0, 0.35, 400) == pytest.approx(0.35)  # no attempts: the league rate
    assert ps.shrink(0, 0, 0.35, 0) == pytest.approx(0.35)
    assert ps.shrink(30, 80, 0.35, 0) == pytest.approx(30 / 80)


def test_missing_players_get_zero_attempts_and_league_rates():
    table = pd.DataFrame(
        {
            "player_id": ["1"],
            **{f"{z}|FGM": [10] for z in ps.ZONES},
            **{f"{z}|FGA": [20] for z in ps.ZONES},
            "overall|FGM": [70],
            "overall|FGA": [140],
        }
    )
    league = {z: 0.4 for z in [*ps.ZONES, "overall"]}
    shots = pd.DataFrame(
        {
            "shot_id": ["s1", "s2"],
            "player_id": ["1", "999"],
            "shot_zone": ["Mid-Range", "Mid-Range"],
        }
    )
    f = ps.shot_features(shots, table, league, {"zone": 20, "overall": 140})
    assert f.ps_zone_attempts.tolist() == [20, 0]
    assert f.ps_zone_make_rate.tolist() == [pytest.approx((10 + 8) / 40), 0.4]
    assert f.ps_overall_make_rate.tolist() == [pytest.approx((70 + 56) / 280), 0.4]
    assert f.ps_has_prior_season.tolist() == [True, False]


# --- feature sets ------------------------------------------------------------------------------
def test_feature_sets_are_tens_cv_set_plus_prior_season_plus_name():
    assert features.FEATURES["ps"] == features.BASE | features.PS
    assert features.FEATURES["ps_name"] - features.FEATURES["ps"] == {"player_name"}
    assert set(ps.PS_FEATURES) == features.PS
    assert features.SUPERVISED_CONFIG_PS["extra_features"] == sorted(features.CV) + sorted(
        features.PS
    )


# --- names -------------------------------------------------------------------------------------
@pytest.mark.parametrize("condition", ["llm_single_budget_ps", "llm_multi_ps"])
def test_no_name_in_non_name_prompts(condition):
    _, messages = run(condition)
    text = json.dumps(messages)
    assert ROW["player_name"] not in text and runner.NAME_CLAUSE not in text
    assert runner.NAME_CLAUSE in prompts.NAME_SENTENCE


def test_guard_refuses_a_name_in_a_non_name_condition():
    guard = runner.Guard(Recorder(), ROW, "ps")
    with pytest.raises(RuntimeError):
        guard.call([{"role": "user", "content": "The shooter is Testy McShooter."}])
    with pytest.raises(RuntimeError):
        guard.call([{"role": "user", "content": prompts.NAME_SENTENCE.format(name="X Y")}])
    guard.call([{"role": "user", "content": "The shooter is open."}])  # own rationale: allowed


@pytest.mark.parametrize("kind", ["single_budget", "multi"])
def test_ps_and_ps_name_prompts_differ_only_by_the_name_sentence(kind):
    _, plain = run(f"llm_{kind}_ps")
    _, named = run(f"llm_{kind}_ps_name")
    sentence = prompts.NAME_SENTENCE.format(name=ROW["player_name"])
    assert len(plain) == len(named) == 5
    differing = 0
    for a, b in zip(plain, named):
        a, b = json.dumps(a), json.dumps(b)
        if a != b:
            differing += 1
            assert b.replace(json.dumps(sentence)[1:-1], "") == a
    # multi: only the Player History analyst and the aggregator see the name
    assert differing == (2 if kind == "multi" else 5)


# --- call budget -------------------------------------------------------------------------------
@pytest.mark.parametrize("condition", list(runner.CONDITIONS))
def test_every_condition_makes_exactly_five_calls(condition):
    calls, messages = run(condition)
    assert len(calls) == len(messages) == runner.CALLS_PER_SHOT == 5


def test_a_shot_with_missing_specialist_inputs_still_makes_five_calls():
    row = {
        **ROW,
        **{
            k: None
            for k in [
                "defender_distance_bh",
                "defenders_within_1bh",
                "defender_hand_up",
                "defender_closing_bhps",
            ]
        },
    }
    calls, _ = run("llm_multi_ps", row)
    assert len(calls) == 5


# --- shots -------------------------------------------------------------------------------------
def test_fresh_test_set_is_disjoint_from_earlier_selections():
    selected = set(pd.read_csv(HERE / "selection_test.csv", dtype=str).shot_id)
    assert selected == set(prepare.fresh_test_ids())
    assert len(selected) == 446
    for path in prepare.EARLIER.values():
        assert not selected & set(pd.read_csv(path, dtype=str).shot_id)
    validation = pd.read_csv(HERE / "selection_validation.csv", dtype=str)
    assert validation.equals(pd.read_csv(prepare.VALIDATION_FROM_10, dtype=str))


def test_test_outputs_require_final_and_an_h2_11_folder():
    with pytest.raises(SystemExit):
        runner.main(["--split", "test", "--output", "artifacts/h2_11_x"])
    with pytest.raises(SystemExit):
        runner.main(["--split", "validation", "--output", "artifacts/h2_10_x"])


def test_spending_cap_counts_only_experiment_11_caches(tmp_path):
    for name, cost in [("h2_11_a", 0.5), ("h2_10_b", 9.0)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "cache.jsonl").write_text(
            json.dumps({"key": "k", "result": {}, "usage": {"cost_usd": cost}}) + "\n"
        )
    assert runner.spent_by_experiment(tmp_path) == pytest.approx(0.5)
    assert np.isfinite(runner.spent_by_experiment(tmp_path))
