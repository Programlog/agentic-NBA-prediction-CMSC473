"""Unit tests for the pure helpers of scripts/match_basketevent_shots.py.

No network, video or frozen data is used.
"""

import pandas as pd
import pytest

from scripts import match_basketevent_shots as matcher


def test_parse_clock_reads_iso_duration():
    assert matcher.parse_clock("PT08M04.00S") == pytest.approx(484.0)
    assert matcher.parse_clock("PT00M00.5S") == pytest.approx(0.5)


def test_parse_clock_rejects_other_formats():
    with pytest.raises(ValueError, match="Unexpected clock"):
        matcher.parse_clock("8:04")


def test_parse_distance_reads_feet_from_description():
    assert matcher.parse_distance("Curry 26' 3PT Jump Shot") == 26
    assert matcher.parse_distance("Curry Layup") is None


def nba_shots(**overrides):
    row = {
        "game_id": "0022500001",
        "period": 2,
        "y_true": 1,
        "game_clock_seconds": 484.0,
        "shot_distance": 25,
        "shot_value": 3,
    }
    return pd.DataFrame([{**row, **overrides}])


CANDIDATE = {
    "game_id": "22500001",
    "period": 2,
    "clock": "PT08M04.00S",
    "action_type": "Made Shot",
    "description": "Curry 26' 3PT Jump Shot",
}


def test_match_shot_accepts_single_consistent_record():
    shot, reason = matcher.match_shot(CANDIDATE, nba_shots())
    assert reason == "matched" and shot["shot_distance"] == 25


def test_match_shot_refuses_ambiguous_timestamp():
    nba = pd.concat([nba_shots(), nba_shots()], ignore_index=True)
    shot, reason = matcher.match_shot(CANDIDATE, nba)
    assert shot is None and "found 2" in reason


def test_match_shot_requires_same_outcome_and_clock():
    assert matcher.match_shot(CANDIDATE, nba_shots(y_true=0))[0] is None
    assert matcher.match_shot(CANDIDATE, nba_shots(game_clock_seconds=483.0))[0] is None


def test_match_shot_rejects_distance_and_value_mismatches():
    assert "Distance mismatch" in matcher.match_shot(CANDIDATE, nba_shots(shot_distance=20))[1]
    assert "Shot-value" in matcher.match_shot(CANDIDATE, nba_shots(shot_value=2))[1]
