"""Record the exact messages the default (Kaggle, H2) agent conditions send to the model.

    PYTHONPATH=src python tests/fixtures/make_h2_default_prompts.py OUT.json

The committed fixture `h2_default_prompts.json` was written by this script from `main` at
commit f39b549, before the opt-in box-feature layout was added. The regression test replays the
same shots through the current code and requires every message to be byte-identical.
"""

from __future__ import annotations

import json
import sys

from nba_shots import agents

# Kaggle-style rows: every allowed feature key, CV features present or missing, and a row with
# no history, so specialists are skipped in some cases.
ROWS = [
    {
        "shot_distance": 22.1,
        "defender_distance": 4.3,
        "game_clock_seconds": 431,
        "shot_clock": 12.5,
        "period": 2,
        "dribbles": 3,
        "touch_time": 2.9,
        "shot_value": 3,
        "location": "H",
        "player_prior_attempts": 57,
        "player_prior_make_rate": 0.4482758620689655,
        "elbow_angle_deg": None,
        "wrist_height_torso": None,
        "defender_distance_torso": None,
        "defender_wrist_height_torso": None,
    },
    {
        "shot_distance": 6.0,
        "defender_distance": 1.1,
        "game_clock_seconds": 12,
        "shot_clock": None,
        "period": 4,
        "dribbles": 0,
        "touch_time": 0.8,
        "shot_value": 2,
        "location": "A",
        "player_prior_attempts": 0,
        "player_prior_make_rate": 0.5,
        "elbow_angle_deg": 93.5,
        "wrist_height_torso": 1.7,
        "defender_distance_torso": 2.2,
        "defender_wrist_height_torso": 1.9,
    },
    {
        "shot_distance": 15.0,
        "defender_distance": None,
        "game_clock_seconds": 300,
        "shot_clock": 20.0,
        "period": 1,
        "dribbles": None,
        "touch_time": None,
        "shot_value": 2,
        "location": "H",
        "player_prior_attempts": None,
        "player_prior_make_rate": None,
        "elbow_angle_deg": None,
        "wrist_height_torso": None,
        "defender_distance_torso": None,
        "defender_wrist_height_torso": None,
    },
]


class RecordingClient:
    model = "recording-model"

    def __init__(self):
        self.messages = []

    def call(self, messages):
        self.messages.append(messages)
        n = len(self.messages)
        return {"p_make": round(0.3 + 0.01 * n, 2), "rationale": f"recorded call {n}"}


def record() -> dict:
    out = {"prompt_version": agents.PROMPT_VERSION, "conditions": agents.CONDITIONS, "shots": []}
    for row in ROWS:
        features = agents.prompt_features(row)
        shot = {
            "features": features,
            "specialists": [[role, subset] for role, subset in agents.specialist_inputs(features)],
            "conditions": {},
        }
        for condition in agents.CONDITIONS:
            client = RecordingClient()

            def assess(role, f, prior, client=client):
                return agents.crewai_assessment(client, role, f, prior)

            result = agents.predict_condition(features, condition, assess)
            shot["conditions"][condition] = {
                "call_budget": agents.call_budget(features, condition),
                "messages": client.messages,
                "result": result,
            }
        out["shots"].append(shot)
    return out


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as stream:
        json.dump(record(), stream, indent=1, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
