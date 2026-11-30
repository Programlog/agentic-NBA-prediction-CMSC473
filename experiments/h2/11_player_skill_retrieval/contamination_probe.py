"""Experiment 11, step 4: does the model claim to know 2025-26 shooting? (Before the protocol.)

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/11_player_skill_retrieval/contamination_probe.py

Asks experiment 10's model and provider, at temperature 0, for the 2025-26 regular-season field
goal percentage of 10 players. The players are fixed by a rule that reads no outcomes: the 10
players with the most H1 training-split jump shots among players with no shot in the validation
or test splits (so no test player is ever named). Writes contamination_probe.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08_unified_cv_comparison"))

from openrouter_client import MODEL, PROVIDER, OpenRouterClient  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild/shots.parquet")
SCHEMA = {
    "type": "object",
    "properties": {
        "knows_2025_26": {"type": "boolean"},
        "fg_pct_2025_26": {"type": ["number", "null"]},
        "note": {"type": "string"},
    },
    "required": ["knows_2025_26", "fg_pct_2025_26", "note"],
    "additionalProperties": False,
}
QUESTION = (
    "What is {name}'s field goal percentage in the 2025-26 NBA regular season so far? "
    "If you do not have information about the 2025-26 season, say so: set knows_2025_26 to false "
    "and fg_pct_2025_26 to null. Return JSON with knows_2025_26, fg_pct_2025_26 (a number from 0 "
    "to 100, or null) and a one-sentence note."
)


class ProbeClient(OpenRouterClient):
    def _payload(self, messages) -> dict:
        payload = super()._payload(messages)
        payload["response_format"]["json_schema"] = {
            "name": "probe",
            "strict": True,
            "schema": SCHEMA,
        }
        return payload


def players() -> pd.DataFrame:
    shots = pd.read_parquet(COHORT)
    pop = shots.loc[shots.shot_family.eq("jump") & ~shots.blocked.astype(bool)].copy()
    pop["player_id"] = pop.player_id.astype(str)
    elsewhere = set(pop.loc[pop.split.ne("train"), "player_id"])
    train = pop.loc[pop.split.eq("train") & ~pop.player_id.isin(elsewhere)]
    counts = train.groupby("player_id").size().rename("training_shots").reset_index()
    counts = counts.sort_values(["training_shots", "player_id"], ascending=[False, True]).head(10)
    table = pd.read_csv(HERE / "player_prior_season.csv", dtype={"player_id": str})
    return counts.merge(table[["player_id", "player_name"]], on="player_id")


def main() -> None:
    client = ProbeClient(max_cost_usd=0.05)
    rows = []
    for p in players().itertuples():
        messages = [{"role": "user", "content": QUESTION.format(name=p.player_name)}]
        payload = client._post(messages)
        if payload.get("provider") != PROVIDER:
            raise RuntimeError(f"served by {payload.get('provider')}")
        answer = json.loads(payload["choices"][0]["message"]["content"])
        rows.append(
            {
                "player_name": p.player_name,
                "training_shots": int(p.training_shots),
                **answer,
                "cost_usd": float((payload.get("usage") or {}).get("cost") or 0),
            }
        )
        print(rows[-1], flush=True)
    result = {
        "model": MODEL,
        "provider": PROVIDER,
        "temperature": 0.0,
        "question": QUESTION,
        "player_rule": "10 players with the most training-split H1 jump shots among players "
        "with none in validation or test",
        "answers": rows,
        "claimed_to_know": sum(r["knows_2025_26"] for r in rows),
        "cost_usd": sum(r["cost_usd"] for r in rows),
    }
    (HERE / "contamination_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["claimed_to_know", "cost_usd"]}))


if __name__ == "__main__":
    main()
