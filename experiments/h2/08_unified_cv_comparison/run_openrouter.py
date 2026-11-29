"""Run the experiment 08 LLM conditions through OpenRouter with the existing run_agents.

    python experiments/h2/08_unified_cv_comparison/run_openrouter.py \
        --split validation --limit 10 --output artifacts/h2_08_smoke_validation_10_openrouter

Everything except the client is ``nba_shots.agents.run_agents`` unchanged: the shot selection,
the box-feature prompts and four-specialist layout, the matched call budget, the cache (so an
interrupted run resumes), the traces and the failure records. Only the local Ollama client is
swapped for the pinned OpenRouter client in this folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_client import MODEL, PROVIDER, OpenRouterClient  # noqa: E402

from nba_shots import agents  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild")
ELIGIBLE = {
    "test": "reports/basketevent_h1_test/test_predictions_seed_mean.csv",
    "validation": "reports/basketevent_h1_test/validation_predictions_seed_mean.csv",
}
CONDITIONS = ["llm_single", "llm_single_budget", "llm_multi"]


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cost-usd", type=float, default=3.0)
    args = parser.parse_args(argv)

    clients = []

    def factory(model, base_url, seed, num_predict):
        client = OpenRouterClient(
            model=model, seed=seed, num_predict=num_predict, max_cost_usd=args.max_cost_usd
        )
        clients.append(client)
        return client

    agents.OllamaClient = factory
    result = agents.run_agents(
        COHORT / "shots.parquet",
        args.output,
        COHORT / "box_features.parquet",
        model=MODEL,
        split=args.split,
        final=args.final,
        limit=args.limit,
        seed=args.seed,
        num_predict=512,
        conditions=CONDITIONS,
        feature_set="boxes",
        agent_layout="four",
        eligible_shots=ELIGIBLE[args.split],
    )
    spent = sum(c.cost_usd for c in clients)
    usage = {"provider": PROVIDER, "model": MODEL, "cost_usd_this_execution": spent}
    with (args.output / "openrouter_usage.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**usage, "completed_at": result["completed_at"]}) + "\n")
    print(json.dumps({**usage, "actual_calls_this_run": result["actual_calls_this_run"]}))
    return result


if __name__ == "__main__":
    main()
