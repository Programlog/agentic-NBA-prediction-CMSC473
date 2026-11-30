"""Experiment 11: single and multi-agent LLMs with prior-season skill, with and without the name.

Conditions (experiment 10's model, provider, temperature, anchoring and four specialists)
  llm_single_budget_ps        one anchored analyst, 5 sequential calls, ps inputs
  llm_multi_ps                four specialists + aggregator (5 calls), ps inputs
  llm_single_budget_ps_name   as above, ps inputs + the shooter's name
  llm_multi_ps_name           as above, ps inputs + the shooter's name (Player History analyst
                              and aggregator only)

Every shot has exactly 5 calls in every condition (checked per shot). Calls are cached by their
exact messages (10's caller), and a spending cap covers every experiment-11 run
(artifacts/h2_11_*/cache.jsonl). ``--max-seconds`` stops starting new shots after that long.

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/11_player_skill_retrieval/run_experiments.py \
        --split validation --output artifacts/h2_11_validation_200
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
H2 = HERE.parent
sys.path.insert(0, str(HERE))

from shared import local, run10  # noqa: E402

ps, prompts = local("player_skill"), local("prompts_ps")
FEATURES, LAYOUTS = local("features").FEATURES, local("features").LAYOUTS
NAME, restrict = local("features").NAME, local("features").restrict

from nba_shots import agents  # noqa: E402
from nba_shots.common import BOX_FEATURES, H1_LLM_FEATURES  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild")
CONDITIONS = {
    "llm_single_budget_ps": ("ps", "single_budget"),
    "llm_multi_ps": ("ps", "multi"),
    "llm_single_budget_ps_name": ("ps_name", "single_budget"),
    "llm_multi_ps_name": ("ps_name", "multi"),
}
CALLS_PER_SHOT = 5
# The name sentence's distinctive clause. ("The shooter is" alone also occurs in the model's own
# rationales, which the single LLM is shown again, so it cannot be banned.)
NAME_CLAUSE = "You may use what you know about this player"
SINGLE_ROLE, AGGREGATOR_ROLE = run10.SINGLE_ROLE, run10.AGGREGATOR_ROLE
MODEL, PROVIDER = run10.MODEL, run10.PROVIDER


def spent_by_experiment(root: Path = Path("artifacts")) -> float:
    """Money spent so far by every experiment-11 cache."""
    total = 0.0
    for path in Path(root).glob("h2_11_*/cache.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            total += json.loads(line)["usage"].get("cost_usd") or 0.0
    return total


class BudgetedCaller(run10.BudgetedCaller):
    """10's caller, with the cap counted over experiment 11's caches."""

    def __init__(self, cache_path: Path, total_cap_usd: float, client_factory=None):
        original = run10.spent_by_experiment
        run10.spent_by_experiment = spent_by_experiment
        try:
            super().__init__(cache_path, total_cap_usd, client_factory)
        finally:
            run10.spent_by_experiment = original


class Guard(run10.Guard):
    """10's guard (IDs, the label, post-release features), plus: no name outside ps_name, and
    no 2025-26 statistic names in any prompt."""

    def __init__(self, caller, row: dict, feature_condition: str, record=None):
        super().__init__(caller, row, "cv", record)
        if feature_condition not in FEATURES:
            raise ValueError(feature_condition)
        if feature_condition != "ps_name":
            self.banned += [str(row[NAME]), NAME_CLAUSE]


def shot_inputs(row: dict) -> dict:
    """The shot's full ps_name input set: 10's 16 LLM features, ps features and the name."""
    features = agents.prompt_features(row, H1_LLM_FEATURES)
    features = {k: v for k, v in features.items() if k in FEATURES["ps_name"]}
    for name in ps.PS_FEATURES:
        value = row[name]
        features[name] = int(value) if name.endswith("attempts") else float(value)
    features[NAME] = row[NAME]
    return features


def run_condition(condition: str, features: dict, client) -> list[dict]:
    """All calls for one shot; the last is the answer. ``features``: shot_inputs(row)."""
    feature_condition, kind = CONDITIONS[condition]
    shown = restrict(features, feature_condition)

    def ask(role, inputs, previous):
        text = prompts.instructions(features, inputs)
        return {
            "role": role,
            **agents.crewai_assessment(client, role, prompts.without_name(inputs), previous, text),
        }

    if kind == "single_budget":
        calls = []
        for _ in range(CALLS_PER_SHOT):
            previous = [{"p_make": c["p_make"], "rationale": c["rationale"]} for c in calls]
            calls.append(ask(SINGLE_ROLE, shown, previous))
    else:
        opinions = [
            ask(role, {k: v for k, v in shown.items() if k in keys}, [])
            for role, keys in LAYOUTS[feature_condition]
        ]
        calls = [*opinions, ask(AGGREGATOR_ROLE, shown, opinions)]
    if len(calls) != CALLS_PER_SHOT:
        raise RuntimeError(f"{condition}: {len(calls)} calls, expected {CALLS_PER_SHOT}")
    return calls


def load_rows(split: str) -> list[dict]:
    selection = pd.read_csv(HERE / f"selection_{split}.csv", dtype={"shot_id": str, "game_id": str})
    shots = pd.read_parquet(COHORT / "shots.parquet")
    shots["player_id"] = shots.player_id.astype(str)
    boxes = pd.read_parquet(COHORT / "box_features.parquet")[["shot_id", *sorted(BOX_FEATURES)]]
    shots = shots.merge(boxes, on="shot_id", validate="one_to_one")
    rows = selection[["shot_id"]].merge(shots, on="shot_id", validate="one_to_one")
    if len(rows) != len(selection) or not rows.split.eq(split).all():
        raise ValueError("The selection does not match the cohort split")
    table, league, k = ps.load()
    extra = ps.shot_features(rows, table, league, k)
    rows = rows.merge(extra, on="shot_id", validate="one_to_one")
    rows[NAME] = rows.player_id.map(table.set_index("player_id").player_name)
    if rows[NAME].isna().any() or rows[ps.PS_FEATURES].isna().any().any():
        raise ValueError("Every selected shot needs a name and prior-season features")
    return rows.to_dict("records")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="required for --split test")
    parser.add_argument(
        "--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS)
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="first N selected shots (smoke run)")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--total-cap-usd", type=float, default=4.5)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final")
    if not args.output.name.startswith("h2_11_"):
        parser.error("Experiment 11 outputs are named artifacts/h2_11_* (the cap reads them)")

    out = args.output
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.split)[: args.limit]
    caller = BudgetedCaller(out / "cache.jsonl", args.total_cap_usd)
    pred_path = out / "predictions.jsonl"
    done = set()
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["status"] == "ok":
                done.add((r["condition"], r["shot_id"]))
    write_lock, started = threading.Lock(), time.time()
    deadline = started + args.max_seconds if args.max_seconds else None
    skipped = []

    def one(condition, row, record):
        if caller.fatal:
            return None
        if deadline and time.time() > deadline:
            skipped.append((condition, row["shot_id"]))
            return None
        features = shot_inputs(row)
        feature_condition = CONDITIONS[condition][0]
        guard = Guard(caller, row, feature_condition, record)
        try:
            calls = run_condition(condition, features, guard)
            rec = {"status": "ok", "p_make": calls[-1]["p_make"], "error": None, "calls": calls}
        except Exception as error:  # noqa: BLE001 - every failure stays visible in the output
            if isinstance(error, run10.BudgetExceeded) or caller.fatal:
                caller.fatal = caller.fatal or str(error)
                return None
            rec = {"status": "error", "p_make": None, "error": repr(error), "calls": []}
        rec = {
            "shot_id": row["shot_id"],
            "game_id": str(row["game_id"]),
            "condition": condition,
            "feature_condition": feature_condition,
            "y_true": int(row["y_true"]),
            "base_rate": prompts.base_rate(features)["make_rate"],
            "ps_zone_attempts": int(row["ps_zone_attempts"]),
            "shown_features": sorted(restrict(features, feature_condition)),
            **rec,
            "call_usage": guard.usage,
        }
        with write_lock, pred_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rec) + "\n")
        return rec

    for condition in args.conditions:
        todo = [r for r in rows if (condition, r["shot_id"]) not in done]
        first = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(one, condition, r, first if r is rows[0] else None) for r in todo
            ]
            for i, future in enumerate(as_completed(futures), 1):
                rec = future.result()
                if rec is not None and (i % 50 == 0 or i == len(todo)):
                    print(
                        f"[{condition}] {i}/{len(todo)} fresh={caller.fresh_calls} "
                        f"spent=${caller.spent_before + caller.cost_usd:.3f} "
                        f"t={time.time() - started:.0f}s",
                        flush=True,
                    )
        if first:
            (out / "prompts" / f"{condition}.json").write_text(
                json.dumps(first, indent=2) + "\n", encoding="utf-8"
            )
        if caller.fatal or (deadline and time.time() > deadline):
            for later in args.conditions[args.conditions.index(condition) + 1 :]:
                skipped.extend(
                    (later, r["shot_id"]) for r in rows if (later, r["shot_id"]) not in done
                )
            break

    record = {
        "split": args.split,
        "conditions": args.conditions,
        "shots": len(rows),
        "model": MODEL,
        "provider": PROVIDER,
        "prompt_version": prompts.PROMPT_VERSION,
        "git_commit": run10.run09.git_commit(),
        "sha256": {
            name: run10.run09.sha256(path)
            for name, path in {
                "features.py": HERE / "features.py",
                "prompts_ps.py": HERE / "prompts_ps.py",
                "player_skill.py": HERE / "player_skill.py",
                "player_prior_season.csv": ps.TABLE,
                "data_audit.json": ps.AUDIT,
                "run_experiments.py": HERE / "run_experiments.py",
                "10/prompts_matched.py": H2 / "10_matched_feature_comparison/prompts_matched.py",
                "10/run_experiments.py": H2 / "10_matched_feature_comparison/run_experiments.py",
                f"selection_{args.split}.csv": HERE / f"selection_{args.split}.csv",
                "agents.py": Path(agents.__file__),
                "shots.parquet": COHORT / "shots.parquet",
                "box_features.parquet": COHORT / "box_features.parquet",
            }.items()
        },
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "stopped_early": caller.fatal,
        "unstarted_by_deadline": len(skipped),
        "fresh_calls_this_execution": caller.fresh_calls,
        "cost_usd_this_execution": round(caller.cost_usd, 5),
        "experiment_11_spend_usd_after": round(spent_by_experiment(), 5),
    }
    with (out / "executions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "sha256"}, indent=2))
    if caller.fatal:
        print(f"Stopped: {caller.fatal}", file=sys.stderr)
        return 2
    if skipped:
        print(f"{len(skipped)} shot-conditions not started (time limit); re-run to resume.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
