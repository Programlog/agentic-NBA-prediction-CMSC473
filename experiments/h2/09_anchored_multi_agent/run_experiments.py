"""Experiment 09: anchored single and multi-agent LLMs on fixed H1 shots, through OpenRouter.

Conditions (experiment 08's features, specialists and call budget, plus prompts.py)
  llm_single         one analyst call, anchored
  llm_single_budget  one analyst, as many sequential calls as llm_multi on that shot, anchored
  llm_multi_anchor   four specialists + aggregator, every call anchored (idea 1)
  llm_multi_delta    as llm_multi_anchor, but specialists report adjustments from the base rate
                     and the aggregator adds them up (ideas 1 + 2)

Every call is cached by its exact messages, so re-running resumes and retries failed shots.

    uv run --frozen --all-extras python experiments/h2/09_anchored_multi_agent/run_experiments.py \
        --split validation --output artifacts/h2_09_validation_200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "08_unified_cv_comparison"))

import prompts  # noqa: E402
from openrouter_client import MODEL, PROVIDER, BudgetExceeded, OpenRouterClient  # noqa: E402

from nba_shots import agents  # noqa: E402
from nba_shots.common import BOX_FEATURES, H1_LLM_FEATURES  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild")
ALL_CONDITIONS = ["llm_single", "llm_single_budget", "llm_multi_anchor", "llm_multi_delta"]
SINGLE_ROLE = "Shot probability analyst"
AGGREGATOR_ROLE = "Shot probability aggregator"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CachedCaller:
    """Thread-safe message cache in front of one OpenRouter client per worker thread."""

    def __init__(self, cache_path: Path, max_cost_usd: float):
        self.cache_path = cache_path
        self.max_cost_usd = max_cost_usd
        self.cache, self.lock, self.local = {}, threading.Lock(), threading.local()
        self.clients, self.fresh_calls, self.fatal = [], 0, None
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                self.cache[entry["key"]] = entry["result"]

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.clients)

    def client(self) -> OpenRouterClient:
        if not hasattr(self.local, "client"):
            self.local.client = OpenRouterClient(max_cost_usd=self.max_cost_usd)
            with self.lock:
                self.clients.append(self.local.client)
        return self.local.client

    def call(self, messages):
        client = self.client()
        key = hashlib.sha256(json.dumps([client.digest, messages]).encode()).hexdigest()
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            if self.cost_usd >= self.max_cost_usd:
                raise BudgetExceeded(f"Spent ${self.cost_usd:.4f}, cap ${self.max_cost_usd:.2f}")
        try:
            result = client.call(messages)
        finally:
            log = client.calls.pop()  # keep memory flat; usage is written to the cache below
        usage = {
            k: log.get(k)
            for k in ("prompt_tokens", "completion_tokens", "cost_usd", "runtime_seconds")
        }
        usage["provider"] = log.get("provider")
        with self.lock:
            self.fresh_calls += 1
            self.cache[key] = result
            with self.cache_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"key": key, "result": result, "usage": usage}) + "\n")
        return result


class Guard:
    """Per-shot view of the caller: refuses prompts that contain identifiers or the label."""

    model = MODEL

    def __init__(self, caller: CachedCaller, row: dict, record: list | None = None):
        self.caller, self.record = caller, record
        self.banned = [str(row["shot_id"]), str(row["game_id"]), str(row["player_id"]), "y_true"]

    def call(self, messages):
        text = json.dumps(messages)
        if leaked := [b for b in self.banned if b in text]:
            raise RuntimeError(f"prompt leaks {leaked}")
        if self.record is not None:
            self.record.append(messages)
        return self.caller.call(messages)


def run_condition(condition: str, features: dict, client) -> list[dict]:
    """All calls for one shot; the last one is the condition's answer."""

    def ask(role, shown, previous, kind="plain"):
        text = prompts.instructions(features, kind=kind)
        return {"role": role, **agents.crewai_assessment(client, role, shown, previous, text)}

    specialists = agents.specialist_inputs(features, "four")
    if condition == "llm_single":
        return [ask(SINGLE_ROLE, features, [])]
    if condition == "llm_single_budget":
        calls = []
        for _ in range(len(specialists) + 1):
            calls.append(
                ask(
                    SINGLE_ROLE,
                    features,
                    [{"p_make": c["p_make"], "rationale": c["rationale"]} for c in calls],
                )
            )
        return calls
    if condition == "llm_multi_anchor":
        opinions = [ask(role, subset, []) for role, subset in specialists]
        return [*opinions, ask(AGGREGATOR_ROLE, features, opinions)]
    if condition == "llm_multi_delta":
        opinions = [ask(role, subset, [], "specialist_delta") for role, subset in specialists]
        adjusted = prompts.with_adjustments(opinions, features)
        return [*adjusted, ask(AGGREGATOR_ROLE, features, adjusted, "aggregator_delta")]
    raise ValueError(f"Unknown condition: {condition}")


def load_rows(split: str) -> list[dict]:
    selection = pd.read_csv(HERE / f"selection_{split}.csv", dtype={"shot_id": str, "game_id": str})
    shots = pd.read_parquet(COHORT / "shots.parquet")
    boxes = pd.read_parquet(COHORT / "box_features.parquet")[["shot_id", *sorted(BOX_FEATURES)]]
    shots = shots.merge(boxes, on="shot_id", validate="one_to_one")
    rows = selection[["shot_id"]].merge(shots, on="shot_id", validate="one_to_one")
    if len(rows) != len(selection) or not rows.split.eq(split).all():
        raise ValueError("The selection does not match the cohort split")
    return rows.to_dict("records")


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="required for --split test")
    parser.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS, choices=ALL_CONDITIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="first N selected shots (smoke run)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-cost-usd", type=float, default=3.0)
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final")

    out = args.output
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.split)[: args.limit]
    caller = CachedCaller(out / "cache.jsonl", args.max_cost_usd)
    pred_path = out / "predictions.jsonl"
    done = set()
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["status"] == "ok":
                done.add((r["condition"], r["shot_id"]))
    write_lock = threading.Lock()

    def one(condition, row, record):
        if caller.fatal:
            return None
        features = agents.prompt_features(row, H1_LLM_FEATURES)
        try:
            calls = run_condition(condition, features, Guard(caller, row, record))
            rec = {"status": "ok", "p_make": calls[-1]["p_make"], "error": None, "calls": calls}
        except BudgetExceeded as error:
            caller.fatal = str(error)
            return None
        except Exception as error:  # noqa: BLE001 - every failure stays visible in the output
            rec = {"status": "error", "p_make": None, "error": repr(error), "calls": []}
        rec = {
            "shot_id": row["shot_id"],
            "game_id": str(row["game_id"]),
            "condition": condition,
            "y_true": int(row["y_true"]),
            "base_rate": prompts.base_rate(features)["make_rate"],
            **rec,
        }
        with write_lock, pred_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rec) + "\n")
        return rec

    started = time.time()
    for condition in args.conditions:
        todo = [r for r in rows if (condition, r["shot_id"]) not in done]
        first = []  # rendered messages of the first selected shot, for review
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(one, condition, r, first if r is rows[0] else None) for r in todo
            ]
            for i, future in enumerate(as_completed(futures), 1):
                rec = future.result()
                if rec is not None and (i % 20 == 0 or i == len(todo)):
                    print(
                        f"[{condition}] {i}/{len(todo)} fresh={caller.fresh_calls} "
                        f"cost=${caller.cost_usd:.3f} t={time.time() - started:.0f}s",
                        flush=True,
                    )
        if first:
            (out / "prompts" / f"{condition}.json").write_text(
                json.dumps(first, indent=2) + "\n", encoding="utf-8"
            )
        if caller.fatal:
            break

    usage = (
        [
            json.loads(line)["usage"]
            for line in (out / "cache.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        if (out / "cache.jsonl").exists()
        else []
    )
    experiment = {
        "split": args.split,
        "conditions": args.conditions,
        "shots": len(rows),
        "model": MODEL,
        "provider": PROVIDER,
        "prompt_version": prompts.PROMPT_VERSION,
        "git_commit": git_commit(),
        "sha256": {
            name: sha256(path)
            for name, path in {
                "prompts.py": HERE / "prompts.py",
                "run_experiments.py": HERE / "run_experiments.py",
                "base_rates.json": HERE / "base_rates.json",
                f"selection_{args.split}.csv": HERE / f"selection_{args.split}.csv",
                "openrouter_client.py": HERE.parent
                / "08_unified_cv_comparison/openrouter_client.py",
                "agents.py": Path(agents.__file__),
                "shots.parquet": COHORT / "shots.parquet",
                "box_features.parquet": COHORT / "box_features.parquet",
            }.items()
        },
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "stopped_early": caller.fatal,
        "fresh_calls_this_execution": caller.fresh_calls,
        "cost_usd_this_execution": round(caller.cost_usd, 4),
        "cached_calls_total": len(usage),
        "cost_usd_total": round(sum(u.get("cost_usd") or 0 for u in usage), 4),
        "prompt_tokens_total": sum(u.get("prompt_tokens") or 0 for u in usage),
        "completion_tokens_total": sum(u.get("completion_tokens") or 0 for u in usage),
        "providers": sorted({str(u.get("provider")) for u in usage}),
    }
    with (out / "executions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(experiment) + "\n")
    print(json.dumps(experiment, indent=2))
    if caller.fatal:
        raise SystemExit(f"Stopped early: {caller.fatal}. Re-run to resume.")


if __name__ == "__main__":
    main()
