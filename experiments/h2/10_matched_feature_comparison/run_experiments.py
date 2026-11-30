"""Experiment 10: single and multi-agent LLMs with and without CV features, through OpenRouter.

Conditions (09's model, provider, anchoring and four specialists; features.py's inputs)
  llm_single_{tab,cv}         one anchored analyst call
  llm_single_budget_{tab,cv}  one anchored analyst, 5 sequential calls
  llm_multi_{tab,cv}          four specialists + aggregator; every specialist is always called,
                              so every shot has 5 calls in both conditions

Calls are cached by their exact messages (09's cache key), so a resumed run repeats only
unfinished calls.
A spending cap covers every experiment-10 run: before each new call, the money already spent by
all experiment-10 caches, plus this execution's spend, plus a reserve for every call in flight,
must stay under ``--total-cap-usd``. ``--max-seconds`` stops starting new shots after that long,
so a run can be done in resumable pieces.

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/10_matched_feature_comparison/run_experiments.py \
        --split validation --output artifacts/h2_10_validation_200
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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

import prompts_matched as prompts  # noqa: E402
from features import CV, LAYOUTS, POST_RELEASE, restrict  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "run09", H2 / "09_anchored_multi_agent/run_experiments.py"
)
run09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run09)

from openrouter_client import MODEL, PROVIDER, BudgetExceeded, OpenRouterClient  # noqa: E402

from nba_shots import agents  # noqa: E402
from nba_shots.common import BOX_FEATURES, H1_LLM_FEATURES  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild")
CONDITIONS = {
    "llm_single_tab": ("tabular", "single"),
    "llm_single_budget_tab": ("tabular", "single_budget"),
    "llm_multi_tab": ("tabular", "multi"),
    "llm_single_cv": ("cv", "single"),
    "llm_single_budget_cv": ("cv", "single_budget"),
    "llm_multi_cv": ("cv", "multi"),
}
SINGLE_ROLE, AGGREGATOR_ROLE = run09.SINGLE_ROLE, run09.AGGREGATOR_ROLE
RESERVE_PER_CALL_USD = 0.001  # more than twice 09's most expensive call ($0.00043)
# Text that must never appear in a tabular-condition prompt (CV names and the box vocabulary),
# and the post-release features, which must never appear in any prompt.
CV_TERMS = sorted(CV) + ["box", "_bh", "bhps", "tracking"]
NEVER = sorted(POST_RELEASE)


def spent_by_experiment(root: Path = Path("artifacts")) -> float:
    """Money spent so far by every experiment-10 cache (calls copied from 09 excluded)."""
    total = 0.0
    for path in root.glob("h2_10_*/cache.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if not entry.get("seeded_from"):
                total += entry["usage"].get("cost_usd") or 0.0
    return total


class BudgetedCaller:
    """Thread-safe message cache with an experiment-wide spending cap, one client per thread."""

    def __init__(self, cache_path: Path, total_cap_usd: float, client_factory=None):
        self.cache_path, self.total_cap_usd = cache_path, total_cap_usd
        self.client_factory = client_factory or (
            lambda: OpenRouterClient(max_cost_usd=total_cap_usd)
        )
        self.cache, self.usage = {}, {}
        self.lock, self.local = threading.Lock(), threading.local()
        self.clients, self.fresh_calls, self.in_flight, self.fatal = [], 0, 0, None
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                self.cache[entry["key"]] = entry["result"]
                self.usage[entry["key"]] = {
                    **entry["usage"],
                    "seeded": bool(entry.get("seeded_from")),
                }
        self.spent_before = spent_by_experiment(cache_path.parent.parent)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.clients)

    def client(self):
        if not hasattr(self.local, "client"):
            self.local.client = self.client_factory()
            with self.lock:
                self.clients.append(self.local.client)
        return self.local.client

    def call(self, messages):
        client = self.client()
        key = hashlib.sha256(json.dumps([client.digest, messages]).encode()).hexdigest()
        with self.lock:
            if key in self.cache:
                self.local.last = {"key": key, "cached": True, **self.usage[key]}
                return self.cache[key]
            committed = self.spent_before + self.cost_usd
            if committed + (self.in_flight + 1) * RESERVE_PER_CALL_USD > self.total_cap_usd:
                self.fatal = (
                    f"Spent ${committed:.4f} of ${self.total_cap_usd:.2f}; "
                    f"{self.in_flight} calls in flight"
                )
                raise BudgetExceeded(self.fatal)
            self.in_flight += 1
        try:
            result = client.call(messages)
        finally:
            log = client.calls.pop()
            with self.lock:
                self.in_flight -= 1
        usage = {
            k: log.get(k)
            for k in ("prompt_tokens", "completion_tokens", "cost_usd", "runtime_seconds")
        }
        usage["provider"] = log.get("provider")
        with self.lock:
            self.fresh_calls += 1
            self.cache[key], self.usage[key] = result, {**usage, "seeded": False}
            with self.cache_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"key": key, "result": result, "usage": usage}) + "\n")
        self.local.last = {"key": key, "cached": False, **usage, "seeded": False}
        return result


class Guard:
    """Per-shot view of the caller: refuses identifiers, the label and, for tabular, CV text."""

    model = MODEL

    def __init__(self, caller, row: dict, feature_condition: str, record=None):
        self.caller, self.record, self.usage = caller, record, []
        self.banned = [str(row["shot_id"]), str(row["game_id"]), str(row["player_id"]), "y_true"]
        self.banned += NEVER
        self.banned_lower = CV_TERMS if feature_condition == "tabular" else []

    def call(self, messages):
        text = json.dumps(messages)
        leaked = [b for b in self.banned if b in text]
        leaked += [t for t in self.banned_lower if t in text.lower()]
        if leaked:
            raise RuntimeError(f"prompt leaks {leaked}")
        if self.record is not None:
            self.record.append(messages)
        result = self.caller.call(messages)
        self.usage.append(self.caller.local.last)
        return result


def run_condition(condition: str, features: dict, client) -> list[dict]:
    """All calls for one shot; the last is the answer. ``features``: the shot's 16 features."""
    feature_condition, kind = CONDITIONS[condition]
    shown = restrict(features, feature_condition)
    text = prompts.instructions(features, feature_condition)

    def ask(role, inputs, previous):
        return {"role": role, **agents.crewai_assessment(client, role, inputs, previous, text)}

    if kind == "single":
        return [ask(SINGLE_ROLE, shown, [])]
    budget = len(LAYOUTS[feature_condition]) + 1
    if kind == "single_budget":
        calls = []
        for _ in range(budget):
            previous = [{"p_make": c["p_make"], "rationale": c["rationale"]} for c in calls]
            calls.append(ask(SINGLE_ROLE, shown, previous))
        return calls
    opinions = [
        ask(role, {k: v for k, v in shown.items() if k in keys}, [])
        for role, keys in LAYOUTS[feature_condition]
    ]
    return [*opinions, ask(AGGREGATOR_ROLE, shown, opinions)]


def load_rows(split: str) -> list[dict]:
    selection = pd.read_csv(HERE / f"selection_{split}.csv", dtype={"shot_id": str, "game_id": str})
    shots = pd.read_parquet(COHORT / "shots.parquet")
    boxes = pd.read_parquet(COHORT / "box_features.parquet")[["shot_id", *sorted(BOX_FEATURES)]]
    shots = shots.merge(boxes, on="shot_id", validate="one_to_one")
    rows = selection[["shot_id"]].merge(shots, on="shot_id", validate="one_to_one")
    if len(rows) != len(selection) or not rows.split.eq(split).all():
        raise ValueError("The selection does not match the cohort split")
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
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--total-cap-usd", type=float, default=4.5)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final")
    if not args.output.name.startswith("h2_10_"):
        parser.error(
            "Experiment 10 outputs are named artifacts/h2_10_* (the spending cap reads them)"
        )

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
        features = agents.prompt_features(row, H1_LLM_FEATURES)
        feature_condition = CONDITIONS[condition][0]
        guard = Guard(caller, row, feature_condition, record)
        try:
            calls = run_condition(condition, features, guard)
            rec = {"status": "ok", "p_make": calls[-1]["p_make"], "error": None, "calls": calls}
        except Exception as error:  # noqa: BLE001 - every failure stays visible in the output
            if isinstance(error, BudgetExceeded) or caller.fatal:
                caller.fatal = caller.fatal or str(error)
                return None  # not a model failure: the shot stays unfinished and resumes later
            rec = {"status": "error", "p_make": None, "error": repr(error), "calls": []}
        rec = {
            "shot_id": row["shot_id"],
            "game_id": str(row["game_id"]),
            "condition": condition,
            "feature_condition": feature_condition,
            "y_true": int(row["y_true"]),
            "base_rate": prompts.base_rate(features)["make_rate"],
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
            # Count the conditions this execution will not reach, so the exit status says so.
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
        "git_commit": run09.git_commit(),
        "sha256": {
            name: run09.sha256(path)
            for name, path in {
                "features.py": HERE / "features.py",
                "prompts_matched.py": HERE / "prompts_matched.py",
                "run_experiments.py": HERE / "run_experiments.py",
                "09/prompts.py": H2 / "09_anchored_multi_agent/prompts.py",
                "09/run_experiments.py": H2 / "09_anchored_multi_agent/run_experiments.py",
                "08/openrouter_client.py": H2 / "08_unified_cv_comparison/openrouter_client.py",
                "base_rates.json": H2 / "09_anchored_multi_agent/base_rates.json",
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
        "experiment_10_spend_usd_after": round(spent_by_experiment(), 5),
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
