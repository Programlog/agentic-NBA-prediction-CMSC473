"""Experiment 12: the LLM step, run in Colab with the frozen code from commit 64ee854.

Run with the *frozen worktree's* environment so that ``nba_shots`` is 64ee854's package:

    cd /content/frozen   # git worktree at 64ee854, `uv sync --frozen --all-extras` done
    uv run --frozen --all-extras python \
        /content/repo/experiments/h2/12_replication_of_02/run_frozen.py \
        --mode {equivalence,timing,final,package} --shots SHOTS.parquet --out RUN_DIR [--final]

This file only imports frozen functions (``prompt_features``, ``OllamaClient``,
``crewai_assessment``, ``predict_condition``, ``call_budget``, ``select_evaluation_rows``) and
refuses to start unless ``nba_shots/agents.py`` has 02's SHA-256 and the local Ollama model's
digest starts with 02's ``0edcdef3``. Settings are 02's: ``qwen3:4b-instruct``, seed 42,
temperature 0, ``num_predict`` 512 (``num_ctx`` 8192 and the 240 s timeout are inside the frozen
client). Conditions: ``llm_single_budget`` and ``llm_multi`` (3 calls each per shot).

Every finished shot-condition is cached as one JSON file in RUN_DIR/<mode>/cache, so a rerun after
a disconnect repeats only unfinished or failed work. Failures are logged in attempts.jsonl and
kept. In ``final`` mode nothing but progress counts is printed: no probability, metric or outcome.
The runner never reads ``y_true``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FROZEN_AGENTS_SHA256 = "aec1e4fe23e723cf89e7de12ffbec30c448a22d99624e93ba5e18f67a9fadac4"
FROZEN_COMMIT = "64ee854"
SHOTS_SHA256 = "4528a5be2a3bfca9349043a9e2c5331bb2096fdf568bcdd297e2e4f9efce69f1"
MODEL, SEED, NUM_PREDICT = "qwen3:4b-instruct", 42, 512
DIGEST_02 = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"
CONDITIONS = ("llm_single_budget", "llm_multi")
CALLS_PER_SHOT = 3
URL = "http://127.0.0.1:11434"
PREDICTIONS_02 = HERE.parent / "02_final_test_100/report/predictions.csv"
EQUIVALENCE_SHOTS = 3


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def frozen_agents():
    """Import 64ee854's agents.py and refuse anything else."""
    from nba_shots import agents

    actual = sha256(agents.__file__)
    if actual != FROZEN_AGENTS_SHA256:
        raise SystemExit(f"STOP: {agents.__file__} has SHA-256 {actual}, not 02's frozen value")
    return agents


def equivalence_ids() -> list[str]:
    """The first 3 shot IDs in 02's predictions.csv (file order)."""
    ids = pd.read_csv(PREDICTIONS_02, dtype={"shot_id": str}).shot_id
    return list(dict.fromkeys(ids))[:EQUIVALENCE_SHOTS]


def selection_digest(path) -> str:
    """SHA-256 of the selected shot IDs, one per line in file order. Independent of line endings
    (git converts them between the Windows laptop and Colab's Linux checkout)."""
    ids = pd.read_csv(path, dtype={"shot_id": str}).shot_id
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def selected_ids() -> list[str]:
    """The committed selection; refuses to run unless the protocol records its checksum."""
    selection, protocol = HERE / "selection.csv", HERE / "protocol.md"
    if not selection.exists() or not protocol.exists():
        raise SystemExit("STOP: protocol.md and selection.csv must be committed before cell 9")
    digest = selection_digest(selection)
    if digest not in protocol.read_text(encoding="utf-8"):
        raise SystemExit(f"STOP: selection.csv ({digest}) is not the one recorded in protocol.md")
    return pd.read_csv(selection, dtype={"shot_id": str}).shot_id.tolist()


def load_rows(shots_path: Path, ids: list[str], split: str) -> list[dict]:
    if sha256(shots_path) != SHOTS_SHA256:
        raise SystemExit(f"STOP: {shots_path} is not 02's prepared data")
    shots = pd.read_parquet(shots_path)
    rows = shots.set_index("shot_id").loc[ids].reset_index()
    if not rows.split.eq(split).all():
        raise SystemExit(f"STOP: selected shots are not all in the {split} split")
    return rows.to_dict("records")


def run_shots(agents, client, rows: list[dict], out: Path, show: bool) -> dict:
    """Both conditions for every row, cached; returns counts."""
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = failed = fresh = 0
    for i, row in enumerate(rows, 1):
        features = agents.prompt_features(row)  # excludes y_true and identities
        for condition in CONDITIONS:
            expected = agents.call_budget(features, condition)
            identity = {
                "shot_id": row["shot_id"],
                "condition": condition,
                "features": features,
                "model": MODEL,
                "digest": client.digest,
                "agents_sha256": FROZEN_AGENTS_SHA256,
                "prompt_version": agents.PROMPT_VERSION,
                "seed": SEED,
                "num_predict": NUM_PREDICT,
            }
            key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode())
            path = cache_dir / f"{key.hexdigest()}.json"
            if path.exists():
                record = json.loads(path.read_text())
                done += 1
            else:
                start, tick = len(client.calls), time.perf_counter()
                record = {
                    "shot_id": row["shot_id"],
                    "game_id": str(row["game_id"]),
                    "split": row["split"],
                    "condition": condition,
                    "status": "error",
                    "p_make": None,
                    "error": None,
                    "expected_calls": expected,
                    "started_at": now(),
                }
                try:
                    result = agents.predict_condition(
                        features,
                        condition,
                        lambda role, f, prior: agents.crewai_assessment(client, role, f, prior),
                    )
                    if len(client.calls) - start != expected:
                        raise ValueError("Actual calls did not match the registered budget")
                    record.update(status="ok", p_make=float(result["p_make"]))
                except Exception as error:  # noqa: BLE001 - kept and reported
                    record["error"] = f"{type(error).__name__}: {error}"
                calls = client.calls[start:]
                del client.calls[start:]  # keep memory flat; everything is written below
                record.update(
                    calls=len(calls),
                    call_details=[
                        {
                            k: c.get(k)
                            for k in (
                                "messages",
                                "raw_response",
                                "status",
                                "p_make",
                                "rationale",
                                "error",
                                "prompt_tokens",
                                "completion_tokens",
                                "runtime_seconds",
                                "sampling_seed",
                                "sampling_temperature",
                            )
                        }
                        for c in calls
                    ],
                    prompt_tokens=sum(c.get("prompt_tokens", 0) for c in calls),
                    completion_tokens=sum(c.get("completion_tokens", 0) for c in calls),
                    runtime_seconds=time.perf_counter() - tick,
                    finished_at=now(),
                    features=features,
                    model=MODEL,
                    digest=client.digest,
                    agents_sha256=FROZEN_AGENTS_SHA256,
                    cache_key=key.hexdigest(),
                )
                with (out / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, default=str) + "\n")
                if record["status"] == "ok":
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(record, default=str))
                    tmp.replace(path)  # atomic on the same file system
                    done += 1
                    fresh += 1
                else:
                    failed += 1
            if show:
                print(
                    f"  {row['shot_id']} {condition}: p_make={record['p_make']} "
                    f"status={record['status']} calls={record['calls']}"
                )
        if not show and (i % 10 == 0 or i == len(rows)):
            print(
                f"[{now()}] shots {i}/{len(rows)}  shot-conditions done {done}  "
                f"failed this pass {failed}  elapsed {time.time() - started:.0f}s",
                flush=True,
            )
    return {"done": done, "failed": failed, "fresh": fresh, "seconds": time.time() - started}


def write_predictions(out: Path) -> pd.DataFrame:
    """One row per shot-condition: the cached success, else the latest failure."""
    records = {}
    attempts = out / "attempts.jsonl"
    if attempts.exists():
        for line in attempts.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            records[(r["shot_id"], r["condition"])] = r
    for path in (out / "cache").glob("*.json"):
        r = json.loads(path.read_text())
        records[(r["shot_id"], r["condition"])] = r
    cols = [
        "shot_id",
        "game_id",
        "split",
        "condition",
        "status",
        "p_make",
        "error",
        "calls",
        "prompt_tokens",
        "completion_tokens",
        "runtime_seconds",
        "digest",
        "agents_sha256",
    ]
    table = pd.DataFrame([{k: r.get(k) for k in cols} for r in records.values()], columns=cols)
    table.sort_values(["shot_id", "condition"]).to_csv(out / "predictions.csv", index=False)
    return table


def gpu() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "no GPU visible"


def ollama_version() -> str:
    try:
        return subprocess.run(
            ["ollama", "--version"], capture_output=True, text=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def log_execution(out: Path, mode: str, counts: dict, started: str) -> None:
    entry = {
        "mode": mode,
        "started_at": started,
        "finished_at": now(),
        **counts,
        "gpu": gpu(),
        "ollama": ollama_version(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": platform.node(),
    }
    with (out / "executions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


def package(run_root: Path) -> None:
    """Cell 10: strict completeness check, manifest and zip of the final run."""
    out = run_root / "final"
    ids = selected_ids()
    table = write_predictions(out)
    problems = []
    for shot in ids:
        for condition in CONDITIONS:
            part = table[(table.shot_id == shot) & (table.condition == condition)]
            if part.empty:
                problems.append(f"{shot} {condition}: missing")
            elif part.status.iloc[0] != "ok":
                problems.append(f"{shot} {condition}: failed ({part.error.iloc[0]})")
            elif int(part.calls.iloc[0]) != CALLS_PER_SHOT:
                problems.append(f"{shot} {condition}: {part.calls.iloc[0]} calls")
    if set(table.shot_id) - set(ids):
        problems.append(f"{len(set(table.shot_id) - set(ids))} shots not in the selection")
    digests = set(table.digest.dropna())
    executions = [json.loads(x) for x in (out / "executions.jsonl").read_text().splitlines()]
    manifest = {
        "experiment": "h2/12_replication_of_02",
        "selection_sha256": selection_digest(HERE / "selection.csv"),
        "protocol_sha256": sha256(HERE / "protocol.md"),
        "agents_sha256": FROZEN_AGENTS_SHA256,
        "frozen_commit": FROZEN_COMMIT,
        "model": MODEL,
        "digests": sorted(digests),
        "digest_matches_02": digests == {DIGEST_02},
        "shots": len(ids),
        "shot_conditions_ok": int(table.status.eq("ok").sum()),
        "shot_conditions_failed": int((~table.status.eq("ok")).sum()),
        "problems": problems,
        "gpu": gpu(),
        "ollama": ollama_version(),
        "platform": platform.platform(),
        "first_started_at": min(e["started_at"] for e in executions),
        "last_finished_at": max(e["finished_at"] for e in executions),
        "executions": executions,
        "packaged_at": now(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    archive = shutil.make_archive(
        str(run_root / "exp12_results"), "zip", root_dir=run_root, base_dir="final"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "executions"}, indent=2))
    print("Results zip:", archive)
    if problems:
        print(f"{len(problems)} problems: rerun cell 9 to retry failures, then package again.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["equivalence", "timing", "final", "package"], required=True
    )
    parser.add_argument("--shots", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="run root on Google Drive")
    parser.add_argument("--final", action="store_true", help="required for the test run")
    args = parser.parse_args(argv)
    # CrewAI's own state (SQLite) stays on local disk, not on Drive; it does not affect outputs.
    import tempfile

    os.environ.setdefault("CREWAI_STORAGE_DIR", str(Path(tempfile.gettempdir()) / "exp12_crewai"))
    if args.mode == "package":
        return package(args.out)
    if args.mode == "final" and not args.final:
        raise SystemExit("STOP: the test run requires --final")

    agents = frozen_agents()
    client = agents.OllamaClient(MODEL, URL, SEED, NUM_PREDICT)
    if not client.digest.startswith(DIGEST_02[:8]):
        raise SystemExit(f"STOP: model digest {client.digest} is not 02's ({DIGEST_02[:8]}...)")
    print(f"frozen agents.py: {agents.__file__}\nmodel digest: {client.digest}")
    out = args.out / args.mode
    out.mkdir(parents=True, exist_ok=True)
    started = now()
    if args.mode == "equivalence":
        rows = load_rows(args.shots, equivalence_ids(), "test")
        counts = run_shots(agents, client, rows, out, show=True)
        table = write_predictions(out)
        p02 = pd.read_csv(PREDICTIONS_02, dtype={"shot_id": str})
        print("\nshot_id                           condition          exp 02      now   same?")
        same_all = True
        for r in table.itertuples():
            ref = p02[(p02.shot_id == r.shot_id) & (p02.model == r.condition)].p_make.iloc[0]
            same = r.p_make is not None and abs(float(r.p_make) - float(ref)) < 1e-12
            same_all &= same
            print(
                f"{r.shot_id:33} {r.condition:18} {ref:8.4f} {r.p_make!s:>8}   "
                f"{'identical' if same else 'different'}"
            )
        print(
            "\nEQUIVALENCE:",
            "identical to 02"
            if same_all
            else "different from 02 (digest matches: hardware nondeterminism; record and continue)",
        )
        counts["identical_to_02"] = same_all
    elif args.mode == "timing":
        shots = pd.read_parquet(args.shots)
        picked = agents.select_evaluation_rows(shots, "validation", 3, SEED, games=3)
        rows = load_rows(args.shots, picked.shot_id.tolist(), "validation")
        counts = run_shots(agents, client, rows, out, show=True)
        table = write_predictions(out)
        per_shot = table.groupby("shot_id").runtime_seconds.sum().mean()
        print(f"\nTIMING: {per_shot:.1f} seconds per shot (both conditions, 6 calls), GPU: {gpu()}")
        counts["seconds_per_shot"] = float(per_shot)
    else:
        rows = load_rows(args.shots, selected_ids(), "test")
        print(f"final run: {len(rows)} selected shots x {len(CONDITIONS)} conditions")
        counts = run_shots(agents, client, rows, out, show=False)
        table = write_predictions(out)
        print(
            f"FINAL PASS DONE: {int(table.status.eq('ok').sum())} of {2 * len(rows)} "
            f"shot-conditions ok, {int((~table.status.eq('ok')).sum())} failed"
        )
    log_execution(out, args.mode, counts, started)


if __name__ == "__main__":
    main()
