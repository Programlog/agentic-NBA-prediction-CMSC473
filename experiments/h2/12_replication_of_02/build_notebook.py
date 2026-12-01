"""Builds experiments/h2/12_replication_of_02/colab_run.ipynb (run from the repository root)."""

import json
from pathlib import Path

OUT = Path("experiments/h2/12_replication_of_02/colab_run.ipynb")
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": text.strip("\n"),
        }
    )


md("""
# Experiment 12: replication of experiment 02 (LLM step on a Colab GPU)

Runs **only** the LLM calls, with experiment 02's frozen code (commit `64ee854`), model
(`qwen3:4b-instruct`, digest `0edcdef3…`) and settings, through **Ollama on localhost inside this
Colab machine**. No hosted API is ever used. Everything else (selection, references, analysis)
happens on the laptop.

Run the cells in order. Cells 1-8 are setup and checks. **Cell 9 is the one test run**: only start
it after `protocol.md` and `selection.csv` are committed on the branch. After a disconnect: rerun
cells 1-6, then cell 9 resumes from the Drive cache. See `COLAB.md`.
""")

md("""
## 1. GPU check
Stops if no NVIDIA GPU is attached (Runtime > Change runtime type > L4 GPU, or T4).
""")
code("""
import subprocess
gpu = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(gpu.stdout or gpu.stderr)
if gpu.returncode != 0:
    raise SystemExit("STOP: no GPU. Choose Runtime > Change runtime type > L4 (or T4) GPU.")
""")

md("""
## 2. Install and start Ollama
Installs Ollama with the official script and starts `ollama serve` on 127.0.0.1:11434 in the
background, logging to `/content/ollama.log`; waits until it answers.
""")
code("""
!apt-get -qq update && apt-get install -y -qq pciutils lshw > /dev/null
!curl -fsSL https://ollama.com/install.sh | sh
import os
import subprocess
import time

import requests

env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"}
if subprocess.run(["pgrep", "-f", "ollama serve"], capture_output=True).returncode != 0:
    subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/content/ollama.log", "a"),
                     stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(60):
    try:
        requests.get("http://127.0.0.1:11434/api/tags", timeout=2).raise_for_status()
        break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("STOP: ollama serve did not start; see /content/ollama.log")
print(subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout)
""")

md("""
## 3. Pull and verify the model
The digest must start with `0edcdef3` (experiment 02's run digest). Anything else is a different
build of the model, and the notebook stops.
""")
code("""
!ollama pull qwen3:4b-instruct
!ollama list
import requests
DIGEST_02 = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"
models = requests.get("http://127.0.0.1:11434/api/tags", timeout=10).json()["models"]
match = [m for m in models if m["name"] == "qwen3:4b-instruct"]
digest = match[0]["digest"] if match else None
print("digest:", digest)
if digest != DIGEST_02:
    raise SystemExit(f"STOP: qwen3:4b-instruct digest is {digest}, not experiment 02's "
                     f"{DIGEST_02[:12]}... This is a different model build: do not run.")
!ollama show qwen3:4b-instruct
""")

md("""
## 4. Mount Google Drive
Inputs come from `MyDrive/nba_exp12/inputs/`; the run cache and every output go to
`MyDrive/nba_exp12/run/`, so a disconnect loses nothing.
""")
code("""
import hashlib
import pathlib

from google.colab import drive

drive.mount("/content/drive")
DRIVE = pathlib.Path("/content/drive/MyDrive/nba_exp12")
INPUTS, RUN = DRIVE / "inputs", DRIVE / "run"
RUN.mkdir(parents=True, exist_ok=True)
SHOTS = INPUTS / "shots.parquet"
if not SHOTS.exists():
    raise SystemExit(f"STOP: upload artifacts/day1/prepared/shots.parquet to {SHOTS}")
sha = hashlib.sha256(SHOTS.read_bytes()).hexdigest()
print("shots.parquet sha256:", sha)
if sha != "4528a5be2a3bfca9349043a9e2c5331bb2096fdf568bcdd297e2e4f9efce69f1":
    raise SystemExit("STOP: shots.parquet is not experiment 02's prepared data")
""")

md("""
## 5. Get the code
Clones the experiment branch to `/content/repo` and makes a worktree of the frozen commit
`64ee854` at `/content/frozen`, whose environment runs every LLM call. Stops if `agents.py` is not
byte-identical to experiment 02's.
""")
code("""
import hashlib
import pathlib
import subprocess

BRANCH = "experiment/h2-12-replication-of-02"
REPO, FROZEN = pathlib.Path("/content/repo"), pathlib.Path("/content/frozen")
if not REPO.exists():
    URL = "https://github.com/Programlog/agentic-NBA-prediction-CMSC473.git"
    !git clone --branch {BRANCH} {URL} {REPO}
else:
    !git -C {REPO} pull --ff-only
if not FROZEN.exists():
    !git -C {REPO} worktree add --detach {FROZEN} 64ee854
!pip install -q uv
!cd {FROZEN} && uv sync --frozen --all-extras
agents = FROZEN / "src/nba_shots/agents.py"
actual = hashlib.sha256(agents.read_bytes()).hexdigest()
print("agents.py sha256:", actual)
if actual != "aec1e4fe23e723cf89e7de12ffbec30c448a22d99624e93ba5e18f67a9fadac4":
    raise SystemExit("STOP: frozen agents.py does not match experiment 02")
RUNNER = REPO / "experiments/h2/12_replication_of_02/run_frozen.py"
def run(mode, *extra):
    cmd = f"cd {FROZEN} && uv run --frozen --all-extras python {RUNNER} --mode {mode} " \\
          f"--shots '{SHOTS}' --out '{RUN}' " + " ".join(extra)
    print(cmd)
    get_ipython().system(cmd)
""")

md("""
## 6. GPU sanity check
One short prompt, then `ollama ps`, which must show the model on the GPU (`100% GPU`).
""")
code("""
!ollama run qwen3:4b-instruct "Reply with the single word OK."
ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
print(ps)
if "GPU" not in ps:
    raise SystemExit("STOP: the model is not running on the GPU")
""")

md("""
## 7. Equivalence check
Re-runs the first 3 shots of experiment 02's `predictions.csv` (already-published 02 shots, not
part of experiment 12's sample) through both conditions and prints each probability next to 02's.
Different values with the same digest mean hardware nondeterminism (02 ran on an Apple M2):
record the output and continue.
""")
code("""
run("equivalence")
""")

md("""
## 8. Timing check
Runs 3 Kaggle **validation** shots (02's smoke-test selection) through both conditions and prints
the mean seconds per shot for both conditions together, and the GPU. Paste the `TIMING:` line back
to Claude Code.
""")
code("""
run("timing")
""")

md("""
## 9. Final run (only after the protocol and selection are committed)
Pulls the branch, checks that `selection.csv` is the one recorded in the committed `protocol.md`
and that the checkout is clean, then runs every selected test shot with `--final`. Prints only
progress counts, never a probability, metric or outcome. Resumes from the Drive cache after a
disconnect: rerun cells 1-6, then this cell.
""")
code("""
!git -C {REPO} pull --ff-only
status = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True,
                        text=True).stdout
if status.strip():
    raise SystemExit(f"STOP: the repository checkout has local changes:\\n{status}")
EXP = REPO / "experiments/h2/12_replication_of_02"
for name in ("protocol.md", "selection.csv"):
    if not (EXP / name).exists():
        raise SystemExit(f"STOP: {name} is not committed yet; wait for the go-ahead")
PROTOCOL = "experiments/h2/12_replication_of_02/protocol.md"
!git -C {REPO} log -1 --format="protocol commit: %H %s" -- {PROTOCOL}
run("final", "--final")
""")

md("""
## 10. Package
Checks every selected shot has both conditions with 3 calls each, writes `manifest.json` (machine,
GPU, Ollama version, digest, start and end times) and zips the run to
`MyDrive/nba_exp12/run/exp12_results.zip`. If it lists problems (failed calls), rerun cell 9 once to
retry them, then this cell again.
""")
code("""
run("package")
""")

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "L4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
for c in notebook["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [line + "\n" for line in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print("wrote", OUT)
