# Running experiment 12's LLM step on Google Colab

Only the LLM calls run on Colab, through Ollama on `localhost` inside the Colab machine, with
experiment 02's frozen code (`64ee854`) and model (`qwen3:4b-instruct`, digest `0edcdef3…`).
Never use a hosted API: OpenRouter's `qwen/qwen3-4b` is a different model.

## Before you start: upload one file to Google Drive

| Local file (laptop) | Upload to (Google Drive) |
|---|---|
| `artifacts/day1/prepared/shots.parquet` (1.7 MB, SHA-256 `4528a5be…`) | `MyDrive/nba_exp12/inputs/shots.parquet` |

Create the folders `nba_exp12/inputs/` in *My Drive* and drop the file in. The notebook checks the
hash and stops if it differs. Nothing else is needed on Drive: the code comes from GitHub, and the
reference models (XGBoost etc.) are scored on the laptop.

## Open the notebook

1. Go to <https://colab.research.google.com>, choose **File > Open notebook > GitHub**.
2. Paste `https://github.com/Programlog/agentic-NBA-prediction-CMSC473`, pick the branch
   `experiment/h2-12-replication-of-02`, and open
   `experiments/h2/12_replication_of_02/colab_run.ipynb`.
   (Direct link:
   `https://colab.research.google.com/github/Programlog/agentic-NBA-prediction-CMSC473/blob/experiment/h2-12-replication-of-02/experiments/h2/12_replication_of_02/colab_run.ipynb`)
3. **Runtime > Change runtime type > GPU: L4** (recommended; T4 is acceptable). Keep the same
   GPU type for the whole run.

## Which cells to run

| Cell | When | What to do with the output |
|---|---|---|
| 1-6 | every session | must all pass; any `STOP:` message means do not continue (send it to Claude Code) |
| 7 Equivalence | once | copy the table and the `EQUIVALENCE:` line to Claude Code |
| 8 Timing | once | copy the `TIMING:` line (seconds per shot and GPU) to Claude Code |
| 9 Final run | **only after** Claude Code says "ready for cell 9" (protocol and selection committed) | let it run; it prints only progress counts |
| 10 Package | after cell 9 finishes | produces `MyDrive/nba_exp12/run/exp12_results.zip` |

Do not open or inspect the predictions in `MyDrive/nba_exp12/run/final/` during the run: the
protocol forbids interim looks (they contain probabilities, not outcomes, but leave them alone).

## After a disconnect

Colab sessions end after idle periods or about 12-24 hours. Nothing is lost: every finished
shot-condition is cached on Drive.

1. Reconnect with the **same GPU type**.
2. Run cells 1-6 again (Ollama and the code are reinstalled; cell 3 rechecks the digest).
3. Run cell 9 again: it skips everything already cached and continues.

Failed calls are kept (`attempts.jsonl`); rerunning cell 9 retries only them.

## Keeping the session alive

- Keep the browser tab open and the laptop awake and on power (disable sleep).
- Colab Pro/Pro+ gives longer runtimes and background execution; on the free tier, check the tab
  every hour or so.
- If the session is about to expire, it is fine to let it stop and resume as above.

## Bringing the results back

1. After cell 10, download `MyDrive/nba_exp12/run/exp12_results.zip` (right-click > Download in
   Drive, or the Colab file browser).
2. On the laptop, unzip it to `artifacts/h2_12_colab/` so the run is at
   `artifacts/h2_12_colab/final/` (with `cache/`, `attempts.jsonl`, `manifest.json`).
3. Tell Claude Code it is there. It validates the run strictly and runs the analysis once.
