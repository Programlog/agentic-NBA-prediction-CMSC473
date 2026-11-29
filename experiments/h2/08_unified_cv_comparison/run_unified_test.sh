#!/usr/bin/env bash
# Experiment 08: single and multi-agent LLMs with box features on 200 frozen H1 test shots.
#
# Protocol: experiments/h2/08_unified_cv_comparison/protocol.md. Do not edit the frozen settings
# below; a changed setting is a different experiment.
#
# Usage (from the repository root, OPENROUTER_API_KEY in the gitignored .env):
#   bash experiments/h2/08_unified_cv_comparison/run_unified_test.sh
#
# Safe to re-run: finished predictions are reused from the run cache, so an interruption only
# repeats the unfinished calls. The test split is run once; re-running resumes that same run.
set -euo pipefail

HERE="experiments/h2/08_unified_cv_comparison"

# ---- Frozen protocol settings ----------------------------------------------------------------
LIMIT=200
FROZEN_AGENTS_SHA256="fa1cf7ecea6810cb3058f453a22208f42615194de194dadd42173dde8cdb7d14"
FROZEN_CLIENT_SHA256="f800e8c18c314739bf8225980f892d4d38380be38ab64e424ab080cb202fdde8"
FROZEN_RUNNER_SHA256="9f9da05a0fbbac6e6a833c8db5c4ca78f5940469fe837b4cfc139e5d7cd19f4a"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
OUT="artifacts/h2_08_unified_test_${LIMIT}"
PROVENANCE="${OUT}_provenance.txt"

log() { printf '\n==> %s\n' "$*"; }
hash_of() { sha256sum "$1" | cut -d' ' -f1; }
check() {
  local actual
  actual=$(hash_of "$1")
  [[ "$actual" == "$2" ]] || { echo "$1 does not match the protocol ($actual)." >&2; exit 1; }
}

# ---- 0. Freeze checks -------------------------------------------------------------------------
log "Checking the frozen protocol"
check src/nba_shots/agents.py "$FROZEN_AGENTS_SHA256"
check "$HERE/openrouter_client.py" "$FROZEN_CLIENT_SHA256"
check "$HERE/run_openrouter.py" "$FROZEN_RUNNER_SHA256"
if [[ -n "$(git status --porcelain -- src configs pyproject.toml uv.lock "$HERE")" ]]; then
  echo "Uncommitted changes in src/, configs/, the lockfile or $HERE; refusing to run." >&2
  exit 1
fi
for path in data/processed/basketevent_cohort_rebuild/shots.parquet \
            data/processed/basketevent_cohort_rebuild/box_features.parquet \
            reports/basketevent_h1_test/test_predictions_seed_mean.csv; do
  [[ -f "$path" ]] || { echo "Missing $path" >&2; exit 1; }
done
grep -q '^OPENROUTER_API_KEY=' .env 2>/dev/null || {
  echo "OPENROUTER_API_KEY is not in .env" >&2
  exit 1
}
mkdir -p artifacts
if [[ ! -f "$PROVENANCE" ]]; then
  {
    echo "git_commit=$(git rev-parse HEAD)"
    echo "agents_sha256=$(hash_of src/nba_shots/agents.py)"
    echo "openrouter_client_sha256=$(hash_of "$HERE/openrouter_client.py")"
    echo "run_openrouter_sha256=$(hash_of "$HERE/run_openrouter.py")"
    echo "shots_sha256=$(hash_of data/processed/basketevent_cohort_rebuild/shots.parquet)"
    echo "box_features_sha256=$(hash_of data/processed/basketevent_cohort_rebuild/box_features.parquet)"
    echo "eligible_sha256=$(hash_of reports/basketevent_h1_test/test_predictions_seed_mean.csv)"
    echo "host=$(uname -sm)"
    echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$PROVENANCE"
fi

# ---- 1. The test run, retried through the cache ------------------------------------------------
complete=0
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  log "Test run, attempt $attempt/$MAX_ATTEMPTS ($LIMIT shots)"
  echo "attempt_${attempt}_started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$PROVENANCE"
  uv run --frozen --all-extras python "$HERE/run_openrouter.py" \
    --split test --final --limit "$LIMIT" --output "$OUT" > "$OUT.attempt${attempt}.json"
  failed=$(uv run --frozen python -c "
import pandas as pd
p = pd.read_csv('$OUT/predictions.csv')
print(int((p.status != 'ok').sum()))")
  echo "attempt_${attempt}_failed_predictions=$failed" >> "$PROVENANCE"
  if [[ "$failed" == 0 ]]; then
    complete=1
    break
  fi
  echo "$failed predictions failed; retrying only those through the cache." >&2
done
echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$PROVENANCE"
if [[ "$complete" != 1 ]]; then
  echo "Failures remain after $MAX_ATTEMPTS attempts; they stay in predictions.csv and are" >&2
  echo "reported, never dropped or imputed." >&2
fi
log "Done. Next: python $HERE/analyze.py $OUT $HERE/results"
