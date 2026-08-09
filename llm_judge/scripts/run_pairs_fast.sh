#!/usr/bin/env bash
# Fast first-pass judging for the score-only resume/JD pair dataset.
#
# This uses a shorter context than the default server config:
#   MAX_LEN=8192 covers ~99.975% of a 20k sampled prompt-length analysis.
#   MAX_SEQS=12 lets vLLM batch more of these shorter prompts.
#
# Overflow/error rows can be retried later with MAX_LEN=16384.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_STORE="${JT_DATA_STORE:-$ROOT/data_store}"

export MAX_LEN="${MAX_LEN:-8192}"
export MAX_SEQS="${MAX_SEQS:-12}"
export JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-12}"
export JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0}"
export JUDGE_TOP_P="${JUDGE_TOP_P:-1}"
export JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-128}"

INPUT="${INPUT:-$DATA_STORE/pairs/pairs.full.jsonl.gz}"
OUTPUT="${OUTPUT:-$DATA_STORE/pairs/judge_results_score_only.fast.jsonl.gz}"
BATCH_SIZE="${BATCH_SIZE:-240}"
LIMIT_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

cd "$ROOT"

if ! curl -fsS "http://127.0.0.1:8000/v1/models" >/dev/null 2>&1; then
  echo "[server] starting vLLM with MAX_LEN=$MAX_LEN MAX_SEQS=$MAX_SEQS"
  mkdir -p "$ROOT/logs"
  ./scripts/serve.sh > "$ROOT/logs/pairs-fast-server.log" 2>&1 &
  SERVER_PID=$!
  echo "[server] pid=$SERVER_PID logs=$ROOT/logs/pairs-fast-server.log"
  for _ in $(seq 1 900); do
    if curl -fsS "http://127.0.0.1:8000/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
fi

curl -fsS "http://127.0.0.1:8000/v1/models" >/dev/null

"$ROOT/.venv/bin/python" "$ROOT/pipeline/judge_pairs_stream.py" \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --batch-size "$BATCH_SIZE" \
  --concurrency "$JUDGE_CONCURRENCY" \
  --temperature "$JUDGE_TEMPERATURE" \
  --top-p "$JUDGE_TOP_P" \
  --max-tokens "$JUDGE_MAX_TOKENS" \
  "${LIMIT_ARGS[@]}"
