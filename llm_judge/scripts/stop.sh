#!/usr/bin/env bash
# Stop the vLLM judge server and confirm the GPU came back.
set -uo pipefail

pkill -f "vllm.entrypoints.openai.api_server" && echo "sent TERM to vLLM" || {
  echo "no vLLM server running"; exit 0;
}

for _ in $(seq 30); do
  pgrep -f "vllm.entrypoints.openai.api_server" >/dev/null || break
  sleep 1
done

if pgrep -f "vllm.entrypoints.openai.api_server" >/dev/null; then
  echo "still alive after 30s, sending KILL"
  pkill -9 -f "vllm.entrypoints.openai.api_server"
  sleep 2
fi

nvidia-smi --query-gpu=memory.used,memory.total --format=csv
