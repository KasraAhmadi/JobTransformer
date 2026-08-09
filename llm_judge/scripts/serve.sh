#!/usr/bin/env bash
# Start the vLLM judge server: Qwen3.5-9B, bfloat16, FlashAttention.
#
# Memory budget on the L4 (23034 MiB = 22.49 GiB total):
#
#   weights   9.65B params x 2 bytes bf16      = 17.98 GiB
#   budget    22.49 GiB x GPU_UTIL 0.95        = 21.37 GiB
#   left for KV cache + activations            =  3.39 GiB
#
# That is tight but workable because Qwen3.5 is a hybrid: only 8 of its 32
# layers are full attention (every 4th, per config.json `layer_types`), so KV
# costs 8 x 2 x 4 kv-heads x 256 head-dim x 2 bytes = 32 KiB/token instead of
# the ~128 KiB/token a dense 9B would need. The other 24 layers carry a
# constant-size linear-attention state per sequence rather than growing KV.
#
# The knobs that matter if you hit OOM, in the order to try them:
#   MAX_LEN=8192          halve the context (KV scales linearly)
#   MAX_SEQS=4            fewer concurrent sequences = fewer linear-attn states
#   ENFORCE_EAGER=1       drops CUDA graphs, frees ~1-2 GiB, ~20% slower decode
#   GPU_UTIL=0.93         leave more headroom for fragmentation
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
SERVED_NAME="${SERVED_NAME:-qwen3.5-9b-judge}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
MAX_LEN="${MAX_LEN:-16384}"
MAX_SEQS="${MAX_SEQS:-8}"
GPU_UTIL="${GPU_UTIL:-0.95}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"

export HF_HOME="${JT_DATA_STORE:-$ROOT/data_store}/hf_models"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"     # weights are already local
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"

# FlashInfer JIT-compiles its sampling kernel on first use, which needs ninja on
# PATH and several minutes of a 4-core box. The judge decodes greedily
# (temperature 0), where that sampler buys nothing, so use the Torch-native one
# and skip the build. Set VLLM_USE_FLASHINFER_SAMPLER=1 to opt back in.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
# ...and make ninja reachable anyway, for any other JIT path that wants it.
export PATH="$ROOT/.venv/bin:$PATH"

mkdir -p "$ROOT/logs"

EXTRA=()
[ "$ENFORCE_EAGER" = "1" ] && EXTRA+=(--enforce-eager)

# The checkpoint is multimodal (Qwen3_5ForConditionalGeneration ships a vision
# tower). A text judge never sends images, and letting vLLM profile for them
# reserves activation memory we cannot spare.
echo "starting vLLM: $MODEL as '$SERVED_NAME' on $HOST:$PORT"
echo "  dtype=bfloat16 max_len=$MAX_LEN max_seqs=$MAX_SEQS gpu_util=$GPU_UTIL"
echo "  attention backend=$VLLM_ATTENTION_BACKEND"

exec .venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  "${EXTRA[@]}"
