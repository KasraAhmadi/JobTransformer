#!/usr/bin/env bash
# Fine-tune gte-reranker-modernbert-base as a 3-class resume<->JD cross-encoder,
# then evaluate on the test split (F1 per label + macro average).
#
# Usage:
#   ./run.sh              # setup venv, train, evaluate
#   ./run.sh eval         # evaluate only (reuse existing outputs/best)
#   ./run.sh train        # train only
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-all}"

# --- GPU selection ---------------------------------------------------------
# Pin to GPU 1 by default (override by exporting CUDA_VISIBLE_DEVICES first).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

# --- Apple Silicon / MPS friendliness -------------------------------------
# Let unimplemented MPS ops fall back to CPU instead of crashing.
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false

# --- Hyperparameters (override by exporting before calling run.sh) ---------
# On a MacBook keep MAX_LEN modest (1024). On a big GPU you can push to 8192.
export MAX_LEN="${MAX_LEN:-8192}"
export EPOCHS="${EPOCHS:-3}"
export TRAIN_BS="${TRAIN_BS:-4}"
export EVAL_BS="${EVAL_BS:-4}"
export GRAD_ACCUM="${GRAD_ACCUM:-2}"
export LR="${LR:-2e-5}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

# --- Python venv -----------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ ! -d ".venv" ]; then
  echo ">> creating virtualenv .venv"
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo ">> installing dependencies"
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt

echo ">> python: $(python --version)  torch/mps check:"
python - <<'PY'
import torch
print("   torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| mps", torch.backends.mps.is_available())
PY

# --- Run -------------------------------------------------------------------
if [ "$MODE" = "all" ] || [ "$MODE" = "train" ]; then
  echo ">> TRAINING"
  python train.py
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "eval" ]; then
  echo ">> EVALUATING (test split)"
  python evaluate.py
fi

echo ">> done."
