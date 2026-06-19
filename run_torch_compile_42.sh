#!/usr/bin/env bash
set -euo pipefail

# Run CS336 Assignment 2 Section 4.2 and print the tables needed for the writeup.
#
# Default usage:
#   ./run_torch_compile_42.sh
#
# Quick environment check:
#   RUN_MODE=quick DEVICE=cpu ./run_torch_compile_42.sh
#
# Useful overrides:
#   DEVICE=cuda DTYPE=float32 MODEL_SIZES="small medium" ./run_torch_compile_42.sh

RUN_MODE="${RUN_MODE:-assignment}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-float32}"
OUTPUT_DIR="${OUTPUT_DIR:-results/torch_compile_42}"
MODEL_SIZES="${MODEL_SIZES:-small}"

# Keep uv from using a read-only home cache on managed machines.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON_CMD=(.venv/bin/python)
else
  PYTHON_CMD=(uv run python)
fi

if [[ "${RUN_MODE}" == "quick" ]]; then
  echo "[torch_compile_42] Running quick smoke test on DEVICE=${DEVICE}"
  "${PYTHON_CMD[@]}" -m cs336_systems.torch_compile_42 \
    --device "${DEVICE}" \
    --dtype "${DTYPE}" \
    --output-dir "${OUTPUT_DIR}_quick" \
    --smoke-test \
    --skip-model
  OUTPUT_DIR="${OUTPUT_DIR}_quick"
elif [[ "${RUN_MODE}" == "assignment" ]]; then
  echo "[torch_compile_42] Running Section 4.2 assignment benchmark on DEVICE=${DEVICE}"
  echo "[torch_compile_42] Output directory: ${OUTPUT_DIR}"
  "${PYTHON_CMD[@]}" -m cs336_systems.torch_compile_42 \
    --device "${DEVICE}" \
    --dtype "${DTYPE}" \
    --output-dir "${OUTPUT_DIR}" \
    --model-sizes ${MODEL_SIZES} \
    --attention-batch-size 8 \
    --attention-d-models 16 32 64 128 \
    --attention-sequence-lengths 256 1024 4096 8192 16384 \
    --attention-warmup-steps 10 \
    --attention-measurement-steps 100 \
    --vocab-size 10000 \
    --batch-size 4 \
    --context-length 512 \
    --model-warmup-steps 5 \
    --model-measurement-steps 10
else
  echo "Unknown RUN_MODE=${RUN_MODE}. Use RUN_MODE=assignment or RUN_MODE=quick." >&2
  exit 2
fi

echo
echo "========== Generated files =========="
find "${OUTPUT_DIR}" -maxdepth 1 -type f | sort

if [[ -f "${OUTPUT_DIR}/attention_compile_table.md" ]]; then
  echo
  echo "========== 4.2(a) Attention Compile Table =========="
  cat "${OUTPUT_DIR}/attention_compile_table.md"
fi

if [[ -f "${OUTPUT_DIR}/model_compile_table.md" ]]; then
  echo
  echo "========== 4.2(b) Transformer Compile Table =========="
  cat "${OUTPUT_DIR}/model_compile_table.md"
fi

if [[ -f "${OUTPUT_DIR}/writeup_snippets.md" ]]; then
  echo
  echo "========== Writeup Snippets =========="
  cat "${OUTPUT_DIR}/writeup_snippets.md"
fi
