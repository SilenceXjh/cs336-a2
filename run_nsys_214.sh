#!/usr/bin/env bash
set -euo pipefail

OUT_DIR=${OUT_DIR:-results/nsys_214}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/uv-cache}
MODEL_SIZES=(${MODEL_SIZES:-small medium})
CONTEXT_LENGTHS=(${CONTEXT_LENGTHS:-256 512 1024})
MODES=(${MODES:-forward train})
WARMUP_STEPS=${WARMUP_STEPS:-2}
MEASUREMENT_STEPS=${MEASUREMENT_STEPS:-1}
BATCH_SIZE=${BATCH_SIZE:-4}
VOCAB_SIZE=${VOCAB_SIZE:-10000}
DTYPE=${DTYPE:-float32}
EXTRA_BENCH_ARGS=(${EXTRA_BENCH_ARGS:-})

mkdir -p "${OUT_DIR}"

for model_size in "${MODEL_SIZES[@]}"; do
  for context_length in "${CONTEXT_LENGTHS[@]}"; do
    for mode in "${MODES[@]}"; do
      output="${OUT_DIR}/${model_size}_ctx${context_length}_${mode}"
      echo "Profiling model=${model_size} context=${context_length} mode=${mode}"
      uv run nsys profile \
        --output="${output}" \
        --force-overwrite=true \
        --trace=cuda,cudnn,cublas,nvtx \
        --sample=none \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --stats=true \
        python -m cs336_systems.benchmark \
          --model-size "${model_size}" \
          --context-length "${context_length}" \
          --batch-size "${BATCH_SIZE}" \
          --vocab-size "${VOCAB_SIZE}" \
          --mode "${mode}" \
          --warmup-steps "${WARMUP_STEPS}" \
          --measurement-steps "${MEASUREMENT_STEPS}" \
          --dtype "${DTYPE}" \
          --profile-nvtx \
          --cuda-profiler-capture \
          --annotate-attention \
          "${EXTRA_BENCH_ARGS[@]}"
    done
  done
done
