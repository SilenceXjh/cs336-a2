#!/usr/bin/env bash
set -euo pipefail

OUT_DIR=${OUT_DIR:-results/nsys_214}

shopt -s nullglob
reports=("${OUT_DIR}"/*.nsys-rep)

if (( ${#reports[@]} == 0 )); then
  echo "No .nsys-rep files found in ${OUT_DIR}"
  exit 1
fi

for report in "${reports[@]}"; do
  base="${report%.nsys-rep}"
  echo "Summarizing ${report}"
  nsys stats --force-export=true --force-overwrite=true --report nvtx_sum --format column --output "${base}" "${report}"
  nsys stats --force-export=true --force-overwrite=true --report cuda_gpu_kern_sum --format column --output "${base}" "${report}"
  nsys stats --force-export=true --force-overwrite=true --report cuda_api_sum --format column --output "${base}" "${report}"
done

echo "Wrote summary files next to each .nsys-rep in ${OUT_DIR}"
