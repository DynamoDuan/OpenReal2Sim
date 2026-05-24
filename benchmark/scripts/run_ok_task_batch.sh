#!/usr/bin/env bash
# Run benchmark on all ok_task keys sequentially (single GPU / single process).
#
# Usage:
#   bash benchmark/scripts/run_ok_task_batch.sh
#   OUTPUT_TAG=my_exp CUDA_VISIBLE_DEVICES=1 bash benchmark/scripts/run_ok_task_batch.sh
#
# Multi-GPU / multi-process:
#   bash benchmark/scripts/run_ok_task_batch_parallel.sh
#
# Monitor parallel batch:
#   bash benchmark/scripts/show_batch_progress.sh <OUTPUT_TAG>

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
OUTPUT_TAG="${OUTPUT_TAG:-ok_batch_$(date +%Y%m%d_%H%M%S)}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${OUTPUT_TAG}"
mkdir -p "${SUMMARY_DIR}"

export OUTPUT_TAG
export WORKER_ID=0
export NUM_WORKERS=1
export WORKER_GPU="${CUDA_VISIBLE_DEVICES}"
export SKIP_EXISTING="${SKIP_EXISTING:-1}"
export START_FROM="${START_FROM:-0}"
export MAX_TASKS="${MAX_TASKS:-0}"
export CLOSED_LOOP="${CLOSED_LOOP:-1}"
export FLOATING_AT_SETTLE="${FLOATING_AT_SETTLE:-1}"
export FORWARD_DYNAMICS="${FORWARD_DYNAMICS:-0}"
export ACTION_RECOGNITION="${ACTION_RECOGNITION:-0}"
export VLM_URL="${VLM_URL:-http://localhost:5000}"
export DEVICE="${DEVICE:-cuda:0}"

echo "[INFO] Sequential mode (1 worker). For multi-GPU use run_ok_task_batch_parallel.sh"
echo "[INFO] OUTPUT_TAG=${OUTPUT_TAG}"
echo "[INFO] Monitor: bash benchmark/scripts/show_batch_progress.sh ${OUTPUT_TAG}"

bash "${REPO_ROOT}/benchmark/scripts/run_ok_task_batch_worker.sh"

# Single-worker: rename w0 files to legacy names for convenience
if [[ -f "${SUMMARY_DIR}/run_status_w0.csv" ]]; then
  cp "${SUMMARY_DIR}/run_status_w0.csv" "${SUMMARY_DIR}/run_status.csv"
fi
if [[ -f "${SUMMARY_DIR}/progress_w0.log" ]]; then
  cp "${SUMMARY_DIR}/progress_w0.log" "${SUMMARY_DIR}/progress.log"
fi
if [[ -f "${SUMMARY_DIR}/progress_w0.json" ]]; then
  cp "${SUMMARY_DIR}/progress_w0.json" "${SUMMARY_DIR}/progress.json"
fi

echo "[INFO] Aggregating results..."
"${PYTHON}" "${REPO_ROOT}/benchmark/scripts/aggregate_benchmark_results.py" \
  --output-tag "${OUTPUT_TAG}" \
  --summary-dir "${SUMMARY_DIR}" \
  --run-status-csv "${SUMMARY_DIR}/run_status.csv"

echo "[INFO] Summary written to ${SUMMARY_DIR}"
echo "  - ${SUMMARY_DIR}/report.txt"
echo "  - ${SUMMARY_DIR}/summary.json"
echo "  - ${SUMMARY_DIR}/per_task.csv"
