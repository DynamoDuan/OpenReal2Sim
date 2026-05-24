#!/usr/bin/env bash
# Launch multi-GPU / multi-process ok_task benchmark batch.
#
# Usage:
#   bash benchmark/scripts/run_ok_task_batch_parallel.sh
#   OUTPUT_TAG=exp_v1 GPUS=0,1,4,5,6,7 bash benchmark/scripts/run_ok_task_batch_parallel.sh
#   (default: 1 process per GPU, auto-pick GPUs with >= NEED_MIB free)
#
# Monitor:
#   bash benchmark/scripts/show_batch_progress.sh exp_v1
#   tail -f benchmark/output/batch_summary/exp_v1/progress_w0.log

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
OUTPUT_TAG="${OUTPUT_TAG:-ok_batch_$(date +%Y%m%d_%H%M%S)}"
NEED_MIB="${NEED_MIB:-15000}"
MAX_PER_GPU="${MAX_PER_GPU:-1}"   # keep 1 unless you explicitly override
GPUS="${GPUS:-}"

LOG_DIR="${REPO_ROOT}/benchmark/output/batch_logs/${OUTPUT_TAG}"
SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${OUTPUT_TAG}"
mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

export OK_TASK_DIR="${OK_TASK_DIR:-${REPO_ROOT}/ok_task}"
mapfile -t ALL_KEYS < <(batch_list_keys "${PYTHON}")
TOTAL_KEYS=${#ALL_KEYS[@]}

declare -a WORKER_GPUS=()
if [[ -n "${GPUS}" ]]; then
  IFS=',' read -ra GPU_ARR <<< "${GPUS}"
  for gpu in "${GPU_ARR[@]}"; do
    gpu="$(echo "${gpu}" | tr -d ' ')"
    for ((i=0; i<MAX_PER_GPU; i++)); do
      WORKER_GPUS+=("${gpu}")
    done
  done
else
  while IFS=',' read -r gpu_idx mem_free; do
    gpu_idx=$(echo "${gpu_idx}" | tr -d ' ')
    mem_free=$(echo "${mem_free}" | tr -d ' ')
    if [[ -n "${mem_free}" && "${mem_free}" -ge "${NEED_MIB}" ]]; then
      n=$((mem_free / NEED_MIB))
      if [[ "${n}" -gt "${MAX_PER_GPU}" ]]; then n="${MAX_PER_GPU}"; fi
      if [[ "${n}" -lt 1 ]]; then n=1; fi
      for ((s=0; s<n; s++)); do
        WORKER_GPUS+=("${gpu_idx}")
      done
    fi
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || true)
fi

N_WORKERS=${#WORKER_GPUS[@]}
if [[ "${N_WORKERS}" -eq 0 ]]; then
  echo "[ERR] No workers. Set GPUS=0,1,... or free GPU memory >= ${NEED_MIB} MiB." >&2
  exit 1
fi

echo "[INFO] OUTPUT_TAG=${OUTPUT_TAG}"
echo "[INFO] total_keys=${TOTAL_KEYS} workers=${N_WORKERS}"
echo "[INFO] worker GPUs: ${WORKER_GPUS[*]}"
echo "[INFO] SUMMARY_DIR=${SUMMARY_DIR}"
echo "[INFO] Monitor: bash benchmark/scripts/show_batch_progress.sh ${OUTPUT_TAG}"

BATCH_START_EPOCH=$(date +%s)
declare -a PIDS=()

for worker_id in "${!WORKER_GPUS[@]}"; do
  gpu="${WORKER_GPUS[$worker_id]}"
  shard_count=$("${PYTHON}" - <<PY
n = ${TOTAL_KEYS}
w = ${worker_id}
nw = ${N_WORKERS}
print(sum(1 for i in range(n) if i % nw == w))
PY
)
  echo "[INFO] spawn worker ${worker_id} on GPU ${gpu} (~${shard_count} keys)"
  (
    export OUTPUT_TAG WORKER_ID="${worker_id}" NUM_WORKERS="${N_WORKERS}" WORKER_GPU="${gpu}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export SKIP_EXISTING="${SKIP_EXISTING:-1}"
    export CLOSED_LOOP="${CLOSED_LOOP:-1}"
    export FLOATING_AT_SETTLE="${FLOATING_AT_SETTLE:-1}"
    export FORWARD_DYNAMICS="${FORWARD_DYNAMICS:-0}"
    export ACTION_RECOGNITION="${ACTION_RECOGNITION:-0}"
    export VLM_URL="${VLM_URL:-http://localhost:5000}"
    bash "${REPO_ROOT}/benchmark/scripts/run_ok_task_batch_worker.sh"
  ) &
  PIDS+=("$!")
done

echo "[INFO] waiting for ${N_WORKERS} workers..."
fail_workers=0
for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  if wait "${pid}"; then
    echo "[INFO] worker ${i} (pid ${pid}) exited 0"
  else
    echo "[WARN] worker ${i} (pid ${pid}) exited non-zero"
    fail_workers=$((fail_workers + 1))
  fi
done

batch_end_epoch=$(date +%s)
batch_total_sec=$((batch_end_epoch - BATCH_START_EPOCH))

echo "[INFO] merging worker status CSVs..."
batch_merge_status_csvs "${SUMMARY_DIR}"

echo "[INFO] aggregating results..."
"${PYTHON}" "${REPO_ROOT}/benchmark/scripts/aggregate_benchmark_results.py" \
  --output-tag "${OUTPUT_TAG}" \
  --summary-dir "${SUMMARY_DIR}" \
  --run-status-csv "${SUMMARY_DIR}/run_status.csv"

batch_show_combined_progress "${SUMMARY_DIR}" "${TOTAL_KEYS}"

echo ""
echo "[INFO] Parallel batch finished in $(batch_fmt_duration "${batch_total_sec}")"
echo "[INFO] workers_failed=${fail_workers}/${N_WORKERS}"
echo "[INFO] Summary: ${SUMMARY_DIR}/report.txt"
