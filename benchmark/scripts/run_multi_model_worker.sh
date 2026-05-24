#!/usr/bin/env bash
# Single worker for multi-model benchmark batch.
# Each worker is pinned to one VLM model + one GPU.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
OK_TASK_DIR="${OK_TASK_DIR:-${REPO_ROOT}/ok_task}"
OUTPUT_TAG="${OUTPUT_TAG:?OUTPUT_TAG required}"
VLM_TAG="${VLM_TAG:?VLM_TAG required}"
VLM_URL="${VLM_URL:?VLM_URL required}"
WORKER_ID="${WORKER_ID:-0}"
NUM_WORKERS="${NUM_WORKERS:-6}"
WORKER_GPU="${WORKER_GPU:-0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${WORKER_GPU}}"
DEVICE="${DEVICE:-cuda:0}"
SEED_SALT="${SEED_SALT:-0}"

SKIP_EXISTING="${SKIP_EXISTING:-1}"
MAX_TASKS="${MAX_TASKS:-0}"
GPU_LOCK="${GPU_LOCK:-0}"

LOG_DIR="${REPO_ROOT}/benchmark/output/batch_logs/${OUTPUT_TAG}"
SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${OUTPUT_TAG}"
LOCK_DIR="${REPO_ROOT}/benchmark/output/gpu_locks/${OUTPUT_TAG}"
mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}" "${LOCK_DIR}"

STATUS_CSV="${SUMMARY_DIR}/run_status_${VLM_TAG}_w${WORKER_ID}.csv"
PROGRESS_LOG="${SUMMARY_DIR}/progress_${VLM_TAG}_w${WORKER_ID}.log"
PROGRESS_JSON="${SUMMARY_DIR}/progress_${VLM_TAG}_w${WORKER_ID}.json"
WORKER_LOG="${LOG_DIR}/worker_${VLM_TAG}_w${WORKER_ID}_gpu${WORKER_GPU}.log"
GPU_LOCK_FILE="${LOCK_DIR}/gpu_${WORKER_GPU}.lock"

if [[ ! -f "${STATUS_CSV}" ]]; then
  echo "key,exit_code,duration_sec,elapsed_sec,log_path,output_dir,finished_at,worker_id,gpu,vlm_tag" > "${STATUS_CSV}"
fi

export OK_TASK_DIR
mapfile -t ALL_KEYS < <(batch_list_keys "${PYTHON}")

# Optional global scene cap (set by orchestrator via KEYS_FILE or MAX_SCENES)
if [[ -n "${KEYS_FILE:-}" && -f "${KEYS_FILE}" ]]; then
  mapfile -t ALL_KEYS < "${KEYS_FILE}"
fi

KEYS=()
global_idx=0
for key in "${ALL_KEYS[@]}"; do
  global_idx=$((global_idx + 1))
  if (((global_idx - 1) % NUM_WORKERS == WORKER_ID)); then
    KEYS+=("${key}")
  fi
done

TOTAL=${#KEYS[@]}
TOTAL_ALL=${#ALL_KEYS[@]}

{
  echo "[WORKER ${WORKER_ID}] vlm=${VLM_TAG} gpu=${WORKER_GPU} keys=${TOTAL}/${TOTAL_ALL} tag=${OUTPUT_TAG}"
  echo "[WORKER ${WORKER_ID}] vlm_url=${VLM_URL} seed_salt=${SEED_SALT}"
  echo "[WORKER ${WORKER_ID}] log=${WORKER_LOG}"
  echo "[WORKER ${WORKER_ID}] progress=${PROGRESS_LOG}"
} | tee -a "${WORKER_LOG}"

batch_build_args
BENCH_ARGS+=(--vlm-tag "${VLM_TAG}" --seed-salt "${SEED_SALT}")

BATCH_START_EPOCH=$(date +%s)
batch_write_progress "worker_start" 0 "${TOTAL}" "" 0 0 0 0 0 0 0 "${WORKER_ID}" "${WORKER_GPU}"

idx=0
ran=0
skipped=0
failed=0
succeeded=0
total_run_sec=0

for key in "${KEYS[@]}"; do
  idx=$((idx + 1))
  if [[ "${MAX_TASKS}" -gt 0 && "${ran}" -ge "${MAX_TASKS}" ]]; then
    break
  fi

  out_dir="${REPO_ROOT}/benchmark/output/${key}_${OUTPUT_TAG}_${VLM_TAG}"
  results_json="${out_dir}/${key}_results.json"
  log_path="${LOG_DIR}/${key}_${VLM_TAG}_w${WORKER_ID}.log"

  now_epoch=$(date +%s)
  elapsed_sec=$((now_epoch - BATCH_START_EPOCH))
  remaining=$((TOTAL - idx))
  eta_sec=0
  if [[ "${ran}" -gt 0 ]]; then
    eta_sec=$((total_run_sec * remaining / ran))
  fi

  if [[ "${SKIP_EXISTING}" == "1" && -f "${results_json}" ]]; then
    echo "[$(date '+%H:%M:%S')] [${VLM_TAG} W${WORKER_ID} ${idx}/${TOTAL}] [SKIP] ${key}" | tee -a "${WORKER_LOG}"
    skipped=$((skipped + 1))
    batch_write_progress "skipped" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" 0 "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
    continue
  fi

  echo "[$(date '+%H:%M:%S')] [${VLM_TAG} W${WORKER_ID} ${idx}/${TOTAL}] [RUN] ${key} | elapsed $(batch_fmt_duration "${elapsed_sec}") | eta ~$(batch_fmt_duration "${eta_sec}")" | tee -a "${WORKER_LOG}"
  batch_write_progress "running" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" 0 "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
  ran=$((ran + 1))

  task_start_epoch=$(date +%s)
  set +e
  if [[ "${GPU_LOCK}" == "1" ]]; then
    (
      flock -x 200
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
        "${PYTHON}" "${REPO_ROOT}/benchmark/run_benchmark.py" \
        --key "${key}" \
        "${BENCH_ARGS[@]}" \
        > "${log_path}" 2>&1
    ) 200>"${GPU_LOCK_FILE}"
    ec=$?
  else
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
      "${PYTHON}" "${REPO_ROOT}/benchmark/run_benchmark.py" \
      --key "${key}" \
      "${BENCH_ARGS[@]}" \
      > "${log_path}" 2>&1
    ec=$?
  fi
  set -e
  task_end_epoch=$(date +%s)
  task_sec=$((task_end_epoch - task_start_epoch))
  total_run_sec=$((total_run_sec + task_sec))
  elapsed_sec=$((task_end_epoch - BATCH_START_EPOCH))
  remaining=$((TOTAL - idx))
  eta_sec=0
  if [[ "${ran}" -gt 0 ]]; then
    eta_sec=$((total_run_sec * remaining / ran))
  fi
  finished_at="$(date '+%Y-%m-%d %H:%M:%S')"

  echo "${key},${ec},${task_sec},${elapsed_sec},${log_path},${out_dir},${finished_at},${WORKER_ID},${WORKER_GPU},${VLM_TAG}" >> "${STATUS_CSV}"

  if [[ "${ec}" -eq 0 ]]; then
    echo "  -> success in $(batch_fmt_duration "${task_sec}")" | tee -a "${WORKER_LOG}"
    succeeded=$((succeeded + 1))
    batch_write_progress "success" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" "${task_sec}" "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
  else
    echo "  -> failed (exit ${ec}) in $(batch_fmt_duration "${task_sec}")" | tee -a "${WORKER_LOG}"
    failed=$((failed + 1))
    batch_write_progress "failed" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" "${task_sec}" "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
    tail -5 "${log_path}" >> "${WORKER_LOG}" || true
  fi
done

batch_end_epoch=$(date +%s)
batch_total_sec=$((batch_end_epoch - BATCH_START_EPOCH))
batch_write_progress "worker_done" "${idx}" "${TOTAL}" "" "${ran}" "${succeeded}" "${failed}" "${skipped}" 0 "${batch_total_sec}" 0 "${WORKER_ID}" "${WORKER_GPU}"

echo "[WORKER ${WORKER_ID}/${VLM_TAG}] done in $(batch_fmt_duration "${batch_total_sec}") ran=${ran} ok=${succeeded} fail=${failed} skip=${skipped}" | tee -a "${WORKER_LOG}"
