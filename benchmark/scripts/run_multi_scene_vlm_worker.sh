#!/usr/bin/env bash
# Scene-centric worker: one Isaac bootstrap per scene, 6 VLMs sequential.
#
# Env: OUTPUT_TAG, WORKER_ID, NUM_WORKERS, WORKER_GPU, KEYS_FILE,
#      VLM_URLS, VLM_TAGS, PORT_BASE, SKIP_EXISTING, SEED_SALT

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
OUTPUT_TAG="${OUTPUT_TAG:?OUTPUT_TAG required}"
WORKER_ID="${WORKER_ID:-0}"
NUM_WORKERS="${NUM_WORKERS:-3}"
WORKER_GPU="${WORKER_GPU:-0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${WORKER_GPU}}"
DEVICE="${DEVICE:-cuda:0}"
SEED_SALT="${SEED_SALT:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

VLM_URLS="${VLM_URLS:-http://127.0.0.1:5010,http://127.0.0.1:5011,http://127.0.0.1:5012,http://127.0.0.1:5013,http://127.0.0.1:5014,http://127.0.0.1:5015}"
VLM_TAGS="${VLM_TAGS:-claude,openai,gemini,glm,qwen,kimi}"

LOG_DIR="${REPO_ROOT}/benchmark/output/batch_logs/${OUTPUT_TAG}"
SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${OUTPUT_TAG}"
mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

STATUS_CSV="${SUMMARY_DIR}/run_status_scene_w${WORKER_ID}.csv"
PROGRESS_LOG="${SUMMARY_DIR}/progress_scene_w${WORKER_ID}.log"
PROGRESS_JSON="${SUMMARY_DIR}/progress_scene_w${WORKER_ID}.json"
WORKER_LOG="${LOG_DIR}/worker_scene_w${WORKER_ID}_gpu${WORKER_GPU}.log"

if [[ ! -f "${STATUS_CSV}" ]]; then
  echo "key,exit_code,duration_sec,elapsed_sec,log_path,output_dir,finished_at,worker_id,gpu,n_models_ok" > "${STATUS_CSV}"
fi

mapfile -t ALL_KEYS < "${KEYS_FILE:?KEYS_FILE required}"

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

IFS=',' read -ra TAG_ARR <<< "${VLM_TAGS}"

_scene_all_done() {
  local key="$1"
  local tag
  for tag in "${TAG_ARR[@]}"; do
    local results="${REPO_ROOT}/benchmark/output/${key}_${OUTPUT_TAG}_${tag}/${key}_results.json"
    if [[ ! -f "${results}" ]]; then
      return 1
    fi
  done
  return 0
}

{
  echo "[SCENE-WORKER ${WORKER_ID}] gpu=${WORKER_GPU} scenes=${TOTAL}/${TOTAL_ALL} tag=${OUTPUT_TAG}"
  echo "[SCENE-WORKER ${WORKER_ID}] vlm_tags=${VLM_TAGS}"
  echo "[SCENE-WORKER ${WORKER_ID}] log=${WORKER_LOG}"
} | tee -a "${WORKER_LOG}"

BENCH_ARGS=(
  --headless
  --enable_cameras
  --device "${DEVICE}"
  --output-tag "${OUTPUT_TAG}"
  --seed-salt "${SEED_SALT}"
  --vlm-urls "${VLM_URLS}"
  --vlm-tags "${VLM_TAGS}"
  --skip-vlm-health
  --placement-mode "${PLACEMENT_MODE:-ee_com_xy_ground}"
  --place-direction "${PLACE_DIRECTION:-right}"
)
if [[ "${CLOSED_LOOP:-1}" == "1" ]]; then
  BENCH_ARGS+=(--closed-loop-placement --closed-loop-grid-n 10 --closed-loop-max-steps 8)
fi
if [[ "${FLOATING_AT_SETTLE:-1}" == "1" ]]; then
  BENCH_ARGS+=(--floating-at-settle)
fi
if [[ "${FORWARD_DYNAMICS:-0}" == "1" ]]; then
  BENCH_ARGS+=(--forward-dynamics)
fi
if [[ "${ACTION_RECOGNITION:-0}" == "1" ]]; then
  BENCH_ARGS+=(--action-recognition)
fi
if [[ "${WRIST_ROTATION:-1}" == "1" ]]; then
  BENCH_ARGS+=(--wrist-rotation --wrist-rotation-delta "${WRIST_ROTATION_DEG:-45}")
fi

BATCH_START_EPOCH=$(date +%s)
batch_write_progress "worker_start" 0 "${TOTAL}" "" 0 0 0 0 0 0 0 "${WORKER_ID}" "${WORKER_GPU}"

idx=0 ran=0 skipped=0 failed=0 succeeded=0 total_run_sec=0

for key in "${KEYS[@]}"; do
  idx=$((idx + 1))
  log_path="${LOG_DIR}/${key}_scene_w${WORKER_ID}.log"
  out_dir="${REPO_ROOT}/benchmark/output/${key}_${OUTPUT_TAG}"

  now_epoch=$(date +%s)
  elapsed_sec=$((now_epoch - BATCH_START_EPOCH))
  remaining=$((TOTAL - idx))
  eta_sec=0
  if [[ "${ran}" -gt 0 ]]; then eta_sec=$((total_run_sec * remaining / ran)); fi

  if [[ "${SKIP_EXISTING}" == "1" ]] && _scene_all_done "${key}"; then
    echo "[$(date '+%H:%M:%S')] [W${WORKER_ID} ${idx}/${TOTAL}] [SKIP] ${key} (all 6 models done)" | tee -a "${WORKER_LOG}"
    skipped=$((skipped + 1))
    batch_write_progress "skipped" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" 0 "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
    continue
  fi

  echo "[$(date '+%H:%M:%S')] [W${WORKER_ID} ${idx}/${TOTAL}] [RUN] ${key} x6 models | elapsed $(batch_fmt_duration "${elapsed_sec}") | eta ~$(batch_fmt_duration "${eta_sec}")" | tee -a "${WORKER_LOG}"
  batch_write_progress "running" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" 0 "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
  ran=$((ran + 1))

  task_start_epoch=$(date +%s)
  set +e
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    "${PYTHON}" "${REPO_ROOT}/benchmark/run_multi_vlm_benchmark.py" \
    --key "${key}" \
    "${BENCH_ARGS[@]}" \
    > "${log_path}" 2>&1
  ec=$?
  set -e
  task_end_epoch=$(date +%s)
  task_sec=$((task_end_epoch - task_start_epoch))
  total_run_sec=$((total_run_sec + task_sec))
  elapsed_sec=$((task_end_epoch - BATCH_START_EPOCH))
  remaining=$((TOTAL - idx))
  eta_sec=0
  if [[ "${ran}" -gt 0 ]]; then eta_sec=$((total_run_sec * remaining / ran)); fi
  finished_at="$(date '+%Y-%m-%d %H:%M:%S')"

  n_ok=0
  for tag in "${TAG_ARR[@]}"; do
    [[ -f "${REPO_ROOT}/benchmark/output/${key}_${OUTPUT_TAG}_${tag}/${key}_results.json" ]] && n_ok=$((n_ok + 1))
  done

  echo "${key},${ec},${task_sec},${elapsed_sec},${log_path},${out_dir},${finished_at},${WORKER_ID},${WORKER_GPU},${n_ok}" >> "${STATUS_CSV}"

  if [[ "${ec}" -eq 0 && "${n_ok}" -eq ${#TAG_ARR[@]} ]]; then
    echo "  -> success (${n_ok}/6 models) in $(batch_fmt_duration "${task_sec}")" | tee -a "${WORKER_LOG}"
    succeeded=$((succeeded + 1))
    batch_write_progress "success" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" "${task_sec}" "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
  else
    echo "  -> partial/fail ec=${ec} models=${n_ok}/6 in $(batch_fmt_duration "${task_sec}")" | tee -a "${WORKER_LOG}"
    failed=$((failed + 1))
    batch_write_progress "failed" "${idx}" "${TOTAL}" "${key}" "${ran}" "${succeeded}" "${failed}" "${skipped}" "${task_sec}" "${elapsed_sec}" "${eta_sec}" "${WORKER_ID}" "${WORKER_GPU}"
    tail -8 "${log_path}" >> "${WORKER_LOG}" || true
  fi
done

batch_end_epoch=$(date +%s)
batch_total_sec=$((batch_end_epoch - BATCH_START_EPOCH))
batch_write_progress "worker_done" "${idx}" "${TOTAL}" "" "${ran}" "${succeeded}" "${failed}" "${skipped}" 0 "${batch_total_sec}" 0 "${WORKER_ID}" "${WORKER_GPU}"
echo "[SCENE-WORKER ${WORKER_ID}] done in $(batch_fmt_duration "${batch_total_sec}") ran=${ran} ok=${succeeded} fail=${failed} skip=${skipped}" | tee -a "${WORKER_LOG}"
