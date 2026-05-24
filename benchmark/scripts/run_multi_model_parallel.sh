#!/usr/bin/env bash
# Multi-model benchmark: 6 cloud VLMs × N scenes in parallel.
#
# GPU layout (default): 2 workers each on GPUs 0, 4, 7 (6 Isaac processes in parallel).
# Set GPU_LOCK=1 only if you hit OOM and want 1 sim per GPU.
#
# Usage:
#   bash benchmark/scripts/run_multi_model_parallel.sh
#   MAX_SCENES=20 OUTPUT_TAG=multi_vlm_v1 bash benchmark/scripts/run_multi_model_parallel.sh
#   GPUS=0,4,7 bash benchmark/scripts/run_multi_model_parallel.sh
#
# Monitor:
#   bash benchmark/scripts/show_multi_model_progress.sh multi_vlm_v1
#   watch -n 5 bash benchmark/scripts/show_multi_model_progress.sh multi_vlm_v1

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
OUTPUT_TAG="${OUTPUT_TAG:-multi_vlm_$(date +%Y%m%d_%H%M%S)}"
MAX_SCENES="${MAX_SCENES:-20}"
PORT_BASE="${PORT_BASE:-5000}"
GPUS="${GPUS:-0,4,7}"
SEED_SALT="${SEED_SALT:-0}"
GPU_LOCK="${GPU_LOCK:-0}"
START_SERVERS="${START_SERVERS:-1}"
STOP_SERVERS="${STOP_SERVERS:-0}"

SKIP_EXISTING="${SKIP_EXISTING:-1}"
CLOSED_LOOP="${CLOSED_LOOP:-1}"
FLOATING_AT_SETTLE="${FLOATING_AT_SETTLE:-1}"
FORWARD_DYNAMICS="${FORWARD_DYNAMICS:-0}"
ACTION_RECOGNITION="${ACTION_RECOGNITION:-0}"

LOG_DIR="${REPO_ROOT}/benchmark/output/batch_logs/${OUTPUT_TAG}"
SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${OUTPUT_TAG}"
KEYS_FILE="${SUMMARY_DIR}/scene_keys.txt"
mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

# worker_id:gpu:vlm_tag:port_offset
declare -a WORKER_SPEC=(
  "0:0:claude:0"
  "1:0:openai:1"
  "2:4:gemini:2"
  "3:4:glm:3"
  "4:7:qwen:4"
  "5:7:kimi:5"
)

IFS=',' read -ra GPU_ARR <<< "${GPUS}"
if [[ "${#GPU_ARR[@]}" -lt 3 ]]; then
  echo "[WARN] Expected 3 GPUs in GPUS=${GPUS}; worker GPU map may not match." >&2
fi

# Build scene key list (first MAX_SCENES valid ok_task keys)
export OK_TASK_DIR="${OK_TASK_DIR:-${REPO_ROOT}/ok_task}"
mapfile -t ALL_KEYS < <(batch_list_keys "${PYTHON}")
if [[ "${#ALL_KEYS[@]}" -eq 0 ]]; then
  echo "[ERR] No valid ok_task keys found under ${OK_TASK_DIR}" >&2
  exit 1
fi

SCENE_COUNT="${MAX_SCENES}"
if [[ "${SCENE_COUNT}" -gt "${#ALL_KEYS[@]}" ]]; then
  SCENE_COUNT="${#ALL_KEYS[@]}"
fi
printf '%s\n' "${ALL_KEYS[@]:0:${SCENE_COUNT}}" > "${KEYS_FILE}"

echo "[INFO] OUTPUT_TAG=${OUTPUT_TAG}"
echo "[INFO] scenes=${SCENE_COUNT} (max ${MAX_SCENES}) keys_file=${KEYS_FILE}"
echo "[INFO] GPUs=${GPUS} seed_salt=${SEED_SALT} gpu_lock=${GPU_LOCK}"
echo "[INFO] SUMMARY_DIR=${SUMMARY_DIR}"

if [[ "${START_SERVERS}" == "1" ]]; then
  PORT_BASE="${PORT_BASE}" bash "${REPO_ROOT}/benchmark/scripts/start_api_vlm_servers.sh"
fi

# Health check all 6 VLM ports
for spec in "${WORKER_SPEC[@]}"; do
  IFS=':' read -r _wid _gpu vlm_tag port_off <<< "${spec}"
  port=$((PORT_BASE + port_off))
  if ! curl -sf "http://127.0.0.1:${port}/health" >/dev/null; then
    echo "[ERR] VLM ${vlm_tag} not healthy on port ${port}" >&2
    exit 1
  fi
done

BATCH_START_EPOCH=$(date +%s)
declare -a PIDS=()

for spec in "${WORKER_SPEC[@]}"; do
  IFS=':' read -r worker_id worker_gpu vlm_tag port_off <<< "${spec}"
  port=$((PORT_BASE + port_off))
  vlm_url="http://127.0.0.1:${port}"

  echo "[INFO] spawn worker ${worker_id} vlm=${vlm_tag} gpu=${worker_gpu} url=${vlm_url}"
  (
    export OUTPUT_TAG WORKER_ID="${worker_id}" NUM_WORKERS=6 WORKER_GPU="${worker_gpu}"
    export CUDA_VISIBLE_DEVICES="${worker_gpu}"
    export VLM_TAG="${vlm_tag}" VLM_URL="${vlm_url}"
    export KEYS_FILE SEED_SALT GPU_LOCK SKIP_EXISTING
    export CLOSED_LOOP FLOATING_AT_SETTLE FORWARD_DYNAMICS ACTION_RECOGNITION
    export PLACEMENT_MODE="${PLACEMENT_MODE:-ee_com_xy_ground}"
    export PLACE_DIRECTION="${PLACE_DIRECTION:-right}"
    bash "${REPO_ROOT}/benchmark/scripts/run_multi_model_worker.sh"
  ) &
  PIDS+=("$!")
done

echo "[INFO] waiting for ${#PIDS[@]} workers..."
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
shopt -s nullglob
MERGED="${SUMMARY_DIR}/run_status.csv"
echo "key,exit_code,duration_sec,elapsed_sec,log_path,output_dir,finished_at,worker_id,gpu,vlm_tag" > "${MERGED}"
for f in "${SUMMARY_DIR}"/run_status_*_w*.csv; do
  tail -n +2 "${f}" >> "${MERGED}" || true
done
shopt -u nullglob

echo "[INFO] aggregating multi-model results..."
"${PYTHON}" "${REPO_ROOT}/benchmark/scripts/aggregate_multi_model_results.py" \
  --output-tag "${OUTPUT_TAG}" \
  --keys-file "${KEYS_FILE}" \
  --summary-dir "${SUMMARY_DIR}"

echo ""
echo "[INFO] Multi-model batch finished in $(batch_fmt_duration "${batch_total_sec}")"
echo "[INFO] workers_failed=${fail_workers}/${#PIDS[@]}"
echo "[INFO] Report: ${SUMMARY_DIR}/multi_model_report.txt"

if [[ "${STOP_SERVERS}" == "1" ]]; then
  bash "${REPO_ROOT}/benchmark/scripts/stop_api_vlm_servers.sh"
fi
