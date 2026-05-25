#!/usr/bin/env bash
# Scene-centric multi-VLM batch: 1 Isaac bootstrap per scene, 6 models sequential.
# 3 GPU workers run different scenes in parallel.
#
# Usage:
#   bash benchmark/scripts/run_multi_scene_vlm_parallel.sh
#   MAX_SCENES=20 OUTPUT_TAG=multi_vlm_v2 bash benchmark/scripts/run_multi_scene_vlm_parallel.sh
#
# Monitor:
#   watch -n 5 bash benchmark/scripts/show_multi_model_progress.sh multi_vlm_v2

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
OUTPUT_TAG="${OUTPUT_TAG:-multi_vlm_$(date +%Y%m%d_%H%M%S)}"
MAX_SCENES="${MAX_SCENES:-20}"
PORT_BASE="${PORT_BASE:-5010}"
SEED_SALT="${SEED_SALT:-0}"
START_SERVERS="${START_SERVERS:-1}"
STOP_SERVERS="${STOP_SERVERS:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

GPUS="${GPUS:-0,4,7}"
CLOSED_LOOP="${CLOSED_LOOP:-1}"
FLOATING_AT_SETTLE="${FLOATING_AT_SETTLE:-1}"
FORWARD_DYNAMICS="${FORWARD_DYNAMICS:-0}"
ACTION_RECOGNITION="${ACTION_RECOGNITION:-0}"
WRIST_ROTATION="${WRIST_ROTATION:-1}"
WRIST_ROTATION_DEG="${WRIST_ROTATION_DEG:-45}"

VLM_TAGS="${VLM_TAGS:-claude,openai,gemini,glm,qwen,kimi}"
if [[ -z "${VLM_URLS:-}" ]]; then
  VLM_URLS="http://127.0.0.1:$((PORT_BASE)),http://127.0.0.1:$((PORT_BASE+1)),http://127.0.0.1:$((PORT_BASE+2)),http://127.0.0.1:$((PORT_BASE+3)),http://127.0.0.1:$((PORT_BASE+4)),http://127.0.0.1:$((PORT_BASE+5))"
fi
IFS=',' read -ra VLM_TAG_ARR <<< "${VLM_TAGS}"
NUM_VLMS=${#VLM_TAG_ARR[@]}

LOG_DIR="${REPO_ROOT}/benchmark/output/batch_logs/${OUTPUT_TAG}"
SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${OUTPUT_TAG}"
KEYS_FILE="${SUMMARY_DIR}/scene_keys.txt"
mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

declare -a GPU_WORKERS=()
IFS=',' read -ra GPU_ARR <<< "${GPUS}"
for gpu in "${GPU_ARR[@]}"; do
  gpu="$(echo "${gpu}" | tr -d ' ')"
  GPU_WORKERS+=("${gpu}")
done
NUM_WORKERS=${#GPU_WORKERS[@]}
if [[ "${NUM_WORKERS}" -lt 1 ]]; then
  echo "[ERR] Set GPUS=0,4,7" >&2
  exit 1
fi

export OK_TASK_DIR="${OK_TASK_DIR:-${REPO_ROOT}/ok_task}"
export OK_TASK_ONLY="${OK_TASK_ONLY:-1}"
KEYS_FILE="${SUMMARY_DIR}/scene_keys.txt"
mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

if [[ -n "${SCENE_KEYS:-}" ]]; then
  # Space- or comma-separated explicit scene list, e.g. SCENE_KEYS="scene_00129 scene_00134 ..."
  SCENE_KEYS="${SCENE_KEYS//,/ }"
  printf '%s\n' ${SCENE_KEYS} > "${KEYS_FILE}"
  mapfile -t ALL_KEYS < "${KEYS_FILE}"
  SCENE_COUNT="${#ALL_KEYS[@]}"
else
  mapfile -t ALL_KEYS < <(batch_list_keys "${PYTHON}")
  SCENE_COUNT="${MAX_SCENES}"
  if [[ "${SCENE_COUNT}" -gt "${#ALL_KEYS[@]}" ]]; then
    SCENE_COUNT="${#ALL_KEYS[@]}"
  fi
  printf '%s\n' "${ALL_KEYS[@]:0:${SCENE_COUNT}}" > "${KEYS_FILE}"
fi

echo "[INFO] OUTPUT_TAG=${OUTPUT_TAG}  mode=scene-centric (1 bootstrap/scene, ${NUM_VLMS} VLM(s) sequential)"
echo "[INFO] scenes=${SCENE_COUNT}  workers=${NUM_WORKERS}  GPUs=${GPUS}"
echo "[INFO] vlm_tags=${VLM_TAGS}"
echo "[INFO] cold_starts=${SCENE_COUNT} (not $((SCENE_COUNT * NUM_VLMS)))"
echo "[INFO] KEYS_FILE=${KEYS_FILE}"

if [[ "${START_SERVERS}" == "1" ]]; then
  PORT_BASE="${PORT_BASE}" bash "${REPO_ROOT}/benchmark/scripts/start_api_vlm_servers.sh"
fi

IFS=',' read -ra VLM_URL_ARR <<< "${VLM_URLS}"
for url in "${VLM_URL_ARR[@]}"; do
  url="$(echo "${url}" | tr -d ' ')"
  port="${url##*:}"
  curl -sf "http://127.0.0.1:${port}/health" >/dev/null || { echo "[ERR] VLM down :${port} (${url})" >&2; exit 1; }
done

BATCH_START_EPOCH=$(date +%s)
declare -a PIDS=()

for worker_id in "${!GPU_WORKERS[@]}"; do
  gpu="${GPU_WORKERS[$worker_id]}"
  echo "[INFO] spawn scene-worker ${worker_id} on GPU ${gpu}"
  (
    export OUTPUT_TAG WORKER_ID="${worker_id}" NUM_WORKERS="${NUM_WORKERS}" WORKER_GPU="${gpu}"
    export CUDA_VISIBLE_DEVICES="${gpu}" KEYS_FILE SEED_SALT SKIP_EXISTING
    export VLM_URLS VLM_TAGS PORT_BASE
    export CLOSED_LOOP FLOATING_AT_SETTLE FORWARD_DYNAMICS ACTION_RECOGNITION
    export WRIST_ROTATION WRIST_ROTATION_DEG
    export PLACEMENT_MODE="${PLACEMENT_MODE:-ee_com_xy_ground}"
    export PLACE_DIRECTION="${PLACE_DIRECTION:-right}"
    bash "${REPO_ROOT}/benchmark/scripts/run_multi_scene_vlm_worker.sh"
  ) &
  PIDS+=("$!")
done

echo "[INFO] waiting for ${NUM_WORKERS} scene workers..."
fail_workers=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "[INFO] scene-worker ${i} exited 0"
  else
    echo "[WARN] scene-worker ${i} exited non-zero"
    fail_workers=$((fail_workers + 1))
  fi
done

batch_total_sec=$(( $(date +%s) - BATCH_START_EPOCH ))

MERGED="${SUMMARY_DIR}/run_status.csv"
echo "key,exit_code,duration_sec,elapsed_sec,log_path,output_dir,finished_at,worker_id,gpu,n_models_ok" > "${MERGED}"
shopt -s nullglob
for f in "${SUMMARY_DIR}"/run_status_scene_w*.csv; do
  tail -n +2 "${f}" >> "${MERGED}" || true
done
shopt -u nullglob

"${PYTHON}" "${REPO_ROOT}/benchmark/scripts/aggregate_multi_model_results.py" \
  --output-tag "${OUTPUT_TAG}" \
  --keys-file "${KEYS_FILE}" \
  --summary-dir "${SUMMARY_DIR}"

echo ""
echo "[INFO] Scene-centric batch done in $(batch_fmt_duration "${batch_total_sec}")"
echo "[INFO] workers_failed=${fail_workers}/${NUM_WORKERS}"
echo "[INFO] Report: ${SUMMARY_DIR}/multi_model_report.txt"

if [[ "${STOP_SERVERS}" == "1" ]]; then
  bash "${REPO_ROOT}/benchmark/scripts/stop_api_vlm_servers.sh"
fi
