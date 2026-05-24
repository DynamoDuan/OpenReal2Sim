#!/usr/bin/env bash
# Real-time dashboard for multi-model benchmark (6 VLMs × N scenes).
#
# Usage:
#   bash benchmark/scripts/show_multi_model_progress.sh multi_vlm_v1
#   watch -n 5 bash benchmark/scripts/show_multi_model_progress.sh multi_vlm_v1
#   watch -n 5 'bash benchmark/scripts/show_multi_model_progress.sh multi_vlm_v1'

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

TAG="${1:-multi_vlm_v1}"
INTERVAL="${INTERVAL:-0}"
SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${TAG}"
LOG_DIR="${REPO_ROOT}/benchmark/output/batch_logs/${TAG}"
VLM_TAGS=(claude openai gemini glm qwen kimi)

if [[ ! -d "${SUMMARY_DIR}" ]]; then
  echo "[ERR] summary dir not found: ${SUMMARY_DIR}" >&2
  exit 1
fi

_total_scenes() {
  if [[ -f "${SUMMARY_DIR}/scene_keys.txt" ]]; then
    wc -l < "${SUMMARY_DIR}/scene_keys.txt" | tr -d ' '
  else
    echo "?"
  fi
}

_print_dashboard() {
  local total_scenes
  total_scenes=$(_total_scenes)
  local target_total=$(( total_scenes * ${#VLM_TAGS[@]} ))

  clear 2>/dev/null || true
  echo "╔══════════════════════════════════════════════════════════════════════╗"
  echo "║  Multi-Model Benchmark Monitor                                       ║"
  echo "╚══════════════════════════════════════════════════════════════════════╝"
  echo "tag: ${TAG}   time: $(date '+%Y-%m-%d %H:%M:%S')   scenes: ${total_scenes}   target runs: ${target_total}"
  if [[ -f "${SUMMARY_DIR}/run_status_scene_w0.csv" ]] || pgrep -af "run_multi_vlm_benchmark.py.*${TAG}" >/dev/null 2>&1; then
    echo "mode: scene-centric (1 Isaac bootstrap/scene, 6 VLMs sequential)"
  else
    echo "mode: model-sharded (legacy)"
  fi
  echo ""

  # ── GPU ──────────────────────────────────────────────────────────────────
  echo "── GPU (all cards) ──"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader \
      | awk -F', ' '{printf "  GPU %s  util=%4s  mem=%s / %s\n", $1, $2, $3, $4}'
  else
    echo "  nvidia-smi not available"
  fi
  echo ""

  # ── Active Isaac processes ───────────────────────────────────────────────
  echo "── Active Isaac jobs ──"
  local n_active=0
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    local pid key tag elapsed=""
    pid=$(echo "${line}" | awk '{print $1}')
    key=$(echo "${line}" | sed -n 's/.*--key \([^ ]*\).*/\1/p')
    if echo "${line}" | grep -q "run_multi_vlm_benchmark"; then
      tag="x6 models"
    else
      tag=$(echo "${line}" | sed -n 's/.*--vlm-tag \([^ ]*\).*/\1/p')
    fi
    elapsed=$(ps -o etime= -p "${pid}" 2>/dev/null | xargs)
    printf "  %-10s %-14s pid=%-8s elapsed=%s\n" "${tag}" "${key}" "${pid}" "${elapsed:-?}"
    n_active=$((n_active + 1))
  done < <((pgrep -af "run_multi_vlm_benchmark.py.*${TAG}" 2>/dev/null; pgrep -af "run_benchmark.py.*${TAG}" 2>/dev/null) | grep -v "show_multi_model" || true)
  if [[ "${n_active}" -eq 0 ]]; then
    echo "  (none — batch may be done or not started)"
  else
    echo "  total active: ${n_active}"
  fi
  echo ""

  # ── Per-model summary ────────────────────────────────────────────────────
  echo "── Per-model progress ──"
  printf "  %-8s %6s %6s %6s %6s  current / last\n" "model" "done" "ok" "fail" "skip"
  local grand_done=0 grand_ok=0 grand_fail=0

  for vlm in "${VLM_TAGS[@]}"; do
    local done=0 ok=0 fail=0 skip=0
    local current="" last_line=""

    # Count finished results from output dirs (works for scene-centric + legacy)
    if [[ -f "${SUMMARY_DIR}/scene_keys.txt" ]]; then
      while IFS= read -r skey; do
        [[ -z "${skey}" ]] && continue
        local rj="${REPO_ROOT}/benchmark/output/${skey}_${TAG}_${vlm}/${skey}_results.json"
        if [[ -f "${rj}" ]]; then
          done=$((done + 1))
          ok=$((ok + 1))
          last_line="${skey} ok"
        fi
      done < "${SUMMARY_DIR}/scene_keys.txt"
    fi

    # Legacy per-model worker CSV
    shopt -s nullglob
    for f in "${SUMMARY_DIR}/run_status_${vlm}_w"*.csv; do
      while IFS=, read -r key ec _rest; do
        [[ "${key}" == "key" ]] && continue
        done=$((done + 1))
        if [[ "${ec}" == "0" ]]; then ok=$((ok + 1)); else fail=$((fail + 1)); fi
        last_line="${key} exit=${ec}"
      done < "${f}"
    done
    shopt -u nullglob

    shopt -s nullglob
    for pf in "${SUMMARY_DIR}"/progress_"${vlm}"_w*.log "${SUMMARY_DIR}"/progress_scene_w*.log; do
      current=$(grep "^current:" "${pf}" 2>/dev/null | tail -1 | sed 's/current:[[:space:]]*//')
    done
    shopt -u nullglob

    grand_done=$((grand_done + done))
    grand_ok=$((grand_ok + ok))
    grand_fail=$((grand_fail + fail))

    local status_note="${current:-idle}"
    if [[ -n "${last_line}" && "${current}" == "${last_line%% exit=*}" ]]; then
      status_note="${current} (last: ${last_line})"
    fi
    printf "  %-8s %6d %6d %6d %6d  %s\n" "${vlm}" "${done}" "${ok}" "${fail}" "${skip}" "${status_note}"
  done

  echo ""
  echo "  TOTAL finished: ${grand_done}/${target_total}   ok=${grand_ok}   fail=${grand_fail}"
  echo ""

  # ── API VLM servers ──
  echo "── API VLM proxies ──"
  local port_base="${PORT_BASE:-5010}"
  for i in "${!VLM_TAGS[@]}"; do
    local port=$((port_base + i))
    local vlm="${VLM_TAGS[$i]}"
    if curl -sf --max-time 1 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      local model
      model=$(curl -sf --max-time 1 "http://127.0.0.1:${port}/health" 2>/dev/null | sed -n 's/.*"model":"\([^"]*\)".*/\1/p')
      echo "  :${port} ${vlm}  OK  (${model:-?})"
    else
      echo "  :${port} ${vlm}  DOWN"
    fi
  done
  echo ""

  echo "── Scene workers ──"
  shopt -s nullglob
  for pf in "${SUMMARY_DIR}"/progress_scene_w*.log; do
    echo "  $(basename "${pf}"):"
    tail -2 "${pf}" 2>/dev/null | sed 's/^/    /'
  done
  shopt -u nullglob
  echo ""

  # ── Recent worker events ──
  echo "── Recent events ──"
  shopt -s nullglob
  for wf in "${LOG_DIR}"/worker_scene_w*_gpu*.log; do
    echo "  [$(basename "${wf}")]"
    tail -2 "${wf}" 2>/dev/null | sed 's/^/    /'
  done
  for vlm in "${VLM_TAGS[@]}"; do
    for wf in "${LOG_DIR}"/worker_${vlm}_w*_gpu*.log; do
      [[ -f "${wf}" ]] || continue
      echo "  [$(basename "${wf}")]"
      tail -2 "${wf}" 2>/dev/null | sed 's/^/    /'
    done
  done
  shopt -u nullglob
  echo ""
  echo "Refresh: watch -n 5 bash benchmark/scripts/show_multi_model_progress.sh ${TAG}"
}

if [[ "${INTERVAL}" -gt 0 ]]; then
  while true; do
    _print_dashboard
    sleep "${INTERVAL}"
  done
else
  _print_dashboard
fi
