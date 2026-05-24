#!/usr/bin/env bash
# Shared helpers for ok_task benchmark batch runners.

batch_fmt_duration() {
  local sec="${1:-0}"
  sec=${sec%.*}
  if [[ "${sec}" -lt 60 ]]; then
    printf '%ss' "${sec}"
  elif [[ "${sec}" -lt 3600 ]]; then
    printf '%dm %02ds' $((sec / 60)) $((sec % 60))
  else
    printf '%dh %02dm %02ds' $((sec / 3600)) $(((sec % 3600) / 60)) $((sec % 60))
  fi
}

batch_list_keys() {
  local python_bin="${1:?python}"
  "${python_bin}" - <<'PY'
import json
from pathlib import Path

ok_task = Path(__import__("os").environ.get("OK_TASK_DIR", "/home/peiqiduan/OpenReal2Sim/ok_task"))
keys = []
for child in sorted(ok_task.iterdir()):
    if not child.is_dir():
        continue
    tj = child / "task.json"
    if not tj.exists():
        continue
    data = json.loads(tj.read_text())
    ref = data.get("reference_trajectory") or []
    if not ref:
        continue
    r0 = ref[0]
    if not r0.get("grasp_pose") or not r0.get("pregrasp_pose"):
        continue
    keys.append(child.name)
print("\n".join(keys))
PY
}

batch_build_args() {
  BENCH_ARGS=(
    --headless
    --enable_cameras
    --device "${DEVICE:-cuda:0}"
    --vlm-url "${VLM_URL:-http://localhost:5000}"
    --output-tag "${OUTPUT_TAG}"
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
  if [[ "${TASK_COMPLETION:-1}" == "1" ]]; then
    BENCH_ARGS+=(--task-completion)
  fi
}

batch_write_progress() {
  local phase="$1"
  local idx="$2"
  local total="$3"
  local key="$4"
  local ran="$5"
  local succeeded="$6"
  local failed="$7"
  local skipped="$8"
  local task_sec="${9:-0}"
  local elapsed_sec="${10:-0}"
  local eta_sec="${11:-0}"
  local worker_id="${12:-0}"
  local gpu="${13:-}"

  local now pct=0
  now="$(date '+%Y-%m-%d %H:%M:%S')"
  if [[ "${total}" -gt 0 ]]; then
    pct=$((idx * 100 / total))
  fi

  {
    echo "=== ${now} | worker ${worker_id} gpu ${gpu} | ${phase} ==="
    echo "progress: ${idx}/${total} (${pct}%)"
    echo "current:  ${key:-n/a}"
    echo "ran: ${ran} | ok: ${succeeded} | fail: ${failed} | skip: ${skipped}"
    echo "last_task: $(batch_fmt_duration "${task_sec}") | elapsed: $(batch_fmt_duration "${elapsed_sec}") | eta: $(batch_fmt_duration "${eta_sec}")"
    echo ""
  } >> "${PROGRESS_LOG}"

  cat > "${PROGRESS_JSON}" <<EOF
{
  "updated_at": "${now}",
  "worker_id": ${worker_id},
  "gpu": "${gpu}",
  "phase": "${phase}",
  "index": ${idx},
  "total": ${total},
  "percent": ${pct},
  "current_key": "${key:-}",
  "ran": ${ran},
  "succeeded": ${succeeded},
  "failed": ${failed},
  "skipped": ${skipped},
  "last_task_sec": ${task_sec},
  "elapsed_sec": ${elapsed_sec},
  "eta_sec": ${eta_sec},
  "output_tag": "${OUTPUT_TAG}"
}
EOF
}

batch_merge_status_csvs() {
  local summary_dir="$1"
  local out_csv="${summary_dir}/run_status.csv"
  echo "key,exit_code,duration_sec,elapsed_sec,log_path,output_dir,finished_at,worker_id,gpu" > "${out_csv}"
  shopt -s nullglob
  for f in "${summary_dir}"/run_status_w*.csv; do
    tail -n +2 "${f}" >> "${out_csv}" || true
  done
  shopt -u nullglob
}

batch_show_combined_progress() {
  local summary_dir="$1"
  local total_keys="${2:-0}"
  shopt -s nullglob
  local done=0 ok=0 fail=0
  for f in "${summary_dir}"/run_status_w*.csv; do
    while IFS=, read -r key ec _rest; do
      [[ "${key}" == "key" ]] && continue
      done=$((done + 1))
      if [[ "${ec}" == "0" ]]; then ok=$((ok + 1)); else fail=$((fail + 1)); fi
    done < "${f}"
  done
  if [[ -f "${summary_dir}/run_status.csv" ]]; then
    done=0 ok=0 fail=0
    while IFS=, read -r key ec _rest; do
      [[ "${key}" == "key" ]] && continue
      done=$((done + 1))
      if [[ "${ec}" == "0" ]]; then ok=$((ok + 1)); else fail=$((fail + 1)); fi
    done < "${summary_dir}/run_status.csv"
  fi
  echo "[PROGRESS] completed=${done}/${total_keys} ok=${ok} fail=${fail}"
  for pf in "${summary_dir}"/progress_w*.log; do
    echo "--- tail ${pf} ---"
    tail -3 "${pf}" || true
  done
  shopt -u nullglob
}
