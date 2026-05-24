#!/usr/bin/env bash
# Show combined progress for a parallel or sequential batch.
#
# Usage:
#   bash benchmark/scripts/show_batch_progress.sh <OUTPUT_TAG>
#   watch -n 10 bash benchmark/scripts/show_batch_progress.sh exp_v1

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${REPO_ROOT}/benchmark/scripts/batch_common.sh"

TAG="${1:?Usage: show_batch_progress.sh <OUTPUT_TAG>}"
SUMMARY_DIR="${REPO_ROOT}/benchmark/output/batch_summary/${TAG}"
PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"

if [[ ! -d "${SUMMARY_DIR}" ]]; then
  echo "[ERR] not found: ${SUMMARY_DIR}" >&2
  exit 1
fi

export OK_TASK_DIR="${OK_TASK_DIR:-${REPO_ROOT}/ok_task}"
TOTAL_KEYS=$(batch_list_keys "${PYTHON}" | wc -l)

echo "=== Batch progress: ${TAG} ==="
echo "time: $(date '+%Y-%m-%d %H:%M:%S')"
batch_show_combined_progress "${SUMMARY_DIR}" "${TOTAL_KEYS}"

shopt -s nullglob
workers=( "${SUMMARY_DIR}"/progress_w*.log )
if [[ ${#workers[@]} -eq 0 && -f "${SUMMARY_DIR}/progress.log" ]]; then
  workers=( "${SUMMARY_DIR}/progress.log" )
fi

for pf in "${workers[@]}"; do
  echo ""
  echo "===== ${pf} (last 6 lines) ====="
  tail -6 "${pf}" || true
done
shopt -u nullglob

if [[ -f "${SUMMARY_DIR}/run_status.csv" ]]; then
  done=$(tail -n +2 "${SUMMARY_DIR}/run_status.csv" | wc -l)
  ok=$(awk -F, 'NR>1 && $2==0 {c++} END{print c+0}' "${SUMMARY_DIR}/run_status.csv")
  fail=$(awk -F, 'NR>1 && $2!=0 {c++} END{print c+0}' "${SUMMARY_DIR}/run_status.csv")
  echo ""
  echo "merged run_status.csv: done=${done}/${TOTAL_KEYS} ok=${ok} fail=${fail}"
fi
