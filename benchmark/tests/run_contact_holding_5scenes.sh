#!/usr/bin/env bash
# Run benchmark on 5 scenes with closed-loop placement, against the local VLM.
# Captures per-scene grasp/holding/placement state plus a summary table.
#
# Requirements:
#   - VLM server reachable at $VLM (default http://localhost:5000)
#   - The issaclab conda env exists; this script invokes its python directly.
#
# Usage:
#   bash benchmark/tests/run_contact_holding_5scenes.sh
#   TAG=mytag bash benchmark/tests/run_contact_holding_5scenes.sh
#   SCENES="scene_00129 scene_00134" bash benchmark/tests/run_contact_holding_5scenes.sh

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
VLM="${VLM:-http://localhost:5000}"
TAG="${TAG:-contact_check_$(date +%H%M%S)}"
SCENES="${SCENES:-scene_00129 scene_00134 scene_00140 scene_00150 scene_00166}"
PER_SCENE_TIMEOUT="${PER_SCENE_TIMEOUT:-900}"   # 15 min ceiling per scene

LOG_DIR="${LOG_DIR:-/tmp/bench5}"
mkdir -p "${LOG_DIR}"

# IsaacLab editable installs in this conda env point at a stale path
# (/data/peiqiduan/pi-I-main/...), so override PYTHONPATH explicitly.
export PYTHONPATH="${REPO}/benchmark/sim_env:${REPO}:${REPO}/third_party/IsaacLab/source/isaaclab:${REPO}/third_party/IsaacLab/source/isaaclab_assets:${REPO}/third_party/IsaacLab/source/isaaclab_tasks:${REPO}/third_party/IsaacLab/source/isaaclab_mimic:${REPO}/third_party/IsaacLab/source/isaaclab_rl"
export PYTHONUNBUFFERED=1

cd "${REPO}"

echo "=================================================="
echo "  Repo     : ${REPO}"
echo "  Python   : ${PYTHON}"
echo "  VLM      : ${VLM}"
echo "  Tag      : ${TAG}"
echo "  Scenes   : ${SCENES}"
echo "  Log dir  : ${LOG_DIR}"
echo "  Per-scene timeout : ${PER_SCENE_TIMEOUT}s"
echo "=================================================="

# Sanity: VLM reachable?
if curl -sf "${VLM}/health" -o /dev/null; then
    echo "[OK] VLM reachable at ${VLM}"
else
    echo "[WARN] VLM not responding at ${VLM} — benchmark will hit fallbacks."
fi

for KEY in ${SCENES}; do
    if [ ! -f "${REPO}/tasks/${KEY}/task.json" ]; then
        echo "[SKIP] ${KEY}: tasks/${KEY}/task.json missing"
        continue
    fi
    echo ""
    echo "==================== ${KEY} ===================="
    LOG="${LOG_DIR}/${KEY}.log"
    START=$(date +%s)

    timeout "${PER_SCENE_TIMEOUT}" "${PYTHON}" -u benchmark/run_benchmark.py \
        --key "${KEY}" \
        --vlm-url "${VLM}" \
        --output-tag "${TAG}" \
        --closed-loop-placement \
        --floating-at-settle \
        >"${LOG}" 2>&1
    RC=$?
    ELAPSED=$(($(date +%s) - START))

    RESULTS="${REPO}/benchmark/output/${KEY}_${TAG}/${KEY}_results.json"
    HOLDING_TRUE=$(grep -c "post-grasp:.*holding=True"  "${LOG}" 2>/dev/null || true)
    HOLDING_FALSE=$(grep -c "post-grasp:.*holding=False" "${LOG}" 2>/dev/null || true)
    PRE_PLACE_HOLD=$(grep "Pre-place hold check" "${LOG}" 2>/dev/null | tail -1 || true)
    CL_HOLD_TRUE=$(grep -c "couple_while_moving.*True\|_verifier_holding.*True" "${LOG}" 2>/dev/null || true)
    CRASHED=$(grep -c "^Traceback" "${LOG}" 2>/dev/null || true)
    ZLIFT=$(grep "object z-lift" "${LOG}" 2>/dev/null | tail -1 || true)

    printf "  rc=%-3s  elapsed=%ss\n" "${RC}" "${ELAPSED}"
    printf "  post-grasp holding=True : %s\n" "${HOLDING_TRUE}"
    printf "  post-grasp holding=False: %s\n" "${HOLDING_FALSE}"
    [ -n "${PRE_PLACE_HOLD}" ] && printf "  %s\n" "$(echo ${PRE_PLACE_HOLD} | xargs)"
    [ -n "${ZLIFT}" ]          && printf "  %s\n" "$(echo ${ZLIFT} | xargs)"
    printf "  crashes (Traceback)     : %s\n" "${CRASHED}"
    if [ -f "${RESULTS}" ]; then
        echo "  results.json: ${RESULTS}"
    else
        echo "  results.json: MISSING (run incomplete or aborted)"
    fi
done

echo ""
echo "==================== Summary ===================="
printf "%-15s | %-6s | %-7s | %-8s | %s\n" "scene" "grasp" "hold_T" "hold_F" "result"
printf -- "----------------|--------|---------|----------|--------\n"
for KEY in ${SCENES}; do
    LOG="${LOG_DIR}/${KEY}.log"
    if [ ! -f "${LOG}" ]; then continue; fi
    RESULTS="${REPO}/benchmark/output/${KEY}_${TAG}/${KEY}_results.json"
    GRASP_OK=$(grep -c "Grasp verified"           "${LOG}" 2>/dev/null || true)
    HOLD_T=$(grep -c "post-grasp:.*holding=True"  "${LOG}" 2>/dev/null || true)
    HOLD_F=$(grep -c "post-grasp:.*holding=False" "${LOG}" 2>/dev/null || true)
    [ -f "${RESULTS}" ] && STATUS=done || STATUS=incomplete
    printf "%-15s | %-6s | %-7s | %-8s | %s\n" "${KEY}" "${GRASP_OK}" "${HOLD_T}" "${HOLD_F}" "${STATUS}"
done

echo ""
echo "Logs:    ${LOG_DIR}/<scene>.log"
echo "Outputs: ${REPO}/benchmark/output/<scene>_${TAG}/"
