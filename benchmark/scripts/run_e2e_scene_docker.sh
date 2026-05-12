#!/usr/bin/env bash
# End-to-end benchmark in the IsaacLab Docker image (GPU required).
#
# Usage (from repo root):
#   bash benchmark/scripts/run_e2e_scene_docker.sh scene_00150
#
# Optional: extra ``run_benchmark.py`` arguments. If unset, defaults to
# ``--continue-after-placement-failure`` so template/smoke runs finish Phase 2.
# For strict placement (exit non-zero on failed place), run:
#   RUN_BENCHMARK_EXTRA= bash benchmark/scripts/run_e2e_scene_docker.sh scene_00150
#
# Requires Docker + NVIDIA runtime, OpenReal2Sim assets, and isaaclab:dev image.

set -euo pipefail

KEY="${1:-scene_00150}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE="${VLM_ROOT}/docker/compose.yml"

OPENREAL2SIM_ROOT="${OPENREAL2SIM_ROOT:-/data/openreal2sim/junsoo/OpenReal2Sim}"
OUTPUT_TAG="${OUTPUT_TAG:-e2e_$(date +%Y%m%d_%H%M%S)}"
# Default: run floating VQA after placement failure (smoke / template runs). Override with RUN_BENCHMARK_EXTRA="".
RUN_BENCHMARK_EXTRA="${RUN_BENCHMARK_EXTRA:---continue-after-placement-failure}"
LOG_DIR="${VLM_ROOT}/benchmark/output"
mkdir -p "${LOG_DIR}/torch_extensions" "${LOG_DIR}/mplconfig" "${LOG_DIR}/ovcache" "${LOG_DIR}/h5py" "${LOG_DIR}/warpcache"
chmod 777 "${LOG_DIR}/warpcache" "${LOG_DIR}/h5py" 2>/dev/null || true
chmod -R a+rX,u+w "${LOG_DIR}/h5py" 2>/dev/null || true

export HOST_UID="${HOST_UID:-$(id -u)}"
export HOST_GID="${HOST_GID:-$(id -g)}"

docker compose -f "${COMPOSE}" run --rm -T \
  -e ACCEPT_EULA=Y \
  -e PRIVACY_CONSENT=N \
  -e OPENREAL2SIM_SKIP_EXECUTION_VIDEO="${OPENREAL2SIM_SKIP_EXECUTION_VIDEO:-1}" \
  -e RUN_BENCHMARK_EXTRA="${RUN_BENCHMARK_EXTRA}" \
  -v "${OPENREAL2SIM_ROOT}:/home/peiqiduan/OpenReal2Sim:ro" \
  -v "${OPENREAL2SIM_ROOT}/tasks:/app/tasks:ro" \
  -v "${OPENREAL2SIM_ROOT}/outputs:/app/outputs:ro" \
  -v "${LOG_DIR}/torch_extensions:/tmp/torch_extensions" \
  -v "${LOG_DIR}/mplconfig:/tmp/mplconfig" \
  -v "${LOG_DIR}/ovcache:/tmp/.cache/ov" \
  -v "${LOG_DIR}/warpcache:/tmp/.cache/warp" \
  -v "${LOG_DIR}/h5py:/app/h5py" \
  isaaclab bash -lc 'set -e
    pip install -q --no-deps --target /tmp/warp_compat warp-lang==1.7.2
    export PYTHONPATH=/tmp/warp_compat:/app/benchmark/sim_env:/app:/app/openreal2sim/simulation/isaaclab/demo:/app/third_party/IsaacLab/source/isaaclab:${PYTHONPATH:-}
    export TORCH_EXTENSIONS_DIR=/tmp/torch_extensions
    export MPLCONFIGDIR=/tmp/mplconfig
    export OPENREAL2SIM_FRANKA_USD_PATH=/app/benchmark/output/isaac_assets/IsaacLab/Robots/FrankaEmika/panda_instanceable.usd
    mkdir -p /tmp/torch_extensions /tmp/mplconfig /tmp/.cache/ov
    # Kit may still prompt for the Omniverse EULA on stdin when the image entrypoint is bash.
    # Pipe a few affirmative lines for non-interactive CI/e2e runs.
    # shellcheck disable=SC2086
    yes Yes | head -n 50 | python3 /app/benchmark/run_benchmark.py --task simple_pick_place --key "'"${KEY}"'" --output-tag "'"${OUTPUT_TAG}"'" --device cuda:0 ${RUN_BENCHMARK_EXTRA}
  '
