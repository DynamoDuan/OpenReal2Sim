#!/usr/bin/env bash
# Start 6 cloud VLM API proxy servers (CPU-only, no GPU needed).
#
# Usage:
#   bash benchmark/scripts/start_api_vlm_servers.sh
#   PORT_BASE=5000 bash benchmark/scripts/start_api_vlm_servers.sh
#
# Keys: set env vars or put them in OpenReal2Sim/api.txt

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-/data/peiqiduan/miniconda3/envs/issaclab/bin/python}"
PORT_BASE="${PORT_BASE:-5000}"
PID_DIR="${PID_DIR:-${REPO_ROOT}/benchmark/output/api_vlm_pids}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/benchmark/output/api_vlm_logs}"
mkdir -p "${PID_DIR}" "${LOG_DIR}"

# provider:default_model  (override with MODEL_<PROVIDER>=...)
declare -a SERVERS=(
  "claude:${MODEL_CLAUDE:-claude-sonnet-4-20250514}"
  "openai:${MODEL_OPENAI:-gpt-4.1}"
  "gemini:${MODEL_GEMINI:-gemini-2.5-pro}"
  "glm:${MODEL_GLM:-glm-4.6v-flash}"
  "qwen:${MODEL_QWEN:-qwen-vl-max}"
  "kimi:${MODEL_KIMI:-moonshot-v1-8k-vision-preview}"
)

wait_for_health() {
  local port="$1"
  local tries="${2:-60}"
  local i
  for ((i=0; i<tries; i++)); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

echo "[INFO] Starting ${#SERVERS[@]} API VLM servers (base port ${PORT_BASE})"

for idx in "${!SERVERS[@]}"; do
  IFS=':' read -r provider model <<< "${SERVERS[$idx]}"
  port=$((PORT_BASE + idx))
  pid_file="${PID_DIR}/${provider}.pid"
  log_file="${LOG_DIR}/${provider}.log"

  if [[ -f "${pid_file}" ]]; then
    old_pid="$(cat "${pid_file}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
      echo "[INFO] ${provider} already running (pid ${old_pid}, port ${port})"
      continue
    fi
  fi

  echo "[INFO] launch ${provider} model=${model} port=${port}"
  nohup "${PYTHON}" -m benchmark.utils.vlm_api_server \
    --provider "${provider}" \
    --model "${model}" \
    --port "${port}" \
    > "${log_file}" 2>&1 &
  echo $! > "${pid_file}"

  if ! wait_for_health "${port}" 90; then
    echo "[ERR] ${provider} failed health check on port ${port}. See ${log_file}" >&2
    tail -20 "${log_file}" >&2 || true
    exit 1
  fi
  curl -s "http://127.0.0.1:${port}/health" | tee -a "${log_file}"
  echo ""
done

cat > "${PID_DIR}/ports.env" <<EOF
PORT_BASE=${PORT_BASE}
PORT_CLAUDE=${PORT_BASE}
PORT_OPENAI=$((PORT_BASE + 1))
PORT_GEMINI=$((PORT_BASE + 2))
PORT_GLM=$((PORT_BASE + 3))
PORT_QWEN=$((PORT_BASE + 4))
PORT_KIMI=$((PORT_BASE + 5))
EOF

echo "[INFO] All API VLM servers ready."
echo "[INFO] Ports: claude=${PORT_BASE} openai=$((PORT_BASE+1)) gemini=$((PORT_BASE+2)) glm=$((PORT_BASE+3)) qwen=$((PORT_BASE+4)) kimi=$((PORT_BASE+5))"
echo "[INFO] PIDs/logs: ${PID_DIR} / ${LOG_DIR}"
