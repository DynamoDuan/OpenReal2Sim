#!/usr/bin/env bash
# Stop API VLM proxy servers started by start_api_vlm_servers.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PID_DIR="${PID_DIR:-${REPO_ROOT}/benchmark/output/api_vlm_pids}"

if [[ ! -d "${PID_DIR}" ]]; then
  echo "[INFO] No pid dir: ${PID_DIR}"
  exit 0
fi

for pid_file in "${PID_DIR}"/*.pid; do
  [[ -f "${pid_file}" ]] || continue
  pid="$(cat "${pid_file}")"
  name="$(basename "${pid_file}" .pid)"
  if kill -0 "${pid}" 2>/dev/null; then
    echo "[INFO] stopping ${name} (pid ${pid})"
    kill "${pid}" || true
  else
    echo "[INFO] ${name} not running (stale pid ${pid})"
  fi
  rm -f "${pid_file}"
done

echo "[INFO] done"
