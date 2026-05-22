#!/usr/bin/env bash
set -uo pipefail
IDS_FILE="/app/backup_rerun_ids.txt"
LOG_DIR="/home/junsookim/backup_logs"
SIM_SCRIPT="/app/openreal2sim/simulation/isaaclab/demo/sim_heuristic_manip.py"
mkdir -p "${LOG_DIR}"

# --- Configurable knobs --------------------------------------------------
# Soft timeout in seconds — SIGTERM at this point.
SOFT_TIMEOUT="${SOFT_TIMEOUT:-900}"
# Grace before SIGKILL after soft timeout.
KILL_GRACE="${KILL_GRACE:-30}"
# Refuse to start the next scene if free disk (GB) falls below this.
MIN_FREE_GB="${MIN_FREE_GB:-30}"
# Max time to wait for disk to recover before bailing out (sec).
DISK_WAIT_MAX="${DISK_WAIT_MAX:-3600}"
# Sleep between disk-recovery polls (sec).
DISK_POLL_SEC="${DISK_POLL_SEC:-30}"

export ACCEPT_EULA=Y
export PYTHONPATH="/app:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd /app

# --- Orphan guard (lockfile-based) ----------------------------------------
# If a previous instance of this script is already running in the container,
# refuse to start so two batches don't fight over GPUs and disk.
LOCKFILE="/tmp/backup_rerun.lock"
if [[ -f "${LOCKFILE}" ]]; then
  OLD_PID=$(cat "${LOCKFILE}" 2>/dev/null)
  if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "[FATAL] Another instance is already running: PID=${OLD_PID}"
    echo "[FATAL] Kill it first:  docker exec <container> kill -9 ${OLD_PID}"
    exit 2
  fi
  echo "[WARN] Stale lockfile found (PID=${OLD_PID} gone) — removing"
fi
echo $$ > "${LOCKFILE}"
trap 'rm -f "${LOCKFILE}"' EXIT

# --- Helpers --------------------------------------------------------------
free_gb() {
  df -BG /app/outputs 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4+0}'
}

wait_for_disk() {
  local need="${MIN_FREE_GB}"
  local waited=0
  while :; do
    local g; g=$(free_gb)
    if (( g >= need )); then return 0; fi
    if (( waited >= DISK_WAIT_MAX )); then
      echo "[FATAL] disk did not recover to ${need}G after ${DISK_WAIT_MAX}s (last=${g}G) — aborting"
      return 1
    fi
    echo "[WAIT] free=${g}G < ${need}G; sleeping ${DISK_POLL_SEC}s (waited ${waited}s)"
    sleep "${DISK_POLL_SEC}"
    waited=$(( waited + DISK_POLL_SEC ))
  done
}

prune_intermediates() {
  local key="$1"
  rm -rf "/app/outputs/${key}/demos_debug" "/app/outputs/${key}/videos_debug"
}

# Run one scene under setsid so we can kill the whole process group on hang.
# Isaac Sim children sometimes swallow SIGTERM; SIGKILL on the negative PGID
# guarantees they die.
run_one_scene() {
  local key="$1"
  local log="$2"
  local rc=0

  # setsid: child becomes its own session/process group leader.
  # We capture its PID, send SIGTERM after SOFT_TIMEOUT, then SIGKILL after grace.
  setsid python3 "${SIM_SCRIPT}" --key "${key}" --skip-placement --headless \
    >"${log}" 2>&1 <<<"${EULA_INPUT}" &
  local pid=$!

  # Watcher subshell that escalates if the sim hangs.
  (
    local elapsed=0
    while kill -0 "${pid}" 2>/dev/null; do
      sleep 5
      elapsed=$(( elapsed + 5 ))
      if (( elapsed == SOFT_TIMEOUT )); then
        echo "[WARN] ${key}: SOFT_TIMEOUT ${SOFT_TIMEOUT}s — sending SIGTERM to PGID ${pid}" >&2
        kill -TERM -- -"${pid}" 2>/dev/null || true
      elif (( elapsed >= SOFT_TIMEOUT + KILL_GRACE )); then
        echo "[WARN] ${key}: HARD KILL — sending SIGKILL to PGID ${pid}" >&2
        kill -KILL -- -"${pid}" 2>/dev/null || true
        break
      fi
    done
  ) &
  local watcher=$!

  wait "${pid}" 2>/dev/null
  rc=$?
  # Reap watcher
  kill -KILL "${watcher}" 2>/dev/null || true
  wait "${watcher}" 2>/dev/null || true
  # Belt-and-suspenders: nuke anything left in the group
  kill -KILL -- -"${pid}" 2>/dev/null || true
  return $rc
}

# --- Main loop ------------------------------------------------------------
n_total=$(wc -l < "${IDS_FILE}")
n_done=0; n_ok=0; n_fail=0
start_ts=$(date +%s)
echo "[INFO] $(date)  backup rerun starting: ${n_total} keys (soft=${SOFT_TIMEOUT}s, grace=${KILL_GRACE}s, min_free=${MIN_FREE_GB}G)"

EULA_INPUT=$(printf 'Yes\n%.0s' {1..50})

while IFS= read -r key; do
  [[ -z "${key}" ]] && continue
  n_done=$((n_done + 1))
  log="${LOG_DIR}/${key}.log"
  echo "==== [${n_done}/${n_total}] ${key} ===="

  # Disk gate before each scene.
  if ! wait_for_disk; then
    echo "[FATAL] aborting batch at ${key} due to disk pressure"
    break
  fi

  run_one_scene "${key}" "${log}"
  rc=$?
  if [[ $rc -eq 0 ]]; then
    n_ok=$((n_ok + 1)); echo "[OK]   ${key}"
  else
    n_fail=$((n_fail + 1)); echo "[FAIL rc=${rc}] ${key} → ${log}"
  fi

  # Free intermediates immediately, even on failure
  prune_intermediates "${key}"

  elapsed=$(( $(date +%s) - start_ts ))
  per=$(( elapsed / n_done ))
  eta=$(( (n_total - n_done) * per ))
  df_free=$(free_gb)
  echo "[STAT] done=${n_done}/${n_total} ok=${n_ok} fail=${n_fail} avg=${per}s eta=${eta}s free=${df_free}G"
done < "${IDS_FILE}"

echo "[DONE] ok=${n_ok} fail=${n_fail} total=${n_total}  at $(date)"
