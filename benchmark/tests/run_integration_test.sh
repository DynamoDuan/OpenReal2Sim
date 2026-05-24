#!/bin/bash
# Integration test: run one full benchmark episode in the issaclab conda env.
#
# Usage:
#   bash tests/run_integration_test.sh [KEY] [EXTRA_ARGS...]
#
# Examples:
#   bash tests/run_integration_test.sh
#   bash tests/run_integration_test.sh scene_00129
#   bash tests/run_integration_test.sh video_00210 --action-recognition
#   bash tests/run_integration_test.sh video_00210 --floating-at-settle
#
# Requirements:
#   - conda env "issaclab" exists
#   - a VLM server is running at $VLM_URL (default http://localhost:5000)
#   - the task key exists under tasks/<KEY>/task.json

set -euo pipefail

CONDA_ENV="issaclab"
KEY="${1:-scene_00129}"
shift 2>/dev/null || true          # remaining args passed to run_benchmark.py
VLM_URL="${VLM_URL:-http://localhost:5000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="$(dirname "$BENCHMARK_DIR")"
LOG_DIR="$BENCHMARK_DIR/output/integration_test_${KEY}"

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/test.log"

echo "=================================================="
echo "  Integration test"
echo "  key        : $KEY"
echo "  vlm_url    : $VLM_URL"
echo "  log        : $LOG"
echo "=================================================="

# ── activate conda env ───────────────────────────────────────────────────────
# shellcheck disable=SC1091
CONDA_BASE="$(conda info --base 2>/dev/null || echo /data/peiqiduan/miniconda3)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
echo "[OK] conda env: $CONDA_ENV (python=$(python --version 2>&1))"

# ── check task exists ────────────────────────────────────────────────────────
TASK_JSON="$PROJECT_ROOT/tasks/$KEY/task.json"
if [[ ! -f "$TASK_JSON" ]]; then
    echo "[ERROR] task.json not found: $TASK_JSON"
    exit 1
fi
echo "[OK] task.json found: $TASK_JSON"

# ── check VLM server ─────────────────────────────────────────────────────────
if curl -sf "$VLM_URL/health" -o /dev/null 2>/dev/null; then
    echo "[OK] VLM server reachable at $VLM_URL"
else
    echo "[WARN] VLM server not responding at $VLM_URL — benchmark will fail on VLM calls"
fi

# ── run benchmark ────────────────────────────────────────────────────────────
echo ""
echo "Running benchmark (output → $LOG_DIR) ..."
cd "$PROJECT_ROOT"

python benchmark/run_benchmark.py \
    --key "$KEY" \
    --vlm-url "$VLM_URL" \
    --output-tag "integration_test" \
    --floating-at-settle \
    "$@" \
    2>&1 | tee "$LOG"

EXIT_CODE="${PIPESTATUS[0]}"

# ── check results ────────────────────────────────────────────────────────────
echo ""
echo "=================================================="
RESULTS="$BENCHMARK_DIR/output/${KEY}_integration_test/${KEY}_results.json"
if [[ -f "$RESULTS" ]]; then
    echo "[PASS] results.json written: $RESULTS"
    python - <<EOF
import json, sys
with open("$RESULTS") as f:
    d = json.load(f)
qs = d.get("question_history", [])
print(f"  questions answered : {len(qs)}")
for q in qs:
    qt = q.get("question_type","?")
    ok = q.get("correct")
    print(f"    {qt}: {'✓' if ok else '✗' if ok is False else '?'}")
EOF
else
    echo "[FAIL] results.json not found (run may have crashed)"
fi
echo "=================================================="
exit "$EXIT_CODE"
