#!/bin/bash
# Visual test for the Q4 rotation MCQ arc drawing in Isaac Lab.
# Runs 2-3 scenes that have wrist-rotation moves, saves annotated images.
#
# Usage:
#   bash benchmark/tests/run_rotation_mcq_visual_test.sh
#   bash benchmark/tests/run_rotation_mcq_visual_test.sh --key scene_00129
#
# Output images are saved to benchmark/output/<key>_rot_mcq_test/
# Look for: action_recognition_*_rot.png   ← the arc MCQ images

set -euo pipefail

CONDA_ENV="issaclab"
VLM_URL="${VLM_URL:-http://localhost:5000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

# Default keys known to have rotation substeps
KEYS=("scene_00129" "scene_00134" "scene_00140")

# Override key if provided
if [[ "${1:-}" == "--key" && -n "${2:-}" ]]; then
    KEYS=("$2")
fi

CONDA_BASE="$(conda info --base 2>/dev/null || echo /data/peiqiduan/miniconda3)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
echo "[OK] conda env: $CONDA_ENV  python=$(python --version 2>&1)"

cd "$PROJECT_ROOT"

# Unit tests first (no Isaac Lab needed, fast)
echo ""
echo "=== Running unit tests for rotation MCQ ==="
python -m pytest benchmark/tests/test_rotation_mcq.py -v --tb=short 2>&1
echo ""

# Save visual outputs from the mock (no Isaac Lab needed)
echo "=== Saving mock visual outputs to /tmp/rotation_mcq_visual/ ==="
python -m pytest benchmark/tests/test_rotation_mcq.py::test_save_visual_outputs -v -s 2>&1
echo ""
echo "  Mock images: /tmp/rotation_mcq_visual/*.png"
echo "  (Check: arcs visible, CW goes CW on screen, CCW goes CCW)"
echo ""

# Full Isaac Lab runs
for KEY in "${KEYS[@]}"; do
    echo "========== $KEY (Isaac Lab) =========="
    TAG="${KEY}_rot_mcq_test"
    python benchmark/run_benchmark.py \
        --key "$KEY" \
        --vlm-url "$VLM_URL" \
        --output-tag "rot_mcq_test" \
        --wrist-rotation \
        --wrist-rotation-delta 45 \
        --floating-at-settle \
        2>&1 | grep -E "action_recognition|rot\.|CW|CCW|WARN|ERROR|Saved|saved|mcq" || true
    echo "  Output dir: benchmark/output/${TAG}/"
    echo "  Look for: action_recognition_*_rot.png"
    echo ""
done

echo "=== Done ==="
echo ""
echo "Visual checklist:"
echo "  1. /tmp/rotation_mcq_visual/ — mock arcs: visible, correct CW/CCW"
echo "  2. benchmark/output/*/action_recognition_*_rot.png — real sim arcs"
echo "     - Arc must be a thick visible colored curve (~120° sweep)"
echo "     - CW label option must sweep clockwise on screen"
echo "     - CCW label option must sweep counter-clockwise on screen"
