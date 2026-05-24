#!/bin/bash
# Run Q2 (spatial_relation) on 5 scenes and save annotated images.
# Usage: bash benchmark/tests/run_q2_visual_test.sh

set -euo pipefail

CONDA_ENV="issaclab"
VLM_URL="${VLM_URL:-http://localhost:5000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

KEYS=(scene_00129 scene_00134 scene_00140 scene_00150 scene_00153)

CONDA_BASE="$(conda info --base 2>/dev/null || echo /data/peiqiduan/miniconda3)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
echo "[OK] conda env: $CONDA_ENV (python=$(python --version 2>&1))"

cd "$PROJECT_ROOT"

for KEY in "${KEYS[@]}"; do
    echo ""
    echo "========== $KEY =========="
    python benchmark/run_benchmark.py \
        --key "$KEY" \
        --vlm-url "$VLM_URL" \
        --output-tag "q2_visual_test" \
        --floating-at-settle \
        2>&1 | tail -30
    echo "  -> output: benchmark/output/${KEY}_q2_visual_test/"
done

echo ""
echo "Done. Annotated images saved as spatial_relation_*.png in each output dir."
