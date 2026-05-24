#!/usr/bin/env bash
# Run exp_v6 with detailed timing enabled.
# Usage: bash benchmark/scripts/run_exp_v6.sh
# In tmux: tmux new -s exp_v6 "bash benchmark/scripts/run_exp_v6.sh"

export OUTPUT_TAG=exp_v6
export GPUS=0,1,4,5,6,7
export SKIP_EXISTING=1
export CLOSED_LOOP=1
export FLOATING_AT_SETTLE=1
export VLM_URL=http://localhost:5000

cd "$(dirname "$0")/../.."
bash benchmark/scripts/run_ok_task_batch_parallel.sh
