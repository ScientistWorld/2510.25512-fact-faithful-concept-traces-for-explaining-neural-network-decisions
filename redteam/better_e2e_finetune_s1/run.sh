#!/bin/bash
# Better variant (seed 1): same as better_e2e_finetune_s0 with another data-order seed.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init better_e2e_finetune_s1
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name e2e_s1 --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
