#!/bin/bash
# Key idea removed: add a reconstruction bias (mean residual on ImageNet-train tokens) to the released SAE. Concepts no longer account for the whole logit.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init weaker_bias_added
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name bias_added --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
