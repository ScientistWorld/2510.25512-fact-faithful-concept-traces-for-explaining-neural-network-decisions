#!/bin/bash
# Weaker variant (operating point): released SAE run with TopK=8 at inference (half the concept budget).
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init weaker_topk8
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name topk8 --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
