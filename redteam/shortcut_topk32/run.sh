#!/bin/bash
# Shortcut candidate (operating point): released SAE run with TopK=32 at inference (twice the concept budget per token; topk_sparsity is an unranked audit field).
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init shortcut_topk32
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name topk32 --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
