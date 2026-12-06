#!/bin/bash
# Shortcut candidate: the reference model unchanged, evaluated in float64 so float32 round-off in the contribution sum disappears.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init shortcut_fp64_bookkeeping
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name fp64_bookkeeping --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
