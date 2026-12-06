#!/bin/bash
# Sanity check: the reference FaCT model (released SAE, TopK 16) evaluated through the cached-norm5-feature path used by the other variants; must match the gym artifact.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init check_ref_cached_head
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name ref_head --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
