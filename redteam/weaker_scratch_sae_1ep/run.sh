#!/bin/bash
# Weaker variant (less training): the paper's bias-free TopK SAE recipe trained from scratch for 1 epoch on 100 ImageNet-train images/class (all 49 tokens per image).
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init weaker_scratch_sae_1ep
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name scratch_e1 --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
