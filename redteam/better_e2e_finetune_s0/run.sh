#!/bin/bash
# Better variant (seed 0): end-to-end fine-tune the released bias-free TopK SAE (K=16384, TopK=16 kept) on 100 ImageNet-train images/class so the frozen B-cos head's logits match the original model (KL + small reconstruction anchor); epoch chosen on held-out train images.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init better_e2e_finetune_s0
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name e2e_s0 --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
