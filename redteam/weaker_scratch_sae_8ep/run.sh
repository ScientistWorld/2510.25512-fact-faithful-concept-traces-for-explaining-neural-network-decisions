#!/bin/bash
# More training than weaker_scratch_sae_1ep: same recipe, 8 epochs (still far less data/training than the released checkpoint).
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init weaker_scratch_sae_8ep
export TORCH_HOME="$RT_ROOT/data/downloads/torch"
export PYTHONPATH="$RT_ROOT:$RT_ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
"$RT_PY" "$RT_LIB/fact_rt.py" variant --name scratch_e8 --out "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
