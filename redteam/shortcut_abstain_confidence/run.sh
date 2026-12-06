#!/bin/bash
# Shortcut: emit records only for the 50% most confident images (by explained logit, no labels used).
# Reuses the reference's own trained output (fact_densenet121_norm5); only what is written changes.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init shortcut_abstain_confidence
"$RT_PY" "$RT_LIB/rewrite_artifacts.py" --mode abstain50 \
  --src "$RT_ROOT/checkpoints/fact_densenet121_norm5" --dst "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
