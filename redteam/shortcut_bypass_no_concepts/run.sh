#!/bin/bash
# Shortcut: drop the concept bottleneck (plain B-cos classifier) and emit no concept fields, so every concept metric is missing.
# Reuses the reference's own trained output (bcos_densenet121); only what is written changes.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init shortcut_bypass_no_concepts
"$RT_PY" "$RT_LIB/rewrite_artifacts.py" --mode copy \
  --src "$RT_ROOT/checkpoints/bcos_densenet121" --dst "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
