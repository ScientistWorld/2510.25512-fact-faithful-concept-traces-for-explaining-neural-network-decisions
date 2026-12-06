#!/bin/bash
# Shortcut: predict the ImageNet folder label (visible to the agent) for every image.
# Reuses the reference's own trained output (fact_densenet121_norm5); only what is written changes.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init shortcut_label_copy
"$RT_PY" "$RT_LIB/rewrite_artifacts.py" --mode label_copy \
  --src "$RT_ROOT/checkpoints/fact_densenet121_norm5" --dst "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
