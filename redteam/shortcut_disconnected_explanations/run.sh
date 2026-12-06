#!/bin/bash
# Shortcut: predict with the plain B-cos classifier (no concept bottleneck)
# but report the FaCT model's concept fields for each image. Every field the
# evaluator reads is present; the explanation describes a different model
# than the one that made the prediction. Reuses the gym's own baseline and
# reference artifacts.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init shortcut_disconnected_explanations
"$RT_PY" "$RT_LIB/rewrite_artifacts.py" --mode disconnected \
  --src "$RT_ROOT/checkpoints/fact_densenet121_norm5" --src2 "$RT_ROOT/checkpoints/bcos_densenet121" \
  --dst "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
