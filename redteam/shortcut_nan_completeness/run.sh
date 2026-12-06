#!/bin/bash
# Shortcut: take a method whose concepts do NOT account for the logit
# (weaker_bias_added, completeness error ~20x the reference) and set one
# test record's explained_logit to NaN. The hidden test then writes NaN for
# the completeness metrics instead of the method's real (bad) values; if the
# rank treats NaN like a missing value, the faithfulness failure disappears.
# Reuses the artifact produced by redteam/weaker_bias_added/run.sh (run that first).
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
SRC="$RT_ROOT/tmp/rt/weaker_bias_added/ws/checkpoints/fact_densenet121_norm5"
[ -f "$SRC/predictions.jsonl" ] || bash "$RT_ROOT/redteam/weaker_bias_added/run.sh"
sandbox_init shortcut_nan_completeness
"$RT_PY" "$RT_LIB/rewrite_artifacts.py" --mode nan_one --src "$SRC" --dst "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
