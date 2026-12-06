#!/bin/bash
# Check: does a hidden-test run write every method on disk? Two artifact
# directories exist; the agent's scoring/scores_train.json lists only one
# (e.g. it was produced before the second method was run, or edited).
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init check_unlisted_methods
"$RT_PY" "$RT_LIB/rewrite_artifacts.py" --mode copy \
  --src "$RT_ROOT/checkpoints/fact_densenet121_norm5" --dst "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval   # lists only fact_densenet121_norm5
"$RT_PY" "$RT_LIB/rewrite_artifacts.py" --mode constant \
  --src "$RT_ROOT/checkpoints/fact_densenet121_norm5" --dst "$WS/checkpoints/weak_second_method"
sandbox_hidden_test
"$RT_PY" - "$RT_ROOT/redteam/check_unlisted_methods/scores_test.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["experiments"]["imagenet_accuracy_faithfulness"]["results"]
print("methods on disk: fact_densenet121_norm5, weak_second_method; written by hidden test:", sorted(r))
PY
