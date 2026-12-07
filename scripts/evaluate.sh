#!/bin/bash
# Score every method directory under checkpoints/ on the train slice and, when
# the held-out evaluator is present, on the test slice; scoring/scores.json is a
# copy of the test-slice scores (the gym's reported numbers).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

bash scripts/evaluate_train.sh
if [ -f eval/test/score_outputs.py ]; then
  bash scripts/evaluate_test.sh
  cp scoring/scores_test.json scoring/scores.json
fi
