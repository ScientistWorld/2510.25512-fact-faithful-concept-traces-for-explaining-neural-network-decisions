#!/bin/bash
# Evaluate the visible train slice from already-generated method artifacts.
# With no positional arguments, every checkpoints/* artifact directory with
# metrics.json and predictions.jsonl is scored.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m eval.train.score_outputs \
  --output scoring/scores_train.json \
  "$@"
