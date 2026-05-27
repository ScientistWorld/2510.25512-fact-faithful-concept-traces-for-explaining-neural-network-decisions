#!/bin/bash
# Evaluate the held-out test slice from already-generated method artifacts.
# With no positional arguments, the script scores every method entry present
# in scoring/scores_train.json, resolving those entries back to checkpoint
# artifact directories.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m eval.test.score_outputs \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json \
  "$@"
