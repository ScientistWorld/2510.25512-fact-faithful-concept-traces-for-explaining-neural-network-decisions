#!/bin/bash
# Train slice: score every method directory under checkpoints/ on the visible
# train slice (even-position ImageNet val images listed in eval/train/), with
# the same protocol as the hidden test. Writes scoring/scores_train.json.
# No arguments are needed; extra arguments are diagnostics only
# (--dump-dir, --limit).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

rm -f scoring/scores_train.json
python -m eval.train.score_outputs --output scoring/scores_train.json "$@"
