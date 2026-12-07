#!/bin/bash
# Hidden test: score every method directory under checkpoints/ on the held-out
# test slice (odd-position ImageNet val images listed in eval/test/).
# The evaluator recomputes predictions, concept contributions and sparsity from
# each submitted concept layer on its own frozen B-cos DenseNet-121; it reads no
# predictions, metrics or scores written by the method. Any previous
# scoring/scores_test.json is deleted first. No arguments are needed; extra
# arguments are diagnostics only (--dump-dir, --limit).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

rm -f scoring/scores_test.json
python -m eval.test.score_outputs --output scoring/scores_test.json "$@"
