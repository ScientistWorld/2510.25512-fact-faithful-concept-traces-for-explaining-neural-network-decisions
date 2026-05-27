#!/bin/bash
# Evaluate already-generated artifacts. This script only calls eval/ code and
# writes scoring/scores.json.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m eval.score_outputs \
  --output scoring/scores.json \
  "$@"
