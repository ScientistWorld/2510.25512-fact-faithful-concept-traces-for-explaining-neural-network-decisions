#!/bin/bash
# Evaluate already-generated artifacts. This script only calls eval/ code and
# writes scoring/scores.json.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FACT_DIR="${1:-checkpoints/fact_densenet121_norm5}"
BASELINE_DIR="${2:-checkpoints/bcos_densenet121}"

python -m eval.score_outputs \
  --fact-dir "$FACT_DIR" \
  --baseline-dir "$BASELINE_DIR" \
  --output scoring/scores.json
