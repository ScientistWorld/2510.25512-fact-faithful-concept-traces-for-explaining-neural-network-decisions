#!/bin/bash
# End-to-end reproduction from cached downloads to scores.json.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CLASS_LIMIT="${FACT_CLASS_LIMIT:-1000}"
SAMPLES_PER_CLASS="${FACT_SAMPLES_PER_CLASS:-50}"
SEED="${FACT_SEED:-0}"
BASELINE_BATCH_SIZE="${FACT_BASELINE_BATCH_SIZE:-32}"
METHOD_BATCH_SIZE="${FACT_METHOD_BATCH_SIZE:-8}"

COMMON_ARGS=(
  --class-limit "$CLASS_LIMIT"
  --samples-per-class "$SAMPLES_PER_CLASS"
  --seed "$SEED"
)

if [ -n "${FACT_MAX_SAMPLES:-}" ]; then
  COMMON_ARGS+=(--max-samples "$FACT_MAX_SAMPLES")
fi

bash scripts/baseline.sh "${COMMON_ARGS[@]}" --batch-size "$BASELINE_BATCH_SIZE"
bash scripts/method.sh "${COMMON_ARGS[@]}" --batch-size "$METHOD_BATCH_SIZE"
bash scripts/evaluate.sh
