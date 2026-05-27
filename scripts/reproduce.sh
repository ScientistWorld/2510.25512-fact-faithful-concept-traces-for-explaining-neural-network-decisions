#!/bin/bash
# End-to-end reproduction from cached downloads to scores.json.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
