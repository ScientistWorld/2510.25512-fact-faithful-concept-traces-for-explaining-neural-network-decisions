#!/bin/bash
# Run the paper method: B-cos backbone with a released bias-free TopK SAE
# inserted at DenseNet-121 Block 4/4 (features.norm5).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export TORCH_HOME="$ROOT/data/downloads/torch"
export PYTHONPATH="$ROOT:$ROOT/method/FaCT:$ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"

python method/run_fact.py "$@"
