#!/bin/bash
# Run the pretrained B-cos DenseNet-121 baseline on the same ImageNet subset.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export TORCH_HOME="$ROOT/data/downloads/torch"
export PYTHONPATH="$ROOT:$ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"

python baseline/run_bcos.py "$@"
