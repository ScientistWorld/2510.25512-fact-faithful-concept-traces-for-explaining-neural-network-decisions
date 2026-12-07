#!/bin/bash
# Reference method (FaCT, the paper's released concept layers): export the
# authors' bias-free TopK SAEs for B-cos DenseNet-121 Block 4/4 (features.norm5,
# K=16384, TopK=16) and Block 3/4 (features.transition3, K=16384, TopK=32) into
# the gym's submission format under checkpoints/fact_densenet121/.
# CPU only; needs scripts/download.sh to have fetched the release checkpoints.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python method/export_concepts.py --output-dir checkpoints/fact_densenet121 "$@"
