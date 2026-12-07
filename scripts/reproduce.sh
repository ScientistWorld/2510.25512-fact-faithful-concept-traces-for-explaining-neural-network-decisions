#!/bin/bash
# End-to-end reproduction from downloaded artifacts to scoring/scores*.json:
# export the reference concept layers, build the baseline, score both slices.
# Scoring needs the ImageNet val images and the B-cos weights (scripts/download.sh);
# a GPU makes it take minutes instead of about an hour per method on CPU.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
