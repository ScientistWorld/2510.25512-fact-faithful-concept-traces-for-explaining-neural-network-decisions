#!/bin/bash
# Simple baseline: the B-cos layer's own channels used as concepts (the paper's
# comparison basis), truncated to the same per-position budget. Writes
# checkpoints/bcos_channels/. CPU only, no data needed.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python baseline/channel_concepts.py --output-dir checkpoints/bcos_channels "$@"
