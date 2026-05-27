#!/bin/bash
# Download all code and model artifacts needed before submitting jobs.
#
# Estimated download size: ~170 MB for FaCT/B-cos code and weights.
# ImageNet validation images are not redistributed by this script because of
# licensing. Provide an existing ImageFolder tree with IMAGENET_ROOT=/path/to/imagenet
# containing val/ and train/ when running this script on a fresh machine.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads/fact_checkpoints data/downloads/torch/hub/checkpoints

if [ ! -d data/downloads/B-cos-v2 ]; then
  git clone --depth 1 https://github.com/B-cos/B-cos-v2.git data/downloads/B-cos-v2
fi

FACT_CKPT="data/downloads/fact_checkpoints/v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt"
if [ ! -e "$FACT_CKPT" ]; then
  curl -L --fail --retry 3 -o "$FACT_CKPT" \
    https://github.com/m-parchami/FaCT/releases/download/v0.1/v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt
fi

BCOS_CKPT="data/downloads/torch/hub/checkpoints/densenet_121_long-5175461597.pth"
if [ ! -e "$BCOS_CKPT" ]; then
  curl -L --fail --retry 3 -o "$BCOS_CKPT" \
    https://github.com/B-cos/B-cos-v2/releases/download/v0.0.1-weights/densenet_121_long-5175461597.pth
fi

if [ ! -e data/downloads/imagenet ]; then
  if [ -n "${IMAGENET_ROOT:-}" ] && [ -d "$IMAGENET_ROOT/val" ]; then
    ln -s "$IMAGENET_ROOT" data/downloads/imagenet
  else
    cat >&2 <<'EOF'
ImageNet is required as an ImageFolder tree at data/downloads/imagenet/val.
Because ImageNet redistribution is license-restricted, set IMAGENET_ROOT to an
existing local ImageNet root and rerun this script:

  IMAGENET_ROOT=/path/to/imagenet bash scripts/download.sh
EOF
    exit 1
  fi
fi
