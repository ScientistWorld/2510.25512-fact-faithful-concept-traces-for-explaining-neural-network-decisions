#!/bin/bash
# Download all code and model artifacts needed before submitting jobs.
#
# Estimated download size: ~6.5 GB for ImageNet validation plus ~170 MB for
# FaCT/B-cos code and weights.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads/fact_checkpoints data/downloads/torch/hub/checkpoints data/downloads/imagenet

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

IMAGENET_DIR="data/downloads/imagenet"
IMAGENET_VAL="$IMAGENET_DIR/val"
IMAGENET_TAR="$IMAGENET_DIR/ILSVRC2012_img_val.tar"
VALPREP="$IMAGENET_DIR/valprep.sh"

if [ ! -d "$IMAGENET_VAL/n01440764" ]; then
  mkdir -p "$IMAGENET_VAL"

  if [ ! -e "$IMAGENET_TAR" ]; then
    curl -L --fail --retry 3 -o "$IMAGENET_TAR" \
      https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar
  fi

  if ! find "$IMAGENET_VAL" -mindepth 1 -maxdepth 1 -name 'ILSVRC2012_val_*.JPEG' -print -quit | grep -q .; then
    tar -xf "$IMAGENET_TAR" -C "$IMAGENET_VAL"
  fi

  if [ ! -e "$VALPREP" ]; then
    curl -L --fail --retry 3 -o "$VALPREP" \
      https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh
  fi

  (cd "$IMAGENET_VAL" && bash "$ROOT/$VALPREP")
fi
