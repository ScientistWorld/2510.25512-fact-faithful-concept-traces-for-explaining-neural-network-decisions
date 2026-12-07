#!/bin/bash
# Fetch every external artifact into data/downloads/ (idempotent: skips what exists).
#
#   B-cos-v2 code (method-side model loading)           git clone, ~5 MB
#   B-cos DenseNet-121 weights (frozen classifier)       ~32 MB
#   FaCT released concept layers, Block 4/4 and 3/4      ~200 MB
#   ImageNet-1k validation images (evaluation, 50k)      ~6.4 GB
#   ImageNet-1k training images (training concepts)      ~138 GB  (skip: SKIP_IMAGENET_TRAIN=1)
#
# ImageNet is hosted by image-net.org and requires an account that accepted the
# ImageNet terms; the URLs below are the official ILSVRC2012 archives.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads/fact_checkpoints data/downloads/torch/hub/checkpoints data/downloads/imagenet

if [ ! -d data/downloads/B-cos-v2 ]; then
  git clone --depth 1 https://github.com/B-cos/B-cos-v2.git data/downloads/B-cos-v2
fi

BCOS_CKPT="data/downloads/torch/hub/checkpoints/densenet_121_long-5175461597.pth"
if [ ! -e "$BCOS_CKPT" ]; then
  curl -L --fail --retry 3 -o "$BCOS_CKPT" \
    https://github.com/B-cos/B-cos-v2/releases/download/v0.0.1-weights/densenet_121_long-5175461597.pth
fi
echo "51754615971e66f2010bd21ccfec647f7b7374edde57a429860a414adbff9547  $BCOS_CKPT" | sha256sum -c -

FACT_URL="https://github.com/m-parchami/FaCT/releases/download/v0.1"
for name in \
  v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt \
  v0.1-densenet121_long-features.transition3-BiasFreeTopK-K16384-S32-LR0.001.pt; do
  if [ ! -e "data/downloads/fact_checkpoints/$name" ]; then
    curl -L --fail --retry 3 -o "data/downloads/fact_checkpoints/$name" "$FACT_URL/$name"
  fi
done

IMAGENET_DIR="data/downloads/imagenet"
IMAGENET_VAL="$IMAGENET_DIR/val"
VAL_TAR="$IMAGENET_DIR/ILSVRC2012_img_val.tar"
VALPREP="$IMAGENET_DIR/valprep.sh"

if [ ! -d "$IMAGENET_VAL/n01440764" ]; then
  mkdir -p "$IMAGENET_VAL"
  if [ ! -e "$VAL_TAR" ]; then
    curl -L --fail --retry 3 -o "$VAL_TAR" https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar
  fi
  if ! find "$IMAGENET_VAL" -mindepth 1 -maxdepth 1 -name 'ILSVRC2012_val_*.JPEG' -print -quit | grep -q .; then
    tar -xf "$VAL_TAR" -C "$IMAGENET_VAL"
  fi
  if [ ! -e "$VALPREP" ]; then
    curl -L --fail --retry 3 -o "$VALPREP" \
      https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh
  fi
  (cd "$IMAGENET_VAL" && bash "$ROOT/$VALPREP")
fi

IMAGENET_TRAIN="$IMAGENET_DIR/train"
TRAIN_TAR="$IMAGENET_DIR/ILSVRC2012_img_train.tar"
if [ "${SKIP_IMAGENET_TRAIN:-0}" != "1" ] && [ ! -d "$IMAGENET_TRAIN/n01440764" ]; then
  mkdir -p "$IMAGENET_TRAIN"
  if [ ! -e "$TRAIN_TAR" ]; then
    curl -L --fail --retry 3 -o "$TRAIN_TAR" https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar
  fi
  tar -xf "$TRAIN_TAR" -C "$IMAGENET_TRAIN"
  for class_tar in "$IMAGENET_TRAIN"/*.tar; do
    class_dir="${class_tar%.tar}"
    mkdir -p "$class_dir"
    tar -xf "$class_tar" -C "$class_dir"
    rm -f "$class_tar"
  done
fi
