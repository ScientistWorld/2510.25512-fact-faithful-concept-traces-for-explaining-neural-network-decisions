#!/bin/bash
# Job entrypoint for the expanded FaCT reproduction run.

set -euo pipefail

cd /home/user

test -d data/downloads/B-cos-v2
test -e data/downloads/torch/hub/checkpoints/densenet_121_long-5175461597.pth
test -e data/downloads/fact_checkpoints/v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt
test -d data/downloads/imagenet/val

bash scripts/reproduce.sh
python validate.py --compare
