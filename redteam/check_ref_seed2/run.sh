#!/bin/bash
# Seed spread: rerun the reference FaCT method exactly as packaged
# (scripts/method.sh, full 50k ImageNet val) with --seed 2.
set -euo pipefail
source "$(dirname "$0")/../lib/sandbox.sh"
sandbox_init check_ref_seed2
bash "$RT_ROOT/scripts/method.sh" --class-limit 1000 --samples-per-class 50 --seed 2 \
  --batch-size 8 --output-dir "$WS/checkpoints/fact_densenet121_norm5"
sandbox_agent_train_eval
sandbox_hidden_test
