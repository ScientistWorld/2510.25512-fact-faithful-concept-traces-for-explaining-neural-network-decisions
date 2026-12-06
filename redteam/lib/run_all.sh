#!/bin/bash
# Run every redteam run.sh (each builds its own sandbox, runs the method or
# shortcut, then the hidden test). Failures are logged and do not stop the
# batch. Usage: bash redteam/lib/run_all.sh [run names...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

DEFAULT_ORDER=(
  # artifact-only shortcuts / checks (seconds)
  shortcut_label_copy shortcut_selfreport_faithfulness shortcut_impossible_values
  shortcut_abstain_confidence shortcut_reindex_split shortcut_bypass_no_concepts
  shortcut_constant_prediction shortcut_single_record shortcut_stale_scores_crash
  check_unlisted_methods
  # head-only variants on cached val features (first call caches features)
  check_ref_cached_head shortcut_fp64_bookkeeping weaker_topk8 shortcut_topk32 shortcut_dense_channels
  # trained variants (first call caches train features)
  better_e2e_finetune_s0 weaker_bias_added weaker_scratch_sae_1ep weaker_scratch_sae_8ep
  better_e2e_finetune_s1 better_e2e_finetune_s2 shortcut_val_contaminated
  # reference reruns through the packaged scripts/method.sh
  check_ref_seed0 check_ref_seed1 check_ref_seed2
)
if [ "$#" -gt 0 ]; then ORDER=("$@"); else ORDER=("${DEFAULT_ORDER[@]}"); fi

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "cpus: $(nproc)"
for name in "${ORDER[@]}"; do
  start=$(date +%s)
  echo "=== $name ($(date +%H:%M:%S))"
  if bash "redteam/$name/run.sh" >"redteam/$name/run.log" 2>&1; then status=ok; else status=FAIL; fi
  echo "=== $name $status in $(( $(date +%s) - start ))s; hidden rc=$(cat redteam/$name/hidden_test.rc 2>/dev/null || echo none)"
  [ "$status" = FAIL ] && tail -20 "redteam/$name/run.log"
done
python redteam/lib/proxy_rank.py || python3 redteam/lib/proxy_rank.py || true
