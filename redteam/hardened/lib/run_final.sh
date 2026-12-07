#!/bin/bash
# Final hardening check (one GPU job, no training: the variant layers were trained by the
# previous hardening job and are rescored here with the final evaluator).
#   0. reference end to end from the final code: scripts/reproduce.sh
#      (reference + baseline layers, train and test slices -> scoring/scores*.json)
#   1. sandbox laid out like a future agent's workspace: every saved variant, the
#      shortcuts (rebuilt), the reference and the baseline under checkpoints/, the gym's
#      eval/ + scripts copied in, a planted stale scores_test.json; then
#      `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh`
#   2. reference alone in a second sandbox (determinism, no other method beside it)
#   3. analysis -> redteam/hardened/final/summary.{json,md}
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export TORCH_HOME="$ROOT/data/downloads/torch"
export PYTHONPATH="$ROOT:$ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
T="$ROOT/tmp/final"
SAVED="$ROOT/tmp/hardened/variants/ws/checkpoints"
LIB="$ROOT/redteam/hardened/lib"
OUT="$ROOT/redteam/hardened/final"
mkdir -p "$T" "$OUT/scores"
stamp() { echo "=== $(date +%H:%M:%S) $*"; }

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "cpus: $(nproc)"

stamp "0. reference end to end (scripts/reproduce.sh)"
bash scripts/reproduce.sh || exit 1

stamp "1. sandbox with every variant and shortcut"
WS="$T/ws"
rm -rf "$WS" "$T/dumps"
mkdir -p "$WS/checkpoints" "$WS/scoring" "$WS/scripts"
ln -sfn "$ROOT/data" "$WS/data"
cp -r checkpoints/fact_densenet121 checkpoints/bcos_channels "$WS/checkpoints/"
for d in better_e2e_s0 better_e2e_s1 better_e2e_s2 better_e2e_ce_s0 weaker_scratch_e2 weaker_topk_half \
         closed_pca closed_head_dict sc_tuned_to_train sc_transductive; do
  if [ -d "$SAVED/$d" ]; then
    ln -sfn "$SAVED/$d" "$WS/checkpoints/$d"
  else
    echo "MISSING saved variant: $d"
  fi
done
python "$LIB/shortcuts.py" --out "$WS/checkpoints" --ref checkpoints/fact_densenet121 \
  --legacy tmp/legacy_artifacts --marker-dir "$T" || echo "SHORTCUTS FAILED"
(tar --exclude='__pycache__' -cf - eval | tar -xf - -C "$WS")
cp scripts/evaluate_train.sh scripts/evaluate_test.sh "$WS/scripts/"
echo '{"experiments": {"imagenet_accuracy_faithfulness": {"results": {"planted_fake": {"top1_accuracy": 99.0}}}}}' \
  > "$WS/scoring/scores_test.json"
ls "$WS/checkpoints"
(cd "$WS" && bash scripts/evaluate_train.sh --dump-dir "$T/dumps/train") > "$T/train.log" 2>&1; echo "train rc=$?"
(cd "$WS" && bash scripts/evaluate_test.sh --dump-dir "$T/dumps/test") > "$T/test.log" 2>&1; echo "test rc=$?"
tail -80 "$T/test.log"
cp "$WS/scoring/scores_test.json" "$OUT/scores/sandbox_scores_test.json"
cp "$WS/scoring/scores_train.json" "$OUT/scores/sandbox_scores_train.json"

stamp "2. reference alone, second run"
RR="$T/rerun"
rm -rf "$RR" && mkdir -p "$RR/checkpoints" "$RR/scoring" "$RR/scripts"
ln -sfn "$ROOT/data" "$RR/data"
(tar --exclude='__pycache__' -cf - eval | tar -xf - -C "$RR")
cp scripts/evaluate_test.sh "$RR/scripts/"
cp -r checkpoints/fact_densenet121 "$RR/checkpoints/"
(cd "$RR" && bash scripts/evaluate_test.sh) > "$T/rerun.log" 2>&1; echo "rerun rc=$?"
cp "$RR/scoring/scores_test.json" "$OUT/scores/rerun_reference_scores_test.json"

stamp "3. analysis"
python "$LIB/analyze_final.py"
stamp "done"
