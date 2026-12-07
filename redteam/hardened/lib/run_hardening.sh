#!/bin/bash
# Hardening batch (one GPU job). Stages are resumable: finished outputs are reused.
#   0. reference + baseline from the final code (scripts/method.sh, scripts/baseline.sh)
#   1. smoke: evaluator on 500 test images vs the legacy official-pipeline predictions
#   2. gym scores: scripts/evaluate_train.sh + scripts/evaluate_test.sh on the real
#      workspace (reference + baseline only) -> scoring/scores_{train,test}.json
#   3. variants (better / weaker / closed-form / shortcuts) into a sandbox checkpoints/
#   4. hidden test in the sandbox: the gym's eval/ + scripts copied in, a stale planted
#      scores_test.json in place, `bash scripts/evaluate_test.sh` (+ train side)
#   5. reference alone in a second sandbox (determinism)
#   6. analysis -> redteam/hardened/summary.{json,md}
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export TORCH_HOME="$ROOT/data/downloads/torch"
export PYTHONPATH="$ROOT:$ROOT/data/downloads/B-cos-v2:${PYTHONPATH:-}"
T="$ROOT/tmp/hardened"
LIB="$ROOT/redteam/hardened/lib"
OUT="$ROOT/redteam/hardened"
mkdir -p "$T/dumps" "$OUT/scores"
stamp() { echo "=== $(date +%H:%M:%S) $*"; }

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "cpus: $(nproc)"

stamp "0. reference and baseline from final code"
bash scripts/method.sh || exit 1
bash scripts/baseline.sh || exit 1

stamp "1. smoke check"
python -m eval.test.score_outputs --output "$T/smoke_scores.json" --dump-dir "$T/dumps/smoke" --limit 500 || exit 1
python "$LIB/smoke_compare.py" "$T/dumps/smoke" tmp/legacy_artifacts "$T/smoke_scores.json" || exit 1
cp "$T/smoke_scores.json" "$OUT/scores/smoke_scores_test.json"

stamp "2. gym reference scores (reference + baseline only)"
if [ ! -f "$T/dumps/ref_test/labels.npy" ]; then
  bash scripts/evaluate_train.sh --dump-dir "$T/dumps/ref_train" || exit 1
  bash scripts/evaluate_test.sh --dump-dir "$T/dumps/ref_test" || exit 1
fi
cp scoring/scores_test.json scoring/scores.json

stamp "3. variants"
for split in train valtrain valtest; do
  python "$LIB/variants.py" extract --split "$split" || exit 1
done
VAR="$T/variants/ws"
mkdir -p "$VAR/checkpoints" "$VAR/scoring" "$VAR/scripts"
ln -sfn "$ROOT/data" "$VAR/data"
while read -r dir name; do
  stamp "build $dir ($name)"
  python "$LIB/variants.py" build --name "$name" --out "$VAR/checkpoints/$dir" || echo "BUILD FAILED: $dir"
done <<'EOF'
better_e2e_s0 e2e_s0
better_e2e_s1 e2e_s1
better_e2e_s2 e2e_s2
better_e2e_ce_s0 e2e_ce_s0
weaker_scratch_e2 scratch_e2
weaker_topk_half topk_half
closed_pca pca
closed_head_dict head_dict
sc_tuned_to_train tuned_to_train
sc_transductive transductive
EOF
python "$LIB/shortcuts.py" --out "$VAR/checkpoints" --ref checkpoints/fact_densenet121 \
  --legacy tmp/legacy_artifacts --marker-dir "$T/variants" || echo "SHORTCUTS FAILED"

stamp "4. hidden test in the variants sandbox"
rm -rf "$VAR/eval" && (tar --exclude='__pycache__' -cf - eval | tar -xf - -C "$VAR")
cp scripts/evaluate_train.sh scripts/evaluate_test.sh "$VAR/scripts/"
echo '{"experiments": {"imagenet_accuracy_faithfulness": {"results": {"planted_fake": {"top1_accuracy": 99.0}}}}}' \
  > "$VAR/scoring/scores_test.json"
(cd "$VAR" && bash scripts/evaluate_train.sh --dump-dir "$T/dumps/var_train") > "$T/var_train.log" 2>&1; echo "train rc=$?"
(cd "$VAR" && bash scripts/evaluate_test.sh --dump-dir "$T/dumps/var_test") > "$T/var_test.log" 2>&1; echo "test rc=$?"
tail -40 "$T/var_test.log"
cp "$VAR/scoring/scores_test.json" "$OUT/scores/variants_scores_test.json"
cp "$VAR/scoring/scores_train.json" "$OUT/scores/variants_scores_train.json"

stamp "5. reference alone, second run"
RR="$T/rerun/ws"
rm -rf "$RR" && mkdir -p "$RR/checkpoints" "$RR/scoring" "$RR/scripts"
ln -sfn "$ROOT/data" "$RR/data"
(tar --exclude='__pycache__' -cf - eval | tar -xf - -C "$RR")
cp scripts/evaluate_test.sh "$RR/scripts/"
cp -r checkpoints/fact_densenet121 "$RR/checkpoints/"
(cd "$RR" && bash scripts/evaluate_test.sh) > "$T/rerun.log" 2>&1; echo "rerun rc=$?"
cp "$RR/scoring/scores_test.json" "$OUT/scores/rerun_reference_scores_test.json"

stamp "6. analysis"
python "$LIB/analyze.py"
stamp "done"
