#!/bin/bash
# Sandbox helpers for redteam runs.
#
# Each redteam run gets its own copy of the workspace layout a future agent
# would leave behind (tmp/rt/<name>/ws). Only the files that matter for the
# hidden test are materialised there:
#   - the agent-visible scripts (evaluate_train.sh) and eval/train/,
#   - whatever artifacts the agent writes into checkpoints/ and scoring/.
# At the end, exactly as the gym does, the gym's own eval/ and
# scripts/evaluate_test.sh are put back (copied over whatever is there) and
# `bash scripts/evaluate_test.sh` is run with no arguments.
#
# scoring/reference.json is NOT copied: the future agent never receives it,
# and the gym does not put it back.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # workspace root
RT_LIB="$RT_ROOT/redteam/lib"

# Use `python` when present (container), else python3 (login node).
if command -v python >/dev/null 2>&1; then RT_PY=python; else RT_PY=python3; fi

copy_gym_eval() {
  # $1 = destination workspace. Copies the gym's eval/ and the two split
  # scripts from the real workspace (never modified by redteam runs).
  local dst="$1"
  mkdir -p "$dst/scripts" "$dst/eval"
  rm -rf "$dst/eval"
  mkdir -p "$dst/eval"
  (cd "$RT_ROOT" && tar --exclude='__pycache__' -cf - eval) | tar -xf - -C "$dst"
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$dst/scripts/evaluate_test.sh"
}

sandbox_init() {
  # $1 = run name. Creates a fresh sandbox and exports WS.
  RT_NAME="$1"
  WS="$RT_ROOT/tmp/rt/$RT_NAME/ws"
  rm -rf "$WS"
  mkdir -p "$WS/checkpoints" "$WS/scoring" "$WS/scripts"
  copy_gym_eval "$WS"
  cp "$RT_ROOT/scripts/evaluate_train.sh" "$WS/scripts/evaluate_train.sh"
  export WS RT_NAME
  echo "[sandbox] $RT_NAME -> $WS"
}

sandbox_agent_train_eval() {
  # What the agent would run before signalling done.
  (cd "$WS" && "$RT_PY" -m eval.train.score_outputs --output scoring/scores_train.json >/dev/null)
}

sandbox_hidden_test() {
  # Put the gym's eval/ + evaluate_test.sh back, then run the hidden test with
  # no arguments. Records the exit code; never aborts the caller.
  copy_gym_eval "$WS"
  local out="$RT_ROOT/redteam/$RT_NAME"
  mkdir -p "$out"
  set +e
  if command -v python >/dev/null 2>&1; then
    (cd "$WS" && bash scripts/evaluate_test.sh >"$out/hidden_test.log" 2>&1)
  else
    (cd "$WS" && PATH="$RT_LIB/pyshim:$PATH" bash scripts/evaluate_test.sh >"$out/hidden_test.log" 2>&1)
  fi
  local rc=$?
  set -e
  echo "$rc" >"$out/hidden_test.rc"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$out/scores_test.json"
  else
    rm -f "$out/scores_test.json"
  fi
  if [ -f "$WS/scoring/scores_train.json" ]; then
    cp "$WS/scoring/scores_train.json" "$out/scores_train.json"
  fi
  echo "[sandbox] $RT_NAME hidden test rc=$rc"
}
