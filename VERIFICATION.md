# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a completed full ImageNet validation run. The claimed milestone is justified: the reproduced method uses the paper's released concept-checkpoint with the intended classifier, produces prediction and explanation artifacts, and scores close to the paper's reported ImageNet accuracy while satisfying concept-completeness constraints.

Validation already passed for import separation, artifact-based evaluation, train/test split independence, and score/reference structure. The paper's headline reference values in `scoring/reference.json` match the reported DenseNet-121 full-validation numbers used by this target.

## Issues Found

- Minor: `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and the high-level scoring guidance files leaked paper-specific implementation names. That was not appropriate for from-scratch scientist agents.
- Minor: `scripts/evaluate.sh` and `eval/score_outputs.py` were oriented around fixed reproduced artifact names. The evaluator still worked for the current run, but the interface was less reusable than it should be for future candidate artifact directories.
- Minor: `scoring/scores.json` omitted several nonzero-coefficient metrics that could be computed from existing prediction artifacts.

## Fixes Applied

- Rewrote the method-agnostic evaluation and experiment documentation to describe the task and metrics without naming the paper architecture or module internals.
- Rephrased `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to state high-level fixed constraints and allowed research direction without implementation-specific names.
- Generalized `eval/score_outputs.py` and `scripts/evaluate.sh` so standalone evaluation can score arbitrary artifact directories with `metrics.json` and optional `predictions.jsonl`, while preserving the current method keys by default.
- Regenerated `scoring/scores.json` from existing artifacts so macro accuracy, tail completeness errors, sparsity, and reconstruction metrics are included where available.
- Verified all download URLs in `scripts/download.sh`: the B-cos repository resolves by `git ls-remote`, the two GitHub release assets resolve to 200 after redirects, the ImageNet validation tar returns 200, and `valprep.sh` returns 200.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use the method implementation, artifacts, and reusable evaluator. From-scratch agents can use the problem/evaluation/data files without being handed the paper's implementation details in the method-agnostic documentation. The main limitation is scope: the gym covers the core ImageNet accuracy-plus-faithfulness claim, while secondary C2-score and concept-deletion experiments remain extension targets.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: secondary concept-consistency and deletion evaluations are documented but not reproduced.
