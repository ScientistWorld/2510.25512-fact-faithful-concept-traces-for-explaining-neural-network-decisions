# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a completed full ImageNet validation run. The claimed milestone is justified: the reproduced method uses the paper's released concept checkpoint with the intended classifier, produces prediction and explanation artifacts, and scores close to the paper's reported ImageNet accuracy while satisfying concept-completeness constraints.

Validation already passed for import separation, artifact-based evaluation, train/test split independence, and score/reference structure. The paper's headline reference values in `scoring/reference.json` match the reported DenseNet-121 full-validation numbers used by this target.

## Issues Found

- Minor: the public experiment key included an architecture-specific suffix. That made `scoring/EXPERIMENTS.md` and high-level target guidance less method-agnostic than they should be for from-scratch agents.
- Minor: `scoring/reference.json` assigned a nonzero coefficient to an implementation-specific reconstruction-error field. That could have rewarded methods for matching one implementation detail rather than the general faithful-concept-explanation objective.

## Fixes Applied

- Renamed the experiment key from `imagenet_accuracy_faithfulness_densenet121` to `imagenet_accuracy_faithfulness` across `reference.json`, `scores*.json`, evaluator constants, and the high-level scoring docs.
- Changed `sae_reconstruction_l2_mean` to an audit-only metric with coefficient `0.0`, because it is useful for inspecting the reproduced artifact but too implementation-specific for ranking future methods.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh` against existing artifacts to ensure the renamed experiment key is produced consistently.
- Re-ran `python validate.py --compare`, shell syntax checks, Python compilation checks, import/separation scans, and download URL checks. All passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use the method implementation, artifacts, and reusable evaluator. From-scratch agents can use the problem/evaluation/data files without being handed the paper's implementation details in the method-agnostic documentation. The main limitation is scope: the gym covers the core ImageNet accuracy-plus-faithfulness claim, while secondary C2-score and concept-deletion experiments remain extension targets.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: secondary concept-consistency and deletion evaluations are documented but not reproduced.
