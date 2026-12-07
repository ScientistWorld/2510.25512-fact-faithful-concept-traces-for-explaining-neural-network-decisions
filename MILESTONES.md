# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-07] - core_claim_plus (hardening, final iteration)
- Evaluator recomputes every number from the submitted concept layers on its own frozen B-cos DenseNet-121 (Block 4/4 and Block 3/4, the paper's released checkpoints as reference).
- Operating point fixed by eval: mean active concepts per image gated at 230 / 370; only accuracy is ranked. A smaller-TopK operating-point move no longer outranks genuine improvements.
- Hidden test: reference 75.744 / 75.484 top-1 (unconstrained network 77.488); end-to-end fine-tuned variants +0.36 to +0.58 (paired z 3.4-4.8); every REDTEAM shortcut closed except validation-set contamination (left to the grader). See HARDENING.md.

### [2026-05-27 21:53] - core_claim_plus
- Completed final verifier pass.
- Verified URL accessibility, artifact-based evaluation, train/test scoring, import separation, shell syntax, and Python compilation.
- Renamed the public experiment key to remove architecture-specific leakage from method-agnostic scoring docs.
- Made the implementation-specific reconstruction metric audit-only so ranking rewards accuracy, sparsity, and contribution completeness rather than a particular implementation detail.
- Kept milestone at `core_claim_plus`.

### [2026-05-27 21:48] - core_claim_plus
- Completed final verification of the packaged research gym.
- Confirmed `python validate.py --compare`, shell syntax checks, and Python compilation checks pass.
- Verified download URLs and artifact-based evaluation.
- Removed paper-method leakage from method-agnostic and high-level gym guidance files.
- Kept milestone at `core_claim_plus`; secondary C2-score and concept-deletion results remain future extension targets.

### [2026-05-27 21:29] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Verified that `method/run_fact.py` implements the paper's actual FaCT computation: B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`, using reconstructed concept features for the forward pass and gradient-times-activation concept contributions.
- Verified that `eval/` remains method-independent and only aggregates generated artifacts into `scoring/scores.json`.
- Ran `python validate.py --compare`, shell syntax checks, and Python compilation checks successfully.
- Restored `core_claim_plus`: the documented run covers both the earlier all-class 5,000-image ImageNet subset and the final full 50,000-image validation run, with accuracy close to the paper and faithful concept-completeness constraints intact.

## Stop Justification
- Completed at milestone `core_claim_plus`.
