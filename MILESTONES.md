# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
