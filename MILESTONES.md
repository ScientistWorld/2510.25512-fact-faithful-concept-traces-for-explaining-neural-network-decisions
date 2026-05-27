# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 20:45] - none
- Read the FaCT paper and identified the core reproducible target: B-cos DenseNet-121 with a bias-free TopK SAE concept layer.
- Created the workspace structure, briefing files, scoring target, and download/environment scripts.

### [2026-05-27 20:55] - method_runs
- Downloaded the B-cos code, B-cos DenseNet-121 weights, and released FaCT SAE checkpoint.
- Ran the actual FaCT forward path far enough to validate checkpoint loading, SAE insertion, and artifact writing after fixing metadata and import issues.

### [2026-05-27 21:20] - core_claim
- Completed the core ImageNet subset experiment with the real FaCT computation.
- Verified that accuracy remains close to the B-cos baseline and concept contributions sum to the explained logit with near-zero error.

### [2026-05-27 22:10] - core_claim_plus
- Completed the full 50,000-image ImageNet validation run for the DenseNet-121 Block 4/4 target.
- Reproduced B-cos top-1/top-5 accuracy and FaCT accuracy within the paper's reported range while preserving the SAE sparsity and completeness constraints.

### [2026-05-27 23:00] - core_claim_plus
- Continuation audit reviewed `method/`, `eval/`, scripts, scoring files, and documentation.
- Confirmed that the implementation is the actual FaCT B-cos + bias-free TopK-SAE computation, `scripts/evaluate.sh` is method-independent, and `python validate.py --compare` passes.

## Stop Justification
- Completed at milestone `core_claim_plus`. The reusable environment covers the main FaCT accuracy-plus-faithfulness claim; higher milestones would require additional secondary evaluations such as C2-score and concept deletion curves.
