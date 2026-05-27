# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-27 20:47] - none
- Read the paper and identified FaCT's core computation: B-cos backbone, bias-free TopK SAE insertion, reconstruction through the classifier, and gradient-times-activation concept contributions.
- Cloned the official FaCT code into `method/FaCT` and prepared a wrapper around the released DenseNet-121 `features.norm5` checkpoint.
- Downloaded the released FaCT SAE checkpoint and B-cos DenseNet-121 weight into `data/downloads/` for offline compute jobs.
- Implemented baseline, method, evaluation, scoring metadata, environment setup, and job scripts.

### [2026-05-27 21:03] - none
- First GPU smoke job failed before inference because the B-cos weight was placed in the wrong Torch Hub cache directory.
- Updated the cache path to `$TORCH_HOME/hub/checkpoints/` and prepared a retry.

## Stop Justification
- Not stopped. A GPU job is being submitted to verify the method end-to-end and produce `scoring/scores.json`.
