# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-27 20:47] - none
- Read the paper and identified FaCT's core computation: B-cos backbone, bias-free TopK SAE insertion, reconstruction through the classifier, and gradient-times-activation concept contributions.
- Cloned the official FaCT code into `method/FaCT` and prepared a wrapper around the released DenseNet-121 `features.norm5` checkpoint.
- Downloaded the released FaCT SAE checkpoint and B-cos DenseNet-121 weight into `data/downloads/` for offline compute jobs.
- Implemented baseline, method, evaluation, scoring metadata, environment setup, and job scripts.

### [2026-05-27 20:55] - none
- First GPU smoke job failed before inference because the B-cos weight was placed in the wrong Torch Hub cache directory.
- Updated the cache path to `$TORCH_HOME/hub/checkpoints/` and prepared a retry.

### [2026-05-27 20:58] - none
- Second GPU smoke job successfully ran the B-cos baseline on the target subset and wrote baseline artifacts.
- FaCT import failed before method inference because `dictionary-learning` imports `nnsight`, which tries to write a log under read-only `site-packages`.
- Replaced the runtime dependency on `dictionary-learning` with an in-runner implementation of the paper's bias-free TopK SAE, SAE hook, and gradient-times-activation contribution computation.

### [2026-05-27 21:02] - none
- Third GPU smoke job reached FaCT checkpoint loading, so the read-only `nnsight` import issue is resolved.
- The released SAE checkpoint contains metadata keys `k` and `threshold`; updated the loader to validate `k` and ignore metadata before loading weights.

## Stop Justification
- Not stopped. A GPU job is being submitted to verify the method end-to-end and produce `scoring/scores.json`.
