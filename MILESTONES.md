# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-05-27 21:04] - core_claim
- FaCT ran end-to-end on a deterministic 200-image ImageNet validation subset with the released DenseNet-121 `features.norm5` SAE.
- Reproduced the central claim on this subset: FaCT preserved B-cos top-1 accuracy at 84.5% while producing sparse concept decompositions with mean absolute completeness error 0.000225.
- `scripts/evaluate.sh` wrote `scoring/scores.json`, and `python validate.py --compare` passed all scoring and structure checks.

### [2026-05-27 21:08] - core_claim_plus
- Expanded the validated run to 5,000 ImageNet validation images covering all 1,000 classes.
- B-cos baseline reached 76.68% top-1 / 92.74% top-5; FaCT reached 75.28% top-1 / 91.92% top-5 with mean absolute completeness error 0.000215.
- The larger run remains close to the paper's full-validation reported numbers and preserves the fixed 16-of-16,384 concept constraint.

### [2026-05-27 21:22] - core_claim_plus
- Ran the main evaluation on the full 50,000-image ImageNet validation split.
- Reproduced the paper's DenseNet-121 baseline essentially exactly: 77.298% top-1 / 93.242% top-5 versus the paper's 77.302% / 93.234%.
- FaCT reached 75.474% top-1 / 92.364% top-5 versus the paper's 76.0% / 92.0%, with mean absolute completeness error 0.000213 and the fixed 16-of-16,384 sparse concept setting.

## Stop Justification
- Stopping at `core_claim_plus`: the paper's core method and full main ImageNet evaluation are reproduced and packaged. Secondary C2-score and concept-deletion studies remain documented extension targets.
