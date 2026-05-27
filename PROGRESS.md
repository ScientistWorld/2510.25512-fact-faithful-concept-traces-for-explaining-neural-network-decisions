# Progress

## What Works

The workspace now contains a faithful FaCT execution path using the official code release. `scripts/method.sh` runs B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`; `scripts/baseline.sh` runs the matching pretrained B-cos baseline; `scripts/evaluate.sh` aggregates output artifacts into `scoring/scores.json`.

The fourth GPU job completed end-to-end. The current reproduction reaches `core_claim`: the actual FaCT computation runs, preserves B-cos accuracy on the evaluated subset, and reports the faithfulness constraints needed to distinguish real concept decomposition from an unconstrained accuracy-only method.

## Results

On the deterministic 200-image ImageNet validation subset, the B-cos DenseNet-121 baseline reached 84.5% top-1 and 95.5% top-5 accuracy. FaCT reached 84.5% top-1 and 94.5% top-5 accuracy with mean concept completeness absolute error 0.000225, mean relative error 0.0000413, 16 active SAE features per spatial token, and 16,384 total concepts. `python validate.py --compare` passed.

## Remaining

The next job expands the default end-to-end reproduction to 5 images per class over all 1,000 ImageNet classes. If that succeeds, the environment should move to `core_claim_plus`; remaining higher milestones would require adding secondary paper evaluations such as C2-score or concept deletion.

## Issues

ImageNet cannot be redistributed directly. On this machine, `data/downloads/imagenet` is a symlink to the provided shared ImageNet tree. `scripts/download.sh` supports fresh machines by symlinking an externally provided ImageNet tree through `IMAGENET_ROOT`.

The first GPU smoke job failed before running inference because the B-cos checkpoint was cached at `data/downloads/torch/checkpoints/`, while `torch.hub` expects `$TORCH_HOME/hub/checkpoints/`. The cache path and checks have been corrected.

The second GPU smoke job ran the baseline successfully, then failed while importing the official SAE class because `nnsight` attempted to create `/usr/local/lib/python3.11/site-packages/nnsight/nnsight.log` on a read-only overlay. The method runner now implements the same bias-free TopK SAE and contribution hook directly, matching the paper's computational steps without importing `dictionary-learning` at inference time.

The patched runner compiles locally, all shell scripts pass syntax checks, and `python validate.py --reference-only` passes. The next job reuses the same offline data/model artifacts and should exercise the direct FaCT inference path plus scoring.

The third GPU smoke job reached FaCT checkpoint loading, confirming the `nnsight` import blocker is fixed. It failed because the released checkpoint includes non-weight metadata entries `k` and `threshold`; the loader now validates the checkpoint TopK value and drops this metadata before loading encoder/decoder weights.

## Deviations from Paper

The first job evaluates a deterministic ImageNet validation subset instead of the full 50,000-image validation set to keep the smoke/core run within a short test allocation. The method itself is unchanged: the B-cos model, bias-free TopK SAE, hook placement, concept count, and sparsity match the paper's released DenseNet-121 Block 4/4 configuration.
