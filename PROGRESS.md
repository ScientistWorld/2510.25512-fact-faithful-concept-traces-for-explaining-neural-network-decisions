# Progress

## What Works

The workspace now contains a faithful FaCT execution path using the official code release. `scripts/method.sh` runs B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`; `scripts/baseline.sh` runs the matching pretrained B-cos baseline; `scripts/evaluate.sh` aggregates output artifacts into `scoring/scores.json`.

## Results

No reproduced scores have been produced yet. The first GPU job will run the baseline, run FaCT on the same ImageNet subset, and compare results with `python validate.py --compare`.

## Remaining

Run the submitted GPU job, inspect `scoring/scores.json`, and only then update the milestone. If the core accuracy and completeness checks pass, extend toward C2-score or concept deletion on a small but non-trivial subset.

## Issues

ImageNet cannot be redistributed directly. On this machine, `data/downloads/imagenet` is a symlink to the provided shared ImageNet tree. `scripts/download.sh` supports fresh machines by symlinking an externally provided ImageNet tree through `IMAGENET_ROOT`.

The first GPU smoke job failed before running inference because the B-cos checkpoint was cached at `data/downloads/torch/checkpoints/`, while `torch.hub` expects `$TORCH_HOME/hub/checkpoints/`. The cache path and checks have been corrected.

The second GPU smoke job ran the baseline successfully, then failed while importing the official SAE class because `nnsight` attempted to create `/usr/local/lib/python3.11/site-packages/nnsight/nnsight.log` on a read-only overlay. The method runner now implements the same bias-free TopK SAE and contribution hook directly, matching the paper's computational steps without importing `dictionary-learning` at inference time.

The patched runner compiles locally, all shell scripts pass syntax checks, and `python validate.py --reference-only` passes. The next job reuses the same offline data/model artifacts and should exercise the direct FaCT inference path plus scoring.

The third GPU smoke job reached FaCT checkpoint loading, confirming the `nnsight` import blocker is fixed. It failed because the released checkpoint includes non-weight metadata entries `k` and `threshold`; the loader now validates the checkpoint TopK value and drops this metadata before loading encoder/decoder weights.

## Deviations from Paper

The first job evaluates a deterministic ImageNet validation subset instead of the full 50,000-image validation set to keep the smoke/core run within a short test allocation. The method itself is unchanged: the B-cos model, bias-free TopK SAE, hook placement, concept count, and sparsity match the paper's released DenseNet-121 Block 4/4 configuration.
