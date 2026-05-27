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

## Deviations from Paper

The first job evaluates a deterministic ImageNet validation subset instead of the full 50,000-image validation set to keep the smoke/core run within a short test allocation. The method itself is unchanged: the B-cos model, bias-free TopK SAE, hook placement, concept count, and sparsity match the paper's released DenseNet-121 Block 4/4 configuration.
