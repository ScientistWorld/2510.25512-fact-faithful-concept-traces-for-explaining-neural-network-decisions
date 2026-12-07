# Progress

## What Works

The workspace now contains a faithful FaCT execution path using the official code release. `scripts/method.sh` runs B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`; `scripts/baseline.sh` runs the matching pretrained B-cos baseline; `scripts/evaluate.sh` aggregates output artifacts into `scoring/scores.json`.

Continuation audit on 2026-05-27 found the implementation and evaluation intact. The method code performs the paper's actual computation rather than a surrogate: it loads the released B-cos DenseNet-121, inserts a bias-free TopK SAE at `features.norm5`, forwards reconstructed SAE features through the remaining classifier, and records gradient-times-activation concept contributions whose sums match the explained logit. The evaluator only reads generated artifacts from `checkpoints/` and does not import or rerun `method/`.

The fourth GPU job completed end-to-end. The reproduction reaches `core_claim`: the actual FaCT computation runs, preserves B-cos accuracy on the evaluated subset, and reports the faithfulness constraints needed to distinguish real concept decomposition from an unconstrained accuracy-only method.

The fifth GPU job expands this to `core_claim_plus`: FaCT runs on a broader 5,000-image subset spanning all 1,000 ImageNet classes, remains close to the paper's full-validation numbers, and keeps the completeness/sparsity constraints intact.

The sixth GPU job completed the full 50,000-image ImageNet validation run. This is the final packaged score for the environment.

Continuation audit on 2026-05-27 21:29 revalidated the workspace after the milestone reset. `python validate.py --compare` passes, all shell scripts pass syntax checks, and the main Python entrypoints compile. The audit found no surrogate-method or dishonest-evaluation issue; the only stale item was milestone metadata, which is now restored to `core_claim_plus`.

## Results

On the deterministic 200-image ImageNet validation subset, the B-cos DenseNet-121 baseline reached 84.5% top-1 and 95.5% top-5 accuracy. FaCT reached 84.5% top-1 and 94.5% top-5 accuracy with mean concept completeness absolute error 0.000225, mean relative error 0.0000413, 16 active SAE features per spatial token, and 16,384 total concepts. `python validate.py --compare` passed.

On the 5,000-image all-class subset, the B-cos baseline reached 76.68% top-1 and 92.74% top-5 accuracy. FaCT reached 75.28% top-1 and 91.92% top-5 accuracy with mean concept completeness absolute error 0.000215 and mean relative error 0.0000413. These are numerically plausible against the paper's 50,000-image reference of 77.302% top-1 for B-cos and 76.0% top-1 for FaCT.

On the full 50,000-image validation split, the B-cos baseline reached 77.298% top-1 and 93.242% top-5 accuracy, matching the paper's 77.302% top-1 and 93.234% top-5. FaCT reached 75.474% top-1 and 92.364% top-5 accuracy, close to the paper's 76.0% top-1 and 92.0% top-5. Mean concept completeness absolute error was 0.000213 and mean relative error was 0.0000408 with the fixed 16,384 concepts and TopK sparsity 16.

## Remaining

The reusable environment is complete for the main paper claim and restored to `core_claim_plus`. Remaining higher milestones would require adding secondary paper evaluations such as C2-score or concept deletion.

The continuation audit did not add those secondary evaluations because the paper reports them primarily as plots and user-study summaries rather than a compact numerical table for this DenseNet-121 target. Adding them would require defining new reproduction-specific numeric targets and additional compute; the current environment already cleanly supports the main accuracy-plus-faithfulness claim on full ImageNet validation.

## Issues

ImageNet cannot be redistributed directly. On this machine, `data/downloads/imagenet` is a symlink to the provided shared ImageNet tree. `scripts/download.sh` supports fresh machines by symlinking an externally provided ImageNet tree through `IMAGENET_ROOT`.

The first GPU smoke job failed before running inference because the B-cos checkpoint was cached at `data/downloads/torch/checkpoints/`, while `torch.hub` expects `$TORCH_HOME/hub/checkpoints/`. The cache path and checks have been corrected.

The second GPU smoke job ran the baseline successfully, then failed while importing the official SAE class because `nnsight` attempted to create `/usr/local/lib/python3.11/site-packages/nnsight/nnsight.log` on a read-only overlay. The method runner now implements the same bias-free TopK SAE and contribution hook directly, matching the paper's computational steps without importing `dictionary-learning` at inference time.

The patched runner compiles locally, all shell scripts pass syntax checks, and `python validate.py --reference-only` passes. The next job reuses the same offline data/model artifacts and should exercise the direct FaCT inference path plus scoring.

The third GPU smoke job reached FaCT checkpoint loading, confirming the `nnsight` import blocker is fixed. It failed because the released checkpoint includes non-weight metadata entries `k` and `threshold`; the loader now validates the checkpoint TopK value and drops this metadata before loading encoder/decoder weights.

## Deviations from Paper

The smoke/core jobs evaluated deterministic ImageNet validation subsets before scaling up. The final score uses the full 50,000-image ImageNet validation split. The method itself is unchanged: the B-cos model, bias-free TopK SAE, hook placement, concept count, and sparsity match the paper's released DenseNet-121 Block 4/4 configuration.

## Hardening (final iteration, 2026-12-07)

The gym now takes a concept layer per depth (`checkpoints/<method>/concepts_block{4,3}.pt`) and the evaluator
rebuilds predictions, contributions and explanation sizes on its own frozen B-cos DenseNet-121. The
explanation size is a gated operating point (230 / 370 concepts per image); top-1 and top-5 are ranked.
Reference (paper's released layers): 75.744 / 75.484 top-1 on the hidden test; channel baseline 72.664 / 70.972.
Details, shortcut scores and what is left open: `HARDENING.md`.
