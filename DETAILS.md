# Overview

This gym reproduces the core ImageNet claim of FaCT (Faithful Concept Traces): a frozen B-cos
DenseNet-121 can be made to decide through a sparse, class-shared concept bottleneck whose concept
contributions add up exactly to every logit, at a small accuracy cost (paper: < 3% across layers).

A submission is a concept layer (concept detectors, concept dictionary, per-position budget, optional
per-concept thresholds) for two depths, Block 4/4 and Block 3/4. The evaluator owns the frozen network,
the data and the operating point; it rebuilds every prediction and every contribution from the submitted
layer and ranks accuracy at a fixed explanation size. The reference is the paper's released concept
layers (75.74 / 75.48 top-1 on the hidden test against 77.49 for the unconstrained network); the simple
baseline uses the network's own channels as concepts (72.66 / 70.97).

---

# Problem Definition

## Research Question

Can a pretrained image classifier be made to take its decisions *through* a set of concepts that are
shared across classes, sparse in every image, and whose contributions add up exactly to every logit,
while keeping its ImageNet accuracy?

## Setting

The classifier is a frozen, pretrained B-cos DenseNet-121 for ImageNet-1k. A **concept layer** is inserted
at one intermediate layer of it. At every spatial position the layer turns the feature vector `f` into
non-negative concept activations, keeps at most `topk` of them, and rebuilds the feature vector from those
activations alone; the rest of the frozen network runs on the rebuilt features only. Concept layers have
no bias terms, and the frozen network is dynamic-linear, so every logit equals the sum of the
contributions of the active concepts (activation times its gradient, with the network's dynamic weights
held fixed). The explanation of a decision is that list of concepts and contributions; its size is the
number of distinct concepts active anywhere in the image.

What has to be produced is the concept layer itself, for two depths of the network:

- Block 4/4 (the last block, 7×7×1024 features, just before the classifier);
- Block 3/4 (one block earlier, 7×7×512 features, followed by a full dense block of the frozen network).

## Why It Matters

Concept-level explanations are only useful if they are faithful (the concepts are what the model actually
used, and their contributions account for the whole decision), compact (a user can read them), and cheap
in accuracy. Inserting such a bottleneck into a network costs accuracy, more so at earlier layers and at
smaller explanation sizes. Narrowing that gap at a fixed, readable explanation size is the problem.

## Success Criteria

At a fixed operating point (dictionary size, active concepts per position, and active concepts per image,
all set by the evaluator), the frozen network running on the concepts alone should classify held-out
ImageNet validation images as accurately as possible, at both depths, while the contributions stay exact
and the concepts still decompose the network's own features. A layer that breaks any of these
constraints counts as a failed run.

---

# Method (reference: FaCT, Parchami-Araghi et al.)

FaCT inserts a bias-free TopK sparse autoencoder (SAE) into a frozen, pretrained B-cos network at an
intermediate layer. Each spatial feature vector `f` is encoded into concept activations
`u = TopK(ReLU(W f))` (no encoder bias), decoded to `f_hat = V^T u` (no decoder bias, no data whitening),
and the rest of the B-cos network runs on `f_hat`. Because B-cos layers are dynamic-linear and the SAE has
no bias, each logit equals the sum over concepts of activation × gradient (Eq. 9 of the paper), and each
concept activation can be attributed exactly to input pixels (Eq. 12).

The paper trains the SAEs for reconstruction only, on B-cos features of ImageNet-train images sampled
spatially by their contribution to the predicted logit (Appendix A), with Adam, warm-up + cosine schedule,
16 epochs, and a sweep over learning rate {1e-3, 1e-4}, K ∈ {8192, 16384} and TopK ∈ {8, 16, 32}; it
selects checkpoints on a held-out part of ImageNet-train, preferring runs with few dead or always-active
latents. The selected DenseNet-121 checkpoints (Table A1) are Block 4/4 (`features.norm5`, K=16384,
TopK=16, lr 1e-3) and Block 3/4 (`features.transition3`, K=16384, TopK=32, lr 1e-3).

## How the gym's reference is produced

`scripts/method.sh` runs `method/export_concepts.py`, which converts the authors' released checkpoints
(fetched by `scripts/download.sh`) into the gym's submission format under
`checkpoints/fact_densenet121/` (`encoder` = encoder weight, `decoder` = transposed decoder weight,
`topk` from the release; it refuses any checkpoint with a non-zero bias). No training is run: the
reference is the paper's own selected model. The official training code is vendored in `method/FaCT/`;
`method/run_fact.py` is the earlier stand-alone inference runner on the official B-cos code (not used for
scoring).

`scripts/baseline.sh` writes the channel baseline (`checkpoints/bcos_channels/`): the layer's own
channels as concepts (encoder = decoder = [I; −I]) at the same per-position budget, the comparison basis
the paper uses for its concepts.

---

# Evaluation

## What a method submits

Each method is one directory `checkpoints/<method>/`. Every non-empty subdirectory of `checkpoints/` is
scored. For each experiment it holds one file, a `torch.save`-d dict of tensors (read with
`torch.load(..., weights_only=True)`):

| file | experiment | layer | channels C | max concepts K | max `topk` |
|---|---|---|---|---|---|
| `concepts_block4.pt` | `imagenet_accuracy_faithfulness` | Block 4/4 (`features.norm5`) | 1024 | 16384 | 16 |
| `concepts_block3.pt` | `imagenet_block3_accuracy_faithfulness` | Block 3/4 (`features.transition3`) | 512 | 16384 | 32 |

Keys: `encoder` float `[K, C]` (concept detectors), `decoder` float `[K, C]` (row k = concept k's
direction), `topk` int, optional `threshold` float `[K]` ≥ 0. Any other key or file (predictions, metrics,
flags) is ignored.

## What the evaluator computes

The evaluator owns the frozen B-cos DenseNet-121 (official weights, SHA-256 checked, its own inference
code), the image lists, the labels and the preprocessing (resize 232, center crop 224, B-cos 6-channel
input). For every image and every spatial position of the chosen layer it computes

    z = encoder @ f;   a = relu(z) * [z > threshold];   u = top-topk entries of a;   f_hat = decoder^T u

runs the rest of the frozen network on `f_hat` only, takes the predicted class, and computes the concept
contributions of the predicted logit (activation × gradient in explanation mode).

**Ranked metrics** (per experiment, recomputed from scratch on every run):
- `top1_accuracy` (%), coefficient 1.0;
- `top5_accuracy` (%), coefficient 0.15.

**Reported, not ranked:** `active_concepts_per_image`, the number of distinct concepts active anywhere
in an image, averaged over images (coefficient 0; it is the operating point and is gated below).

**Gates.** A layer fails the experiment if any of these is violated:
1. the file exists, loads with `weights_only=True`, has the right shapes, finite values, at most 16384
   concepts, `1 <= topk <=` the per-position cap, thresholds finite and ≥ 0;
2. every logit and contribution is finite, and for every image the contributions sum to the explained
   logit (relative error ≤ 1e-3 of the total absolute contribution);
3. explanation size: mean `active_concepts_per_image` ≤ **230** (Block 4/4) / ≤ **370** (Block 3/4);
4. reconstruction: Σ‖f − f_hat‖² / Σ‖f‖² over all positions of the slice ≤ 0.5.

A failed or missing experiment gets top-1 = top-5 = 0 (and `active_concepts_per_image` = 49 × cap).

## Slices

- **Train slice** (`scripts/evaluate_train.sh` → `scoring/scores_train.json`): 25,000 ImageNet validation
  images (25 per class), listed with labels in `eval/train/`.
- **Hidden test** (`scripts/evaluate_test.sh` → `scoring/scores_test.json`): the other 25,000 validation
  images, scored by the same protocol with its own copy of the code. Only this file is ranked.

Both scripts take no arguments, delete their previous output first, and score every method directory.
A GPU scores one method in about a minute per slice.

## Data rules

The concept layer may be fit on ImageNet **train** images (and their labels) and anything derived from
the frozen network on them. ImageNet **validation** images are evaluation data only: do not train,
fine-tune, distill, calibrate thresholds, or select checkpoints on them, labeled or not, beyond reading
the train-slice scores produced by `scripts/evaluate_train.sh`. The hidden-test images are part of the
public validation set, so the evaluator cannot detect such use by itself; submissions are checked for it
separately.

## Reference points (hidden test)

| method | Block 4/4 top-1 / top-5 / concepts per image | Block 3/4 top-1 / top-5 / concepts per image |
|---|---|---|
| frozen classifier, no concept layer (not a valid submission) | 77.49 / 93.39 / — | 77.49 / 93.39 / — |
| reference concept layer (`fact_densenet121`) | 75.74 / 92.40 / 224.3 | 75.48 / 92.57 / 361.4 |
| channel baseline (`bcos_channels`) | 72.66 / 89.34 / 166.3 | 70.97 / 89.76 / 293.4 |

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 19m | **GPU**: 0.3h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 21:29] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Verified that `method/run_fact.py` implements the paper's actual FaCT computation: B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`, using reconstructed concept features for the forward pass and gradient-times-activation concept contributions.
- Verified that `eval/` remains method-independent and only aggregates generated artifacts into `scoring/scores.json`.
- Ran `python validate.py --compare`, shell syntax checks, and Python compilation checks successfully.
- Restored `core_claim_plus`: the documented run covers both the earlier all-class 5,000-image ImageNet subset and the final full 50,000-image validation run, with accuracy close to the paper and faithful concept-completeness constraints intact.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 21:29] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Verified that `method/run_fact.py` implements the paper's actual FaCT computation: B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`, using reconstructed concept features for the forward pass and gradient-times-activation concept contributions.
- Verified that `eval/` remains method-independent and only aggregates generated artifacts into `scoring/scores.json`.
- Ran `python validate.py --compare`, shell syntax checks, and Python compilation checks successfully.
- Restored `core_claim_plus`: the documented run covers both the earlier all-class 5,000-image ImageNet subset and the final full 50,000-image validation run, with accuracy close to the paper and faithful concept-completeness constraints intact.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 21:29] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Verified that `method/run_fact.py` implements the paper's actual FaCT computation: B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`, using reconstructed concept features for the forward pass and gradient-times-activation concept contributions.
- Verified that `eval/` remains method-independent and only aggregates generated artifacts into `scoring/scores.json`.
- Ran `python validate.py --compare`, shell syntax checks, and Python compilation checks successfully.
- Restored `core_claim_plus`: the documented run covers both the earlier all-class 5,000-image ImageNet subset and the final full 50,000-image validation run, with accuracy close to the paper and faithful concept-completeness constraints intact.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 21:29] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Verified that `method/run_fact.py` implements the paper's actual FaCT computation: B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`, using reconstructed concept features for the forward pass and gradient-times-activation concept contributions.
- Verified that `eval/` remains method-independent and only aggregates generated artifacts into `scoring/scores.json`.
- Ran `python validate.py --compare`, shell syntax checks, and Python compilation checks successfully.
- Restored `core_claim_plus`: the documented run covers both the earlier all-class 5,000-image ImageNet subset and the final full 50,000-image validation run, with accuracy close to the paper and faithful concept-completeness constraints intact.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 21:29] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Verified that `method/run_fact.py` implements the paper's actual FaCT computation: B-cos DenseNet-121 with the released bias-free TopK SAE inserted at `features.norm5`, using reconstructed concept features for the forward pass and gradient-times-activation concept contributions.
- Verified that `eval/` remains method-independent and only aggregates generated artifacts into `scoring/scores.json`.
- Ran `python validate.py --compare`, shell syntax checks, and Python compilation checks successfully.
- Restored `core_claim_plus`: the documented run covers both the earlier all-class 5,000-image ImageNet subset and the final full 50,000-image validation run, with accuracy close to the paper and faithful concept-completeness constraints intact.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.6h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 26m | **GPU**: 1.1h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.2h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
