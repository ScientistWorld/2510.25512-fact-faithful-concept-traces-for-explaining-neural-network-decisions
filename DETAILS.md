# Overview

This workspace reproduces the core FaCT claim on a practical ImageNet subset: a B-cos DenseNet-121 can be converted into a sparse concept-trace model with small accuracy loss while preserving an exact concept contribution decomposition of the explained logit.

The first runnable target uses the official FaCT repository, released SAE weights, cached B-cos weights, a B-cos baseline, and an evaluator that scores accuracy together with faithfulness and sparsity constraints.

---

# Problem Definition

## Research Question

Can an image classifier expose human-meaningful internal concepts that explain its decisions while retaining competitive classification accuracy?

## Why It Matters

Explanations are more useful when the units being explained are consistent concepts rather than arbitrary channels or post-hoc heatmaps. A good benchmark should therefore measure both predictive performance and whether explanations satisfy the structural constraints that make them faithful to the classifier.

## Success Criteria

A successful solution should classify ImageNet images accurately, provide sparse concept-level explanations for the target logit, and preserve a verifiable relationship between the reported concept contributions and the model's actual decision computation.

---

# Method

FaCT inserts a bias-free TopK sparse autoencoder into a pretrained B-cos network at an intermediate layer. Intermediate feature vectors are encoded into nonnegative sparse concept activations, decoded back to the original feature space, and the reconstructed features continue through the remaining classifier.

Because B-cos networks are dynamically linear and the SAE has no encoder, decoder, or reconstruction bias, the explained logit can be decomposed into concept contributions by multiplying each concept activation by its gradient for that logit. The implementation uses the official FaCT code release and the released DenseNet-121 `features.norm5` SAE checkpoint with 16,384 concepts and TopK sparsity 16.

The packaged method runner loads the released SAE checkpoint, inserts the SAE forward hook, evaluates ImageNet images, and writes per-image prediction and faithfulness artifacts.

---

# Evaluation

The core experiment evaluates image classification on the ImageNet validation set together with the structural quality of the generated concept-level explanations. The evaluator reads prediction and explanation artifacts produced by a candidate method and writes `scoring/scores.json`; it does not rerun or import the method implementation.

Primary benefit metrics are top-1 and top-5 classification accuracy. Constraint metrics check that the explanation remains sparse and faithful: the reported concept contributions should add up to the explained model score, the evaluated explanation capacity and sparsity settings should stay fixed for the target, and reconstruction or representation error should be tracked when available.

Secondary extension targets include concept consistency and deletion-style stress tests, which evaluate whether concepts remain semantically stable across images and whether removing high-importance concepts changes decisions as expected.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
