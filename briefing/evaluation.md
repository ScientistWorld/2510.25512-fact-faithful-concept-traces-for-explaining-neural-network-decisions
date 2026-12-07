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
