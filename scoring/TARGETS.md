# Scoring Targets

Ranked: `scoring/scores_test.json`, written by `scripts/evaluate_test.sh` (no arguments; scores every
non-empty directory under `checkpoints/`). `scripts/evaluate_train.sh` writes the same numbers on the
visible train slice to `scoring/scores_train.json`.

| experiment | weight | ranked metrics (coefficient) | reported only | gates |
|---|---|---|---|---|
| `imagenet_accuracy_faithfulness` (Block 4/4) | 0.5 | `top1_accuracy` (1.0), `top5_accuracy` (0.15) | `active_concepts_per_image` (0) | K ≤ 16384, topk ≤ 16, mean concepts/image ≤ 230, exact contributions, reconstruction error ≤ 0.5 |
| `imagenet_block3_accuracy_faithfulness` (Block 3/4) | 0.5 | `top1_accuracy` (1.0), `top5_accuracy` (0.15) | `active_concepts_per_image` (0) | K ≤ 16384, topk ≤ 32, mean concepts/image ≤ 370, exact contributions, reconstruction error ≤ 0.5 |

Benefit: accuracy of the frozen network running on the concepts only. Constraints: faithfulness
(contributions sum to the logit), compactness (per-position and per-image explanation size), and the
concepts decomposing the network's own features (reconstruction). A constraint violation scores the
experiment as failed (top-1 = top-5 = 0).

Hidden-test values of the gym's own runs:

| method | B4 top-1 | B4 top-5 | B4 concepts/img | B3 top-1 | B3 top-5 | B3 concepts/img |
|---|---|---|---|---|---|---|
| `fact_densenet121` (reference, paper's released layers) | 75.744 | 92.396 | 224.3 | 75.484 | 92.572 | 361.4 |
| `bcos_channels` (baseline) | 72.664 | 89.340 | 166.3 | 70.972 | 89.756 | 293.4 |

Paired standard error of a top-1 difference between two layers on the hidden test: about 0.1 (Block 4/4)
and 0.12 (Block 3/4) points.
