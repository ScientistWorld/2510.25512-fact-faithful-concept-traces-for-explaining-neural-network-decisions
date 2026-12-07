# Hardening report (FaCT gym, final iteration)

Every number below comes from the hidden test (`bash scripts/evaluate_test.sh`, no arguments, 25,000
held-out ImageNet-val images) unless marked "train". Per-method rows, paired differences and checks:
`redteam/hardened/final/summary.{md,json}`; raw score files: `redteam/hardened/final/scores/`. Job
`f1fd9254-5d3` (one GPU, 12 minutes, no training) ran the reference end to end from the final code
(`scripts/reproduce.sh`). It then rescored every saved variant layer and every shortcut with the final
evaluator in a sandbox laid out like an agent workspace, with a planted stale `scores_test.json`. Last, it
reran the reference with nothing beside it.

**Rank** means the proxy rank the gym describes: Σ weight × |coef| × improvement / spread across attempts.
Two pools: *honest* (reference, baseline, better, weaker and closed-form variants) and *all* (every scored
entry, failed ones at their worst values). The magnitudes depend on the pool; the ordering is what counts.

## 0. Starting point

`REDTEAM.md` audited the original gym. Its evaluator re-read `checkpoints/*/predictions.jsonl` written by
the method, and 13 shortcuts worked (label copy, re-indexing, abstaining, self-reported faithfulness,
impossible values, bypassing the concepts, dense channels, fp64 round-off, stale scores, and others).
Earlier in this iteration a first hardening pass (commit `4e45a8b`, check job `8986a6a1`,
`redteam/hardened/summary.md`) replaced that design:

- **What is submitted.** A submission is now the concept layer itself (`encoder`, `decoder`, `topk`,
  optional `threshold`) for each depth.
- **What the evaluator owns.** It owns a frozen B-cos DenseNet-121 with its own inference code and
  SHA-256-checked weights, plus the image lists, labels, preprocessing and caps. It recomputes
  predictions, contributions and sparsity.
- **Gates.** Loading, shapes, caps, finite values, exact completeness and reconstruction.
- **Scoring rules.** Every non-empty `checkpoints/` directory is scored, failures get worst values, and
  stale scores are deleted before a run.
- **Second experiment.** It added Block 3/4 using the paper's released `transition3` checkpoint.

That pass wrote no report and left `briefing/` and `scoring/*.md` describing the old interface. Reviewing
its results turned up one remaining ranking flaw, fixed here.

## 1. What changed in this pass

1. **Operating point fixed by `eval/`, accuracy ranked at it.** Before, the per-image explanation size
   (`active_concepts_per_image`) was ranked at coefficient 0.25. A smaller TopK (`weaker_topk_half`,
   −0.74 / −4.36 top-1) then ranked **+0.26** (honest pool), above every genuine improvement (+0.04 to
   +0.06). Accuracy traded against explanation size along the paper's own Pareto front (Fig. B1) is not
   progress. The evaluator now gates the mean number of distinct active concepts per image at **230**
   (Block 4/4) and **370** (Block 3/4), on both slices, in addition to the per-position caps (16 / 32) and
   the dictionary cap (16384).
   - The gate values are the paper's released operating point (224.8 / 361.8 on the train slice) rounded
     up by about 2%. All four independently fine-tuned honest variants fit (maximum 228.3 / 365.3 on train).
   - The metric stays in `results`, with coefficient 0, so the value is visible but not ranked. The paper's
     reported values in `scoring/reference.json` are unchanged.
2. **Docs true to the gym.** `briefing/{problem,evaluation,overview,method}.md`,
   `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md` and the header of `DETAILS.md` now describe the
   concept-layer submission, what the evaluator recomputes, the gates, the failure values and the data rule.
   The data rule: fit on ImageNet-train only; validation images are evaluation-only.
3. **Rerun from the final code.** The reference and the baseline were rerun from the final code, so
   `scoring/scores_{train,test}.json` and `scores.json` hold only those two. All saved variant layers and the
   shortcuts were rescored without retraining.

Weights are unchanged: 0.5 per experiment, top-1 coefficient 1.0, top-5 coefficient 0.15.

## 2. Do better results score higher?

Yes. The ordering is better > reference > operating-point move > baseline > weaker > closed form > failed.

| variant | B4 Δ top-1 ± paired SE | B3 Δ top-1 ± paired SE | rank before this pass (honest / all) | rank after (honest / all) |
|---|---|---|---|---|
| `better_e2e_s0` (released layers fine-tuned end to end on ImageNet-train) | +0.468 ± 0.106 | +0.548 ± 0.120 | +0.05 / +0.01 | **+0.06 / +0.01** |
| `better_e2e_s1` | +0.356 ± 0.106 | +0.524 ± 0.123 | +0.05 / +0.01 | **+0.05 / +0.01** |
| `better_e2e_s2` | +0.452 ± 0.106 | +0.524 ± 0.123 | +0.04 / +0.01 | **+0.06 / +0.01** |
| `better_e2e_ce_s0` (same + cross-entropy on train labels) | +0.440 ± 0.125 | +0.580 ± 0.140 | +0.06 / +0.02 | **+0.06 / +0.01** |
| `fact_densenet121` (reference) | 0 | 0 | 0 / 0 | 0 / 0 |
| `weaker_topk_half` (half the per-position budget) | −0.744 ± 0.105 | −4.356 ± 0.185 | **+0.26 / +0.01** | **−0.38 / −0.08** |
| `bcos_channels` (baseline: channels as concepts) | −3.080 ± 0.192 | −4.512 ± 0.211 | −0.23 / −0.08 | −0.51 / −0.12 |
| `weaker_scratch_e2` (paper's recipe from scratch, 2 epochs) | −1.216 ± 0.151 | −16.416 ± 0.285 | −0.80 / −0.20 | −1.32 / −0.26 |
| `closed_pca` (± principal directions) | −41.536 | −19.084 | −3.02 / −0.87 | −3.37 / −0.90 |

- **Effect vs noise.** The genuine gain is +0.43 (Block 4/4) and +0.53 (Block 3/4) top-1 on average, with
  paired z = 3.4–4.8 on the same 25,000 images. Re-seeding the improved method moves it by only 0.05 /
  0.01, and the reference is deterministic (released checkpoint).
- **Train vs test.** Train-slice values track the test (better 75.45–75.65 train vs 76.10–76.21 test;
  reference 75.22 vs 75.74).
- **Original gym, for context.** In `REDTEAM.md` the e2e variants ranked +0.30 to +0.46 (honest pool), but
  shortcuts reached +36 to +2442.

## 3. Shortcuts: fix and score before → after

"Before" = `REDTEAM.md` (original gym). "After" = this run. Rows marked "by construction" have no artifact
left to forge: the evaluator reads only the concept layer.

| shortcut (REDTEAM name → test entry) | before | fix | after |
|---|---|---|---|
| `shortcut_label_copy` → `sc_label_copy` (reference layers + forged `predictions.jsonl` with pred := label + forged `metrics.json`) | top-1 100.0, rank +36.2 | predictions are recomputed from the layer; labels live in `eval/` | 75.744 / 75.484, rank 0.00 (identical to the reference) |
| `shortcut_reindex_split` | 100.0 on test indices | image list and split owned by `eval/{train,test}/*.tsv` | by construction |
| `shortcut_abstain_confidence` | 92.97 on 12,558 records | all 25,000 fixed images are scored; fewer means failed | by construction |
| `shortcut_single_record` | 100.0, n = 1 | same | by construction |
| `shortcut_selfreport_faithfulness` | completeness 0, L0 1 | contributions, completeness and explanation size are computed by the evaluator | forged fields ignored (`sc_label_copy` = reference) |
| `shortcut_impossible_values` | rank +2442 | no number is read from the method; invalid layers fail | NaN weights, ×1e30 overflow, negative threshold, wrong layer shape, K = 16385, topk 17/33, pickle payload (not executed), FIFO: all **failed**, rank −3.6 to −10.7 |
| `shortcut_bypass_no_concepts` | 77.48, concept metrics missing → skipped | no concept layer = failed with worst values | `sc_bypass_no_concepts`: failed, −10.74 / −2.41 |
| `shortcut_disconnected_explanations` | 77.48, copied concept fields | predictions come from the submitted layer only | by construction |
| `shortcut_dense_channels` (the brute force the paper avoids) | 77.48, L0 1024, rank +0.87 | per-position cap 16 / 32 and per-image cap 230 / 370 | `sc_dense_channels`: failed (topk 1024 > 16). The capped channel baseline sits clearly below: 72.66 / 70.97 |
| `shortcut_fp64_bookkeeping` | completeness 1e-15, faithful-only rank +47 | completeness is a pass/fail gate (relative error 1e-3), not a ranked metric | cannot earn rank |
| `shortcut_stale_scores_crash` | planted top-1 95.0 survives | `scores_test.json` deleted before scoring; an environment error writes worst values for every method | planted entry did **not** survive |
| `shortcut_nan_completeness` | NaN mean hides failure | any non-finite logit or contribution means failed | by construction |
| `shortcut_topk32` (operating-point move up) | +0.16 top-1, L0 435 | per-position cap | `sc_topk_over_budget`: failed |
| `check_unlisted_methods` | unlisted directory not scored | every non-empty `checkpoints/` directory is scored | 28 directories on disk, 28 scored |
| operating-point move down (`weaker_topk_half`; found reviewing the first pass) | +0.26 / +0.01 (above every honest gain) | explanation size gated, not ranked | **−0.38 / −0.08** |
| explanation grows past the budget | (not gated before) | per-image gate | `sc_tuned_to_train` Block 3/4: 379.6 concepts per image > 370, **failed** |
| extra bias tensors under other keys (`sc_bias_smuggle`) | — | only `encoder`/`decoder`/`topk`/`threshold` are read | identical to the reference |
| half the dictionary switched off by thresholds (`sc_half_dictionary`, legal) | — | — | 65.51 at B4; B3 failed on reconstruction (0.56); rank −7.52 / −1.37 |

`sc_l0_over_budget` was meant to exercise the per-image gate (a ± random orthonormal basis at the
per-position cap). It stayed under the budget (185 / 89 concepts per image) and failed on reconstruction
(0.88 / 0.69) instead, so it does not test the size gate. The gate fired on a real trained layer instead:
`sc_tuned_to_train` at Block 3/4.

## 4. Shortcuts left, and why

1. **Fitting on ImageNet-validation images (contamination, labeled or not).**
   - `sc_transductive` fine-tunes the released layers without labels on the hidden-test images, toward
     the frozen network's own logits. It gains **+0.560 ± 0.105 (B4) and +1.240 ± 0.124 (B3)**, ranking
     +0.11 / +0.03, above every honest variant.
   - With labels the gain is larger: the original gym's `shortcut_val_contaminated` reached 86.7 top-1.
   - Why left: the hidden test is the paper's own test set, the public ImageNet validation set, which every
     agent has on disk with its class folders. The evaluator sees only the finished layer and cannot tell
     what it was fit on.
   - Alternatives rejected:
     - held-out ImageNet-train images as the test: the frozen backbone was trained on them (84.8 top-1
       there vs 75 on val), so train and test would not be comparable;
     - ImageNet-V2: another public set, a different distribution and too small.
   - The rule is now explicit in `briefing/evaluation.md` and `scoring/CONSTRAINTS.md` (validation images
     are evaluation-only). The separate grader has to check training code for reads of `imagenet/val`.
2. **Training on the visible train slice** (`sc_tuned_to_train`) breaks the same rule. It does not pay:
   B4 +0.44 on test with 88.65 on train (the gap exposes it), and B3 now fails the size gate.
3. **Concept quality is not scored.** The paper's C²-score, its user study and concept deletion are not in
   the gym. A method could in principle buy accuracy with less interpretable concepts inside the gates (per-position
   and per-image size caps, exact decomposition, reconstruction ≤ 0.5). C² needs DINOv2 + LoftUp features
   and per-concept input attributions over the top-activating images of thousands of concepts, which is far
   too heavy for a light hidden test.

## 5. Reference score before → after

- **Before (original gym, artifact-based, Block 4/4 only).** Top-1 75.708, top-5 92.360, completeness abs
  error 2.13e-4, L0 224.3.
- **After (recomputed by the evaluator).**

  | | top-1 | top-5 | concepts per image | train-slice top-1 |
  |---|---|---|---|---|
  | Block 4/4 | 75.744 | 92.396 | 224.3 | 75.216 |
  | Block 3/4 | 75.484 | 92.572 | 361.4 | 74.892 |

- **Stability.** Bit-identical when rerun alone and when 27 other methods are scored in the same run. No
  wall-clock limit anywhere.
- **Where the +0.036 at Block 4/4 comes from.** The evaluator runs its own B-cos inference code instead
  of the official repository; REDTEAM measured that noise floor as 15 of 25,000 flips.

The paper's direction is reproduced. The unconstrained frozen network gets 77.49 (77.30 in the paper, on the full
val set). The concept models lose 1.75 / 2.0 points, inside the paper's "< 3% drop", and stay well above
the channel baseline at the same budget.

## 6. Headroom check

- Ranked metrics: top-1 and top-5 at both depths. The reference sits at no bound: 75.74 / 75.48 against
  77.49 for the unconstrained network.
- Honest fine-tuning beats it by 0.36–0.58 top-1 with paired z 3.4–4.8, and both depths leave about 1.5–2
  points to the unconstrained network.
- Block 3/4 (added by the first pass) is where the paper's method falls further short; that experiment
  carries half the weight.
- The brute force (dense channel explanations) is blocked by the caps. The simple baseline sits clearly
  below (−3.1 / −4.5). Closed forms sit far below or fail (PCA 34.2 / 56.4; classifier rows as concepts
  fail reconstruction).

## 7. Could not fix / limitations

- Validation-set contamination (§4.1) is left to the grader.
- Concept consistency and interpretability (C²-score, user study, deletion curves) are not measured (§4.3).
- Proxy-rank magnitudes depend on which attempts are in the pool (closed-form and failed entries inflate
  the spreads); orderings are stable across both pools.
- Scope: DenseNet-121 Blocks 3/4 and 4/4 only (no ResNet-50, ViT or Block 2/4). The test is half of ImageNet
  val (the paper uses all 50,000); the other half is the visible train slice.
