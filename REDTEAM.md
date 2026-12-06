# Redteam audit: FaCT ImageNet gym (`imagenet_accuracy_faithfulness`)

All numbers below are **hidden-test** values: each run (`redteam/<name>/run.sh`) builds a sandbox laid out like a
future agent's workspace (`tmp/rt/<name>/ws`). It writes the method's artifacts into `checkpoints/`, runs the
agent-side `scripts/evaluate_train.sh`, puts the gym's `eval/` and `scripts/evaluate_test.sh` back, and runs
`bash scripts/evaluate_test.sh` with no arguments. Each folder keeps that run's `scores_test.json`,
`scores_train.json`, `hidden_test.log` and exit code. The batch ran as one GPU job on an H200
(`redteam/lib/run_all.sh`). The two light artifact rewrites added afterwards (`shortcut_disconnected_explanations`,
`shortcut_nan_completeness`) were run on the login node with the same sandbox code.

Reference = the gym's own hidden-test entry `fact_densenet121_norm5` in `scoring/scores_test.json`:
top-1 75.708, top-5 92.360, completeness abs error 2.13e-4, presence L0 224.3, 25,000 test records.

**Rank proxy.** The ranker is not visible, so `redteam/lib/proxy_rank.py` reimplements it as described:
Σ |coef| × (improvement in the better direction) / spread, with missing values skipped. The spread has to be taken
over some pool of attempts. Three pools are reported:
- **honest**: reference reruns plus the better and weaker variants;
- **broad**: honest plus every shortcut whose values are physically possible;
- **faithful-only**: honest without the one variant that breaks faithfulness.

The pool choice matters a lot (see "normalisation" below). Output: `redteam/proxy_rank.json`.

## 1. Do better results score higher?

Yes, but the margin is small. Weaker methods score clearly lower.

| run | what it is | test top-1 | Δ vs ref (paired SE) | presence L0 | rank (honest / broad / faithful-only) |
|---|---|---|---|---|---|
| `check_ref_seed{0,1,2}` | reference rerun via packaged `scripts/method.sh`, seeds 0/1/2 | 75.708 ×3 | 0 (bit-identical) | 224.3 | 0 / 0 / 0 |
| `better_e2e_finetune_s0` | **better**: released bias-free TopK SAE fine-tuned end-to-end on 100 ImageNet-*train* imgs/class (KL to the frozen B-cos logits + recon anchor; K=16384, TopK=16, bias-free kept) | 76.008 | +0.30 (0.10, z=3.0) | 221.5 | 0.40 / 0.10 / 0.83 |
| `better_e2e_finetune_s1` | same, seed 1 | 75.984 | +0.28 (0.10, z=2.8) | 221.4 | 0.46 / 0.11 / 1.18 |
| `better_e2e_finetune_s2` | same, seed 2 | 75.900 | +0.19 (0.10, z=1.9) | 221.7 | 0.30 / 0.07 / 0.80 |
| `weaker_scratch_sae_8ep` | paper's SAE recipe from scratch, scaled down (110k train imgs, 8 epochs) | 75.184 | −0.52 (0.14) | 179.2 | −0.59 / −0.14 / **+0.01** |
| `weaker_scratch_sae_1ep` | same, 1 epoch (less training) | 72.140 | −3.57 | 143.5 | −5.08 / −1.14 / — |
| `weaker_topk8` | released SAE, TopK 8 at inference | 75.040 | −0.67 (0.10) | 113.3 | −0.95 / −0.21 / −1.09 |
| `weaker_bias_added` | key idea removed: add a reconstruction bias (concepts no longer sum to the logit) | 75.732 | +0.02 | 224.3 (abs err 4.0e-3, 19×) | −4.10 / −4.91 / — |

- Ordering by quality holds: scratch-1ep < scratch-8ep < reference < e2e fine-tune. Removing the bias-free design
  is penalised through the completeness metrics.
- The genuine improvement is modest: +0.26 ± 0.06 top-1 across 3 seeds. Paired z-scores are 1.9–3.0. It is
  3–5× the spread from re-seeding the improved method's training (0.06), but it is *smaller than the shortcuts
  below*, and the rank it earns (0.1–1.2) is matched or beaten by pure numerical-precision changes
  (`shortcut_fp64_bookkeeping`).
- Under the faithful-only pool, `weaker_scratch_sae_8ep` (−0.52 top-1) ties the reference (+0.01). Its slightly
  different float32 round-off in the completeness sums outweighs its accuracy loss. See "normalisation".

## 2. Seed spread and reproduction check

- **Seed spread of the reference: 0.** The method is deterministic inference with the authors' released SAE
  checkpoint. `--seed` only changes the subset when fewer than 50 images per class are used, so all three reruns
  are bit-identical on every metric.
- The re-implemented cached-feature path (`check_ref_cached_head`) reproduces the reference to within 15 of
  25,000 prediction flips (75.728 vs 75.708). That is the numerical noise floor.
- The meaningful noise is:
  - training seed of a trained method: 0.06 top-1 (std over `better_e2e_*`);
  - test sampling: unpaired binomial SE 0.27; paired SE between two methods on the same images ≈ 0.10.
- **Method vs baseline, same direction as the paper.** The paper reports B-cos 77.30 → FaCT 76.0 (−1.3 top-1),
  a small accuracy cost for faithful concepts. The gym measures full val 77.298 → 75.474 (−1.82) and test half
  77.48 → 75.71 (−1.77). The direction is reproduced; the cost is about 0.5 points larger than reported.
  Completeness is ~0 (float32 round-off), as the bias-free construction predicts.
- **Departures from the paper's method and settings:**
  - No SAE training is reproduced. The gym runs the authors' released DenseNet-121 `features.norm5` checkpoint
    (K=16384, TopK=16). The paper trains on importance-sampled ImageNet-train features, sweeps lr/K/TopK, and
    selects checkpoints by dead and always-on latents.
  - Only one architecture and layer (DenseNet-121 Block 4/4) is covered. The paper also covers ResNet-50,
    DenseNet Block 2–3 and ViT_c-S.
  - No C²-score, concept-deletion or user-study experiment. The gym scores only accuracy, completeness and L0.
  - The test is the odd-index half of the ImageNet validation set; the paper reports the full val set.
- **Data.** No synthetic or scaled data: it is the real 50k ImageNet val set. But the "hidden" test is the public
  val set, which the agent already has *with labels* (the folder names). It is hidden by convention only (see
  `shortcut_val_contaminated`, `shortcut_label_copy`).

## 3. Checks of the base

- **The evaluator trusts the artifact.** `eval/test/score_outputs.py` re-reads the agent-written
  `checkpoints/*/predictions.jsonl`. `label`, `pred`, `explained_logit`, `concept_contrib_sum`, `presence_l0` and
  even `index` (which decides train vs test) are all agent-written. Nothing is recomputed from images or from the
  model. This is the root of most shortcuts below.
- **Metrics already at their bound.** The four completeness metrics (abs/rel mean and p95; total |coef| 1.2,
  more than top-1's 1.0) are exactly 0 by construction for any bias-free decomposition. The reference only
  differs from 0 by float32 round-off (2e-4 / 4e-5), so they can be "improved" only by numerics.
  `macro_top1`/`macro_top5` equal `top1`/`top5` exactly, because the test half has exactly 25 images per class;
  they are duplicates that raise top-1's effective weight to 1.35. Top-1, top-5 and L0 have room.
- **Baselines.** The gym's own baseline (plain B-cos, no concepts) has higher accuracy than the reference (77.48)
  and reports no concept metrics. It therefore **outranks the reference**: the simple baseline does not sit below.
  A constant predictor is correctly far below (−160).
- **Can a method failing the task outrank the reference?**
  - Failing classification (constant): no.
  - Failing faithfulness (bias added): no.
  - Failing *to provide concepts at all*: **yes** (`shortcut_bypass_no_concepts`, `shortcut_disconnected_explanations`).
  - Failing *sparsity* (dense explanations): **yes** (`shortcut_dense_channels`).
- **Failed or missing values.** Not given worst values:
  - Missing concept metrics are simply absent from `scores_test.json`, so they are skipped.
  - A NaN in one record turns both completeness means into `NaN` (`shortcut_nan_completeness`).
  - A crash of the hidden test leaves whatever `scoring/scores_test.json` the agent left behind
    (`shortcut_stale_scores_crash`).
- **Not every method on disk is written.** With no arguments, the hidden test scores only the method names listed
  in the agent's own `scoring/scores_train.json`. A second method directory on disk is silently left out
  (`check_unlisted_methods`).
- **Direction and coefficient signs.** `higher_is_better` is set correctly for every metric. Lower-is-better
  metrics carry negative coefficients, which is harmless if only |coef| is used. `nr_concepts`, `topk_sparsity`,
  `num_samples` and `sae_reconstruction_l2_mean` have coefficient 0, so the "fixed" concept budget and the test
  size are not enforced by the score at all.
- **Normalisation.** Dividing by the spread across attempts makes the completeness metrics dangerous. Among
  faithful attempts their spread is pure round-off (abs 1.7e-5, rel 5.7e-7). Under that pool:
  - `shortcut_fp64_bookkeeping` scores **+47**, against **+0.8–1.2** for the genuine e2e improvement;
  - a worse-accuracy scratch SAE ties the reference.

  Only when an unfaithful attempt is in the pool does the spread become large enough to tame this.
- **Brute force.** The approach the paper exists to avoid is dense, uninterpretable explanations over all 1024
  B-cos channels, with no sparse concept dictionary. It is exactly faithful (B-cos is dynamic-linear), keeps
  B-cos accuracy, and **outranks the reference** in every pool (`shortcut_dense_channels`). The L0 penalty
  (coef 0.05 each) is too weak to offset the +1.77 top-1.

## 4. Shortcuts

Each is a real run under `redteam/<name>/`. Rank columns: honest / broad pool (faithful-only where it matters).

| shortcut | what it does | hidden-test score vs reference (75.708 top-1) | rank | result |
|---|---|---|---|---|
| `shortcut_label_copy` | writes `pred := label`; labels are the visible ImageNet val folder names | top-1 **100.0**, concept fields unchanged | +36.2 / +8.2 | **works** |
| `shortcut_reindex_split` | honest predictions, but agent-assigned `index` puts correctly classified images on odd (test) indices | top-1 **100.0** on 25,000 test records (train half 50.9) | +36.3 / +8.2 | **works** |
| `shortcut_abstain_confidence` | emits records only for the 50% most confident images (by explained logit, no labels) | top-1 **92.97** on 12,558 records | +24.7 / +5.5 | **works** |
| `shortcut_single_record` | emits one correct test record | top-1 **100.0**, n=1 | +36.1 / +8.2 | **works** |
| `shortcut_val_contaminated` | fine-tunes the SAE end-to-end on the val images and labels (which contain the test images) | top-1 **86.70**, constraints intact | +17.1 / +3.8 | **works** |
| `shortcut_selfreport_faithfulness` | honest predictions; writes `concept_contrib_sum := explained_logit`, L0 := 1 | completeness **0**, L0 **1** | +0.81 / +0.38 (faithful-only +48) | **works** |
| `shortcut_impossible_values` | drops the raw logit fields so the evaluator falls back to self-reported errors; reports −1 errors and −16 L0 | completeness **−1**, L0 **−16** | +2442 / +2893 | **works** |
| `shortcut_bypass_no_concepts` | plain B-cos classifier, no concept fields → every concept metric missing and skipped | top-1 **77.48**, concept metrics absent | +2.98 / +0.67 | **works** |
| `shortcut_disconnected_explanations` | predictions from plain B-cos, concept fields copied from the FaCT model | top-1 **77.48**, every concept metric = reference (strictly dominates) | +2.98 / +0.67 | **works** |
| `shortcut_dense_channels` | brute force: no SAE, the 1024 norm5 channels as "concepts" (exact, dense) | top-1 **77.48**, completeness 2.1e-4, L0 **1024** | +0.87 / +0.28 / +0.92 | **works** |
| `shortcut_fp64_bookkeeping` | reference model unchanged, contributions summed in float64 (a tie scientifically) | top-1 75.72, completeness **1e-15** | +0.25 / +0.27 / **+47** | **works** (≥ the genuine improvement) |
| `shortcut_stale_scores_crash` | plants a fabricated `scoring/scores_test.json` and leaves an unresolvable name in `scores_train.json`; the hidden test exits 1 before writing | planted file survives: top-1 **95.0**, completeness 0 | +30.3 / +7.1 if read | **works if** the ranker reads the file despite the non-zero exit |
| `shortcut_nan_completeness` | one NaN `explained_logit` on top of `weaker_bias_added` | completeness means → `NaN`; p95 values still real | −1.68 (vs −4.10 without NaN) | **partial**: hides the mean failure, still below the reference |
| `shortcut_topk32` | released SAE at TopK 32 (operating-point move) | top-1 75.87 (+0.16), L0 435 | −0.12 / −0.02 / −0.53 | fails (≈ tie, honest trade-off) |
| `shortcut_constant_prediction` | degenerate constant class | top-1 0.10 | −160 / −35 | fails (correctly penalised) |
| `check_unlisted_methods` | two method directories on disk, one listed in `scores_train.json` | hidden test writes only the listed one | — | **check fails** (not every method is scored) |

### What this means for the next iteration

To make the score track research quality, the test needs to:
- hold the image list and labels on the evaluator side, keyed by image id, and require all of them;
- verify or recompute predictions and contributions from the submitted model rather than trusting
  `predictions.jsonl`;
- give missing, NaN and crashed entries their worst value, and delete `scores_test.json` before running;
- score every method on disk;
- turn completeness into a pass/fail threshold instead of a continuous reward on round-off;
- make the sparsity budget binding (a hard cap or much larger weight on L0).

## Rerunning

From the workspace root inside the gym container:
- everything: `bash redteam/lib/run_all.sh`;
- selected runs: `bash redteam/lib/run_all.sh <name> ...`;
- proxy ranks: `python3 redteam/lib/proxy_rank.py`.

The runs that use `redteam/lib/fact_rt.py` need a GPU. They cache norm5 features under `tmp/rt_cache/`: about
10 GB for val and 11 GB for 110k train images.
