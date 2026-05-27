# Train/Test Evaluation Design Notes

## What I Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval/train/` and writes `scoring/scores_train.json`; the test script invokes `eval/test/` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults. The split scripts discover artifact directories or resolve methods from train scores rather than defaulting to a fixed method name.
- Checked for train/test leakage with greps for cross-imports and path references. No `eval/train` to `eval/test` imports, or the reverse, were found.
- Checked for paper-agreement metric names. The scoring schema does not use paper-value deviation, published-number fit, or reproduction-error style metrics.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split scripts.

## What I Changed

- Strengthened both `eval/train/score_outputs.py` and `eval/test/score_outputs.py` to recompute top-1 correctness from `pred` and `label` when those raw fields exist, instead of trusting the derived `top1_correct` flag.
- Strengthened concept-completeness scoring to recompute absolute and relative errors from `explained_logit` and `concept_contrib_sum` when those raw fields exist, instead of trusting precomputed error fields.
- Added macro top-1 and macro top-5 accuracy to reduce the value of class-skewed shortcuts.
- Added p95 absolute and relative completeness errors to expose tail failures that can be hidden by mean completeness.
- Added per-slice scoring of `presence_l0_mean`, `signed_contribution_l0_mean`, and `sae_reconstruction_l2_mean` from prediction records when present.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Set `nr_concepts` and `topk_sparsity` coefficients to `0.0` audit fields. Treating them as simple lower-is-better metrics would reward breaking the fixed target configuration rather than genuine improvement.

## Runtime Concerns for the Runner Iteration

- Top-5 accuracy still falls back to the derived `top5_correct` flag when artifacts do not include `top5` or `top5_indices`. Existing artifacts appear to lack raw top-5 indices, so a future method could still game that secondary metric unless method outputs are expanded later.
- Baseline artifacts do not contain concept fields, so concept metrics are only emitted for concept-bearing methods. This matches the current benchmark shape, but runners should watch for missing concept metrics in future proposed-method artifacts.
- The paper markdown path provided in the prompt was not present on disk during this source-only pass, so metric choices were based on the existing workspace targets, method artifacts, and scoring docs.
