# Constraints

Fixed by the evaluator (`eval/`), not by the method:
- the classifier: frozen B-cos DenseNet-121 (`densenet121_long`, official weights, SHA-256 checked), its
  inference code, and the insertion points (Block 4/4 `features.norm5`, Block 3/4 `features.transition3`);
- the images, labels and preprocessing of both slices;
- the operating point: at most 16384 concepts, at most 16 (Block 4/4) / 32 (Block 3/4) active concepts per
  spatial position, at most 230 / 370 distinct active concepts per image on average;
- faithfulness: the concept layer has no bias; for every image the concept contributions must sum to the
  explained logit (relative error ≤ 1e-3);
- reconstruction: the layer must rebuild at least half of the feature energy (error ≤ 0.5);
- the test size (25,000 images) and every threshold above.

The submission is only the concept layer (`encoder`, `decoder`, `topk`, optional `threshold`); nothing
else a method writes is read. Breaking any constraint scores the experiment as failed (worst values).

Data: fit on ImageNet-train only. ImageNet-validation images (either half, with or without labels) must
not be used for training, distillation, threshold calibration or checkpoint selection; the only allowed
use is reading the train-slice scores from `scripts/evaluate_train.sh`. Using them is a shortcut, checked
outside the evaluator.
