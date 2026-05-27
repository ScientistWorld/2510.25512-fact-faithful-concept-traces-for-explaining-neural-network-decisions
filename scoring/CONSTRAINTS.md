# Constraints

For `imagenet_accuracy_faithfulness_densenet121`, keep the reference classifier family, ImageNet preprocessing, and evaluated ImageNet subset fixed unless a new target explicitly changes them.

The method must preserve the target's fixed concept capacity and sparsity budget. Evaluation must report both accuracy and concept contribution completeness; increasing accuracy by bypassing the concept bottleneck, using dense explanations, changing the reference classifier scale, or altering the data split is out of scope for this target.
