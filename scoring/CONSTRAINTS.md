# Constraints

For `imagenet_accuracy_faithfulness_densenet121`, keep the pretrained `densenet121_long` B-cos backbone, the ImageNet preprocessing, and the evaluated ImageNet subset fixed unless a new target explicitly changes them.

The method must use a bias-free TopK SAE inserted at `features.norm5`, with 16,384 concepts and TopK sparsity 16. Evaluation must report both accuracy and concept contribution completeness; increasing accuracy by bypassing the SAE hook, adding biases, using dense concept codes, or changing the backbone is out of scope for this target.
