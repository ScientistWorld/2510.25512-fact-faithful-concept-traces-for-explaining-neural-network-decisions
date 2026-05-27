# Experiments

## imagenet_accuracy_faithfulness_densenet121

This experiment checks whether the reproduced model retains useful ImageNet classification accuracy while producing sparse concept-level outputs that exactly account for the explained logit. The baseline is the pretrained B-cos DenseNet-121 without an inserted concept layer; the reproduced method is the corresponding FaCT model evaluated on the same images.
