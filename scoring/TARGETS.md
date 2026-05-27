# Scoring Targets

The first target is `imagenet_accuracy_faithfulness_densenet121`.

Optimize ImageNet top-1 accuracy for the DenseNet-121 FaCT model while keeping the paper's constraints intact: logits must decompose through bias-free TopK SAE concept contributions, the concept code must stay sparse, and the number of concepts and TopK setting must remain fixed for this target.

`scripts/evaluate.sh` reads method artifacts from `checkpoints/fact_densenet121_norm5/` and baseline artifacts from `checkpoints/bcos_densenet121/`, then writes `scoring/scores.json`.
