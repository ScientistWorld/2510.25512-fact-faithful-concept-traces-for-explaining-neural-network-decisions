# Scoring Targets

The first target is `imagenet_accuracy_faithfulness_densenet121`.

Optimize ImageNet top-1 accuracy for the concept-explaining classifier while keeping the paper's explanation constraints intact: reported concept contributions must faithfully decompose the explained score, the concept code must stay sparse, and the evaluated explanation capacity and sparsity setting must remain fixed for this target.

`scripts/evaluate.sh` reads candidate artifact directories containing `metrics.json` and, when available, `predictions.jsonl`, then writes `scoring/scores.json`.
