# Experiments

Both experiments ask the same question at two depths of a frozen ImageNet classifier: when the network
is forced to decide through a submitted concept layer, with exact concept contributions and a fixed
explanation size, how much of its accuracy survives? Everything except the concept layer (the network,
the images, the labels, the preprocessing, the operating point and the thresholds) is fixed by the
evaluator, which recomputes every number from the submitted layer.

## imagenet_accuracy_faithfulness (weight 0.5)

Concept layer at the last block (Block 4/4, 7×7×1024 features, directly before the classifier). Ranked
on top-1 (coefficient 1.0) and top-5 (0.15) accuracy on the 25,000 hidden-test ImageNet validation images,
at most 16384 concepts, at most 16 active per position and at most 230 distinct active concepts per image
on average. This establishes whether a faithful, compact concept decomposition can be had at the network's
last layer for a small accuracy cost relative to the unconstrained network (77.49 top-1), and whether a
method beats the reference (75.74) and the channel baseline (72.66).

## imagenet_block3_accuracy_faithfulness (weight 0.5)

The same at Block 3/4 (7×7×512 features), with a full dense block of the frozen network running on top of
the concepts: at most 16384 concepts, at most 32 active per position, at most 370 per image. Earlier layers
need more concepts for the same accuracy, so this is where the trade-off is hardest (reference 75.48,
channel baseline 70.97). It establishes whether gains carry across depth rather than only at the last
layer.

## Failure

A layer that cannot be loaded, breaks a cap, has non-finite outputs, whose contributions do not add up to
the logit, whose mean explanation exceeds the per-image budget, or that reconstructs less than half of the
feature energy, scores 0 top-1 and 0 top-5 in that experiment.
