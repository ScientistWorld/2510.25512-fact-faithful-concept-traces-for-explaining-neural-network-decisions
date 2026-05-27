# Evaluation

The core experiment evaluates image classification on the ImageNet validation set together with the structural quality of the generated concept-level explanations. The evaluator reads prediction and explanation artifacts produced by a candidate method and writes `scoring/scores.json`; it does not rerun or import the method implementation.

Primary benefit metrics are top-1 and top-5 classification accuracy. Constraint metrics check that the explanation remains sparse and faithful: the reported concept contributions should add up to the explained model score, the evaluated explanation capacity and sparsity settings should stay fixed for the target, and reconstruction or representation error should be tracked when available.

Secondary extension targets include concept consistency and deletion-style stress tests, which evaluate whether concepts remain semantically stable across images and whether removing high-importance concepts changes decisions as expected.
