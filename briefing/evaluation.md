# Evaluation

The core experiment compares a concept-explaining classifier against the same backbone without concept insertion on an ImageNet validation subset. The evaluator reads artifacts written by the method and baseline runs, then writes `scoring/scores.json`.

Primary benefit metrics are top-1 and top-5 classification accuracy. Constraint metrics check that the explanation remains sparse and faithful: concept contribution sums should match the explained logit, the evaluated concept count and TopK sparsity should stay fixed, and reconstruction error should be tracked.

The paper also evaluates concept consistency with the C2-score and concept deletion curves. Those are documented as extension targets after the first core run is established.
