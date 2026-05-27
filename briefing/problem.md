# Problem Definition

## Research Question

Can an image classifier expose human-meaningful internal concepts that explain its decisions while retaining competitive classification accuracy?

## Why It Matters

Explanations are more useful when the units being explained are consistent concepts rather than arbitrary channels or post-hoc heatmaps. A good benchmark should therefore measure both predictive performance and whether explanations satisfy the structural constraints that make them faithful to the classifier.

## Success Criteria

A successful solution should classify ImageNet images accurately, provide sparse concept-level explanations for the target logit, and preserve a verifiable relationship between the reported concept contributions and the model's actual decision computation.
