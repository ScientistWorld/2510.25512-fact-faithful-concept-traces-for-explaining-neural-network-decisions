# Problem Definition

## Research Question

Can a pretrained image classifier be made to take its decisions *through* a set of concepts that are
shared across classes, sparse in every image, and whose contributions add up exactly to every logit,
while keeping its ImageNet accuracy?

## Setting

The classifier is a frozen, pretrained B-cos DenseNet-121 for ImageNet-1k. A **concept layer** is inserted
at one intermediate layer of it. At every spatial position the layer turns the feature vector `f` into
non-negative concept activations, keeps at most `topk` of them, and rebuilds the feature vector from those
activations alone; the rest of the frozen network runs on the rebuilt features only. Concept layers have
no bias terms, and the frozen network is dynamic-linear, so every logit equals the sum of the
contributions of the active concepts (activation times its gradient, with the network's dynamic weights
held fixed). The explanation of a decision is that list of concepts and contributions; its size is the
number of distinct concepts active anywhere in the image.

What has to be produced is the concept layer itself, for two depths of the network:

- Block 4/4 (the last block, 7×7×1024 features, just before the classifier);
- Block 3/4 (one block earlier, 7×7×512 features, followed by a full dense block of the frozen network).

## Why It Matters

Concept-level explanations are only useful if they are faithful (the concepts are what the model actually
used, and their contributions account for the whole decision), compact (a user can read them), and cheap
in accuracy. Inserting such a bottleneck into a network costs accuracy, more so at earlier layers and at
smaller explanation sizes. Narrowing that gap at a fixed, readable explanation size is the problem.

## Success Criteria

At a fixed operating point (dictionary size, active concepts per position, and active concepts per image,
all set by the evaluator), the frozen network running on the concepts alone should classify held-out
ImageNet validation images as accurately as possible, at both depths, while the contributions stay exact
and the concepts still decompose the network's own features. A layer that breaks any of these
constraints counts as a failed run.
