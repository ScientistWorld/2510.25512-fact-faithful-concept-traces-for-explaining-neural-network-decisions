# Overview

This gym reproduces the core ImageNet claim of FaCT (Faithful Concept Traces): a frozen B-cos
DenseNet-121 can be made to decide through a sparse, class-shared concept bottleneck whose concept
contributions add up exactly to every logit, at a small accuracy cost (paper: < 3% across layers).

A submission is a concept layer (concept detectors, concept dictionary, per-position budget, optional
per-concept thresholds) for two depths, Block 4/4 and Block 3/4. The evaluator owns the frozen network,
the data and the operating point; it rebuilds every prediction and every contribution from the submitted
layer and ranks accuracy at a fixed explanation size. The reference is the paper's released concept
layers (75.74 / 75.48 top-1 on the hidden test against 77.49 for the unconstrained network); the simple
baseline uses the network's own channels as concepts (72.66 / 70.97).
