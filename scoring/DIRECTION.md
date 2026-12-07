# Research Direction

Work on the concept layer itself: concepts that let the frozen network keep more of its accuracy at the
fixed explanation size, at both depths. The headroom is the gap between the reference (75.74 / 75.48
top-1) and the unconstrained network (77.49), largest at Block 3/4.

Directions that stay inside the problem: how the concept dictionary is learned (objective, data,
sampling of spatial positions, initialisation, schedule, dead or always-on concepts), how activations are
selected within the per-position and per-image budgets (per-concept thresholds, sharing concepts across
positions), and how the layer is adapted to the frozen network it feeds. Spending the explanation budget
better counts; moving it does not (it is fixed and gated).

Out of scope: bypassing the bottleneck, bias terms or anything that breaks the exact decomposition,
changing the frozen network or its preprocessing, and using ImageNet-validation images for anything but
the train-slice scores.
