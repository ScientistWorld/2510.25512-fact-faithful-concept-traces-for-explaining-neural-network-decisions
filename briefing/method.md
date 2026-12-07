# Method (reference: FaCT, Parchami-Araghi et al.)

FaCT inserts a bias-free TopK sparse autoencoder (SAE) into a frozen, pretrained B-cos network at an
intermediate layer. Each spatial feature vector `f` is encoded into concept activations
`u = TopK(ReLU(W f))` (no encoder bias), decoded to `f_hat = V^T u` (no decoder bias, no data whitening),
and the rest of the B-cos network runs on `f_hat`. Because B-cos layers are dynamic-linear and the SAE has
no bias, each logit equals the sum over concepts of activation × gradient (Eq. 9 of the paper), and each
concept activation can be attributed exactly to input pixels (Eq. 12).

The paper trains the SAEs for reconstruction only, on B-cos features of ImageNet-train images sampled
spatially by their contribution to the predicted logit (Appendix A), with Adam, warm-up + cosine schedule,
16 epochs, and a sweep over learning rate {1e-3, 1e-4}, K ∈ {8192, 16384} and TopK ∈ {8, 16, 32}; it
selects checkpoints on a held-out part of ImageNet-train, preferring runs with few dead or always-active
latents. The selected DenseNet-121 checkpoints (Table A1) are Block 4/4 (`features.norm5`, K=16384,
TopK=16, lr 1e-3) and Block 3/4 (`features.transition3`, K=16384, TopK=32, lr 1e-3).

## How the gym's reference is produced

`scripts/method.sh` runs `method/export_concepts.py`, which converts the authors' released checkpoints
(fetched by `scripts/download.sh`) into the gym's submission format under
`checkpoints/fact_densenet121/` (`encoder` = encoder weight, `decoder` = transposed decoder weight,
`topk` from the release; it refuses any checkpoint with a non-zero bias). No training is run: the
reference is the paper's own selected model. The official training code is vendored in `method/FaCT/`;
`method/run_fact.py` is the earlier stand-alone inference runner on the official B-cos code (not used for
scoring).

`scripts/baseline.sh` writes the channel baseline (`checkpoints/bcos_channels/`): the layer's own
channels as concepts (encoder = decoder = [I; −I]) at the same per-position budget, the comparison basis
the paper uses for its concepts.
