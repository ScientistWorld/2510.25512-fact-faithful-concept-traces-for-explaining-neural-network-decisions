# Overview

This workspace reproduces the core FaCT claim on a practical ImageNet subset: a B-cos DenseNet-121 can be converted into a sparse concept-trace model with small accuracy loss while preserving an exact concept contribution decomposition of the explained logit.

The first runnable target uses the official FaCT repository, released SAE weights, cached B-cos weights, a B-cos baseline, and an evaluator that scores accuracy together with faithfulness and sparsity constraints.
