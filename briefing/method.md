# Method

FaCT inserts a bias-free TopK sparse autoencoder into a pretrained B-cos network at an intermediate layer. Intermediate feature vectors are encoded into nonnegative sparse concept activations, decoded back to the original feature space, and the reconstructed features continue through the remaining classifier.

Because B-cos networks are dynamically linear and the SAE has no encoder, decoder, or reconstruction bias, the explained logit can be decomposed into concept contributions by multiplying each concept activation by its gradient for that logit. The implementation uses the official FaCT code release and the released DenseNet-121 `features.norm5` SAE checkpoint with 16,384 concepts and TopK sparsity 16.

The packaged method runner loads the released SAE checkpoint, inserts the SAE forward hook, evaluates ImageNet images, and writes per-image prediction and faithfulness artifacts.
