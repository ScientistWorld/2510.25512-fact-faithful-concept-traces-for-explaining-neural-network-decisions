"""Frozen B-cos DenseNet-121 ("densenet121_long" of the B-cos-v2 model zoo), evaluator copy.

This is a self-contained re-implementation of the *inference* path of the official
B-cos-v2 code (BcosConv2d with B=2 and unit-norm weights, uncentered batch norm
without bias in eval mode, average pooling, no ReLUs, 1x1 B-cos classifier followed by
global average pooling). The evaluator uses it instead of importing the B-cos repository
from the workspace, so scoring never executes code that a submission could have edited.
The weights are the official release file, verified by SHA-256 and loaded with
``weights_only=True``.

Explanation mode (``explain=True``) detaches the dynamic scaling of every B-cos
convolution exactly as the official ``model.explanation_mode()`` does. The network then
is a fixed linear map of its input for that input, so gradient x input of a logit
equals the logit (completeness).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F

WEIGHTS_RELPATH = "data/downloads/torch/hub/checkpoints/densenet_121_long-5175461597.pth"
WEIGHTS_SHA256 = "51754615971e66f2010bd21ccfec647f7b7374edde57a429860a414adbff9547"
BLOCK_CONFIG = (6, 12, 24, 16)
BN_EPS = 1e-5
LOGIT_BIAS = -math.log(1000 - 1)  # scalar logit bias of the release; never changes the argmax


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenBcosDenseNet121:
    def __init__(self, weights_path: Path, device: torch.device):
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(f"B-cos weights not found: {weights_path}")
        found = sha256_file(weights_path)
        if found != WEIGHTS_SHA256:
            raise ValueError(f"B-cos weights checksum mismatch: {found}")
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.device = device
        self.conv_w: dict[str, torch.Tensor] = {}
        self.bn_std: dict[str, torch.Tensor] = {}
        self.bn_w: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.endswith(".linear.weight"):
                name = key[: -len(".linear.weight")]
                w = value.float()
                w = w / torch.linalg.vector_norm(w, dim=(1, 2, 3), keepdim=True)
                self.conv_w[name] = w.to(device).contiguous()
            elif key.endswith(".running_var"):
                name = key[: -len(".running_var")]
                self.bn_std[name] = (value.float() + BN_EPS).sqrt()[None, :, None, None].to(device)
                self.bn_w[name] = state[name + ".weight"].float()[None, :, None, None].to(device)
        if "classifier" not in self.conv_w or "features.norm5" not in self.bn_std:
            raise ValueError("unexpected B-cos DenseNet-121 state dict")

    # ------------------------------------------------------------------ layers
    def conv(self, x, name, k, stride=1, padding=0, explain=False):
        out = F.conv2d(x, self.conv_w[name], None, stride, padding)
        squares = (x * x).sum(1, keepdim=True)
        norm = (F.avg_pool2d(squares, k, padding=padding, stride=stride) * (k * k) + 1e-6).sqrt()
        if explain:
            scale = out.detach().abs() / norm.detach()
        else:
            scale = out.abs() / norm
        return scale * out

    def bn(self, x, name):
        # uncentered batch norm in eval mode, no bias: linear in x
        return self.bn_w[name] * (x / self.bn_std[name])

    def dense_block(self, x, index, explain=False):
        feats = [x]
        for i in range(1, BLOCK_CONFIG[index - 1] + 1):
            prefix = f"features.denseblock{index}.denselayer{i}"
            h = torch.cat(feats, 1)
            h = self.conv(self.bn(h, prefix + ".norm1"), prefix + ".conv1", 1, explain=explain)
            h = self.conv(self.bn(h, prefix + ".norm2"), prefix + ".conv2", 3, 1, 1, explain=explain)
            feats.append(h)
        return torch.cat(feats, 1)

    # ------------------------------------------------------------------ network
    def backbone(self, x):
        """Images (B,6,224,224) -> (transition3 output (B,512,7,7), norm5 output (B,1024,7,7))."""
        x = self.conv(x, "features.conv0", 7, 2, 3)
        x = self.bn(x, "features.norm0")
        x = F.avg_pool2d(x, 3, 2, 1)
        t3 = None
        for index in range(1, 5):
            x = self.dense_block(x, index)
            if index != 4:
                prefix = f"features.transition{index}"
                x = self.conv(self.bn(x, prefix + ".norm"), prefix + ".conv", 1)
                x = F.avg_pool2d(x, 2, 2)
                if index == 3:
                    t3 = x
        return t3, self.bn(x, "features.norm5")

    def logits_from_norm5(self, n5, explain=False):
        """Class logits without the scalar logit bias (the explained logit)."""
        return self.conv(n5, "classifier", 1, explain=explain).mean((2, 3))

    def logits_from_transition3(self, t3, explain=False):
        x = self.dense_block(t3, 4, explain=explain)
        return self.logits_from_norm5(self.bn(x, "features.norm5"), explain=explain)
