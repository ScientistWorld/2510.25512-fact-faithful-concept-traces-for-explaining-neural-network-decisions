from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

from torch.utils.data import Subset
from torchvision import datasets


def build_imagenet_subset(
    root: str | Path,
    transform,
    samples_per_class: Optional[int] = None,
    class_limit: Optional[int] = None,
    max_samples: Optional[int] = None,
    seed: int = 0,
):
    """Load ImageNet ImageFolder data and choose a deterministic class-balanced subset."""
    dataset = datasets.ImageFolder(str(root), transform=transform)
    if samples_per_class is None and class_limit is None and max_samples is None:
        return dataset

    rng = random.Random(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        by_class[label].append(idx)

    class_ids = sorted(by_class)
    if class_limit is not None:
        class_ids = class_ids[:class_limit]

    selected: list[int] = []
    for class_id in class_ids:
        indices = list(by_class[class_id])
        rng.shuffle(indices)
        if samples_per_class is not None:
            indices = indices[:samples_per_class]
        selected.extend(indices)

    rng.shuffle(selected)
    if max_samples is not None:
        selected = selected[:max_samples]
    selected.sort()

    return Subset(dataset, selected)
