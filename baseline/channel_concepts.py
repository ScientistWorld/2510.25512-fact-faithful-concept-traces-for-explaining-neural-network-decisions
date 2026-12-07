"""Simple baseline: the B-cos network's own channels as concepts.

The paper compares its learned concepts with plain B-cos channels. Used as a concept
layer under the same per-position budget, channel c gives two concepts (its positive and
its negative part): encoder = decoder = [I; -I], so each position keeps its `topk`
largest-magnitude channels and drops the rest. No data and no training are involved.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {"concepts_block4.pt": (1024, 16), "concepts_block3.pt": (512, 32)}


def channel_layer(channels: int, topk: int) -> dict:
    eye = torch.eye(channels)
    basis = torch.cat([eye, -eye], 0).contiguous()
    return {"encoder": basis.clone(), "decoder": basis.clone(), "topk": topk}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "bcos_channels"))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (channels, topk) in LAYERS.items():
        torch.save(channel_layer(channels, topk), out / name)
        print(f"wrote {out / name} (K={2 * channels}, TopK={topk})")


if __name__ == "__main__":
    main()
