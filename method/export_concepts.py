"""Export the paper's released FaCT concept layers into the gym's submission format.

FaCT (Parchami-Araghi et al.) inserts a bias-free TopK sparse autoencoder into a frozen
B-cos network: concept activations u = TopK(ReLU(W f)) per spatial position, the network
continues on the reconstruction f_hat = V^T u, and every logit decomposes exactly into
concept contributions. The authors release the trained SAEs (checkpoint selection as in
the paper's Appendix A / Table A1); this script converts them to

    checkpoints/<method>/concepts_block4.pt   features.norm5,       K=16384, TopK=16
    checkpoints/<method>/concepts_block3.pt   features.transition3, K=16384, TopK=32

each a dict {"encoder": [K, C], "decoder": [K, C], "topk": int}. It refuses checkpoints
that carry any bias, because the decomposition is only exact for bias-free SAEs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "data" / "downloads" / "fact_checkpoints"
RELEASES = {
    "concepts_block4.pt": ("v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt", 16384, 16, 1024),
    "concepts_block3.pt": ("v0.1-densenet121_long-features.transition3-BiasFreeTopK-K16384-S32-LR0.001.pt", 16384, 32, 512),
}


def export(release: str, nr_concepts: int, topk: int, channels: int) -> dict:
    ckpt = torch.load(CKPT_DIR / release, map_location="cpu", weights_only=True)
    for key, value in ckpt.items():
        if "bias" in key or key == "b_dec":
            if torch.as_tensor(value).abs().max() != 0:
                raise ValueError(f"{release}: non-zero bias '{key}'")
    k = int(ckpt.get("k", topk))
    if k != topk:
        raise ValueError(f"{release}: TopK {k}, expected {topk}")
    encoder = ckpt["encoder.weight"].float().contiguous()          # [K, C]
    decoder = ckpt["decoder.weight"].float().t().contiguous()      # stored [C, K] -> [K, C]
    if encoder.shape != (nr_concepts, channels) or decoder.shape != (nr_concepts, channels):
        raise ValueError(f"{release}: unexpected shapes {tuple(encoder.shape)} / {tuple(decoder.shape)}")
    return {"encoder": encoder, "decoder": decoder, "topk": topk}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "fact_densenet121"))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (release, nr_concepts, topk, channels) in RELEASES.items():
        torch.save(export(release, nr_concepts, topk, channels), out / name)
        print(f"wrote {out / name} (K={nr_concepts}, TopK={topk}, C={channels})")


if __name__ == "__main__":
    main()
