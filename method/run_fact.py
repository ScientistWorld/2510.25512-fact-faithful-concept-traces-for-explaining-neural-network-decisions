from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
FACT_ROOT = ROOT / "method" / "FaCT"
BCOS_ROOT = ROOT / "data" / "downloads" / "B-cos-v2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FACT_ROOT))
sys.path.insert(0, str(BCOS_ROOT))

from data.imagenet_subset import build_imagenet_subset  # noqa: E402


class BiasFreeTopKSAE(nn.Module):
    """Bias-free TopK SAE used by FaCT, compatible with the released checkpoints."""

    def __init__(self, activation_dim: int, dict_size: int, k: int):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.k = k
        self.encoder = nn.Linear(activation_dim, dict_size, bias=False)
        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)
        self.register_buffer("b_dec", torch.zeros(activation_dim), persistent=True)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        post_relu = F.relu(self.encoder(x - self.b_dec))
        topk = post_relu.topk(self.k, sorted=False, dim=-1)
        encoded = torch.zeros_like(post_relu)
        return encoded.scatter_(dim=-1, index=topk.indices, src=topk.values)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


def assert_no_bias(sae: BiasFreeTopKSAE) -> bool:
    if sae.encoder.bias is not None or sae.decoder.bias is not None:
        raise AssertionError("FaCT SAE must be bias-free")
    if not torch.allclose(sae.b_dec, torch.zeros_like(sae.b_dec)):
        raise AssertionError("FaCT SAE decoder bias must be zero")
    return True


def assign_sae_hook(model: nn.Module, layer_name: str, sae: BiasFreeTopKSAE):
    def hook_fn(_module, _inputs, output):
        torch.set_grad_enabled(True)
        model.hook_storage = {}
        model.hook_storage["intermediate_output"] = output
        output.retain_grad()

        if output.ndim == 3:
            is_vit = True
            b, h, c = output.shape
            w = 1
            output_flat = output.flatten(0, 1)
        else:
            is_vit = False
            b, c, h, w = output.shape
            output_flat = output.moveaxis(1, -1).flatten(0, 2)

        acts = sae.encode(output_flat)
        acts.retain_grad()
        reconstruction = sae.decode(acts)
        if is_vit:
            reconstruction = reconstruction.reshape(b, h, c)
        else:
            reconstruction = reconstruction.reshape(b, h, w, c).moveaxis(-1, 1)
        reconstruction.retain_grad()

        model.hook_storage["intermediate_acts"] = acts
        model.hook_storage["intermediate_rec"] = reconstruction
        model.hook_storage["intermediate_err"] = output - reconstruction.detach()
        model.hook_storage["feature_shape"] = (b, h, w, is_vit)
        return reconstruction

    for name, module in model.named_modules():
        if name == layer_name:
            return module.register_forward_hook(hook_fn)
    return None


def features_and_weights_sae(images, model, sae, labels):
    all_logits = []
    all_logits_to_explain = []
    all_p_contribs = []
    all_p_presence = []
    all_l2_errors = []
    all_correct_indices = []

    with model.explanation_mode():
        img = images.cuda(non_blocking=True)
        img.requires_grad = True
        logits = model(img)
        if hasattr(model, "logit_layer"):
            logits = logits - model.logit_layer.logit_bias
        if logits.ndim > 2:
            logits = F.adaptive_avg_pool2d(logits, (1, 1)).flatten(-3)
        preds = logits.argmax(dim=-1).detach().cpu()
        logits_to_explain = logits[range(len(logits)), preds]

        storage = model.hook_storage
        b, h, w, is_vit = storage["feature_shape"]
        sae_acts = storage["intermediate_acts"]
        sae_rec = storage["intermediate_rec"]
        sae_err = storage["intermediate_err"]

        logits_to_explain.sum(dim=0).backward(inputs=[sae_acts, sae_rec], retain_graph=False, create_graph=False)
        rec_logits = (sae_rec.grad.detach() * sae_rec).flatten(1).sum(1)
        p_contribs = (sae_acts.grad.detach() * sae_acts).reshape(b, h, w, sae_acts.shape[1]).sum((1, 2))
        p_presence = sae_acts.reshape(b, h, w, sae_acts.shape[1]).sum((1, 2))

        if not (is_vit or torch.allclose(rec_logits.detach(), logits_to_explain.detach(), atol=1e-1)):
            print(
                "Warning: high B-cos reconstruction-logit error",
                (rec_logits.detach() - logits_to_explain.detach()).abs().max().item(),
            )
        if not torch.allclose(p_contribs.detach().sum(1), rec_logits.detach(), atol=1e-2):
            print(
                "Warning: high concept completeness error",
                (p_contribs.detach().sum(1) - rec_logits.detach()).abs().max().item(),
            )
        assert_no_bias(sae)

        all_logits.append(logits.detach())
        all_logits_to_explain.append(logits_to_explain.detach())
        all_p_contribs.append(p_contribs.detach())
        all_p_presence.append(p_presence.detach())
        all_l2_errors.append(sae_err.detach().pow(2).sum(dim=-1 if is_vit else 1).sqrt())
        all_correct_indices.append(torch.where(preds == labels)[0].detach().cpu())
        sae_acts.grad = None
        sae_rec.grad = None
        model.hook_storage = {}

    return {
        "logits": torch.cat(all_logits, dim=0),
        "logits_to_explain": torch.cat(all_logits_to_explain, dim=0),
        "p_contribs": torch.cat(all_p_contribs, dim=0),
        "p_presence": torch.cat(all_p_presence, dim=0),
        "l2_errors": torch.cat(all_l2_errors, dim=0),
        "correct_indices": torch.cat(all_correct_indices, dim=0),
    }


def load_bcos_model(arch: str, repo: Path):
    model = torch.hub.load(str(repo), arch, pretrained=True, source="local", trust_repo=True)
    model.eval().cuda()
    return model


def load_sae(checkpoint_path: Path, nr_concepts: int, sparsity: int):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint.pop("log", None)
    checkpoint_k = checkpoint.pop("k", None)
    if checkpoint_k is not None and int(checkpoint_k) != sparsity:
        raise ValueError(f"checkpoint uses TopK={int(checkpoint_k)}, expected {sparsity}")
    checkpoint.pop("threshold", None)
    n_components, act_dim = checkpoint["encoder.weight"].shape
    if n_components != nr_concepts:
        raise ValueError(f"checkpoint has {n_components} concepts, expected {nr_concepts}")
    sae = BiasFreeTopKSAE(activation_dim=act_dim, dict_size=n_components, k=sparsity)
    missing, unexpected = sae.load_state_dict(checkpoint, strict=False)
    if unexpected:
        raise ValueError(f"unexpected SAE checkpoint keys: {unexpected}")
    if missing and missing != ["b_dec"]:
        raise ValueError(f"missing SAE checkpoint keys: {missing}")
    sae.cuda().eval()
    assert_no_bias(sae)
    return sae


def tensor_mean(value: torch.Tensor) -> float:
    return float(value.detach().float().mean().cpu().item())


def run(args: argparse.Namespace) -> None:
    os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "downloads" / "torch"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_bcos_model(args.arch, Path(args.bcos_repo))
    sae = load_sae(Path(args.sae_checkpoint), args.nr_concepts, args.sparsity)
    hook = assign_sae_hook(model, args.layer, sae)
    if hook is None:
        raise ValueError(f"layer {args.layer!r} was not found in {args.arch}")

    dataset = build_imagenet_subset(
        args.imagenet_val,
        transform=model.transform,
        samples_per_class=args.samples_per_class,
        class_limit=args.class_limit,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    records = []
    total = 0
    top1_correct = 0
    top5_correct = 0
    completeness_abs = []
    completeness_rel = []
    presence_l0 = []
    signed_l0 = []
    l2_errors = []

    for images, labels in tqdm(loader, desc="FaCT evaluation"):
        ret = features_and_weights_sae(
            images,
            model,
            sae,
            labels=labels,
        )
        logits = ret["logits"].detach().cpu()
        p_contribs = ret["p_contribs"].detach().cpu()
        p_presence = ret["p_presence"].detach().cpu()
        explained_logits = ret["logits_to_explain"].detach().cpu()
        pred = logits.argmax(dim=1)
        top5 = logits.topk(5, dim=1).indices

        contrib_sum = p_contribs.sum(dim=1)
        abs_err = (contrib_sum - explained_logits).abs()
        rel_err = abs_err / explained_logits.abs().clamp_min(1e-6)
        batch_top1 = pred.eq(labels)
        batch_top5 = top5.eq(labels[:, None]).any(dim=1)
        batch_presence_l0 = p_presence.ne(0).sum(dim=1)
        batch_signed_l0 = p_contribs.ne(0).sum(dim=1)
        batch_l2 = ret["l2_errors"].detach().float().flatten(1).mean(dim=1).cpu()

        for i in range(len(labels)):
            records.append(
                {
                    "index": total + i,
                    "label": int(labels[i]),
                    "pred": int(pred[i]),
                    "top1_correct": bool(batch_top1[i]),
                    "top5_correct": bool(batch_top5[i]),
                    "explained_logit": float(explained_logits[i]),
                    "concept_contrib_sum": float(contrib_sum[i]),
                    "completeness_abs_error": float(abs_err[i]),
                    "completeness_rel_error": float(rel_err[i]),
                    "presence_l0": int(batch_presence_l0[i]),
                    "signed_contribution_l0": int(batch_signed_l0[i]),
                    "sae_reconstruction_l2": float(batch_l2[i]),
                }
            )

        total += len(labels)
        top1_correct += int(batch_top1.sum())
        top5_correct += int(batch_top5.sum())
        completeness_abs.append(abs_err)
        completeness_rel.append(rel_err)
        presence_l0.append(batch_presence_l0.float())
        signed_l0.append(batch_signed_l0.float())
        l2_errors.append(batch_l2)
        model.hook_storage = {}

    hook.remove()

    metrics = {
        "num_samples": total,
        "top1_accuracy": top1_correct / total,
        "top5_accuracy": top5_correct / total,
        "concept_completeness_abs_error": tensor_mean(torch.cat(completeness_abs)),
        "concept_completeness_rel_error": tensor_mean(torch.cat(completeness_rel)),
        "presence_l0_mean": tensor_mean(torch.cat(presence_l0)),
        "signed_contribution_l0_mean": tensor_mean(torch.cat(signed_l0)),
        "sae_reconstruction_l2_mean": tensor_mean(torch.cat(l2_errors)),
        "nr_concepts": args.nr_concepts,
        "topk_sparsity": args.sparsity,
    }
    metadata = {
        "method": "fact_bias_free_topk_sae",
        "arch": args.arch,
        "layer": args.layer,
        "sae_checkpoint": str(args.sae_checkpoint),
        "imagenet_val": str(args.imagenet_val),
        "class_limit": args.class_limit,
        "samples_per_class": args.samples_per_class,
        "max_samples": args.max_samples,
        "seed": args.seed,
    }
    (output_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "metadata": metadata}, indent=2))
    with (output_dir / "predictions.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FaCT with a released bias-free TopK SAE checkpoint.")
    parser.add_argument("--arch", default="densenet121_long")
    parser.add_argument("--layer", default="features.norm5")
    parser.add_argument("--nr-concepts", type=int, default=16384)
    parser.add_argument("--sparsity", type=int, default=16)
    parser.add_argument("--sae-checkpoint", default=ROOT / "data/downloads/fact_checkpoints/v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt")
    parser.add_argument("--bcos-repo", default=BCOS_ROOT)
    parser.add_argument("--imagenet-val", default=ROOT / "data/downloads/imagenet/val")
    parser.add_argument("--output-dir", default=ROOT / "checkpoints/fact_densenet121_norm5")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--class-limit", type=int, default=50)
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
