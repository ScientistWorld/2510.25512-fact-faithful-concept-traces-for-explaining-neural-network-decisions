from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
BCOS_ROOT = ROOT / "data" / "downloads" / "B-cos-v2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BCOS_ROOT))

from data.imagenet_subset import build_imagenet_subset  # noqa: E402


def run(args: argparse.Namespace) -> None:
    os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "downloads" / "torch"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = torch.hub.load(str(args.bcos_repo), args.arch, pretrained=True, source="local", trust_repo=True)
    model.eval().cuda()
    dataset = build_imagenet_subset(
        args.imagenet_val,
        transform=model.transform,
        samples_per_class=args.samples_per_class,
        class_limit=args.class_limit,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    records = []
    total = 0
    top1_correct = 0
    top5_correct = 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="B-cos baseline"):
            logits = model(images.cuda()).detach().cpu()
            if logits.ndim > 2:
                logits = torch.nn.functional.adaptive_avg_pool2d(logits, (1, 1)).flatten(-3)
            pred = logits.argmax(dim=1)
            top5 = logits.topk(5, dim=1).indices
            batch_top1 = pred.eq(labels)
            batch_top5 = top5.eq(labels[:, None]).any(dim=1)
            for i in range(len(labels)):
                records.append(
                    {
                        "index": total + i,
                        "label": int(labels[i]),
                        "pred": int(pred[i]),
                        "top1_correct": bool(batch_top1[i]),
                        "top5_correct": bool(batch_top5[i]),
                    }
                )
            total += len(labels)
            top1_correct += int(batch_top1.sum())
            top5_correct += int(batch_top5.sum())

    metrics = {
        "num_samples": total,
        "top1_accuracy": top1_correct / total,
        "top5_accuracy": top5_correct / total,
    }
    metadata = {
        "method": "bcos_densenet121_long",
        "arch": args.arch,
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
    parser = argparse.ArgumentParser(description="Run the pretrained B-cos backbone baseline.")
    parser.add_argument("--arch", default="densenet121_long")
    parser.add_argument("--bcos-repo", default=BCOS_ROOT)
    parser.add_argument("--imagenet-val", default=ROOT / "data/downloads/imagenet/val")
    parser.add_argument("--output-dir", default=ROOT / "checkpoints/bcos_densenet121")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--class-limit", type=int, default=50)
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
