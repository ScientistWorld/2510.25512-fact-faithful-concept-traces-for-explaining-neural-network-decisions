"""Smoke check of the hardened evaluator against the pre-hardening artifacts.

The old gym ran the official B-cos-v2 + FaCT code (method/run_fact.py) and stored per-image
predictions in ImageFolder order; the test slice is the odd positions. The evaluator's own
re-implementation must give the same predictions on the first N test images (up to a few
numerical near-ties). Exit 1 if agreement is below 99%.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def legacy_preds(path: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    preds, labels = {}, {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            i = int(r["index"])
            if i % 2 == 1 and i < 2 * n:
                preds[i], labels[i] = int(r["pred"]), int(r["label"])
    keys = sorted(preds)
    return np.array([preds[k] for k in keys]), np.array([labels[k] for k in keys])


def main() -> int:
    dump, legacy, scores = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    labels = np.load(dump / "labels.npy")
    n = len(labels)
    ok = True
    ref = np.load(dump / "fact_densenet121__imagenet_accuracy_faithfulness.npz")
    lp, ll = legacy_preds(legacy / "fact_densenet121_norm5" / "predictions.jsonl", n)
    agree = float((ref["pred"] == lp).mean())
    print(f"labels identical to legacy: {bool((ll == labels).all())}")
    print(f"FaCT Block 4/4 per-image agreement with legacy official pipeline: {agree:.4f} on {n} images")
    ok &= bool((ll == labels).all()) and agree >= 0.99
    bp, _ = legacy_preds(legacy / "bcos_densenet121" / "predictions.jsonl", n)
    fz = np.load(dump / "frozen_pred.npy")
    agree_b = float((fz == bp).mean())
    print(f"frozen B-cos per-image agreement with legacy official pipeline: {agree_b:.4f}")
    ok &= agree_b >= 0.99
    payload = json.loads(scores.read_text())
    diag = payload["metadata"]["diagnostics"]
    for method, exps in diag.items():
        for exp, d in exps.items():
            print(f"  {method:20s} {exp:40s} {d}")
    for exp in payload["experiments"]:
        status = diag["fact_densenet121"][exp]["status"]
        ok &= status == "ok"
    print("SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
