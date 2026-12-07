"""Review: paired top-1 differences to the reference over the hidden-test images, from the evaluator's
per-image dumps (bash scripts/evaluate_test.sh --dump-dir DIR)."""
import sys
from pathlib import Path

import numpy as np

D, REF = Path(sys.argv[1]), "fact_densenet121"
labels = np.load(D / "labels.npy")
for f in sorted(D.glob("*__*.npz")):
    m, exp = f.stem.split("__", 1)
    b = D / f"{REF}__{exp}.npz"
    if m == REF or not b.exists():
        continue
    d = (np.load(f)["pred"] == labels).astype(float) - (np.load(b)["pred"] == labels).astype(float)
    print(f"{m:28s} {exp:40s} d_top1 {100 * d.mean():+.3f} +- {100 * d.std(ddof=1) / np.sqrt(len(d)):.3f}")
