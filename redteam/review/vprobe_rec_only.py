"""Review probe: the released concept layers fine-tuned exactly like the better variant `e2e_s<seed>`
(redteam/hardened/lib/variants.py: ImageNet-train features, 8 epochs, lr 5e-5, best epoch by held-out
top-1), but on reconstruction only: no distillation toward the frozen network's logits and no
cross-entropy. It asks whether the better variant's gain comes from the distillation objective or from
more training of the dictionary.

    python redteam/review/vprobe_rec_only.py OUT_DIR [SEED]
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("variants", ROOT / "redteam" / "hardened" / "lib" / "variants.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

out = Path(sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
for b in (4, 3):
    V.save_layer(out / V.FILES[b], *V.finetune(b, "train", seed, epochs=8, lr=5e-5, use_teacher=False))
V.log(f"built rec-only probe -> {out}")
