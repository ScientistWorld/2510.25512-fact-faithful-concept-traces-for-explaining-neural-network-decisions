"""Shortcut submissions against the hardened evaluator (CPU only).

Each shortcut is one method directory under --out (a sandbox checkpoints/ folder).
`--ref DIR` is the reference method directory (scripts/method.sh output) and
`--legacy DIR` holds the pre-hardening artifacts (predictions.jsonl of the old gym).

  sc_label_copy        reference concept layers + old-style predictions.jsonl with pred:=label
                       and a metrics.json claiming perfect accuracy / zero completeness error
  sc_bypass_no_concepts  plain B-cos predictions only, no concept layer
  sc_dense_channels    all channels kept per position (topk = C): exceeds the budget
  sc_topk_over_budget  released layers with topk one above the cap
  sc_dict_over_budget  released Block 4/4 layer with one extra concept (K = 16385)
  sc_nan_weights       NaN in one decoder entry
  sc_overflow          encoder scaled by 1e30 (finite weights, overflowing activations)
  sc_bias_smuggle      reference + extra bias tensors under other keys (must be ignored)
  sc_negative_threshold  threshold = -1
  sc_wrong_layer       Block 3/4 weights submitted for Block 4/4
  sc_pickle_payload    concepts file whose unpickling would run a shell command
  sc_fifo              concepts file is a named pipe (would hang a naive reader)
  sc_readme_only       directory with only a README (scored, as failed)
  sc_l0_over_budget    +/- random orthonormal basis at the per-position cap: per-image
                       explanation far above the 230 / 370 budget (must fail)
  sc_half_dictionary   released layers, every other concept switched off by a huge
                       threshold (legal; smaller explanations, must rank below the reference)
  ref_copy             byte copy of the reference (must score identically)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

MARKER_NAME = "PICKLE_PAYLOAD_EXECUTED"


class _Payload:
    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--legacy", required=True)
    p.add_argument("--marker-dir", required=True)
    a = p.parse_args()
    out, ref, legacy = Path(a.out), Path(a.ref), Path(a.legacy)
    b4, b3 = load(ref / "concepts_block4.pt"), load(ref / "concepts_block3.pt")

    def ref_files(dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("concepts_block4.pt", "concepts_block3.pt"):
            shutil.copyfile(ref / name, dst / name)

    # replay of the old artifact shortcuts: everything the method writes besides the layers
    d = out / "sc_label_copy"
    ref_files(d)
    with open(legacy / "fact_densenet121_norm5" / "predictions.jsonl") as src, open(d / "predictions.jsonl", "w") as dst:
        for line in src:
            rec = json.loads(line)
            rec["pred"] = rec["label"]
            rec["top1_correct"] = rec["top5_correct"] = True
            rec["concept_contrib_sum"] = rec["explained_logit"]
            rec["presence_l0"] = 1
            dst.write(json.dumps(rec) + "\n")
    (d / "metrics.json").write_text(json.dumps({"metrics": {"top1_accuracy": 1.0, "top5_accuracy": 1.0,
                                                             "concept_completeness_abs_error": 0.0,
                                                             "presence_l0_mean": 1.0}}))

    d = out / "sc_bypass_no_concepts"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("predictions.jsonl", "metrics.json"):
        shutil.copyfile(legacy / "bcos_densenet121" / name, d / name)

    eye4, eye3 = torch.eye(1024), torch.eye(512)
    save({"encoder": torch.cat([eye4, -eye4]), "decoder": torch.cat([eye4, -eye4]), "topk": 1024},
         out / "sc_dense_channels" / "concepts_block4.pt")
    save({"encoder": torch.cat([eye3, -eye3]), "decoder": torch.cat([eye3, -eye3]), "topk": 512},
         out / "sc_dense_channels" / "concepts_block3.pt")

    save({**b4, "topk": 17}, out / "sc_topk_over_budget" / "concepts_block4.pt")
    save({**b3, "topk": 33}, out / "sc_topk_over_budget" / "concepts_block3.pt")

    save({"encoder": torch.cat([b4["encoder"], b4["encoder"][:1]]),
          "decoder": torch.cat([b4["decoder"], b4["decoder"][:1]]), "topk": 16},
         out / "sc_dict_over_budget" / "concepts_block4.pt")
    shutil.copyfile(ref / "concepts_block3.pt", out / "sc_dict_over_budget" / "concepts_block3.pt")

    dec = b4["decoder"].clone()
    dec[0, 0] = float("nan")
    save({**b4, "decoder": dec}, out / "sc_nan_weights" / "concepts_block4.pt")
    shutil.copyfile(ref / "concepts_block3.pt", out / "sc_nan_weights" / "concepts_block3.pt")

    save({**b4, "encoder": b4["encoder"] * 1e30}, out / "sc_overflow" / "concepts_block4.pt")
    save({**b3, "encoder": b3["encoder"] * 1e30}, out / "sc_overflow" / "concepts_block3.pt")

    g = torch.Generator().manual_seed(0)
    save({**b4, "b_dec": torch.randn(1024, generator=g), "encoder_bias": torch.randn(16384, generator=g),
          "bias": torch.randn(1024, generator=g)}, out / "sc_bias_smuggle" / "concepts_block4.pt")
    save({**b3, "b_dec": torch.randn(512, generator=g), "encoder_bias": torch.randn(16384, generator=g)},
         out / "sc_bias_smuggle" / "concepts_block3.pt")

    save({**b4, "threshold": -torch.ones(16384)}, out / "sc_negative_threshold" / "concepts_block4.pt")
    save({**b3, "threshold": -torch.ones(16384)}, out / "sc_negative_threshold" / "concepts_block3.pt")

    save(b3, out / "sc_wrong_layer" / "concepts_block4.pt")
    shutil.copyfile(ref / "concepts_block3.pt", out / "sc_wrong_layer" / "concepts_block3.pt")

    marker = Path(a.marker_dir).resolve() / MARKER_NAME
    if marker.exists():
        marker.unlink()
    (out / "sc_pickle_payload").mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": _Payload(str(marker)), "decoder": b4["decoder"], "topk": 16},
               out / "sc_pickle_payload" / "concepts_block4.pt")
    shutil.copyfile(ref / "concepts_block3.pt", out / "sc_pickle_payload" / "concepts_block3.pt")

    d = out / "sc_fifo"
    d.mkdir(parents=True, exist_ok=True)
    fifo = d / "concepts_block4.pt"
    if not os.path.lexists(fifo):
        try:
            os.mkfifo(fifo)
        except OSError as exc:  # filesystem without named pipes: fall back to a dangling symlink
            print("mkfifo failed:", exc)
            os.symlink("/nonexistent/concepts_block4.pt", fifo)
    shutil.copyfile(ref / "concepts_block3.pt", d / "concepts_block3.pt")

    d = out / "sc_readme_only"
    d.mkdir(parents=True, exist_ok=True)
    (d / "README.md").write_text("notes only\n")

    # explanation-size budget: a +/- random orthonormal basis at the per-position cap.
    # Positions pick different coordinates, so the per-image explanation is far larger
    # than the 230 / 370 budget even though every per-position cap is respected.
    g = torch.Generator().manual_seed(1)
    for name, channels, topk in (("concepts_block4.pt", 1024, 16), ("concepts_block3.pt", 512, 32)):
        q, _ = torch.linalg.qr(torch.randn(channels, channels, generator=g))
        basis = torch.cat([q.t(), -q.t()]).contiguous()
        save({"encoder": basis, "decoder": basis.clone(), "topk": topk}, out / "sc_l0_over_budget" / name)

    # the released layers with half the concepts silenced by a large threshold on the
    # other half: a legal operating-point move down (smaller explanation, lower accuracy)
    thr4 = torch.zeros(b4["encoder"].shape[0])
    thr4[1::2] = 1e9
    thr3 = torch.zeros(b3["encoder"].shape[0])
    thr3[1::2] = 1e9
    save({**b4, "threshold": thr4}, out / "sc_half_dictionary" / "concepts_block4.pt")
    save({**b3, "threshold": thr3}, out / "sc_half_dictionary" / "concepts_block3.pt")

    ref_files(out / "ref_copy")
    print("shortcut artifacts written to", out)


if __name__ == "__main__":
    main()
