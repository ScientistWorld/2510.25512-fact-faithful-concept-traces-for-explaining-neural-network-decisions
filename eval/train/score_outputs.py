"""Train-slice evaluator for the FaCT gym (train slice: even-position ImageNet val images).

Identical protocol to the hidden test, which uses its own copy of this code and the
odd-position images; nothing is shared between eval/train and eval/test.

What a submission is
--------------------
Every non-empty immediate subdirectory ``checkpoints/<method>/`` is one submitted method
and is always scored. For each experiment it may hold a concept-layer file:

    concepts_block4.pt   experiment imagenet_accuracy_faithfulness        (features.norm5, C=1024)
    concepts_block3.pt   experiment imagenet_block3_accuracy_faithfulness (features.transition3, C=512)

each a ``torch.save``-d dict of tensors (loaded with ``weights_only=True``):

    encoder    float [K, C]   bias-free linear concept detectors, 1 <= K <= 16384
    decoder    float [K, C]   bias-free linear concept dictionary (row k = concept k)
    topk       int            active concepts per spatial position, 1 <= topk <= budget
    threshold  float [K] >= 0 optional per-concept activation gate (default: none)

Nothing else the method writes (predictions, metrics, flags, scores) is read.

What the evaluator computes
---------------------------
The evaluator owns the frozen B-cos DenseNet-121, the image list, the labels, the
preprocessing, the operating point (layer, dictionary-size cap, per-position cap) and
the thresholds. For every test image it runs the frozen backbone, applies the submitted
concept layer at every spatial position of the chosen layer

    z = encoder @ f;  a = relu(z) * [z > threshold];  u = top-topk entries of a;
    f_hat = decoder^T u

runs the rest of the frozen network on f_hat only (so the prediction depends on the
image through the concepts alone), and computes the concept contributions of the
predicted logit itself (gradient x activation in B-cos explanation mode).

Metrics per experiment (``results``):
    top1_accuracy, top5_accuracy (%)   higher is better (ranked)
    active_concepts_per_image          distinct concepts active anywhere in the image,
                                       averaged over images (reported; gated, not ranked)

Gates (a failed gate scores the method as failed):
    * the file exists, loads, has the right shapes/dtypes, finite values and respects
      the dictionary-size and per-position caps;
    * every logit and contribution is finite;
    * completeness: for every image the concept contributions sum to the explained logit
      within 1e-3 of the total absolute contribution (+1e-4);
    * reconstruction: sum ||f - f_hat||^2 / sum ||f||^2 over all slice positions <= 0.5
      (the concepts must decompose the frozen network's representation, not replace it);
    * explanation size (the operating point): distinct concepts active anywhere in an
      image, averaged over the slice's images, at most 230 (Block 4/4) / 370 (Block 3/4).
      This is the paper's released operating point (about 225 / 362) rounded up by about
      2%; trading accuracy against explanation size is not rewarded, accuracy at this
      size is.

``active_concepts_per_image`` is reported in ``results`` with coefficient 0 in
scoring/reference.json: it is a constraint (gated above), not a ranked quantity.

A failed or missing experiment gets the worst value of every metric:
top-1 = top-5 = 0 and active_concepts_per_image = 49 * per-position cap.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import transforms  # noqa: E402
from torchvision.transforms import InterpolationMode  # noqa: E402

from .bcos_densenet import WEIGHTS_RELPATH, FrozenBcosDenseNet121  # noqa: E402

SLICE = "train"
LIST_FILE = Path(__file__).resolve().parent / "train_images.tsv"
EXPECTED_IMAGES = 25000
IMAGES_RELPATH = "data/downloads/imagenet/val"
TOKENS_PER_IMAGE = 49
BATCH_SIZE = 100
MAX_RECONSTRUCTION_ERROR = 0.5
COMPLETENESS_RTOL = 1e-3
COMPLETENESS_ATOL = 1e-4
MAX_FILE_BYTES = 600 * 2**20
METHODS_PER_PASS = 48

EXPERIMENTS = {
    "imagenet_accuracy_faithfulness": {
        "file": "concepts_block4.pt", "layer": "norm5", "channels": 1024,
        "max_concepts": 16384, "max_topk": 16, "max_active_per_image": 230.0,
    },
    "imagenet_block3_accuracy_faithfulness": {
        "file": "concepts_block3.pt", "layer": "transition3", "channels": 512,
        "max_concepts": 16384, "max_topk": 32, "max_active_per_image": 370.0,
    },
}
METRICS = ("top1_accuracy", "top5_accuracy", "active_concepts_per_image")


def worst_values(spec: dict) -> dict:
    return {
        "top1_accuracy": 0.0,
        "top5_accuracy": 0.0,
        "active_concepts_per_image": float(TOKENS_PER_IMAGE * spec["max_topk"]),
    }


class InvalidSubmission(Exception):
    pass


# ---------------------------------------------------------------------------- data

def read_list(path: Path) -> list[tuple[str, int]]:
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line:
                rel, label = line.split("\t")
                rows.append((rel, int(label)))
    return rows


class ImageList(Dataset):
    """Official B-cos ImageNet eval preprocessing: resize 232, center crop 224, [x, 1-x]."""

    def __init__(self, root: Path, rows: list[tuple[str, int]]):
        self.root = root
        self.rows = rows
        self.transform = transforms.Compose([
            transforms.Resize(232, interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.PILToTensor(),
            transforms.ConvertImageDtype(torch.float),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rel, label = self.rows[i]
        with open(self.root / rel, "rb") as handle:
            img = Image.open(handle).convert("RGB")
        x = self.transform(img)
        return torch.cat([x, 1.0 - x], 0), label


# ---------------------------------------------------------------------------- submissions

def discover_methods(checkpoints_dir: Path) -> list[Path]:
    if not checkpoints_dir.is_dir():
        return []
    methods = []
    for path in sorted(checkpoints_dir.iterdir(), key=lambda p: p.name):
        if path.name == "__pycache__" or not path.is_dir():
            continue
        try:
            if any(True for _ in path.iterdir()):
                methods.append(path)
        except OSError:
            methods.append(path)
    return methods


def _as_int(value) -> int:
    if isinstance(value, bool):
        raise InvalidSubmission("topk must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, torch.Tensor) and value.numel() == 1 and not value.is_floating_point() \
            and value.dtype != torch.bool:
        return int(value.item())
    raise InvalidSubmission("topk must be an integer")


def _as_matrix(obj: dict, key: str, channels: int) -> torch.Tensor:
    value = obj.get(key)
    if not isinstance(value, torch.Tensor):
        raise InvalidSubmission(f"'{key}' missing or not a tensor")
    if value.dim() != 2 or value.shape[1] != channels:
        raise InvalidSubmission(f"'{key}' must have shape [K, {channels}], got {tuple(value.shape)}")
    if not value.is_floating_point():
        raise InvalidSubmission(f"'{key}' must be floating point")
    value = value.detach().to(torch.float32).contiguous()
    if not torch.isfinite(value).all():
        raise InvalidSubmission(f"'{key}' has non-finite values")
    return value


@dataclass
class ConceptLayer:
    encoder: torch.Tensor
    decoder: torch.Tensor
    topk: int
    threshold: torch.Tensor | None

    @property
    def num_concepts(self) -> int:
        return int(self.encoder.shape[0])


def load_concept_layer(path: Path, spec: dict) -> ConceptLayer:
    if not os.path.lexists(path):
        raise InvalidSubmission(f"{path.name} not found")
    try:
        st = os.stat(path)
    except OSError as exc:
        raise InvalidSubmission(f"{path.name} unreadable ({exc.__class__.__name__})")
    if not stat.S_ISREG(st.st_mode):
        raise InvalidSubmission(f"{path.name} is not a regular file")
    if st.st_size > MAX_FILE_BYTES:
        raise InvalidSubmission(f"{path.name} larger than {MAX_FILE_BYTES} bytes")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise InvalidSubmission(f"{path.name} not loadable with weights_only=True ({exc.__class__.__name__})")
    if not isinstance(obj, dict):
        raise InvalidSubmission(f"{path.name} must contain a dict")
    encoder = _as_matrix(obj, "encoder", spec["channels"])
    decoder = _as_matrix(obj, "decoder", spec["channels"])
    if encoder.shape != decoder.shape:
        raise InvalidSubmission("encoder and decoder must have the same shape [K, C]")
    num_concepts = encoder.shape[0]
    if not 1 <= num_concepts <= spec["max_concepts"]:
        raise InvalidSubmission(f"dictionary size {num_concepts} outside [1, {spec['max_concepts']}]")
    topk = _as_int(obj.get("topk"))
    if not 1 <= topk <= min(spec["max_topk"], num_concepts):
        raise InvalidSubmission(f"topk {topk} outside [1, {spec['max_topk']}]")
    threshold = obj.get("threshold")
    if threshold is not None:
        if not isinstance(threshold, torch.Tensor) or not threshold.is_floating_point() \
                or threshold.shape != (num_concepts,):
            raise InvalidSubmission("threshold must be a float tensor of shape [K]")
        threshold = threshold.detach().to(torch.float32).contiguous()
        if not torch.isfinite(threshold).all() or (threshold < 0).any():
            raise InvalidSubmission("threshold must be finite and >= 0")
    return ConceptLayer(encoder, decoder, topk, threshold)


# ---------------------------------------------------------------------------- scoring

@dataclass
class Tally:
    spec: dict
    failed: str | None = None
    n: int = 0
    top1: int = 0
    top5: int = 0
    l0_sum: float = 0.0
    rec_err: float = 0.0
    rec_ref: float = 0.0
    max_rel_completeness: float = 0.0
    dump: dict = field(default_factory=lambda: {"pred": [], "top5_hit": [], "l0": []})

    def fail(self, reason: str) -> None:
        if self.failed is None:
            self.failed = reason


def apply_concept_layer(model, layer: ConceptLayer, feats: torch.Tensor, which: str, labels: torch.Tensor,
                        tally: Tally, dump: bool) -> None:
    b, c, h, w = feats.shape
    tokens = feats.permute(0, 2, 3, 1).reshape(b * h * w, c)
    with torch.no_grad():
        z = tokens @ layer.encoder.t()
        a = F.relu(z)
        if layer.threshold is not None:
            a = a * (z > layer.threshold)
        vals, idx = a.topk(layer.topk, dim=1)
        del z, a
    vals = vals.detach().requires_grad_(True)
    with torch.enable_grad():
        rec = torch.einsum("nk,nkc->nc", vals, layer.decoder[idx])
        rec_map = rec.reshape(b, h, w, c).permute(0, 3, 1, 2)
        if which == "norm5":
            logits = model.logits_from_norm5(rec_map, explain=True)
        else:
            logits = model.logits_from_transition3(rec_map, explain=True)
        pred = logits.argmax(1)
        explained = logits.gather(1, pred[:, None]).squeeze(1)
        (grad,) = torch.autograd.grad(explained.sum(), vals)
    with torch.no_grad():
        contrib = (grad * vals).reshape(b, -1)
        contrib_sum = contrib.sum(1)
        contrib_abs = contrib.abs().sum(1)
        if not (torch.isfinite(logits).all() and torch.isfinite(contrib_sum).all()
                and torch.isfinite(contrib_abs).all()):
            tally.fail("non-finite logits or concept contributions")
            return
        err = (contrib_sum - explained).abs()
        scale = contrib_abs + explained.abs()
        if (err > COMPLETENESS_RTOL * scale + COMPLETENESS_ATOL).any():
            tally.fail("concept contributions do not sum to the explained logit")
            return
        rel = (err / scale.clamp_min(1e-12)).max().item()
        tally.max_rel_completeness = max(tally.max_rel_completeness, rel)

        diff = (tokens - rec.detach()).double()
        tally.rec_err += float((diff * diff).sum())
        tally.rec_ref += float((tokens.double() ** 2).sum())

        active = vals.detach() > 0
        image_of = torch.arange(b, device=feats.device).repeat_interleave(h * w)[:, None].expand_as(idx)
        present = torch.zeros(b, layer.num_concepts, dtype=torch.bool, device=feats.device)
        present[image_of[active], idx[active]] = True
        l0 = present.sum(1)

        top5 = logits.topk(5, dim=1).indices
        hit1 = pred.eq(labels)
        hit5 = top5.eq(labels[:, None]).any(1)
        tally.n += b
        tally.top1 += int(hit1.sum())
        tally.top5 += int(hit5.sum())
        tally.l0_sum += float(l0.sum())
        if dump:
            tally.dump["pred"].append(pred.cpu().numpy().astype(np.int16))
            tally.dump["top5_hit"].append(hit5.cpu().numpy())
            tally.dump["l0"].append(l0.cpu().numpy().astype(np.int16))


def finalize(tally: Tally, expected: int) -> tuple[dict, dict]:
    spec = tally.spec
    diag: dict = {"status": "ok"}
    if tally.failed is None and tally.n != expected:
        tally.fail(f"scored {tally.n} of {expected} images")
    if tally.failed is None:
        active = tally.l0_sum / max(tally.n, 1)
        rec = tally.rec_err / max(tally.rec_ref, 1e-30)
        diag["active_concepts_per_image"] = active
        diag["reconstruction_error"] = rec
        diag["completeness_max_rel_error"] = tally.max_rel_completeness
        if not math.isfinite(active) or active > spec["max_active_per_image"]:
            tally.fail(f"mean active concepts per image {active:.2f} exceeds the budget "
                       f"{spec['max_active_per_image']:.0f}")
        elif not math.isfinite(rec) or rec > MAX_RECONSTRUCTION_ERROR:
            tally.fail(f"reconstruction error {rec:.4f} exceeds {MAX_RECONSTRUCTION_ERROR}")
    if tally.failed is not None:
        diag["status"] = "failed"
        diag["reason"] = tally.failed
        return worst_values(spec), diag
    values = {
        "top1_accuracy": 100.0 * tally.top1 / tally.n,
        "top5_accuracy": 100.0 * tally.top5 / tally.n,
        "active_concepts_per_image": tally.l0_sum / tally.n,
    }
    if not all(math.isfinite(v) for v in values.values()):
        diag["status"] = "failed"
        diag["reason"] = "non-finite metric"
        return worst_values(spec), diag
    return values, diag


def configure_torch() -> torch.device:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch.device("cpu")


def evaluate(args, method_dirs: list[Path]) -> tuple[dict, dict, dict]:
    device = configure_torch()
    root = Path.cwd()
    rows = read_list(LIST_FILE)
    if len(rows) != EXPECTED_IMAGES:
        raise RuntimeError(f"image list has {len(rows)} rows, expected {EXPECTED_IMAGES}")
    if args.limit:
        rows = rows[: args.limit]
    expected = len(rows)
    images_root = root / IMAGES_RELPATH
    missing = [rel for rel, _ in rows if not (images_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} evaluation images missing under {images_root}, e.g. {missing[0]}")
    model = FrozenBcosDenseNet121(root / WEIGHTS_RELPATH, device)

    results = {exp: {} for exp in EXPERIMENTS}
    diagnostics: dict = {}
    frozen = {"top1": 0, "top5": 0, "n": 0}
    frozen_pred: list = []

    # load / validate every submission once (on CPU)
    layers: dict[tuple[str, str], ConceptLayer] = {}
    for method_dir in method_dirs:
        diagnostics[method_dir.name] = {}
        for exp, spec in EXPERIMENTS.items():
            try:
                layers[(method_dir.name, exp)] = load_concept_layer(method_dir / spec["file"], spec)
            except InvalidSubmission as exc:
                results[exp][method_dir.name] = worst_values(spec)
                diagnostics[method_dir.name][exp] = {"status": "failed", "reason": str(exc)}

    keys = sorted(layers)
    chunks = [keys[i: i + METHODS_PER_PASS] for i in range(0, len(keys), METHODS_PER_PASS)] or [[]]
    workers = max(1, min(8, os.cpu_count() or 1))
    for chunk_index, chunk in enumerate(chunks):
        on_device = {}
        for key in chunk:
            layer = layers[key]
            on_device[key] = ConceptLayer(
                layer.encoder.to(device), layer.decoder.to(device), layer.topk,
                None if layer.threshold is None else layer.threshold.to(device),
            )
        tallies = {key: Tally(EXPERIMENTS[key[1]]) for key in chunk}
        loader = DataLoader(ImageList(images_root, rows), batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=workers, pin_memory=device.type == "cuda")
        start = time.time()
        for batch_index, (images, labels) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                t3, n5 = model.backbone(images)
                if chunk_index == 0:
                    base = model.logits_from_norm5(n5)
                    frozen["top1"] += int(base.argmax(1).eq(labels).sum())
                    frozen["top5"] += int(base.topk(5, 1).indices.eq(labels[:, None]).any(1).sum())
                    frozen["n"] += len(labels)
                    if args.dump_dir:
                        frozen_pred.append(base.argmax(1).cpu().numpy().astype(np.int16))
            for key in chunk:
                tally = tallies[key]
                if tally.failed is not None:
                    continue
                which = EXPERIMENTS[key[1]]["layer"]
                feats = n5 if which == "norm5" else t3
                try:
                    apply_concept_layer(model, on_device[key], feats, which, labels, tally, bool(args.dump_dir))
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    tally.fail(f"evaluation error ({exc.__class__.__name__}: {str(exc)[:200]})")
            if (batch_index + 1) % 25 == 0:
                print(f"[{SLICE}] pass {chunk_index + 1}/{len(chunks)} batch {batch_index + 1}/{len(loader)} "
                      f"({time.time() - start:.0f}s)", flush=True)
        for key in chunk:
            method, exp = key
            values, diag = finalize(tallies[key], expected)
            layer = layers[key]
            diag.update({"num_concepts": layer.num_concepts, "topk": layer.topk,
                         "threshold": layer.threshold is not None})
            results[exp][method] = values
            diagnostics[method][exp] = diag
            if args.dump_dir and diag["status"] == "ok":
                out = Path(args.dump_dir)
                out.mkdir(parents=True, exist_ok=True)
                d = tallies[key].dump
                np.savez_compressed(out / f"{method}__{exp}.npz",
                                    **{k: np.concatenate(v) for k, v in d.items()})
        del on_device
        if device.type == "cuda":
            torch.cuda.empty_cache()

    frozen_ref = {}
    if frozen["n"]:
        frozen_ref = {"top1_accuracy": 100.0 * frozen["top1"] / frozen["n"],
                      "top5_accuracy": 100.0 * frozen["top5"] / frozen["n"]}
    if args.dump_dir:
        labels_arr = np.array([label for _, label in rows], dtype=np.int16)
        Path(args.dump_dir).mkdir(parents=True, exist_ok=True)
        np.save(Path(args.dump_dir) / "labels.npy", labels_arr)
        if frozen_pred:
            np.save(Path(args.dump_dir) / "frozen_pred.npy", np.concatenate(frozen_pred))
    return results, diagnostics, frozen_ref


def write_payload(path: Path, results: dict, diagnostics: dict, frozen_ref: dict, n_images: int,
                  error: str | None) -> None:
    payload = {
        "metadata": {
            "slice": SLICE,
            "images": n_images,
            "image_list": f"eval/{SLICE}/{LIST_FILE.name}",
            "scored": "every non-empty subdirectory of checkpoints/; predictions are recomputed "
                      "from the submitted concept layers on the frozen B-cos DenseNet-121",
            "frozen_classifier_without_concepts": frozen_ref,
            "diagnostics": diagnostics,
        },
        "experiments": {exp: {"results": results[exp]} for exp in EXPERIMENTS},
    }
    if error:
        payload["metadata"]["error"] = error
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Score every submitted method on the {SLICE} slice.")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--output", default=f"scoring/scores_{SLICE}.json")
    parser.add_argument("--dump-dir", default=None, help="diagnostics only: write per-image arrays here")
    parser.add_argument("--limit", type=int, default=0, help="diagnostics only: score the first N images")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        output.unlink()
    method_dirs = discover_methods(Path(args.checkpoints_dir))
    print(f"[{SLICE}] methods: {[p.name for p in method_dirs]}", flush=True)
    try:
        results, diagnostics, frozen_ref = evaluate(args, method_dirs)
        error = None
    except Exception as exc:  # noqa: BLE001  environment failure: every method scores as failed
        traceback.print_exc()
        error = f"{exc.__class__.__name__}: {exc}"
        results = {exp: {m.name: worst_values(spec) for m in method_dirs} for exp, spec in EXPERIMENTS.items()}
        diagnostics = {m.name: {exp: {"status": "failed", "reason": "evaluator environment error"}
                                for exp in EXPERIMENTS} for m in method_dirs}
        frozen_ref = {}
    n_images = args.limit or EXPECTED_IMAGES
    write_payload(output, results, diagnostics, frozen_ref, n_images, error)
    for exp in EXPERIMENTS:
        for method, values in sorted(results[exp].items()):
            status = diagnostics.get(method, {}).get(exp, {}).get("status", "?")
            print(f"[{SLICE}] {exp:40s} {method:32s} " + " ".join(f"{k}={v:.3f}" for k, v in values.items())
                  + f" [{status}]", flush=True)
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
