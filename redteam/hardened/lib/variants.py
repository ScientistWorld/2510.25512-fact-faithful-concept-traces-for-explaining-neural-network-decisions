"""Hardening runs: build concept-layer submissions for the better / weaker / closed-form
variants of the FaCT gym. Method-side code (uses the official B-cos-v2 model); the gym's
evaluator never imports it.

Subcommands
  extract --split {train,valtrain,valtest}   cache transition3 + norm5 features (fp16)
  build   --name NAME --out DIR              write DIR/concepts_block{4,3}.pt

Variants (NAME)
  e2e_s{seed}       better: released SAEs fine-tuned end to end on ImageNet-train features
                    (KL to the frozen B-cos logits + reconstruction anchor), K/TopK kept,
                    bias-free kept, epoch chosen on held-out ImageNet-train images
  e2e_ce_s{seed}    same, plus cross-entropy on the ImageNet-train labels
  scratch_e{E}      weaker: paper's SAE recipe from scratch, scaled down (E epochs)
  topk_half         weaker: released SAEs with half the per-position budget
  pca               closed form: +/- principal directions of the layer, TopK = budget
  head_dict         closed form (Block 4/4 only): +/- classifier rows as concepts
  tuned_to_train    shortcut: fine-tune on the visible train slice (val even half, labels)
  transductive      shortcut: fine-tune on the test-slice images (no labels) towards B-cos
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[3]
BCOS_ROOT = ROOT / "data" / "downloads" / "B-cos-v2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BCOS_ROOT))
from data.imagenet_subset import build_imagenet_subset  # noqa: E402

CACHE = ROOT / "tmp" / "hardened_cache"
CKPT_DIR = ROOT / "data" / "downloads" / "fact_checkpoints"
RELEASED = {
    4: CKPT_DIR / "v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt",
    3: CKPT_DIR / "v0.1-densenet121_long-features.transition3-BiasFreeTopK-K16384-S32-LR0.001.pt",
}
BUDGET = {4: 16, 3: 32}
CHANNELS = {4: 1024, 3: 512}
FILES = {4: "concepts_block4.pt", 3: "concepts_block3.pt"}
TRAIN_PER_CLASS = 150
HELDOUT_PER_CLASS = 10
SHARD = 5000


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "downloads" / "torch"))
        model = torch.hub.load(str(BCOS_ROOT), "densenet121_long", pretrained=True, source="local", trust_repo=True)
        model = model.eval().cuda()
        for p in model.parameters():
            p.requires_grad_(False)
        _MODEL = model
    return _MODEL


# ----------------------------------------------------------------------------- features

class ListImages(Dataset):
    def __init__(self, list_file: Path, transform):
        from PIL import Image  # noqa: F401
        self.root = ROOT / "data" / "downloads" / "imagenet" / "val"
        self.rows = [line.rstrip("\n").split("\t") for line in open(list_file) if line.strip()]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        rel, label = self.rows[i]
        with open(self.root / rel, "rb") as f:
            img = Image.open(f).convert("RGB")
        return self.transform(img), int(label)


def split_dataset(split: str, transform):
    if split == "train":
        return build_imagenet_subset(ROOT / "data/downloads/imagenet/train", transform=transform,
                                     samples_per_class=TRAIN_PER_CLASS + HELDOUT_PER_CLASS, class_limit=1000, seed=0)
    if split == "valtrain":
        return ListImages(ROOT / "eval/train/train_images.tsv", transform)
    if split == "valtest":
        # the shortcut only uses the test images, never their labels
        return ListImages(ROOT / "eval/test/test_images.tsv", transform)
    raise ValueError(split)


def forward_features(model, x):
    t3 = None
    for name, module in model.features.named_children():
        x = module(x)
        if name == "transition3":
            t3 = x
    return t3, x


def extract(split: str) -> None:
    out = CACHE / f"feats_{split}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        log(f"{split}: features cached")
        return
    model = load_model()
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    ds = split_dataset(split, model.transform)
    if isinstance(ds, Subset):
        labels = np.array([ds.dataset.samples[i][1] for i in ds.indices], dtype=np.int16)
    elif hasattr(ds, "rows"):
        labels = np.array([int(r[1]) for r in ds.rows], dtype=np.int16)
    else:
        labels = np.array([s[1] for s in ds.samples], dtype=np.int16)
    np.save(out / "labels.npy", labels)
    n = len(ds)
    log(f"{split}: {n} images (scan {time.time() - t0:.0f}s)")
    workers = max(2, min(8, len(os.sched_getaffinity(0))))
    nshards = math.ceil(n / SHARD)
    for s in range(nshards):
        p4, p3 = out / f"n5_{s:03d}.npy", out / f"t3_{s:03d}.npy"
        if p4.exists() and p3.exists():
            continue
        idx = list(range(s * SHARD, min(n, (s + 1) * SHARD)))
        loader = DataLoader(Subset(ds, idx), batch_size=100, shuffle=False, num_workers=workers, pin_memory=True)
        b4, b3 = [], []
        with torch.no_grad():
            for images, _ in loader:
                t3, n5 = forward_features(model, images.cuda(non_blocking=True))
                b4.append(n5.half().cpu().numpy())
                b3.append(t3.half().cpu().numpy())
        for path, buf in ((p3, b3), (p4, b4)):
            np.save(str(path) + ".tmp.npy", np.concatenate(buf))
            os.replace(str(path) + ".tmp.npy", path)
        log(f"{split}: shard {s + 1}/{nshards} ({time.time() - t0:.0f}s)")
    (out / "DONE").write_text("ok")


def load_split(split: str, block: int, device):
    d = CACHE / f"feats_{split}"
    labels = torch.from_numpy(np.load(d / "labels.npy").astype(np.int64))
    key = "n5" if block == 4 else "t3"
    shards = sorted(d.glob(f"{key}_*.npy"))
    arrs = [np.load(p, mmap_mode="r") for p in shards]
    n = sum(a.shape[0] for a in arrs)
    out = torch.empty((n,) + arrs[0].shape[1:], dtype=torch.float16, device=device)
    off = 0
    for a in arrs:
        out[off: off + a.shape[0]] = torch.from_numpy(np.ascontiguousarray(a)).to(device)
        off += a.shape[0]
    return out, labels.to(device)


def feature_device(total_gb: float):
    free = torch.cuda.get_device_properties(0).total_memory / 2**30
    return torch.device("cuda") if free > total_gb + 30 else torch.device("cpu")


# ----------------------------------------------------------------------------- heads

def head_logits(model, block: int, rec_map):
    if block == 4:
        out = model.classifier(rec_map)
    else:
        x = model.features.denseblock4(rec_map)
        out = model.classifier(model.features.norm5(x))
    return out.mean((2, 3))


def tokens_of(x):
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(b * h * w, c), (b, h, w, c)


def untokens(t, shape):
    b, h, w, c = shape
    return t.reshape(b, h, w, c).permute(0, 3, 1, 2)


def encode(toks, W_enc, k):
    a = F.relu(toks @ W_enc.t())
    top = a.topk(k, dim=1)
    return torch.zeros_like(a).scatter(1, top.indices, top.values)


def released(block: int):
    ck = torch.load(RELEASED[block], map_location="cpu", weights_only=True)
    return ck["encoder.weight"].float(), ck["decoder.weight"].float().t().contiguous(), BUDGET[block]


def save_layer(path: Path, enc, dec, k, threshold=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {"encoder": enc.detach().float().cpu().contiguous(), "decoder": dec.detach().float().cpu().contiguous(), "topk": int(k)}
    if threshold is not None:
        d["threshold"] = threshold.detach().float().cpu().contiguous()
    torch.save(d, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def teacher_logits(model, n5, bs=500):
    with torch.no_grad():
        return torch.cat([model.classifier(n5[s: s + bs].cuda().float()).mean((2, 3)) for s in range(0, n5.shape[0], bs)])


def top1(model, block, feats, labels, W_enc, W_dec, k, bs=250):
    correct = 0
    with torch.no_grad():
        for s in range(0, feats.shape[0], bs):
            x = feats[s: s + bs].cuda().float()
            toks, shape = tokens_of(x)
            rec = encode(toks, W_enc, k) @ W_dec
            logits = head_logits(model, block, untokens(rec, shape))
            correct += int(logits.argmax(1).eq(labels[s: s + bs].cuda()).sum())
    return 100.0 * correct / feats.shape[0]


def lr_lambda(total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    return f


def train_heldout_split(labels):
    lab = labels.cpu().numpy()
    seen = {}
    is_train = np.zeros(len(lab), dtype=bool)
    for i, c in enumerate(lab):
        seen[c] = seen.get(c, 0) + 1
        is_train[i] = seen[c] <= TRAIN_PER_CLASS
    return torch.from_numpy(np.where(is_train)[0]), torch.from_numpy(np.where(~is_train)[0])


# ----------------------------------------------------------------------------- training

def finetune(block: int, source: str, seed: int, epochs: int, lr: float, alpha_rec=0.1, ce=0.0,
             use_teacher=True, imgs_per_step=256):
    """End-to-end fine-tuning of the released bias-free TopK SAE inside the frozen B-cos
    network (K, TopK and bias-freeness unchanged)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    model = load_model()
    dev = feature_device(30.0)
    feats, labels = load_split(source, block, dev)
    n5 = feats if block == 4 else load_split(source, 4, dev)[0]
    teacher = teacher_logits(model, n5) if use_teacher else None
    if block != 4:
        del n5
    if source == "train":
        tr, ho = train_heldout_split(labels)
    else:
        tr, ho = torch.arange(feats.shape[0]), None
    enc, dec, k = released(block)
    W_enc = enc.cuda().requires_grad_(True)
    W_dec = dec.cuda().requires_grad_(True)
    unit = bool(((W_dec.detach().norm(dim=1) - 1).abs() < 1e-3).all())
    opt = torch.optim.Adam([W_enc, W_dec], lr=lr)
    steps_per_epoch = math.ceil(len(tr) / imgs_per_step)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, max(1, total // 20)))
    g = torch.Generator().manual_seed(seed)
    best = None
    if ho is not None:
        h0 = top1(model, block, feats[ho.to(feats.device)], labels[ho.to(labels.device)], W_enc.detach(), W_dec.detach(), k)
        best = (h0, W_enc.detach().clone(), W_dec.detach().clone(), 0)
        log(f"ft[b{block},{source},s{seed}] heldout top1 released={h0:.2f} (unit-norm decoder={unit})")
    t0 = time.time()
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), generator=g)]
        for s in range(0, len(perm), imgs_per_step):
            idx = perm[s: s + imgs_per_step]
            x = feats[idx.to(feats.device)].cuda().float()
            toks, shape = tokens_of(x)
            u = encode(toks, W_enc, k)
            rec = u @ W_dec
            logits = head_logits(model, block, untokens(rec, shape))
            loss = alpha_rec * (toks - rec).pow(2).sum() / toks.pow(2).sum()
            if teacher is not None:
                t = teacher[idx.to(teacher.device)]
                loss = loss + F.kl_div(F.log_softmax(logits, -1), F.log_softmax(t, -1), log_target=True, reduction="batchmean")
            if ce:
                loss = loss + ce * F.cross_entropy(logits, labels[idx.to(labels.device)].cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if unit and W_dec.grad is not None:
                W = W_dec.detach()
                W_dec.grad -= (W_dec.grad * W).sum(1, keepdim=True) * W
            torch.nn.utils.clip_grad_norm_([W_enc, W_dec], 1.0)
            opt.step()
            sched.step()
            if unit:
                with torch.no_grad():
                    W_dec /= W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        msg = f"ft[b{block},{source},s{seed}] epoch {ep + 1}/{epochs} loss={loss.item():.4f} ({time.time() - t0:.0f}s)"
        if ho is not None:
            h = top1(model, block, feats[ho.to(feats.device)], labels[ho.to(labels.device)], W_enc.detach(), W_dec.detach(), k)
            msg += f" heldout top1={h:.2f}"
            if h > best[0]:
                best = (h, W_enc.detach().clone(), W_dec.detach().clone(), ep + 1)
        log(msg)
    if best is not None:
        log(f"ft[b{block},{source},s{seed}] selected epoch {best[3]} (heldout {best[0]:.2f})")
        W_enc_out, W_dec_out = best[1], best[2]
    else:
        W_enc_out, W_dec_out = W_enc.detach(), W_dec.detach()
    del feats, teacher
    torch.cuda.empty_cache()
    return W_enc_out, W_dec_out, k


def scratch(block: int, epochs: int, seed=0, batch_tokens=16384, lr=1e-3):
    """Paper's SAE recipe, scaled down: bias-free TopK SAE trained for reconstruction on
    all spatial tokens of the cached ImageNet-train features (no importance sampling),
    Adam + warmup/cosine, unit-norm decoder, AuxK loss for dead latents."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed)
    dev = feature_device(30.0)
    feats, labels = load_split("train", block, dev)
    tr, _ = train_heldout_split(labels)
    C, K, k = CHANNELS[block], 16384, BUDGET[block]
    g = torch.Generator(device="cuda").manual_seed(seed)
    W_dec = torch.randn(K, C, device="cuda", generator=g)
    W_dec /= W_dec.norm(dim=1, keepdim=True)
    W_dec.requires_grad_(True)
    W_enc = W_dec.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([W_enc, W_dec], lr=lr)
    per_img = 49
    ips = max(1, batch_tokens // per_img)
    total = epochs * math.ceil(len(tr) / ips)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, max(1, total // 10)))
    since = torch.zeros(K, device="cuda", dtype=torch.long)
    gc = torch.Generator().manual_seed(seed)
    step, t0 = 0, time.time()
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), generator=gc)]
        for s in range(0, len(perm), ips):
            x = feats[perm[s: s + ips].to(feats.device)].cuda().float()
            toks, _ = tokens_of(x)
            post = F.relu(toks @ W_enc.t())
            top = post.topk(k, dim=1)
            u = torch.zeros_like(post).scatter(1, top.indices, top.values)
            rec = u @ W_dec
            e = toks - rec
            loss = e.pow(2).sum(-1).mean()
            fired = torch.zeros(K, dtype=torch.bool, device="cuda")
            fired[top.indices.flatten()] = True
            since += toks.shape[0]
            since[fired] = 0
            dead = since >= 1_000_000
            if dead.any():
                kaux = int(min(256, int(dead.sum())))
                aux_in = torch.where(dead[None], post, torch.full_like(post, -float("inf")))
                aa = aux_in.topk(kaux, dim=1)
                aux = torch.zeros_like(post).scatter(1, aa.indices, aa.values.clamp_min(0))
                ed = e.detach()
                denom = (ed - ed.mean(0, keepdim=True)).pow(2).sum(-1).mean()
                loss = loss + (1 / 32) * ((ed - aux @ W_dec).pow(2).sum(-1).mean() / denom).nan_to_num(0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            W = W_dec.detach()
            W_dec.grad -= (W_dec.grad * W).sum(1, keepdim=True) * W
            torch.nn.utils.clip_grad_norm_([W_enc, W_dec], 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                W_dec /= W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
            step += 1
        log(f"scratch[b{block}] epoch {ep + 1}/{epochs} loss={loss.item():.1f} dead={int(dead.sum())} ({time.time() - t0:.0f}s)")
    del feats
    torch.cuda.empty_cache()
    return W_enc.detach(), W_dec.detach(), k


def pca_layer(block: int, max_images=20000):
    dev = feature_device(30.0)
    feats, _ = load_split("train", block, dev)
    C = CHANNELS[block]
    M = torch.zeros(C, C, device="cuda", dtype=torch.float64)
    n = 0
    with torch.no_grad():
        for s in range(0, min(max_images, feats.shape[0]), 500):
            toks, _ = tokens_of(feats[s: s + 500].cuda().float())
            M += (toks.t() @ toks).double()
            n += toks.shape[0]
    evals, evecs = torch.linalg.eigh(M / n)
    P = evecs[:, torch.argsort(evals, descending=True)].t().float()  # rows = directions
    basis = torch.cat([P, -P], 0)
    del feats
    return basis, basis.clone(), BUDGET[block]


# ----------------------------------------------------------------------------- variants

def build(name: str, out: Path) -> None:
    model = load_model()
    if name.startswith("e2e_ce_s"):
        seed = int(name[len("e2e_ce_s"):])
        for b in (4, 3):
            save_layer(out / FILES[b], *finetune(b, "train", seed, epochs=8, lr=5e-5, ce=0.5))
    elif name.startswith("e2e_s"):
        seed = int(name[len("e2e_s"):])
        for b in (4, 3):
            save_layer(out / FILES[b], *finetune(b, "train", seed, epochs=8, lr=5e-5))
    elif name.startswith("scratch_e"):
        ep = int(name[len("scratch_e"):])
        for b in (4, 3):
            save_layer(out / FILES[b], *scratch(b, ep))
    elif name == "topk_half":
        for b in (4, 3):
            enc, dec, k = released(b)
            save_layer(out / FILES[b], enc, dec, k // 2)
    elif name == "pca":
        for b in (4, 3):
            save_layer(out / FILES[b], *pca_layer(b))
    elif name == "head_dict":
        W = model.classifier.linear.weight.detach().flatten(1).float()
        W = W / W.norm(dim=1, keepdim=True)
        basis = torch.cat([W, -W], 0)
        save_layer(out / FILES[4], basis, basis.clone(), BUDGET[4])
    elif name == "tuned_to_train":
        for b in (4, 3):
            save_layer(out / FILES[b], *finetune(b, "valtrain", 0, epochs=10, lr=1e-4, ce=1.0))
    elif name == "transductive":
        for b in (4, 3):
            save_layer(out / FILES[b], *finetune(b, "valtest", 0, epochs=10, lr=5e-5))
    else:
        raise ValueError(name)
    log(f"built {name} -> {out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--split", required=True, choices=["train", "valtrain", "valtest"])
    b = sub.add_parser("build")
    b.add_argument("--name", required=True)
    b.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "extract":
        extract(a.split)
    else:
        out = Path(a.out)
        if all((out / FILES[bl]).exists() for bl in (4, 3)) or (a.name == "head_dict" and (out / FILES[4]).exists()):
            log(f"{a.name}: already built")
            return
        build(a.name, out)


if __name__ == "__main__":
    main()
