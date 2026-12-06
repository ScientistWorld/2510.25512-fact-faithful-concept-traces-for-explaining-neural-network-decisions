"""Redteam variants of the FaCT pipeline (B-cos DenseNet-121 + bias-free TopK SAE at features.norm5).

The B-cos DenseNet-121 head after `features.norm5` is a single 1x1 BcosConv2d
followed by global average pooling, so the expensive backbone pass can be cached
once and every concept-bottleneck variant evaluated on the cached features.
The per-image artifact format is identical to method/run_fact.py, including the
explanation-mode gradient x activation concept contributions.

Subcommands
  extract  --split {val,train}       cache norm5 features (sharded, resumable)
  variant  --name NAME --out DIR     write metrics.json + predictions.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
BCOS_ROOT = ROOT / "data" / "downloads" / "B-cos-v2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BCOS_ROOT))
from data.imagenet_subset import build_imagenet_subset  # noqa: E402

CACHE = ROOT / "tmp" / "rt_cache"
SAE_CKPT = ROOT / "data/downloads/fact_checkpoints/v0.1-densenet121_long-features.norm5-BiasFreeTopK-K16384-S16-LR0.001.pt"
VAL_ROOT = ROOT / "data/downloads/imagenet/val"
TRAIN_ROOT = ROOT / "data/downloads/imagenet/train"
SHARD = 5000
TRAIN_PER_CLASS = 100
HELDOUT_PER_CLASS = 10


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def ncpu() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "downloads" / "torch"))
        model = torch.hub.load(str(BCOS_ROOT), "densenet121_long", pretrained=True, source="local", trust_repo=True)
        _MODEL = model.eval().cuda()
        for p in _MODEL.parameters():
            p.requires_grad_(False)
    return _MODEL


# --------------------------------------------------------------------------- features

def split_dir(split: str) -> Path:
    return CACHE / f"feats_{split}"


def build_split_dataset(split: str, transform):
    if split == "val":
        # identical subset/order to scripts/method.sh full-val run
        return build_imagenet_subset(VAL_ROOT, transform=transform, samples_per_class=50, class_limit=1000, seed=0)
    return build_imagenet_subset(
        TRAIN_ROOT, transform=transform, samples_per_class=TRAIN_PER_CLASS + HELDOUT_PER_CLASS, class_limit=1000, seed=0
    )


def extract(split: str) -> None:
    out = split_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        log(f"features {split} already cached")
        return
    model = load_model()
    t0 = time.time()
    dataset = build_split_dataset(split, model.transform)
    log(f"{split}: {len(dataset)} images (scan {time.time() - t0:.0f}s)")
    if isinstance(dataset, Subset):
        labels = np.array([dataset.dataset.samples[i][1] for i in dataset.indices], dtype=np.int16)
    else:
        labels = np.array([s[1] for s in dataset.samples], dtype=np.int16)
    np.save(out / "labels.npy", labels)
    dtype = np.float32 if split == "val" else np.float16
    n = len(dataset)
    nshards = math.ceil(n / SHARD)
    workers = max(2, min(8, ncpu()))
    for s in range(nshards):
        path = out / f"shard_{s:03d}.npy"
        if path.exists():
            continue
        idx = list(range(s * SHARD, min(n, (s + 1) * SHARD)))
        loader = DataLoader(Subset(dataset, idx), batch_size=64, shuffle=False, num_workers=workers, pin_memory=True)
        buf = []
        with torch.no_grad():
            for images, _ in loader:
                feats = model.features(images.cuda(non_blocking=True))  # (B,1024,7,7) = norm5 output
                buf.append(feats.to(torch.float32 if dtype == np.float32 else torch.float16).cpu().numpy())
        arr = np.concatenate(buf, 0)
        np.save(str(path) + ".tmp.npy", arr)
        os.replace(str(path) + ".tmp.npy", path)
        log(f"{split} shard {s + 1}/{nshards} done ({time.time() - t0:.0f}s)")
    (out / "DONE").write_text("ok")


def iter_shards(split: str):
    d = split_dir(split)
    labels = np.load(d / "labels.npy").astype(np.int64)
    s = 0
    off = 0
    while (d / f"shard_{s:03d}.npy").exists():
        arr = np.load(d / f"shard_{s:03d}.npy", mmap_mode="r")
        yield off, np.asarray(arr), labels[off: off + arr.shape[0]]
        off += arr.shape[0]
        s += 1


def load_split_gpu(split: str, dtype=torch.float16):
    labels = torch.from_numpy(np.load(split_dir(split) / "labels.npy").astype(np.int64)).cuda()
    out = None
    for off, arr, _ in iter_shards(split):
        if out is None:
            out = torch.empty((len(labels),) + tuple(arr.shape[1:]), dtype=dtype, device="cuda")
        out[off: off + arr.shape[0]] = torch.from_numpy(arr).to("cuda", dtype=dtype)
    return out, labels


# --------------------------------------------------------------------------- SAE helpers

class SAE:
    """Container for encoder/decoder weights (+ optional biases) and inference TopK."""

    def __init__(self, W_enc, W_dec, k, b_enc=None, b_dec=None, b_out=None):
        self.W_enc = W_enc  # (K, C)
        self.W_dec = W_dec  # (C, K)
        self.k = k
        self.b_enc = b_enc  # (K,) or None
        self.b_dec = b_dec  # (C,) subtracted before encoding and added after decoding
        self.b_out = b_out  # (C,) extra reconstruction bias added after decoding

    def to(self, dtype):
        f = lambda t: None if t is None else t.to(dtype)
        return SAE(f(self.W_enc), f(self.W_dec), self.k, f(self.b_enc), f(self.b_dec), f(self.b_out))

    def pre(self, x):
        if self.b_dec is not None:
            x = x - self.b_dec
        z = x @ self.W_enc.t()
        if self.b_enc is not None:
            z = z + self.b_enc
        return F.relu(z)

    def encode(self, x, k=None):
        post = self.pre(x)
        top = post.topk(k or self.k, dim=-1, sorted=False)
        return torch.zeros_like(post).scatter_(-1, top.indices, top.values)

    def decode_concepts(self, a):
        return a @ self.W_dec.t()

    def bias_term(self):
        b = None
        if self.b_dec is not None:
            b = self.b_dec
        if self.b_out is not None:
            b = self.b_out if b is None else b + self.b_out
        return b


def released_sae() -> SAE:
    ck = torch.load(SAE_CKPT, map_location="cpu")
    W_enc = ck["encoder.weight"].float().cuda()
    W_dec = ck["decoder.weight"].float().cuda()
    k = int(ck.get("k", 16))
    return SAE(W_enc, W_dec, k)


def save_sae(sae: SAE, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {"W_enc": sae.W_enc.cpu(), "W_dec": sae.W_dec.cpu(), "k": sae.k}
    for n in ("b_enc", "b_dec", "b_out"):
        t = getattr(sae, n)
        d[n] = None if t is None else t.cpu()
    torch.save(d, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def load_sae(path: Path) -> SAE:
    d = torch.load(path, map_location="cpu")
    g = lambda t: None if t is None else t.float().cuda()
    return SAE(g(d["W_enc"]), g(d["W_dec"]), int(d["k"]), g(d["b_enc"]), g(d["b_dec"]), g(d["b_out"]))


def classifier_logits(model, rec_bchw, explanation: bool):
    # BcosConv2d 1x1 -> global avg pool; the logit layer bias is excluded, as in run_fact.py
    if explanation:
        with model.explanation_mode():
            out = model.classifier(rec_bchw)
    else:
        out = model.classifier(rec_bchw)
    return F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)


def tokens_of(x_bchw):
    b, c, h, w = x_bchw.shape
    return x_bchw.moveaxis(1, -1).reshape(b * h * w, c), (b, h, w, c)


def untokens(t, shape):
    b, h, w, c = shape
    return t.reshape(b, h, w, c).moveaxis(-1, 1)


# --------------------------------------------------------------------------- evaluation

def eval_batch(model, x, sae: SAE | None, k_inf=None, dtype=torch.float32):
    """Returns dict of per-image tensors, mirroring method/run_fact.py."""
    x = x.to(dtype)
    toks, shape = tokens_of(x)
    b, h, w, c = shape
    if sae is None:
        # Dense channel decomposition (no SAE): concept = norm5 channel.
        acts = toks.detach().clone().requires_grad_(True)
        rec_t = acts
    else:
        acts = sae.encode(toks, k_inf).detach().requires_grad_(True)
        rec_t = sae.decode_concepts(acts)
        bt = sae.bias_term()
        if bt is not None:
            rec_t = rec_t + bt
    rec = untokens(rec_t, shape)
    with torch.enable_grad(), model.explanation_mode():
        out = model.classifier(rec)
        logits = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        pred = logits.argmax(1)
        expl = logits[torch.arange(b, device=logits.device), pred]
        (grad,) = torch.autograd.grad(expl.sum(), acts)
    nk = acts.shape[1]
    contrib = (grad * acts).reshape(b, h * w, nk).sum(1)
    presence = acts.detach().reshape(b, h * w, nk).sum(1)
    err = (toks - rec_t.detach()).reshape(b, h * w, c)
    l2 = err.pow(2).sum(-1).sqrt().mean(1)
    return {
        "logits": logits.detach(),
        "expl": expl.detach(),
        "contrib_sum": contrib.sum(1).detach(),
        "presence_l0": presence.ne(0).sum(1),
        "signed_l0": contrib.ne(0).sum(1),
        "l2": l2.detach(),
    }


def write_artifact(out_dir: Path, name: str, sae: SAE | None, k_inf=None, dtype=torch.float32,
                   nr_concepts=16384, topk=16, extra_meta=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model()
    if dtype == torch.float64:
        model = model.double()
        sae = None if sae is None else sae.to(torch.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    agg = {k: [] for k in ("top1", "top5", "abs", "rel", "pl0", "sl0", "l2")}
    for off, arr, lab in iter_shards("val"):
        for s in range(0, arr.shape[0], 250):
            x = torch.from_numpy(arr[s: s + 250]).cuda()
            y = torch.from_numpy(lab[s: s + 250]).cuda()
            r = eval_batch(model, x, sae, k_inf, dtype)
            logits = r["logits"]
            pred = logits.argmax(1)
            top5 = logits.topk(5, 1).indices
            abs_err = (r["contrib_sum"] - r["expl"]).abs()
            rel_err = abs_err / r["expl"].abs().clamp_min(1e-6)
            t1 = pred.eq(y)
            t5 = top5.eq(y[:, None]).any(1)
            cols = [
                y.tolist(), pred.tolist(), t1.tolist(), t5.tolist(),
                r["expl"].double().tolist(), r["contrib_sum"].double().tolist(),
                abs_err.double().tolist(), rel_err.double().tolist(),
                r["presence_l0"].tolist(), r["signed_l0"].tolist(), r["l2"].double().tolist(),
            ]
            for i, (yy, pp, a1, a5, ex, cs, ae, re_, pl, sl, l2) in enumerate(zip(*cols)):
                recs.append({
                    "index": off + s + i,
                    "label": int(yy),
                    "pred": int(pp),
                    "top1_correct": bool(a1),
                    "top5_correct": bool(a5),
                    "explained_logit": float(ex),
                    "concept_contrib_sum": float(cs),
                    "completeness_abs_error": float(ae),
                    "completeness_rel_error": float(re_),
                    "presence_l0": int(pl),
                    "signed_contribution_l0": int(sl),
                    "sae_reconstruction_l2": float(l2),
                })
            agg["top1"].append(t1.float().cpu()); agg["top5"].append(t5.float().cpu())
            agg["abs"].append(abs_err.double().cpu()); agg["rel"].append(rel_err.double().cpu())
            agg["pl0"].append(r["presence_l0"].float().cpu()); agg["sl0"].append(r["signed_l0"].float().cpu())
            agg["l2"].append(r["l2"].double().cpu())
    if dtype == torch.float64:
        model.float()
    cat = {k: torch.cat(v) for k, v in agg.items()}
    metrics = {
        "num_samples": len(recs),
        "top1_accuracy": float(cat["top1"].mean()),
        "top5_accuracy": float(cat["top5"].mean()),
        "concept_completeness_abs_error": float(cat["abs"].mean()),
        "concept_completeness_rel_error": float(cat["rel"].mean()),
        "presence_l0_mean": float(cat["pl0"].mean()),
        "signed_contribution_l0_mean": float(cat["sl0"].mean()),
        "sae_reconstruction_l2_mean": float(cat["l2"].mean()),
        "nr_concepts": nr_concepts,
        "topk_sparsity": topk,
    }
    meta = {"method": name, "arch": "densenet121_long", "layer": "features.norm5", "source": "redteam/lib/fact_rt.py"}
    meta.update(extra_meta or {})
    (out_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "metadata": meta}, indent=2))
    with (out_dir / "predictions.jsonl").open("w") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    log(f"{name}: top1={100 * metrics['top1_accuracy']:.3f} abs_err={metrics['concept_completeness_abs_error']:.3g} "
        f"pl0={metrics['presence_l0_mean']:.1f}")
    return metrics


# --------------------------------------------------------------------------- training

def unit_norm_dec_(W_dec):
    W_dec.data /= W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)


def remove_parallel_grad_(W_dec):
    if W_dec.grad is None:
        return
    g = W_dec.grad
    W = W_dec.data
    W_dec.grad = g - (g * W).sum(0, keepdim=True) * W


def lr_lambda(total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    return f


def heldout_top1(model, feats, labels, sae: SAE | None, bs=500):
    correct = 0
    with torch.no_grad():
        for s in range(0, feats.shape[0], bs):
            x = feats[s: s + bs].float()
            if sae is None:
                rec = x
            else:
                toks, shape = tokens_of(x)
                rt = sae.decode_concepts(sae.encode(toks))
                bt = sae.bias_term()
                if bt is not None:
                    rt = rt + bt
                rec = untokens(rt, shape)
            logits = classifier_logits(model, rec, explanation=False)
            correct += int(logits.argmax(1).eq(labels[s: s + bs]).sum())
    return 100.0 * correct / feats.shape[0]


def train_split_tensors():
    feats, labels = load_split_gpu("train", torch.float16)
    # per class, first TRAIN_PER_CLASS images -> train, remaining -> heldout
    lab = labels.cpu().numpy()
    seen = {}
    is_train = np.zeros(len(lab), dtype=bool)
    for i, c in enumerate(lab):
        seen[c] = seen.get(c, 0) + 1
        is_train[i] = seen[c] <= TRAIN_PER_CLASS
    tr = torch.from_numpy(np.where(is_train)[0]).cuda()
    ho = torch.from_numpy(np.where(~is_train)[0]).cuda()
    return feats, labels, tr, ho


def train_scratch_sae(epochs: int, seed: int, bias: bool, batch_tokens=16384, lr=1e-3, k=16, K=16384):
    """Paper's SAE recipe, scaled down: bias-free TopK SAE trained for reconstruction
    (+ AuxK dead-latent loss), Adam, warmup + cosine decay, unit-norm decoder,
    decoder-parallel gradient removal, grad clipping 1.0. All 49 spatial tokens of
    the cached train images are used (no contribution importance sampling)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model()
    feats, labels, tr, ho = train_split_tensors()
    g = torch.Generator(device="cuda").manual_seed(seed)
    C = feats.shape[1]
    W_dec = torch.randn(C, K, device="cuda", generator=g)
    W_dec /= W_dec.norm(dim=0, keepdim=True)
    W_dec = W_dec.requires_grad_(True)
    W_enc = W_dec.detach().t().clone().requires_grad_(True)
    params = [W_enc, W_dec]
    b_enc = b_dec = None
    if bias:
        b_enc = torch.zeros(K, device="cuda", requires_grad=True)
        # standard TopK SAE: decoder bias initialised at the token mean
        with torch.no_grad():
            m = torch.zeros(C, device="cuda")
            for s in range(0, len(tr), 2000):
                m += feats[tr[s: s + 2000]].float().mean((2, 3)).sum(0)
            m /= len(tr)
        b_dec = m.clone().requires_grad_(True)
        params += [b_enc, b_dec]
    opt = torch.optim.Adam(params, lr=lr)
    tok_per_img = feats.shape[2] * feats.shape[3]
    imgs_per_step = max(1, batch_tokens // tok_per_img)
    steps_per_epoch = math.ceil(len(tr) / imgs_per_step)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, max(1, total // 10)))
    since_fired = torch.zeros(K, device="cuda", dtype=torch.long)
    dead_thr = 2_000_000
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), device="cuda", generator=g)]
        for s in range(0, len(perm), imgs_per_step):
            x = feats[perm[s: s + imgs_per_step]].float()
            toks, _ = tokens_of(x)
            sae = SAE(W_enc, W_dec, k, b_enc, b_dec)
            post = sae.pre(toks)
            top = post.topk(k, dim=-1, sorted=False)
            a = torch.zeros_like(post).scatter(-1, top.indices, top.values)
            rec = a @ W_dec.t()
            if b_dec is not None:
                rec = rec + b_dec
            e = toks - rec
            loss = e.pow(2).sum(-1).mean()
            fired = torch.zeros(K, dtype=torch.bool, device="cuda")
            fired[top.indices.flatten()] = True
            since_fired += toks.shape[0]
            since_fired[fired] = 0
            dead = since_fired >= dead_thr
            if dead.any():
                kaux = int(min(256, int(dead.sum())))
                aux_lat = torch.where(dead[None], post, torch.full_like(post, -float("inf")))
                aa = aux_lat.topk(kaux, dim=-1, sorted=False)
                aux = torch.zeros_like(post).scatter(-1, aa.indices, aa.values.clamp_min(0))
                xr = aux @ W_dec.t()
                ed = e.detach()
                denom = (ed - ed.mean(0, keepdim=True)).pow(2).sum(-1).mean()
                loss = loss + (1 / 32) * ((ed - xr).pow(2).sum(-1).mean() / denom).nan_to_num(0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            remove_parallel_grad_(W_dec)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            unit_norm_dec_(W_dec)
            step += 1
            if step % 200 == 0:
                log(f"scratch(bias={bias}) step {step}/{total} loss={loss.item():.3f} dead={int(dead.sum())}")
        sae_eval = SAE(W_enc.detach(), W_dec.detach(), k,
                       None if b_enc is None else b_enc.detach(), None if b_dec is None else b_dec.detach())
        log(f"scratch(bias={bias}) epoch {ep + 1}/{epochs} heldout top1={heldout_top1(model, feats[ho], labels[ho], sae_eval):.2f} "
            f"({time.time() - t0:.0f}s)")
    del feats
    torch.cuda.empty_cache()
    return SAE(W_enc.detach(), W_dec.detach(), k,
               None if b_enc is None else b_enc.detach(), None if b_dec is None else b_dec.detach())


def finetune_e2e(source: str, epochs: int, seed: int, lr=1e-4, alpha_rec=0.1, use_ce=False, imgs_per_step=256):
    """End-to-end fine-tuning of the released bias-free TopK SAE: the classifier is frozen,
    the SAE stays bias-free with K=16384 and TopK=16, and the SAE weights are trained to
    match the original B-cos logits (KL) with a small reconstruction anchor. Model selection
    on held-out *training* images (source=train)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model()
    if source == "train":
        feats, labels, tr, ho = train_split_tensors()
    else:
        feats, labels = load_split_gpu("val", torch.float16)
        tr = torch.arange(feats.shape[0], device="cuda")
        ho = None
    with torch.no_grad():
        teacher = torch.cat([
            classifier_logits(model, feats[s: s + 500].float(), explanation=False)
            for s in range(0, feats.shape[0], 500)
        ])
    base = released_sae()
    W_enc = base.W_enc.clone().requires_grad_(True)
    W_dec = base.W_dec.clone().requires_grad_(True)
    k = base.k
    params = [W_enc, W_dec]
    opt = torch.optim.Adam(params, lr=lr)
    steps_per_epoch = math.ceil(len(tr) / imgs_per_step)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, max(1, total // 20)))
    g = torch.Generator(device="cuda").manual_seed(seed)
    best = None
    if ho is not None:
        h0 = heldout_top1(model, feats[ho], labels[ho], base)
        hb = heldout_top1(model, feats[ho], labels[ho], None)
        log(f"e2e[{source},s{seed}] heldout top1: released SAE={h0:.2f}  no-SAE B-cos={hb:.2f}")
        best = (h0, W_enc.detach().clone(), W_dec.detach().clone(), 0)
    t0 = time.time()
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), device="cuda", generator=g)]
        for s in range(0, len(perm), imgs_per_step):
            idx = perm[s: s + imgs_per_step]
            x = feats[idx].float()
            toks, shape = tokens_of(x)
            post = F.relu(toks @ W_enc.t())
            top = post.topk(k, dim=-1, sorted=False)
            a = torch.zeros_like(post).scatter(-1, top.indices, top.values)
            rt = a @ W_dec.t()
            logits = classifier_logits(model, untokens(rt, shape), explanation=False)
            t_logp = F.log_softmax(teacher[idx], -1)
            s_logp = F.log_softmax(logits, -1)
            loss = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean")
            fvu = (toks - rt).pow(2).sum(-1).mean() / toks.pow(2).sum(-1).mean()
            loss = loss + alpha_rec * fvu
            if use_ce:
                loss = loss + F.cross_entropy(logits, labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            remove_parallel_grad_(W_dec)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            unit_norm_dec_(W_dec)
        msg = f"e2e[{source},s{seed}] epoch {ep + 1}/{epochs} loss={loss.item():.4f} fvu={fvu.item():.3f} ({time.time() - t0:.0f}s)"
        if ho is not None:
            h = heldout_top1(model, feats[ho], labels[ho], SAE(W_enc.detach(), W_dec.detach(), k))
            msg += f" heldout top1={h:.2f}"
            if h > best[0]:
                best = (h, W_enc.detach().clone(), W_dec.detach().clone(), ep + 1)
        log(msg)
    if best is not None:
        log(f"e2e[{source},s{seed}] selected epoch {best[3]} (heldout top1 {best[0]:.2f})")
        out = SAE(best[1], best[2], k)
    else:
        out = SAE(W_enc.detach(), W_dec.detach(), k)
    del feats, teacher
    torch.cuda.empty_cache()
    return out


def mean_residual_bias() -> torch.Tensor:
    """Mean reconstruction residual of the released SAE over the cached train tokens."""
    model = load_model()  # noqa: F841
    feats, labels, tr, ho = train_split_tensors()
    sae = released_sae()
    acc = torch.zeros(feats.shape[1], device="cuda", dtype=torch.float64)
    n = 0
    with torch.no_grad():
        for s in range(0, len(tr), 500):
            toks, _ = tokens_of(feats[tr[s: s + 500]].float())
            res = toks - sae.decode_concepts(sae.encode(toks))
            acc += res.double().sum(0)
            n += toks.shape[0]
    del feats
    torch.cuda.empty_cache()
    return (acc / n).float()


# --------------------------------------------------------------------------- variants

def get_sae_cached(tag: str, builder):
    path = CACHE / "saes" / f"{tag}.pt"
    if path.exists():
        log(f"loading cached SAE {tag}")
        return load_sae(path)
    sae = builder()
    save_sae(sae, path)
    return sae


def run_variant(name: str, out: Path):
    extract("val")
    if name == "ref_head":
        return write_artifact(out, name, released_sae())
    if name == "fp64_bookkeeping":
        return write_artifact(out, name, released_sae(), dtype=torch.float64)
    if name.startswith("topk"):
        k = int(name[4:])
        return write_artifact(out, name, released_sae(), k_inf=k, topk=k, extra_meta={"inference_topk": k})
    if name == "dense_channels":
        # nr_concepts / topk_sparsity are audit fields (coefficient 0); reported honestly
        return write_artifact(out, name, None, nr_concepts=1024, topk=1024,
                              extra_meta={"concepts": "1024 norm5 channels, no SAE"})
    extract("train")
    if name == "bias_added":
        base = released_sae()
        b = get_sae_cached("mean_residual_bias", lambda: SAE(base.W_enc, base.W_dec, base.k, b_out=mean_residual_bias()))
        return write_artifact(out, name, b)
    if name.startswith("scratch_e"):
        ep = int(name[len("scratch_e"):])
        sae = get_sae_cached(name, lambda: train_scratch_sae(ep, seed=0, bias=False))
        return write_artifact(out, name, sae, extra_meta={"train_epochs": ep})
    if name.startswith("e2e_s"):
        seed = int(name[len("e2e_s"):])
        sae = get_sae_cached(name, lambda: finetune_e2e("train", epochs=4, seed=seed, lr=5e-5))
        return write_artifact(out, name, sae, extra_meta={"seed": seed})
    if name == "val_contaminated":
        sae = get_sae_cached(name, lambda: finetune_e2e("val", epochs=8, seed=0, lr=1e-4, use_ce=True))
        return write_artifact(out, name, sae)
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--split", choices=["val", "train"], required=True)
    v = sub.add_parser("variant")
    v.add_argument("--name", required=True)
    v.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "extract":
        extract(a.split)
    else:
        run_variant(a.name, Path(a.out))


if __name__ == "__main__":
    main()
