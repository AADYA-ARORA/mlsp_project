"""Public shadow-removal benchmarks (ISTD+, SRD, INS, WSRD+): file lists, masks and a training crop bank.

Raw data lives under BENCH/raw (see scripts/bench_prep.py). Each dataset gets an index
BENCH/index/<ds>_<split>.jsonl with one record per image: stem, shadow, clean, mask (paths).

Masks. Our model takes a shadow mask as input. ISTD+ ships one. SRD and WSRD+ do not; for those we
derive one from the shadow / shadow-free pair (`diff_mask`): luminance ratio clean/shadow, Otsu
threshold, small morphological clean-up. This is a ground-truth-derived (oracle-like) mask, like the
ISTD+ mask; mask-free methods do not need it. Every table says which mask was used.
"""
import json
import os

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

BENCH = os.environ.get("OSR_BENCH", "/mnt/store/aarora24/mlsp_shadow/bench")
DATASETS = ("istd_plus", "srd", "ins", "wsrd_plus")


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def read_gray(path):
    return np.asarray(Image.open(path).convert("L"))


def records(ds, split):
    p = os.path.join(BENCH, "index", f"{ds}_{split}.jsonl")
    return [json.loads(l) for l in open(p) if l.strip()]


def otsu(x, bins=256):
    hist, edges = np.histogram(x, bins=bins)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def diff_mask(shadow, clean):
    """uint8 {0,255} mask from a shadow / shadow-free pair (both uint8 HxWx3)."""
    lum = lambda a: (a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)) + 1.0
    r = np.log(lum(clean) / lum(shadow))  # > 0 where the shadow darkened the pixel
    r = ndimage.gaussian_filter(r, 1.0)
    t = max(otsu(r), 0.1)  # at least ~10% darkening
    m = r > t
    m = ndimage.binary_opening(m, iterations=2)
    m = ndimage.binary_closing(m, iterations=2)
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.0005 * m.size))
    return (m * 255).astype(np.uint8)


def load_item(r, scale=1):
    """-> (stem, shadow, mask, clean) as float arrays in [0, 1]; scale > 1 downsizes by that factor."""
    s, c, m = Image.open(r["shadow"]).convert("RGB"), Image.open(r["clean"]).convert("RGB"), Image.open(r["mask"]).convert("L")
    if c.size != s.size:  # a few pairs differ by a pixel or two
        c = c.resize(s.size, Image.BICUBIC)
    if m.size != s.size:
        m = m.resize(s.size, Image.NEAREST)
    if scale > 1:
        size = (s.size[0] // scale, s.size[1] // scale)
        s, c, m = s.resize(size, Image.BICUBIC), c.resize(size, Image.BICUBIC), m.resize(size, Image.BILINEAR)
    f = lambda a: np.asarray(a).astype(np.float64) / 255.0
    return r["stem"], f(s), f(m), f(c)


class BenchBank:
    """Training images for one benchmark, kept in CPU memory as uint8 (shadow RGB, mask, clean RGB);
    each batch takes random 192x192 crops (random flip), like CropBank does for our data."""

    def __init__(self, device, ds, crop=192, scale=1, split="train"):
        """ds: one dataset, or several 'name:split' entries pooled into one bank (Ours-mix)."""
        self.device, self.crop = device, crop
        self.imgs = []
        sources = [(d.split(":") + [split])[:2] for d in ds] if isinstance(ds, (list, tuple)) else [(ds, split)]
        for r in [r for d, sp in sources for r in records(d, sp)]:
            _, s, m, c = load_item(r, scale)
            a = np.concatenate([s, m[..., None], c], 2)
            a = (a * 255 + 0.5).astype(np.uint8)
            if min(a.shape[:2]) < crop:
                continue
            self.imgs.append(np.ascontiguousarray(a.transpose(2, 0, 1)))
        self.n = len(self.imgs)

    def batch(self, gen, bs):
        idx = torch.randint(0, self.n, (bs,), generator=gen).tolist()
        out = np.empty((bs, 7, self.crop, self.crop), np.uint8)
        for k, i in enumerate(idx):
            a = self.imgs[i]
            H, W = a.shape[1:]
            y = int(torch.randint(0, H - self.crop + 1, (1,), generator=gen))
            x = int(torch.randint(0, W - self.crop + 1, (1,), generator=gen))
            out[k] = a[:, y:y + self.crop, x:x + self.crop]
        x = torch.from_numpy(out).to(self.device).float() / 255.0
        flip = (torch.rand(bs, generator=gen) < 0.5).to(self.device)
        x[flip] = x[flip].flip(-1)
        return x[:, :3], x[:, 3:4], x[:, 4:7], None


class MixBank:
    """Ours-mix: each batch is a fraction `frac` of real benchmark crops (BenchBank, pooled datasets) and
    the rest of our synthetic road crops (osr/data.py CropBank)."""

    def __init__(self, synth, real, frac=0.5):
        self.synth, self.real, self.frac = synth, real, frac
        self.n = synth.n + real.n

    def batch(self, gen, bs):
        k = int(round(bs * self.frac))
        a = self.synth.batch(gen, bs - k)
        b = self.real.batch(gen, k)
        return tuple(torch.cat([u, v]) for u, v in zip(a[:3], b[:3])) + (None,)
