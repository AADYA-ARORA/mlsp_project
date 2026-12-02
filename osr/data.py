"""Datasets: training crops (held on the GPU as uint8) and full 640x360 val/test images."""
import json
import os

import numpy as np
import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SYNTH = os.path.join(ROOT, "data", "raw", "osr_synth")
SPLITS = os.path.join(ROOT, "data", "splits")


def read_png(path):
    return np.asarray(Image.open(path))


def render_records(split):
    return [json.loads(l) for l in open(os.path.join(SPLITS, f"render_{split}.jsonl")) if l.strip()]


class CropBank:
    """All training crops as one uint8 tensor (N, 7 or 8, 192, 192) = shadow RGB, mask, clean RGB
    [, estimated mask]. data: 'v1' (original renderer), 'v2' (data/shadows_v2.py) or 'v1+v2' (both)."""

    def __init__(self, device, types=None, data="v1", est=False):
        recs = []
        for v in data.split("+"):
            root = SYNTH if v == "v1" else SYNTH + "_v2"
            rr = render_records("train" if v == "v1" else "train_v2")
            recs += [(root, r) for r in rr if r["ok"] and (types is None or r["type"] in types)]
        arr = np.empty((len(recs), 8 if est else 7, 192, 192), np.uint8)
        for i, (root, r) in enumerate(recs):
            p = lambda k: os.path.join(root, "train_crops", k, r["name"] + ".png")
            arr[i, :3] = read_png(p("shadow")).transpose(2, 0, 1)
            arr[i, 3] = read_png(p("mask"))
            arr[i, 4:7] = read_png(p("clean")).transpose(2, 0, 1)
            if est:
                arr[i, 7] = read_png(p("est"))
        self.data = torch.from_numpy(arr).to(device)
        self.n = len(recs)
        self.est = est

    def batch(self, gen, bs):
        """-> shadow (B,3,h,w), mask (B,1,h,w), clean (B,3,h,w), estimated mask (B,1,h,w) or None."""
        idx = torch.randint(0, self.n, (bs,), generator=gen, device="cpu").to(self.data.device)
        x = self.data[idx].float() / 255.0
        flip = torch.rand(bs, generator=gen) < 0.5
        x[flip.to(x.device)] = x[flip.to(x.device)].flip(-1)
        return x[:, :3], x[:, 3:4], x[:, 4:7], (x[:, 7:8] if self.est else None)


def full_split(split, types=None):
    """List of (stem, shadow, mask, clean) float arrays for val/test."""
    out = []
    for r in render_records(split):
        if not r["ok"] or (types is not None and r["type"] not in types):
            continue
        p = lambda k: os.path.join(SYNTH, split, k, r["stem"] + ".png")
        out.append((r["stem"], read_png(p("shadow")) / 255.0, read_png(p("mask")) / 255.0, read_png(p("clean")) / 255.0))
    return out
