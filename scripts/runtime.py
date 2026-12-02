"""S16: runtime per 640x360 frame for every method (batch 1, median of timed frames after warm-up).

Usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/runtime.py --ckpts A1=...,A2=...,A3=... [--n 50]
Writes results/runtime.csv (one row per method + device).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from eval.run_synth import load_method  # noqa: E402
from osr.data import full_split  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    items = full_split("test")[: a.n]
    rows = []
    specs = [("B1", "B1", None, "cpu"), ("B2", "B2", None, "cpu"), ("B3", "B3", None, "cuda")]
    specs += [(k, "ckpt", v, "cuda") for k, v in (kv.split("=") for kv in a.ckpts.split(","))]
    gpu = torch.cuda.get_device_name(0)
    for name, method, ckpt, dev in specs:
        f = load_method(argparse.Namespace(method=method, ckpt=ckpt, beta=a.beta), dev)
        for _, s, m, _ in items[:5]:
            f(s, m)
        ts = []
        for _, s, m, _ in items:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            f(s, m)
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t0))
        ms = float(np.median(ts))
        rows.append(dict(method=name, device=gpu if dev == "cuda" else "CPU (1 process)", resolution="640x360",
                         ms=round(ms, 2), fps=round(1000 / ms, 2), n=len(ts)))
        print(rows[-1], flush=True)
    with open(os.path.join(ROOT, "results", "runtime.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
