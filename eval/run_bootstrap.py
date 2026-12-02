"""Paired bootstrap (1,000 resamples over test images) for the key comparisons, inside-shadow PSNR.

Learned models: per-image score averaged over seeds 0-2 first. Reads results/per_image/<tag>_s<seed>_test.csv.
Upserts rows of results/bootstrap.csv keyed by (a, b, metric, split).
Usage: python -m eval.run_bootstrap [--pairs A3:A1,A3:A2,A3:B1,A3:B3] [--split test|test_hard]
"""
import argparse
import csv
import glob
import os

import numpy as np

from eval.bootstrap import paired_bootstrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PI = os.path.join(ROOT, "results", "per_image")


def scores(tag, metric, split="test"):
    files = sorted(glob.glob(os.path.join(PI, f"{tag}_s[0-9]_{split}.csv")))
    if not files:
        raise SystemExit(f"no per-image file for {tag}")
    per = []
    for f in files:
        rows = sorted(csv.DictReader(open(f)), key=lambda r: r["stem"])
        per.append([float(r[metric]) for r in rows])
    return np.mean(per, 0), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="A3:A1,A3:A2,A3:B1,A3:B3,A3long:A1long,A2long:A1long,A3long:A2long")
    ap.add_argument("--metrics", default="psnr_in,ssim_in")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rows = []
    for pair in a.pairs.split(","):
        x, y = pair.split(":")
        if not (glob.glob(os.path.join(PI, f"{x}_s[0-9]_{a.split}.csv")) and glob.glob(os.path.join(PI, f"{y}_s[0-9]_{a.split}.csv"))):
            print("skip", pair, "(no per-image results yet)")
            continue
        for met in a.metrics.split(","):
            sx, nx = scores(x, met, a.split)
            sy, ny = scores(y, met, a.split)
            r = paired_bootstrap(sx, sy, n_resamples=1000, seed=0)
            rows.append(dict(a=x, b=y, metric=met, split=a.split, seeds_a=nx, seeds_b=ny, n=r["n"], mean_diff=round(r["mean_diff"], 4),
                             ci_lo=round(r["lo"], 4), ci_hi=round(r["hi"], 4), p_le_0=round(r["p_le_0"], 4)))
            print(rows[-1])
    path = os.path.join(ROOT, "results", "bootstrap.csv")
    key = lambda r: (r["a"], r["b"], r["metric"], r.get("split") or "test")
    new = {key(r) for r in rows}
    old = [dict(r, split=r.get("split") or "test") for r in csv.DictReader(open(path))] if os.path.exists(path) else []
    rows = [r for r in old if key(r) not in new] + rows
    fields = ["a", "b", "metric", "split", "seeds_a", "seeds_b", "n", "mean_diff", "ci_lo", "ci_hi", "p_le_0"]
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in fields} for r in rows)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
