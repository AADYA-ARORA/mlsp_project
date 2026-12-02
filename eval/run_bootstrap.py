"""Paired bootstrap (1,000 resamples over test images) for the key comparisons, inside-shadow PSNR.

Learned models: per-image score averaged over seeds 0-2 first. Reads results/per_image/<tag>_s<seed>_test.csv.
Writes results/bootstrap.csv. Usage: python -m eval.run_bootstrap [--pairs A3:A1,A3:A2,A3:B1,A3:B3]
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
    a = ap.parse_args()
    rows = []
    for pair in a.pairs.split(","):
        x, y = pair.split(":")
        if not (glob.glob(os.path.join(PI, f"{x}_s[0-9]_test.csv")) and glob.glob(os.path.join(PI, f"{y}_s[0-9]_test.csv"))):
            print("skip", pair, "(no per-image results yet)")
            continue
        for met in a.metrics.split(","):
            sx, nx = scores(x, met)
            sy, ny = scores(y, met)
            r = paired_bootstrap(sx, sy, n_resamples=1000, seed=0)
            rows.append(dict(a=x, b=y, metric=met, seeds_a=nx, seeds_b=ny, n=r["n"], mean_diff=round(r["mean_diff"], 4),
                             ci_lo=round(r["lo"], 4), ci_hi=round(r["hi"], 4), p_le_0=round(r["p_le_0"], 4)))
            print(rows[-1])
    with open(os.path.join(ROOT, "results", "bootstrap.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
