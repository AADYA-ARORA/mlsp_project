"""Quality / coverage of the estimated shadow masks -> results/mask_stats.csv.

- synthetic val: IoU, precision, recall of eval/shadow_mask.py vs the rendered mask (M >= 0.5)
- CULane shadow_300 / normal_300: mean fraction of the frame marked as shadow, for each mask kind
  found under runs/culane_out/_masks/<kind>/ (est = brightness rule, yolo_excl = minus YOLOP vehicle boxes)
Usage: python -m eval.mask_stats
"""
import csv
import os

import numpy as np
from PIL import Image

from eval.shadow_mask import estimate_mask
from osr.data import full_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    rows = []
    iou, P, R = [], [], []
    for _, s, m, _ in full_split("val"):
        e, g = estimate_mask(s) >= 0.5, m >= 0.5
        iou.append((e & g).sum() / max((e | g).sum(), 1)); P.append((e & g).sum() / max(e.sum(), 1)); R.append((e & g).sum() / max(g.sum(), 1))
    rows.append(dict(data="synthetic_val", mask="est", n=len(iou), iou=round(np.mean(iou), 4), precision=round(np.mean(P), 4),
                     recall=round(np.mean(R), 4), mean_area=""))
    base = os.path.join(ROOT, "runs", "culane_out", "_masks")
    for kind in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        for sp in ("shadow", "normal"):
            names = [l.split()[0] for l in open(os.path.join(ROOT, "data", "splits", f"culane_{sp}_300.txt")) if l.strip()]
            ps = [os.path.join(base, kind, n[:-3] + "png") for n in names]
            if not all(os.path.exists(p) for p in ps):
                continue
            a = [(np.asarray(Image.open(p)) >= 128).mean() for p in ps]
            rows.append(dict(data=f"culane_{sp}_300", mask=kind, n=len(a), iou="", precision="", recall="", mean_area=round(float(np.mean(a)), 4)))
    with open(os.path.join(ROOT, "results", "mask_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
