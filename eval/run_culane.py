"""UFLDv2 lane F1 on a CULane list, for raw images or a method's output directory.

Usage:
  python -m eval.run_culane --list data/raw/culane/list/test_split/test3_shadow.txt \
      --split shadow_full --method raw [--img_root DIR] [--device cuda]

- Predictions are cached as .lines.txt under runs/culane_pred/<method>/ (skipped if present).
- One row per (method, split) in results/culane_f1.csv; an existing row is replaced, never duplicated.
- For --method other than raw, --img_root must hold the method's outputs at the same relative paths.
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

from eval import lane_metrics as L

ROOT = os.path.join(os.path.dirname(__file__), "..")
CULANE = os.path.join(ROOT, "data", "raw", "culane")
FIELDS = ["method", "split", "n_images", "tp", "fp", "fn", "precision", "recall", "f1"]


def _upsert(path, row, keys=("method", "split")):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if tuple(r[k] for k in keys) != tuple(str(row[k]) for k in keys)]
    rows.append({k: row[k] for k in FIELDS})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def upsert(*a, **k):
    from eval.io_retry import retry
    return retry(lambda: _upsert(*a, **k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--method", default="raw")
    ap.add_argument("--img_root", default=CULANE)
    ap.add_argument("--img_ext", default="jpg", help="png for method outputs from eval/culane_apply.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images")
    ap.add_argument("--csv", default=os.path.join(ROOT, "results", "culane_f1.csv"))
    a = ap.parse_args()

    names = [l.split()[0].lstrip("/") for l in open(a.list) if l.strip()]
    if a.limit:
        names = names[: a.limit]
    pred_root = os.path.join(ROOT, "runs", "culane_pred", a.method)
    model = None
    tot = np.zeros(3, dtype=np.int64)
    for i, n in enumerate(names):
        pf = os.path.join(pred_root, n[:-3] + "lines.txt")
        if not os.path.exists(pf):
            if model is None:
                from eval.ufld_wrapper import UFLDv2, write_lines
                model = UFLDv2(device=a.device)
            img = np.array(Image.open(os.path.join(a.img_root, n[:-3] + a.img_ext)).convert("RGB"))
            write_lines(model(img), pf + ".tmp")
            os.replace(pf + ".tmp", pf)
        pred = L.read_culane_lines(pf)
        gt = L.read_culane_lines(os.path.join(CULANE, n[:-3] + "lines.txt"))
        tot += L.image_counts(pred, gt)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(names)} running F1 {L.f1_from_counts(*tot)['f1']:.4f}", flush=True)
    m = L.f1_from_counts(*tot)
    row = dict(method=a.method, split=a.split if not a.limit else f"{a.split}_smoke{a.limit}", n_images=len(names),
               tp=int(tot[0]), fp=int(tot[1]), fn=int(tot[2]), **{k: round(v, 5) for k, v in m.items()})
    upsert(a.csv, row)
    print(row)


if __name__ == "__main__":
    main()
