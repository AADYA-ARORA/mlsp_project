"""YOLOP evaluation (vehicles only) on a set of BDD100K images.

Usage:
  python -m eval.run_yolop --stems STEMS.txt --images DIR --method original --split val_clearday \
      [--masks DIR] [--device cuda] [--limit N]

- --images: directory searched recursively for <stem>.jpg / <stem>.png (originals or a method's outputs).
- GT vehicles = BDD categories car/bus/truck/train merged (YOLOP's single_cls set); boxes are rescaled
  from 1280x720 to the evaluated image size. GT drivable = direct (id 1) or alternative (id 2) area.
- --masks: optional dir of <stem>.png (uint8, 255 = full shadow) or <stem>.npy soft masks; enables
  missed-in-shadow and phantom rate. Without it those columns are blank.
- Per-image YOLOP outputs are cached in runs/yolop_pred/<method>/<split>/<stem>.npz (skipped if present).
- One row per (method, split) in results/yolop.csv (upsert, no duplicates).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image

from eval import det_metrics as D

ROOT = os.path.join(os.path.dirname(__file__), "..")
BDD = os.path.join(ROOT, "data", "raw", "bdd100k")
LAB = os.path.join(BDD, "dronefreak_BDD100K", "data", "labels", "100k", "val")
DRV = os.path.join(BDD, "dronefreak_drivable", "data", "drivable_maps", "labels", "val")
VEHICLES = {"car", "bus", "truck", "train"}
FIELDS = ["method", "split", "n_images", "drivable_miou", "drivable_iou", "map50", "recall_op",
          "missed_in_shadow", "gt_in_shadow", "missed_in_shadow_rate", "phantoms", "phantom_per100"]


def stem_map(d, exts):
    out = {}
    for e in exts:
        for p in glob.glob(os.path.join(d, "**", "*" + e), recursive=True):
            out.setdefault(os.path.basename(p)[: -len(e)], p)
    return out


def gt_vehicles(label_path, sx, sy):
    lab = json.load(open(label_path))
    objs = lab["frames"][0]["objects"] if "frames" in lab else lab.get("labels", [])
    b = [[o["box2d"]["x1"] * sx, o["box2d"]["y1"] * sy, o["box2d"]["x2"] * sx, o["box2d"]["y2"] * sy]
         for o in objs if o.get("category") in VEHICLES and "box2d" in o]
    return np.array(b, dtype=np.float64).reshape(-1, 4)


def gt_drivable(path, size):
    m = np.array(Image.open(path).resize(size, Image.NEAREST))
    if m.ndim == 3:
        m = m[..., 0]
    # *_drivable_id.png: 0 background, 1 direct, 2 alternative. Checked against the colour PNGs
    # (black / red / blue); the mirror README's id list (0 direct, 1 alt, 2 bg) is wrong for these files.
    return (m == 1) | (m == 2)


def load_mask(masks, stem):
    p = masks.get(stem)
    if p is None:
        return None
    if p.endswith(".npy"):
        return np.load(p).astype(np.float64)
    return np.array(Image.open(p).convert("L"), dtype=np.float64) / 255.0


def _upsert(path, row, keys=("method", "split")):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if tuple(r[k] for k in keys) != tuple(str(row[k]) for k in keys)]
    rows.append({k: row.get(k, "") for k in FIELDS})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def upsert(*a, **k):
    from eval.io_retry import retry
    return retry(lambda: _upsert(*a, **k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--masks", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--csv", default=os.path.join(ROOT, "results", "yolop.csv"))
    a = ap.parse_args()

    stems = [s.strip() for s in open(a.stems) if s.strip()]
    if a.limit:
        stems = stems[: a.limit]
    imgs = stem_map(a.images, [".jpg", ".png"])
    labs = stem_map(LAB, [".json"])
    drvs = stem_map(DRV, ["_drivable_id.png"])
    masks = stem_map(a.masks, [".npy", ".png"]) if a.masks else None
    missing = [s for s in stems if s not in imgs or s not in labs or s not in drvs]
    if missing:
        raise SystemExit(f"{len(missing)} stems missing image/label/drivable, e.g. {missing[:3]}")

    split = a.split if not a.limit else f"{a.split}_smoke{a.limit}"
    cache = os.path.join(ROOT, "runs", "yolop_pred", a.method, split)
    os.makedirs(cache, exist_ok=True)
    model = None
    miou = D.DrivableIoU()
    ap_items, n_gt, tp_op = [], 0, 0
    sh = {"missed_in_shadow": 0, "gt_in_shadow": 0, "phantoms": 0}
    for i, s in enumerate(stems):
        cf = os.path.join(cache, s + ".npz")
        img = np.array(Image.open(imgs[s]).convert("RGB"))
        h, w = img.shape[:2]
        if not os.path.exists(cf):
            if model is None:
                from eval.yolop_wrapper import YOLOP
                model = YOLOP(device=a.device)
            o = model(img)
            np.savez_compressed(cf + ".tmp.npz", det_map=o["det_map"], det_op=o["det_op"], drivable=o["drivable"])
            os.replace(cf + ".tmp.npz", cf)
        o = np.load(cf)
        gt = gt_vehicles(labs[s], w / 1280.0, h / 720.0)
        miou.update(o["drivable"], gt_drivable(drvs[s], (w, h)))
        ap_items.append((o["det_map"][:, :4], o["det_map"][:, 4], gt))
        _, matched = D.match_greedy(o["det_op"][:, :4], o["det_op"][:, 4], gt, 0.5)
        n_gt += len(gt)
        tp_op += int(matched.sum())
        if masks is not None:
            m = load_mask(masks, s)
            if m is None:
                raise SystemExit(f"no mask for {s}")
            r = D.per_image_shadow_errors(o["det_op"][:, :4], o["det_op"][:, 4], gt, m)
            for k in sh:
                sh[k] += r[k]
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(stems)}", flush=True)
    row = dict(method=a.method, split=split, n_images=len(stems), drivable_miou=round(miou.miou(), 5),
               drivable_iou=round(float(miou.ious()[1]), 5), map50=round(D.average_precision(ap_items), 5),
               recall_op=round(tp_op / max(n_gt, 1), 5))
    if masks is not None:
        row.update(sh, missed_in_shadow_rate=round(sh["missed_in_shadow"] / max(sh["gt_in_shadow"], 1), 5),
                   phantom_per100=round(100.0 * sh["phantoms"] / len(stems), 3))
    upsert(a.csv, row)
    print(row)


if __name__ == "__main__":
    main()
