"""Pick the real frames for the demo's "Real roads" tab by a fixed rule (written before looking at Ours-mix outputs).

Candidates: CULane shadow_300 frames, not from the videos of the Drive clip (data/lists/demo_seq.txt).
Per frame, from the road-only map v2 (runs/culane_out/_masks/silt_road25) and Ours-mix seed 0's output
(runs/culane_out/mix_road25_s0, scripts/culane_mix.py), both at half resolution:
  solid    the largest shadow component of the map (>= 0.5, 8-connected) covers >= 1% of the image and fills
           >= 85% of its outline (area / area with holes filled): overpass, building and dense tree shadows;
           dappled shadows break into small, holey patches and fail this.
  gain     mean brightness gain (luma, 0-255) of the output over the input inside the map.
  lane     per-frame UFLDv2 lane F1 (CULane matching) of the output >= that of the raw frame (no drop).
Rule: solid and lane, then the top 10 by gain, at most one frame per video.
-> runs/demo_pick/frame_scores.csv (all candidates), results/demo/real_frames.csv and runs/demo_pick/picked.txt.

Usage: python scripts/demo_pick_frames.py [--tag mix_road25_s0]
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eval import lane_metrics as L  # noqa: E402

CUL = os.path.join(ROOT, "data", "raw", "culane")
MASKS = os.path.join(ROOT, "runs", "culane_out", "_masks", "silt_road25")
OUT = os.path.join(ROOT, "runs", "demo_pick")
N, MIN_AREA, MIN_FILL = 10, 0.01, 0.85


def lum(a):
    return a.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def frame_f1(pred_file, rel):
    tp, fp, fn = L.image_counts(L.read_culane_lines(pred_file), L.read_culane_lines(os.path.join(CUL, rel[:-3] + "lines.txt")))
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mix_road25_s0")
    a = ap.parse_args()
    names = [l.split()[0].lstrip("/") for l in open(os.path.join(ROOT, "data", "splits", "culane_shadow_300.txt")) if l.strip()]
    seq_vids = {os.path.dirname(l.split()[0].lstrip("/")) for l in open(os.path.join(ROOT, "data", "lists", "demo_seq.txt")) if l.strip()}
    rows = []
    for rel in names:
        if os.path.dirname(rel) in seq_vids:
            continue
        m = np.asarray(Image.open(os.path.join(MASKS, rel[:-3] + "png"))) >= 128
        lab, n = label(m, structure=np.ones((3, 3)))
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            big = lab == 1 + int(np.argmax(sizes))
            area, fill = big.mean(), big.sum() / binary_fill_holes(big).sum()
        else:
            area, fill = 0.0, 0.0
        full = Image.open(os.path.join(CUL, rel)).convert("RGB")
        size = (full.width // 2, full.height // 2)
        x = np.asarray(full.resize(size, Image.BOX))
        y = np.asarray(Image.open(os.path.join(ROOT, "runs", "culane_out", a.tag, rel[:-3] + "png")).convert("RGB").resize(size, Image.BOX))
        gain = float((lum(y) - lum(x))[m].mean()) if m.any() else 0.0
        f_raw = frame_f1(os.path.join(ROOT, "runs", "culane_pred", "raw", rel[:-3] + "lines.txt"), rel)
        f_out = frame_f1(os.path.join(ROOT, "runs", "culane_pred", a.tag, rel[:-3] + "lines.txt"), rel)
        rows.append(dict(rel=rel, map_area=round(float(m.mean()), 5), comp_area=round(float(area), 5), comp_fill=round(float(fill), 4),
                         gain=round(gain, 3), f1_raw=round(f_raw, 4), f1_out=round(f_out, 4),
                         solid=int(area >= MIN_AREA and fill >= MIN_FILL), no_drop=int(f_out >= f_raw)))
    os.makedirs(OUT, exist_ok=True)
    fields = list(rows[0])
    with open(os.path.join(OUT, "frame_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    ok = sorted([r for r in rows if r["solid"] and r["no_drop"]], key=lambda r: -r["gain"])
    picked, vids = [], set()
    for r in ok:
        if os.path.dirname(r["rel"]) in vids:
            continue
        picked.append(r); vids.add(os.path.dirname(r["rel"]))
        if len(picked) == N:
            break
    os.makedirs(os.path.join(ROOT, "results", "demo"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "demo", "real_frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["rank"] + fields); w.writeheader()
        w.writerows([dict(rank=i + 1, **r) for i, r in enumerate(picked)])
    open(os.path.join(OUT, "picked.txt"), "w").writelines(r["rel"] + "\n" for r in picked)
    g = np.array([r["gain"] for r in rows])
    print(f"candidates {len(rows)}, solid {sum(r['solid'] for r in rows)}, solid + no lane drop {len(ok)}, picked {len(picked)}; "
          f"gain median all {np.median(g):.2f}, picked {[r['gain'] for r in picked]}")


if __name__ == "__main__":
    main()
