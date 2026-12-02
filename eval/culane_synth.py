"""Controlled CULane test: our synthetic shadows rendered onto CULane *normal* frames (exact masks known).

Separates "the mask estimate is poor" from "removing shadows doesn't help UFLDv2". For each image of
data/splits/culane_normal_300.txt: the road = polygon between the leftmost and rightmost GT lanes
(at half resolution, 820x295); a shadow of type TYPES[i % 3] is placed on it with seed (SEED, i) by
data/shadows.py; the soft mask is upsampled to 1640x590 and Eq. 1 is applied at full resolution.
Outputs: runs/culane_synth/shadow/<rel>.jpg-as-png and runs/culane_synth/mask/<rel>.png, plus
data/splits/culane_synth_render.jsonl (committed). Usage: python -m eval.culane_synth
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from data import shadows as S
from eval import lane_metrics as L

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CUL = os.path.join(ROOT, "data", "raw", "culane")
OUT = os.path.join(ROOT, "runs", "culane_synth")
SEED = 20261203


def road_polygon(lanes, w=820, h=295):
    lanes = [np.asarray(l, float) / 2 for l in lanes if len(l) > 1]
    if len(lanes) < 2:
        return None
    lanes.sort(key=lambda l: l[np.argmax(l[:, 1]), 0])  # by x at the lowest point
    left, right = lanes[0], lanes[-1]
    poly = [tuple(p) for p in left[np.argsort(-left[:, 1])]] + [tuple(p) for p in right[np.argsort(right[:, 1])]]
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon(poly, fill=1)
    return np.asarray(im).astype(bool)


def main():
    names = [l.split()[0] for l in open(os.path.join(ROOT, "data", "splits", "culane_normal_300.txt")) if l.strip()]
    recs = []
    for i, rel in enumerate(names):
        t = S.TYPES[i % 3]
        lanes = L.read_culane_lines(os.path.join(CUL, rel[:-3] + "lines.txt"))
        road = road_polygon(lanes)
        rec = dict(i=i, rel=rel, type=t, seed=[SEED, i], ok=False)
        if road is not None and road.mean() > 0.01:
            rng = np.random.default_rng([SEED, i])
            m = S.make_mask(rng, road, t)
            if m is not None:
                k = S.draw_k(rng)
                full = np.asarray(Image.open(os.path.join(CUL, rel)).convert("RGB"), dtype=np.float64) / 255.0
                M = np.asarray(Image.fromarray(m.astype(np.float32)).resize((1640, 590), Image.BILINEAR), dtype=np.float64)
                sh = S.apply_shadow(full, np.clip(M, 0, 1), k)
                for sub, arr in (("shadow", sh), ("mask", M)):
                    p = os.path.join(OUT, sub, rel[:-3] + "png")
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    Image.fromarray(np.round(np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(p)
                rec.update(ok=True, k=[round(float(v), 4) for v in k], area=round(float((M >= 0.5).mean()), 4))
        recs.append(rec)
    with open(os.path.join(ROOT, "data", "splits", "culane_synth_render.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in recs) + "\n")
    ok = [r["rel"] for r in recs if r["ok"]]
    with open(os.path.join(ROOT, "data", "splits", "culane_synth_list.txt"), "w") as f:
        f.write("\n".join(ok) + "\n")
    print("rendered", len(ok), "/", len(recs))


if __name__ == "__main__":
    main()
