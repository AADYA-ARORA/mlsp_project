"""Extra training data for round 2 (val/test are never touched):

--what est_v1 : the brightness-rule estimated mask (eval/shadow_mask.py) of every v1 training image,
                computed on the full 640x360 shadowed frame (re-rendered from its fixed seed, checked
                against the saved crop) and cut with the same crop -> osr_synth/train_crops/est/
--what v2     : renderer v2 (data/shadows_v2.py) on the same 1,198 training images, 4 shadows each,
                seed (RENDER_SEED_V2, 0, i, j), crops cut as in v1, plus their estimated masks
                -> osr_synth_v2/train_crops/{clean,shadow,mask,est}/ and data/splits/render_train_v2.jsonl
Idempotent: existing files are kept.

Usage: python data/build_train_extra.py --what est_v1|v2 [--workers 16]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data import shadows as S  # noqa: E402
from data import shadows_v2 as S2  # noqa: E402
from data.bdd_paths import LAB, stem_map  # noqa: E402
from data.build_dataset import CROP, CROPS_PER_IMAGE, H, OUT, RENDER_SEED, SPLITS, W, load, save_png, to8, write_lines  # noqa: E402
from eval.shadow_mask import estimate_mask  # noqa: E402

RENDER_SEED_V2 = 20261212
OUT_V2 = OUT + "_v2"
VEHICLES = {"car", "bus", "truck", "train"}
_labs = None


def boxes(stem):
    global _labs
    if _labs is None:
        _labs = stem_map(LAB, ".json")
    lab = json.load(open(_labs[stem]))
    objs = lab["frames"][0]["objects"] if "frames" in lab else lab.get("labels", [])
    b = [[o["box2d"][k] * W / 1280 if k[0] == "x" else o["box2d"][k] * H / 720 for k in ("x1", "y1", "x2", "y2")]
         for o in objs if o.get("category") in VEHICLES and "box2d" in o]
    return np.array(b, np.float64).reshape(-1, 4)


def est_crop(sh, y0, x0):
    m = estimate_mask(to8(sh) / 255.0)
    return to8(m[y0:y0 + CROP, x0:x0 + CROP])


def est_v1(rec):
    if not rec["ok"]:
        return 0.0
    p = os.path.join(OUT, "train_crops", "est", rec["name"] + ".png")
    if os.path.exists(p):
        return 0.0
    img, road = load(rec["stem"])
    sh, _, _ = S.render(img, road, np.random.default_rng(rec["seed"]), rec["type"])
    y0, x0 = rec["crop"]
    saved = np.asarray(Image.open(os.path.join(OUT, "train_crops", "shadow", rec["name"] + ".png")), np.float64)
    err = float(np.abs(to8(sh[y0:y0 + CROP, x0:x0 + CROP]).astype(np.float64) - saved).max())
    save_png(est_crop(sh, y0, x0), p)
    return err


def render_v2(args):
    i, stem = args
    img, road = load(stem)
    bx = boxes(stem)
    recs = []
    for j in range(CROPS_PER_IMAGE):
        t = S.TYPES[(i + j) % 3]
        seed = [RENDER_SEED_V2, 0, i, j]
        rng = np.random.default_rng(seed)
        r = S2.render(img, road, rng, t, bx)
        name = f"{stem}_{j}"
        if r is None:
            recs.append(dict(split="train", i=i, j=j, stem=stem, name=name, type=t, seed=seed, ok=False))
            continue
        sh, m, k = r
        ys, xs = np.nonzero(m >= 0.5)
        c = rng.integers(len(ys))
        y0 = int(np.clip(ys[c] + rng.integers(-CROP // 4, CROP // 4 + 1) - CROP // 2, 0, H - CROP))
        x0 = int(np.clip(xs[c] + rng.integers(-CROP // 4, CROP // 4 + 1) - CROP // 2, 0, W - CROP))
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        paths = {kk: os.path.join(OUT_V2, "train_crops", kk, name + ".png") for kk in ("clean", "shadow", "mask", "est")}
        if not all(os.path.exists(p) for p in paths.values()):
            save_png(to8(img[sl]), paths["clean"])
            save_png(to8(sh[sl]), paths["shadow"])
            save_png(to8(m[sl]), paths["mask"])
            save_png(est_crop(sh, y0, x0), paths["est"])
        recs.append(dict(split="train", i=i, j=j, stem=stem, name=name, type=t, seed=seed, crop=[y0, x0],
                         k=[round(float(v), 4) for v in k], area=round(float((m[sl] >= 0.5).mean()), 4), ok=True))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=["est_v1", "v2"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.what == "est_v1":
        os.makedirs(os.path.join(OUT, "train_crops", "est"), exist_ok=True)
        recs = [json.loads(l) for l in open(os.path.join(SPLITS, "render_train.jsonl")) if l.strip()]
        recs = recs[: a.limit] if a.limit else recs
        with Pool(a.workers) as p:
            errs = p.map(est_v1, recs, chunksize=8)
        print("est masks for", sum(r["ok"] for r in recs), "crops; max re-render error (0-255):", max(errs))
        return
    for k in ("clean", "shadow", "mask", "est"):
        os.makedirs(os.path.join(OUT_V2, "train_crops", k), exist_ok=True)
    stems = [s.strip() for s in open(os.path.join(SPLITS, "train.txt")) if s.strip()]
    stems = stems[: a.limit] if a.limit else stems
    with Pool(a.workers) as p:
        recs = [r for rr in p.map(render_v2, list(enumerate(stems)), chunksize=4) for r in rr]
    if not a.limit:
        write_lines(os.path.join(SPLITS, "render_train_v2.jsonl"), [json.dumps(r) for r in recs])
    print("v2 train crops", sum(r["ok"] for r in recs), "/", len(recs))


if __name__ == "__main__":
    main()
