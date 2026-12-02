"""Build the synthetic-shadow BDD100K dataset: filter, split by image, render shadows.

1. Start from the 1,764 clear + daytime BDD100K val images (data/lists/bdd_val_clearday_1764.txt).
2. Removal rule (fixed): drop an image if its drivable area (GT id 1 or 2, at 640x360) covers
   < 1% of the frame ("too little visible road"), or if any of the 3 shadow types cannot be
   placed on the road within 50 draws with the fixed probe seed ("no valid place for a shadow").
3. Split by image with SPLIT_SEED: test / val fractions 290/1693 and 195/1693, the rest train.
4. Render (Eq. 1, data/shadows.py) at 640x360:
   - val/test: one shadow per image, type = TYPES[i % 3] in split order, seed (RENDER_SEED, split, i).
   - train: 4 shadows per image (type TYPES[(i + j) % 3]), each with one 192x192 crop around the
     shadow, so crops are cut after splitting -> 4 x n_train crops.
Outputs: data/splits/*.txt + manifest.json + render_*.jsonl (committed), images under
data/raw/osr_synth/ (not committed). Idempotent: existing image files are kept.

Usage: python data/build_dataset.py [--workers 16] [--only_splits]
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
from data.bdd_paths import ROOT, bdd_maps  # noqa: E402

W, H = 640, 360
CROP = 192
CROPS_PER_IMAGE = 4
SPLIT_SEED = 0
RENDER_SEED = 20261202
PROBE_SEED = 7
MIN_ROAD_FRAC = 0.01
SPLITS = os.path.join(ROOT, "data", "splits")
OUT = os.path.join(ROOT, "data", "raw", "osr_synth")
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}

_maps = None


def maps():
    global _maps
    if _maps is None:
        _maps = bdd_maps()
    return _maps


def load(stem):
    imgs, _, drvs = maps()
    img = np.asarray(Image.open(imgs[stem]).convert("RGB").resize((W, H), Image.BOX), dtype=np.float64) / 255.0
    d = np.array(Image.open(drvs[stem]).resize((W, H), Image.NEAREST))
    if d.ndim == 3:
        d = d[..., 0]
    return img, (d == 1) | (d == 2)


def check(stem):
    _, road = load(stem)
    if road.mean() < MIN_ROAD_FRAC:
        return stem, "road<1%"
    for t in S.TYPES:
        if S.make_mask(np.random.default_rng([PROBE_SEED, S.TYPES.index(t)]), road, t) is None:
            return stem, f"no_place:{t}"
    return stem, ""


def save_png(arr, path):
    tmp = path + ".tmp.png"
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def to8(x):
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def render_full(args):
    split, i, stem = args
    t = S.TYPES[i % 3]
    seed = [RENDER_SEED, SPLIT_CODE[split], i]
    paths = {k: os.path.join(OUT, split, k, stem + ".png") for k in ("clean", "shadow", "mask")}
    img, road = load(stem)
    r = S.render(img, road, np.random.default_rng(seed), t)
    if r is None:
        return dict(split=split, i=i, stem=stem, type=t, seed=seed, ok=False)
    sh, m, k = r
    if not all(os.path.exists(p) for p in paths.values()):
        save_png(to8(img), paths["clean"])
        save_png(to8(sh), paths["shadow"])
        save_png(to8(m), paths["mask"])
    return dict(split=split, i=i, stem=stem, type=t, seed=seed, k=[round(float(v), 4) for v in k],
                area=round(float((m >= 0.5).mean()), 4), ok=True)


def render_train(args):
    _, i, stem = args
    img, road = load(stem)
    recs = []
    for j in range(CROPS_PER_IMAGE):
        t = S.TYPES[(i + j) % 3]
        seed = [RENDER_SEED, 0, i, j]
        rng = np.random.default_rng(seed)
        r = S.render(img, road, rng, t)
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
        paths = {kk: os.path.join(OUT, "train_crops", kk, name + ".png") for kk in ("clean", "shadow", "mask")}
        if not all(os.path.exists(p) for p in paths.values()):
            save_png(to8(img[sl]), paths["clean"])
            save_png(to8(sh[sl]), paths["shadow"])
            save_png(to8(m[sl]), paths["mask"])
        recs.append(dict(split="train", i=i, j=j, stem=stem, name=name, type=t, seed=seed, crop=[y0, x0],
                         k=[round(float(v), 4) for v in k], area=round(float((m[sl] >= 0.5).mean()), 4), ok=True))
    return recs


def write_lines(path, lines):
    with open(path + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only_splits", action="store_true")
    a = ap.parse_args()
    os.makedirs(SPLITS, exist_ok=True)
    stems = sorted(s.strip() for s in open(os.path.join(ROOT, "data", "lists", "bdd_val_clearday_1764.txt")) if s.strip())
    man_path = os.path.join(SPLITS, "manifest.json")

    if os.path.exists(man_path):  # the split is fixed once written: never recompute it
        man = json.load(open(man_path))
        split = {k: [s.strip() for s in open(os.path.join(SPLITS, f"{k}.txt")) if s.strip()] for k in SPLIT_CODE}
        print("using existing split", man["counts"])
    else:
        with Pool(a.workers) as p:
            res = p.map(check, stems, chunksize=8)
        removed = [(s, r) for s, r in res if r]
        kept = [s for s, r in res if not r]
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(kept))
        n = len(kept)
        n_test, n_val = round(n * 290 / 1693), round(n * 195 / 1693)
        order = [kept[j] for j in perm]
        split = {"test": order[:n_test], "val": order[n_test:n_test + n_val], "train": order[n_test + n_val:]}
        for k, v in split.items():
            write_lines(os.path.join(SPLITS, f"{k}.txt"), v)
        write_lines(os.path.join(SPLITS, "removed.txt"), [f"{s}\t{r}" for s, r in removed])
        man = dict(source="data/lists/bdd_val_clearday_1764.txt", n_source=len(stems), n_removed=len(removed),
                   removed_reasons={r: sum(1 for _, x in removed if x == r) for r in sorted({x for _, x in removed})},
                   n_kept=n, counts={k: len(v) for k, v in split.items()}, train_crops=CROPS_PER_IMAGE * len(split["train"]),
                   seeds=dict(split=SPLIT_SEED, render=RENDER_SEED, probe=PROBE_SEED), size=[W, H], crop=CROP,
                   min_road_frac=MIN_ROAD_FRAC, k_range=list(S.K_RANGE), blue_extra=S.BLUE_EXTRA, types=list(S.TYPES))
        with open(man_path + ".tmp", "w") as f:
            json.dump(man, f, indent=1)
        os.replace(man_path + ".tmp", man_path)
        print(json.dumps(man, indent=1))
    if a.only_splits:
        return

    for sp in ("val", "test"):
        for k in ("clean", "shadow", "mask"):
            os.makedirs(os.path.join(OUT, sp, k), exist_ok=True)
    for k in ("clean", "shadow", "mask"):
        os.makedirs(os.path.join(OUT, "train_crops", k), exist_ok=True)
    with Pool(a.workers) as p:
        for sp in ("val", "test"):
            recs = p.map(render_full, [(sp, i, s) for i, s in enumerate(split[sp])], chunksize=4)
            write_lines(os.path.join(SPLITS, f"render_{sp}.jsonl"), [json.dumps(r) for r in recs])
            print(sp, "rendered", sum(r["ok"] for r in recs), "/", len(recs), flush=True)
        recs = [r for rr in p.map(render_train, [("train", i, s) for i, s in enumerate(split["train"])], chunksize=4)
                for r in rr]
        write_lines(os.path.join(SPLITS, "render_train.jsonl"), [json.dumps(r) for r in recs])
        print("train crops", sum(r["ok"] for r in recs), "/", len(recs), flush=True)


if __name__ == "__main__":
    main()
