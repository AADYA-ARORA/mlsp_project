"""Hard-shadows setting (round 2, R7; added after the progress report as an extra stress test).

Same val/test images and shadow-type assignment (TYPES[i % 3]) as the original sets, the v1 renderer,
but darker shadows: k ~ U(0.15, 0.4) (blue still up to +0.1) and a new fixed seed (HARD_SEED, split, i).
Rendered once and frozen: render_{val,test}_hard.jsonl are committed; images go to
data/raw/osr_synth/{val,test}_hard/. The original val/test sets are not touched.
val_hard is used only for model selection; test_hard only for the final evaluation.

Usage: python data/build_hard.py [--workers 16]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data import shadows as S  # noqa: E402
from data.build_dataset import OUT, SPLITS, load, save_png, to8, write_lines  # noqa: E402

HARD_SEED = 20261215
HARD_K = (0.15, 0.4)
CODE = {"val": 1, "test": 2}


def render(args):
    split, i, stem = args
    S.K_RANGE = HARD_K
    t = S.TYPES[i % 3]
    seed = [HARD_SEED, CODE[split], i]
    paths = {k: os.path.join(OUT, split + "_hard", k, stem + ".png") for k in ("clean", "shadow", "mask")}
    img, road = load(stem)
    r = S.render(img, road, np.random.default_rng(seed), t)
    if r is None:
        return dict(split=split + "_hard", i=i, stem=stem, type=t, seed=seed, ok=False)
    sh, m, k = r
    if not all(os.path.exists(p) for p in paths.values()):
        save_png(to8(img), paths["clean"])
        save_png(to8(sh), paths["shadow"])
        save_png(to8(m), paths["mask"])
    return dict(split=split + "_hard", i=i, stem=stem, type=t, seed=seed, k=[round(float(v), 4) for v in k],
                area=round(float((m >= 0.5).mean()), 4), ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for sp in CODE:
        out = os.path.join(SPLITS, f"render_{sp}_hard.jsonl")
        if os.path.exists(out):
            print("exists, frozen:", out)
            continue
        for k in ("clean", "shadow", "mask"):
            os.makedirs(os.path.join(OUT, sp + "_hard", k), exist_ok=True)
        stems = [s.strip() for s in open(os.path.join(SPLITS, f"{sp}.txt")) if s.strip()]
        with Pool(a.workers) as p:
            recs = p.map(render, [(sp, i, s) for i, s in enumerate(stems)], chunksize=4)
        write_lines(out, [json.dumps(r) for r in recs])
        print(sp + "_hard", "rendered", sum(r["ok"] for r in recs), "/", len(recs))


if __name__ == "__main__":
    main()
