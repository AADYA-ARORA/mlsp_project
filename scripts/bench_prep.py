"""Index the public benchmarks and build masks where the dataset has none.

Usage: python scripts/bench_prep.py [ds ...]   (default: every dataset whose raw files are present)
Writes BENCH/index/<ds>_<split>.jsonl and, for SRD / WSRD+, BENCH/masks/<ds>/<split>/<stem>.png.
Idempotent: existing masks are kept. Layouts (under BENCH/raw):
  istd_plus: istd/ISTD_Dataset/{train,test}/{X_A (shadow), X_B (mask)} + istd_plus/{train_C_fixed_ours, test_C_fixed_official}
  srd:       srd_train/Train/{shadow, shadow_free}, srd_test/<...>/{shadow, shadow_free}; clean = <stem>_no_shadow.jpg
  wsrd_plus: wsrd_{train,val}_{in,gt}/<...>/*.png; val is the test split (its test GT is not public)
  ins:       ins/<...>/{train,test}/{origin|shadow|input, shadow_free|gt|target}[, mask]
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from osr.bench import BENCH, diff_mask, read_rgb  # noqa: E402

RAW = os.path.join(BENCH, "raw")
IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif")


def imgs(d):
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(IMG))


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def find_dir(root, names):
    """First directory under root (any depth) whose basename is in names (case-insensitive)."""
    names = {n.lower() for n in names}
    for d, sub, _ in sorted(os.walk(root)):
        if os.path.basename(d).lower() in names and imgs(d):
            return d
    return None


def istd_plus():
    out = {}
    for sp, cdir in (("train", "train_C_fixed_ours"), ("test", "test_C_fixed_official")):
        base = os.path.join(RAW, "istd", "ISTD_Dataset", sp)
        recs = []
        for p in imgs(os.path.join(base, f"{sp}_A")):
            s = stem(p)
            c = os.path.join(RAW, "istd_plus", cdir, os.path.basename(p))
            m = os.path.join(base, f"{sp}_B", os.path.basename(p))
            assert os.path.exists(c) and os.path.exists(m), p
            recs.append(dict(stem=s, shadow=p, clean=c, mask=m, mask_src="dataset"))
        out[sp] = recs
    return out


def paired(sdir, cdir, clean_name):
    recs = []
    for p in imgs(sdir):
        c = clean_name(cdir, p)
        if c is None:
            print("no clean for", p)
            continue
        recs.append(dict(stem=stem(p), shadow=p, clean=c))
    return recs


def srd_clean(cdir, p):
    for ext in (".jpg", ".png"):
        for name in (stem(p) + "_no_shadow" + ext, stem(p) + "_free" + ext, stem(p) + ext):
            c = os.path.join(cdir, name)
            if os.path.exists(c):
                return c
    return None


def same_name(cdir, p):
    for ext in IMG:
        c = os.path.join(cdir, stem(p) + ext)
        if os.path.exists(c):
            return c
    return None


def srd():
    out = {}
    for sp, root in (("train", "srd_train"), ("test", "srd_test")):
        r = os.path.join(RAW, root)
        sdir, cdir = find_dir(r, ["shadow"]), find_dir(r, ["shadow_free", "shadowfree", "free"])
        if not (sdir and cdir):
            return None
        out[sp] = paired(sdir, cdir, srd_clean)
    return out


def wsrd_plus():
    out = {}
    for sp, tag in (("train", "train"), ("test", "val")):
        si = [d for d, _, _ in os.walk(os.path.join(RAW, f"wsrd_{tag}_in")) if imgs(d)]
        ci = [d for d, _, _ in os.walk(os.path.join(RAW, f"wsrd_{tag}_gt")) if imgs(d)]
        if not (si and ci):
            return None
        recs = paired(si[0], ci[0], same_name)
        if not recs:  # names like 0000_in.png / 0000_gt.png
            recs = paired(si[0], ci[0], lambda cd, p: same_name(cd, p.replace("_in", "_gt").replace("input", "gt")))
        out[sp] = recs
    return out


def ins():
    r = os.path.join(RAW, "ins")
    if not os.path.isdir(r):
        return None
    out = {}
    for sp in ("train", "test"):
        base = find_dir(r, [sp])
        cands = [d for d, _, _ in os.walk(r) if os.path.basename(d) == sp]
        if not cands:
            return None
        base = cands[0]
        sdir = find_dir(base, ["origin", "shadow", "input", "A"])
        cdir = find_dir(base, ["shadow_free", "gt", "target", "C", "free"])
        mdir = find_dir(base, ["mask", "B", "shadow_mask"])
        if not (sdir and cdir):
            return None
        recs = paired(sdir, cdir, same_name)
        if mdir:
            for rec in recs:
                m = same_name(mdir, rec["shadow"])
                if m:
                    rec.update(mask=m, mask_src="dataset")
        out[sp] = recs
    return out


def make_mask(job):
    rec, path = job
    if not os.path.exists(path):
        s = read_rgb(rec["shadow"])
        c = Image.open(rec["clean"]).convert("RGB")
        if c.size != (s.shape[1], s.shape[0]):
            c = c.resize((s.shape[1], s.shape[0]), Image.BICUBIC)
        m = diff_mask(s, np.asarray(c))
        Image.fromarray(m).save(path + ".tmp.png")
        os.replace(path + ".tmp.png", path)
    return path


def main():
    builders = dict(istd_plus=istd_plus, srd=srd, wsrd_plus=wsrd_plus, ins=ins)
    todo = sys.argv[1:] or list(builders)
    os.makedirs(os.path.join(BENCH, "index"), exist_ok=True)
    for ds in todo:
        try:
            splits = builders[ds]()
        except (FileNotFoundError, AssertionError) as e:
            print(ds, "not ready:", e)
            continue
        if not splits:
            print(ds, "not ready (raw files missing)")
            continue
        for sp, recs in splits.items():
            jobs = []
            for rec in recs:
                if "mask" not in rec:
                    d = os.path.join(BENCH, "masks", ds, sp)
                    os.makedirs(d, exist_ok=True)
                    rec["mask"] = os.path.join(d, rec["stem"] + ".png")
                    rec["mask_src"] = "diff"
                    jobs.append((rec, rec["mask"]))
            if jobs:
                with Pool(16) as pool:
                    pool.map(make_mask, jobs, chunksize=4)
            with open(os.path.join(BENCH, "index", f"{ds}_{sp}.jsonl"), "w") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            cover = np.mean([np.asarray(Image.open(r["mask"])).mean() / 255 for r in recs[:200]])
            print(f"{ds} {sp}: {len(recs)} images, mask {recs[0]['mask_src']}, mean mask cover {cover:.3f}")


if __name__ == "__main__":
    main()
