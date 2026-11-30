"""Acceptance check for the BDD100K mirror (S0). Read-only; prints a report.

Checks: 10,000 val label files, matching image names, images open, and the number of
val images with weather == clear and timeofday == daytime (README spec: 1,764).
Usage: python data/verify_bdd.py [--open_n 200]
"""
import argparse
import glob
import json
import os
import random

from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "raw", "bdd100k")
LAB = os.path.join(ROOT, "dronefreak_BDD100K", "data", "labels", "100k", "val")
IMG = os.path.join(ROOT, "dronefreak_BDD100K", "data", "images_100k", "100k", "val")
DRV = os.path.join(ROOT, "dronefreak_drivable", "data", "drivable_maps", "labels", "val")


def stem_map(d, ext):
    return {os.path.basename(p)[: -len(ext)]: p for p in glob.glob(os.path.join(d, "**", "*" + ext), recursive=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open_n", type=int, default=200)
    a = ap.parse_args()
    labs = stem_map(LAB, ".json")
    imgs = stem_map(IMG, ".jpg")
    drv = stem_map(DRV, "_drivable_id.png")
    print(f"labels {len(labs)}  images {len(imgs)}  drivable {len(drv)}")
    print(f"labels without image {len(set(labs) - set(imgs))}  images without label {len(set(imgs) - set(labs))}"
          f"  labels without drivable {len(set(labs) - set(drv))}")
    clear_day, attrs_missing = [], 0
    for s, p in labs.items():
        at = json.load(open(p)).get("attributes", {})
        if not at:
            attrs_missing += 1
        if at.get("weather") == "clear" and at.get("timeofday") == "daytime":
            clear_day.append(s)
    print(f"clear+daytime {len(clear_day)} (spec 1,764)  labels missing attributes {attrs_missing}")
    random.seed(0)
    bad = 0
    sample = random.sample(sorted(imgs), min(a.open_n, len(imgs)))
    for s in sample:
        try:
            with Image.open(imgs[s]) as im:
                im.verify()
            if s in drv:
                with Image.open(drv[s]) as m:
                    assert m.size == (1280, 720), m.size
        except Exception as e:  # noqa
            bad += 1
            print("bad", s, e)
    print(f"opened {len(sample)} images (+ drivable masks), bad {bad}")


if __name__ == "__main__":
    main()
