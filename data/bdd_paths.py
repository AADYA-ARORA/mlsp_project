"""Locate BDD100K val images, labels and drivable masks by stem (the mirrors are sharded)."""
import glob
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BDD = os.path.join(ROOT, "data", "raw", "bdd100k")
IMG = os.path.join(BDD, "dronefreak_BDD100K", "data", "images_100k", "100k", "val")
LAB = os.path.join(BDD, "dronefreak_BDD100K", "data", "labels", "100k", "val")
DRV = os.path.join(BDD, "dronefreak_drivable", "data", "drivable_maps", "labels", "val")


def stem_map(d, suffix):
    out = {}
    for p in glob.glob(os.path.join(d, "**", "*" + suffix), recursive=True):
        out.setdefault(os.path.basename(p)[: -len(suffix)], p)
    return out


def bdd_maps():
    return stem_map(IMG, ".jpg"), stem_map(LAB, ".json"), stem_map(DRV, "_drivable_id.png")
