"""Road-restricted SILT shadow masks for real CULane frames (story deck figures and demo).

SILT marks every dark region as shadow, including trees, buildings, dark cars and the car's own hood.
For illustrations we keep only shadow on the road surface:
    M_road = SILT  *  dilate(YOLOP drivable area, 6 px)  *  (no YOLOP vehicle box, grown by 4 px)  *  (above the hood edge)
The car's own hood is found per video from its persistent edge (see hood_mask).
Masks are written to runs/culane_out/_masks/silt_road/<rel>.png (half resolution, 820x295) so that
`python -m eval.culane_apply --mask silt_road ...` picks them up from the cache.
Per-frame statistics go to runs/culane_out/_masks/silt_road_stats.csv.

Usage: python scripts/road_masks.py --list data/splits/culane_shadow_300.txt [--device cuda]
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
CUL = os.path.join(ROOT, "data", "raw", "culane")
MASKS = os.path.join(ROOT, "runs", "culane_out", "_masks")


_hoods = {}


def hood_mask(rel, shape):
    """The car's own hood, found per video. Its top edge is a horizontal edge that stays put while the road
    moves, so we average the vertical brightness drop (2 px above minus 2 px below) over up to 40 frames of the
    video, average it over the central 27% of columns, and take the strongest row in the bottom 30% of the frame.
    The hood is highest at the centre, so everything below that row minus 3 px is masked. No hood if the peak
    is weak (< 0.035). Cached per video directory."""
    vid = os.path.dirname(rel)
    if vid not in _hoods:
        fs = sorted(f for f in os.listdir(os.path.join(CUL, vid)) if f.endswith(".jpg"))
        fs = fs[:: max(1, len(fs) // 40)][:40]
        g = 0
        for f in fs:
            im = Image.open(os.path.join(CUL, vid, f)).convert("L")
            y = np.asarray(im.resize((im.width // 2, im.height // 2), Image.BOX), np.float64) / 255.0
            d = np.zeros_like(y)
            d[2:-2] = y[:-4] - y[4:]
            g = g + d / len(fs)
        H, W = g.shape
        prof = g[:, int(0.365 * W):int(0.635 * W)].mean(1)
        y0 = int(0.7 * H)
        r = y0 + int(np.argmax(prof[y0:H - 3]))
        hm = np.zeros((H, W), bool)
        if prof[r] >= 0.035:
            hm[r - 3:] = True
        _hoods[vid] = hm
    return _hoods[vid]


def road_mask(small_u8, silt, yolop, rel):
    o = yolop(small_u8)
    H, W = silt.shape
    drv = o["drivable"]
    road = binary_dilation(drv, iterations=6)
    hm = hood_mask(rel, (H, W))
    road &= ~hm
    hood = int(np.argmax(hm.any(1))) if hm.any() else H
    veh = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in o["det_op"][:, :4].astype(int):
        veh[max(y1 - 4, 0):max(y2 + 4, 0), max(x1 - 4, 0):max(x2 + 4, 0)] = True
    keep = road & ~veh
    m = silt * gaussian_filter(keep.astype(np.float64), 1.5)
    return np.clip(m, 0, 1), dict(hood=int(hood), n_veh=len(o["det_op"]), silt_area=float((silt >= 0.5).mean()),
                                  road_area=float((m >= 0.5).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from eval.culane_apply import get_mask
    from eval.yolop_wrapper import YOLOP
    yolop = YOLOP(device=a.device)
    names = [l.split()[0].lstrip("/") for l in open(a.list) if l.strip()]
    stats_p = os.path.join(MASKS, "silt_road_stats.csv")
    done = set()
    if os.path.exists(stats_p):
        done = {r["rel"] for r in csv.DictReader(open(stats_p))}
    new = not os.path.exists(stats_p)
    fh = open(stats_p, "a", newline="")
    w = csv.DictWriter(fh, ["rel", "hood", "n_veh", "silt_area", "road_area"])
    if new:
        w.writeheader()
    for i, rel in enumerate(names):
        out = os.path.join(MASKS, "silt_road", rel[:-3] + "png")
        if rel in done and os.path.exists(out):
            continue
        full = Image.open(os.path.join(CUL, rel)).convert("RGB")
        small_im = full.resize((full.width // 2, full.height // 2), Image.BOX)
        small = np.asarray(small_im, dtype=np.float64) / 255.0
        silt = get_mask(small, rel, "silt")
        m, st = road_mask(np.asarray(small_im), silt, yolop, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        Image.fromarray(np.round(m * 255).astype(np.uint8)).save(out + ".tmp.png")
        os.replace(out + ".tmp.png", out)
        w.writerow(dict(rel=rel, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in st.items()}))
        fh.flush()
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)
    print("done", len(names))


if __name__ == "__main__":
    main()
