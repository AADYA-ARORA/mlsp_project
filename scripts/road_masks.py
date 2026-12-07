"""Road-restricted SILT shadow masks for real CULane frames (story deck figures and demo).

SILT marks every dark region as shadow, including trees, buildings, dark cars and the car's own hood.
For illustrations we keep only shadow on the road surface:
    M_road = SILT  *  dilate(YOLOP drivable area, 6 px)  *  (no YOLOP vehicle box, grown by 4 px)  *  (above the hood edge)
The car's own hood is found per video from its persistent edge (see hood_mask).
Masks are written to runs/culane_out/_masks/silt_road/<rel>.png (half resolution, 820x295) so that
`python -m eval.culane_apply --mask silt_road ...` picks them up from the cache.
Per-frame statistics go to runs/culane_out/_masks/silt_road_stats.csv.

Road-only map v2 (Ours-mix, 12/7): the 6 px margin cut off shadow edges and the road shoulders, and many small
dappled specks gave the model little to work on. v2 = SILT * dilate(drivable, 25 px) * (no vehicle box, +4 px)
* (above the hood), then only connected shadow components (map >= 0.5, 8-connected) larger than 0.5% of the image
are kept (with a 3 px fringe for their soft edges). Written to _masks/silt_road25/, statistics (incl. the coverage
of SILT shadow pixels on the road by the old and the new map) to _masks/silt_road25_stats.csv.

Usage: python scripts/road_masks.py --list data/splits/culane_shadow_300.txt [--v2] [--device cuda]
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


ROAD_DIL, MIN_COMP = 25, 0.005


def road_keep(drivable, det, hood_row=None, dil=ROAD_DIL):
    """Road area: drivable area grown by `dil` px, minus vehicle boxes (+4 px) and everything below the hood row."""
    H, W = drivable.shape
    road = binary_dilation(drivable, iterations=dil)
    if hood_row is not None:
        road[hood_row:] = False
    for x1, y1, x2, y2 in det[:, :4].astype(int):
        road[max(y1 - 4, 0):max(y2 + 4, 0), max(x1 - 4, 0):max(x2 + 4, 0)] = False
    return road


def road_map_v2(silt, keep, min_frac=MIN_COMP):
    """-> (map, stats). Map: SILT on the road (soft edge), only shadow components larger than min_frac of the image.
    coverage = share of SILT shadow pixels on the road (SILT >= 0.5 inside `keep`) that the map keeps (>= 0.5)."""
    from scipy.ndimage import label
    m = np.clip(silt * gaussian_filter(keep.astype(np.float64), 1.5), 0, 1)
    lab, n = label(m >= 0.5, structure=np.ones((3, 3)))
    big = np.zeros(m.shape, bool)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        big = np.isin(lab, 1 + np.flatnonzero(sizes > min_frac * m.size))
    m = m * binary_dilation(big, iterations=3)
    on_road = (silt >= 0.5) & keep
    cov = float(((m >= 0.5) & on_road).sum() / on_road.sum()) if on_road.any() else float("nan")
    return m, dict(n_comp=int(n), n_kept=int(len(np.unique(lab[big]))), map_area=float((m >= 0.5).mean()),
                   silt_road_px=int(on_road.sum()), coverage=cov)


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


def main_v2(names, yolop):
    """Writes _masks/silt_road25/<rel>.png and silt_road25_stats.csv (one row per frame, skipped if present).
    The old map's coverage is measured against the same road area (25 px), so both numbers are comparable."""
    from eval.culane_apply import get_mask
    stats_p = os.path.join(MASKS, "silt_road25_stats.csv")
    fields = ["rel", "hood", "n_veh", "silt_area", "n_comp", "n_kept", "map_area", "silt_road_px", "coverage",
              "coverage_old"]
    done = {r["rel"] for r in csv.DictReader(open(stats_p))} if os.path.exists(stats_p) else set()
    new = not os.path.exists(stats_p)
    fh = open(stats_p, "a", newline="")
    w = csv.DictWriter(fh, fields)
    if new:
        w.writeheader()
    for i, rel in enumerate(names):
        out = os.path.join(MASKS, "silt_road25", rel[:-3] + "png")
        if rel in done and os.path.exists(out):
            continue
        full = Image.open(os.path.join(CUL, rel)).convert("RGB")
        small_im = full.resize((full.width // 2, full.height // 2), Image.BOX)
        small = np.asarray(small_im, dtype=np.float64) / 255.0
        silt = get_mask(small, rel, "silt")
        o = yolop(np.asarray(small_im))
        hm = hood_mask(rel, silt.shape)
        hood = int(np.argmax(hm.any(1))) if hm.any() else None
        keep = road_keep(o["drivable"], o["det_op"], hood)
        m, st = road_map_v2(silt, keep)
        old, _ = road_mask(np.asarray(small_im), silt, yolop, rel)
        on_road = (silt >= 0.5) & keep
        st["coverage_old"] = float(((old >= 0.5) & on_road).sum() / on_road.sum()) if on_road.any() else float("nan")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        Image.fromarray(np.round(m * 255).astype(np.uint8)).save(out + ".tmp.png")
        os.replace(out + ".tmp.png", out)
        w.writerow(dict(rel=rel, hood=hood if hood is not None else silt.shape[0], n_veh=len(o["det_op"]),
                        silt_area=round(float((silt >= 0.5).mean()), 5),
                        **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in st.items()}))
        fh.flush()
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)
    print("done v2", len(names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.v2:
        from eval.yolop_wrapper import YOLOP
        main_v2([l.split()[0].lstrip("/") for l in open(a.list) if l.strip()], YOLOP(device=a.device))
        return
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
