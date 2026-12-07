"""Score every CULane shadow-test frame by how visibly our pipeline lifts the road shadow:
gap closed = (mean luma inside the road-only map after - before) / (lit road luma - shadow luma before).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/demo_score_frames.py  -> runs/demo_pick/scores.csv
Only frames with a road-only map >= 3% of the frame and >= 2% visible lit road are scored. demo/core.py EXAMPLES
were picked by eye among the highest-scoring frames (gap >= 25 luma levels, map >= 5%, one per video)."""
import csv, os, sys
sys.path.insert(0, "/data/aarora24/shadow/mlsp_project")
import numpy as np
from scipy.ndimage import binary_dilation
from demo import core as C
E = C.Engine()
seq = {os.path.dirname(f) for f in C.seq_frames()}
rels = [l.split()[0].lstrip("/") for l in open(os.path.join(C.CUL, "list/test_split/test3_shadow.txt")) if l.strip()]
os.makedirs("runs/demo_pick", exist_ok=True); out = open("runs/demo_pick/scores.csv", "w"); w = csv.writer(out); w.writerow(["rel", "area", "lit_area", "gap", "closed", "lift"])
Y = lambda a: a.astype(np.float64) @ [0.299, 0.587, 0.114]
for i, rel in enumerate(rels):
    if os.path.dirname(rel) in seq: continue
    im, hood = C.culane_half(rel)
    st = E.road_shadow_steps(im, hood)
    m = st["map"] >= 0.5
    lit = st["road"] & ~binary_dilation(st["silt"] >= 0.3, iterations=4)
    if hood is not None: lit[hood:] = False
    if m.mean() < 0.03 or lit.mean() < 0.02:
        w.writerow([rel, m.mean(), lit.mean(), "", "", ""]); continue
    o, _ = E.remove(im, st["map"], robust=True)
    yi, yo = Y(im), Y(o)
    gap = yi[lit].mean() - yi[m].mean(); lift = yo[m].mean() - yi[m].mean()
    w.writerow([rel, f"{m.mean():.4f}", f"{lit.mean():.4f}", f"{gap:.2f}", f"{lift / max(gap, 1):.3f}", f"{lift:.2f}"])
    if i % 100 == 0: out.flush(); print(i, flush=True)
out.close(); print("done")
