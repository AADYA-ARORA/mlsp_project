"""Python port of the CULane lane evaluation (F1 at IoU 0.5, 30-px lanes).

Follows the official evaluate/ code (culane_metric): each lane is a polyline of
(x, y) points in the 1640x590 frame; it is interpolated with a cubic spline
(scipy splprep, like the widely used Python port), drawn as a line of width 30,
and pred/GT lanes are matched by Hungarian assignment on the pixel IoU matrix.
A pair counts as TP if IoU >= 0.5.

Must be checked against the official C++ evaluator before reporting numbers (S2).
"""
import cv2
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.optimize import linear_sum_assignment

IMG_SHAPE = (590, 1640)  # H, W
LANE_WIDTH = 30


def interp(points, n=50):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return pts
    k = min(3, len(pts) - 1)
    try:
        tck, u = splprep([pts[:, 0], pts[:, 1]], s=0, t=n, k=k)
    except Exception:
        return pts
    u = np.linspace(0.0, 1.0, num=(len(u) - 1) * n + 1)
    return np.array(splev(u, tck)).T


def draw_lane(points, shape=IMG_SHAPE, width=LANE_WIDTH):
    img = np.zeros(shape, dtype=np.uint8)
    pts = np.round(np.asarray(points)).astype(np.int32)
    for p, q in zip(pts[:-1], pts[1:]):
        cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), color=1, thickness=width)
    return img.astype(bool)


def iou_matrix(pred, gt, shape=IMG_SHAPE, width=LANE_WIDTH):
    pm = [draw_lane(interp(l), shape, width) for l in pred]
    gm = [draw_lane(interp(l), shape, width) for l in gt]
    m = np.zeros((len(pm), len(gm)))
    for i, a in enumerate(pm):
        for j, b in enumerate(gm):
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            m[i, j] = inter / union if union else 0.0
    return m


def image_counts(pred, gt, iou_thr=0.5, shape=IMG_SHAPE, width=LANE_WIDTH):
    """Return (tp, fp, fn) for one image. pred/gt: lists of (N_i, 2) point arrays."""
    pred = [p for p in pred if len(p) >= 2]
    gt = [g for g in gt if len(g) >= 2]
    if not pred:
        return 0, 0, len(gt)
    if not gt:
        return 0, len(pred), 0
    m = iou_matrix(pred, gt, shape, width)
    r, c = linear_sum_assignment(1 - m)
    tp = int((m[r, c] >= iou_thr).sum())
    return tp, len(pred) - tp, len(gt) - tp


def f1_from_counts(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def read_culane_lines(path):
    """Read a CULane .lines.txt file: one lane per line, 'x1 y1 x2 y2 ...'."""
    lanes = []
    with open(path) as f:
        for line in f:
            v = [float(t) for t in line.split()]
            if len(v) >= 4:
                lanes.append(np.array(v).reshape(-1, 2))
    return lanes
