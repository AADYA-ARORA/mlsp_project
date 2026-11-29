"""Detection / segmentation metrics for the YOLOP evaluation (vehicles only).

Boxes are arrays (N, 4) in pixel xyxy. Detections carry scores (N,).

Definitions (from the README spec, fixed before any results):
- shadow fraction of a box = fraction of its pixels with mask >= MASK_THRESHOLD.
- missed-in-shadow: GT vehicles with shadow fraction > 0.5 that are not matched
  (IoU >= 0.5, greedy by score) by any detection.
- phantom: a detection whose max IoU to every GT vehicle is < 0.3 and whose shadow
  fraction is > 0.5. Phantom rate = phantoms per 100 images.
- mAP@0.5: VOC-style all-point interpolated AP over the whole set (single class).
- drivable mIoU: mean of IoU(drivable) and IoU(background) over the whole set.
"""
import numpy as np

from .image_metrics import MASK_THRESHOLD


def box_iou(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-12)


def shadow_fraction(boxes, mask, threshold=MASK_THRESHOLD):
    """Fraction of each box's pixels that lie inside the binarised shadow mask."""
    inside = np.asarray(mask) >= threshold
    H, W = inside.shape
    out = []
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        xa, ya = int(np.clip(np.floor(x1), 0, W)), int(np.clip(np.floor(y1), 0, H))
        xb, yb = int(np.clip(np.ceil(x2), 0, W)), int(np.clip(np.ceil(y2), 0, H))
        patch = inside[ya:yb, xa:xb]
        out.append(float(patch.mean()) if patch.size else 0.0)
    return np.array(out)


def match_greedy(det_boxes, det_scores, gt_boxes, iou_thr=0.5):
    """Greedy matching by descending score. Returns (det_is_tp, gt_matched)."""
    order = np.argsort(-np.asarray(det_scores, dtype=np.float64), kind="stable")
    ious = box_iou(det_boxes, gt_boxes)
    tp = np.zeros(len(order), dtype=bool)
    gt_used = np.zeros(len(gt_boxes), dtype=bool)
    for d in order:
        if ious.shape[1] == 0:
            break
        cand = np.where(~gt_used, ious[d], -1.0)
        g = int(np.argmax(cand))
        if cand[g] >= iou_thr:
            tp[d] = True
            gt_used[g] = True
    return tp, gt_used


def per_image_shadow_errors(det_boxes, det_scores, gt_boxes, mask):
    """Returns dict(missed_in_shadow, gt_in_shadow, phantoms) for one image."""
    det_boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    _, gt_matched = match_greedy(det_boxes, det_scores, gt_boxes, 0.5)
    gt_sh = shadow_fraction(gt_boxes, mask) > 0.5
    missed = int((gt_sh & ~gt_matched).sum())
    if len(det_boxes):
        max_iou = box_iou(det_boxes, gt_boxes).max(axis=1) if len(gt_boxes) else np.zeros(len(det_boxes))
        phantom = (max_iou < 0.3) & (shadow_fraction(det_boxes, mask) > 0.5)
        n_ph = int(phantom.sum())
    else:
        n_ph = 0
    return {"missed_in_shadow": missed, "gt_in_shadow": int(gt_sh.sum()), "phantoms": n_ph}


def average_precision(per_image, iou_thr=0.5):
    """per_image: list of (det_boxes, det_scores, gt_boxes). VOC all-point AP."""
    scores, tps, n_gt = [], [], 0
    for det_b, det_s, gt_b in per_image:
        tp, _ = match_greedy(det_b, det_s, gt_b, iou_thr)
        order = np.argsort(-np.asarray(det_s, dtype=np.float64), kind="stable")
        scores.extend(np.asarray(det_s, dtype=np.float64)[order].tolist())
        tps.extend(tp[order].tolist())
        n_gt += len(np.asarray(gt_b).reshape(-1, 4))
    if n_gt == 0:
        return float("nan")
    if not scores:
        return 0.0
    o = np.argsort(-np.array(scores), kind="stable")
    tp = np.array(tps, dtype=np.float64)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


class DrivableIoU:
    """Accumulates a 2-class confusion matrix over the set; mIoU over {background, drivable}."""

    def __init__(self):
        self.cm = np.zeros((2, 2), dtype=np.int64)

    def update(self, pred, gt, ignore=None):
        pred = np.asarray(pred).astype(bool).ravel()
        gt = np.asarray(gt).astype(bool).ravel()
        if ignore is not None:
            keep = ~np.asarray(ignore).astype(bool).ravel()
            pred, gt = pred[keep], gt[keep]
        self.cm += np.bincount(gt.astype(int) * 2 + pred.astype(int), minlength=4).reshape(2, 2)

    def ious(self):
        tp = np.diag(self.cm).astype(np.float64)
        denom = self.cm.sum(0) + self.cm.sum(1) - tp
        return tp / np.maximum(denom, 1)

    def miou(self):
        return float(self.ious().mean())
