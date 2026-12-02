"""Renderer v2 (training data only; val/test keep the v1 renderer). Same Eq. 1 and shadow types as
data/shadows.py, with three changes meant to look more like real road shadows:

- soft penumbra: the mask is a blend of a sharp and a wide blur of the hard shape, mixed by a smooth
  random ramp across the shadow (penumbra width grows with distance from the occluder);
- wider darkness range: k ~ U(0.15, 0.7), blue channel up to +0.15;
- placement anchors: with prob. 0.35 the shadow is centred on a GT vehicle box (so it falls over the
  car), with prob. 0.35 on a lane-marking pixel (bright thin structure on the road), else anywhere on
  the road as in v1. The road-overlap / area checks of v1 still apply. With prob. 0.25 a second shadow
  of another type is added (mask = max of the two, one k).
"""
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d

from data import shadows as S

K_RANGE = (0.15, 0.7)
BLUE_EXTRA = 0.15
P_CAR, P_MARK, P_SECOND = 0.35, 0.35, 0.25


def lane_mark_pixels(img, road):
    """Bright thin structures on the road: luminance well above the local row average (31 px)."""
    Y = S.srgb_to_linear(img) @ np.array([0.2126, 0.7152, 0.0722])
    loc = uniform_filter1d(Y, 31, axis=1)
    return road & (Y > 1.6 * loc) & (Y > 0.08)


def _soft(rng, hard, blur):
    h, w = hard.shape
    sharp = gaussian_filter(hard, rng.uniform(0.5, 1.5))
    wide = gaussian_filter(hard, blur * rng.uniform(1.5, 3.0))
    th = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    ramp = (np.cos(th) * xx + np.sin(th) * yy) / max(h, w)
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-8)
    ramp = np.clip(ramp * rng.uniform(0.5, 1.5) + rng.uniform(-0.3, 0.3), 0, 1)
    return np.clip((1 - ramp) * sharp + ramp * wide, 0, 1)


def make_mask(rng, road, stype, anchors):
    h, w = road.shape
    for _ in range(S.TRIES):
        u = rng.random()
        pts = anchors["car"] if u < P_CAR else anchors["mark"] if u < P_CAR + P_MARK else None
        if pts is None or len(pts[0]) == 0:
            pts = np.nonzero(road)
        if len(pts[0]) == 0:
            return None
        i = rng.integers(len(pts[0]))
        hard, blur = S.SHAPES[stype](rng, h, w, float(pts[0][i]), float(pts[1][i]))
        m = _soft(rng, hard, blur)
        core = m >= 0.5
        a = core.mean()
        if a < S.MIN_AREA or a > S.MAX_AREA:
            continue
        if (core & road).sum() < S.MIN_ROAD_OVERLAP * core.sum():
            continue
        return m
    return None


def car_pixels(boxes, h, w):
    """Lower half of each GT vehicle box (where a cast shadow would cover the car)."""
    sel = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes.astype(int):
        ym = (y1 + y2) // 2
        sel[max(ym, 0):max(min(y2, h), 0), max(x1, 0):max(min(x2, w), 0)] = True
    return np.nonzero(sel)


def render(img, road, rng, stype, boxes):
    h, w = road.shape
    anchors = dict(car=car_pixels(boxes, h, w), mark=np.nonzero(lane_mark_pixels(img, road)))
    m = make_mask(rng, road, stype, anchors)
    if m is None:
        return None
    if rng.random() < P_SECOND:
        t2 = S.TYPES[(S.TYPES.index(stype) + 1 + rng.integers(2)) % 3]
        m2 = make_mask(rng, road, t2, anchors)
        if m2 is not None and (np.maximum(m, m2) >= 0.5).mean() <= S.MAX_AREA:
            m = np.maximum(m, m2)
    k = rng.uniform(*K_RANGE)
    k = np.array([k, k, min(1.0, k + rng.uniform(0, BLUE_EXTRA))])
    return S.apply_shadow(img, m, k), m, k
