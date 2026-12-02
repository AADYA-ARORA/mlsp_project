"""Synthetic shadow renderer (Eq. 1): I_c' = I_c * (1 - M (1 - k_c)) in linear RGB.

M is a soft mask in [0, 1]; k ~ U(0.3, 0.6) for R and G, and the blue channel gets up to
+0.1 (skylight fills shadows with bluer light): k_B = min(1, k + U(0, 0.1)).

Three shadow types, all placed so that they fall on the road (drivable area):
- "tree":    canopy = cluster of ellipses with sun-fleck holes from thresholded smooth noise
- "vehicle": dark elongated blob under/behind a car (skewed rounded quadrilateral)
- "pole":    a thin cast pole shadow across the road, or a wide overpass band
Every draw comes from a numpy Generator, so a render is fixed by its seed.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

TYPES = ("tree", "vehicle", "pole")
K_RANGE = (0.3, 0.6)
BLUE_EXTRA = 0.1
MIN_ROAD_OVERLAP = 0.3   # >= 30% of the shadow (M >= 0.5) must lie on the road
MIN_AREA = 0.01          # shadow core covers >= 1% of the image
MAX_AREA = 0.35
TRIES = 50


def srgb_to_linear(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _grid(h, w):
    return np.mgrid[0:h, 0:w].astype(np.float64)


def _ellipse(yy, xx, cy, cx, ry, rx, theta):
    c, s = np.cos(theta), np.sin(theta)
    u = (xx - cx) * c + (yy - cy) * s
    v = -(xx - cx) * s + (yy - cy) * c
    return (u / rx) ** 2 + (v / ry) ** 2 <= 1.0


def _tree(rng, h, w, cy, cx):
    yy, xx = _grid(h, w)
    m = np.zeros((h, w), bool)
    spread_x, spread_y = rng.uniform(60, 160), rng.uniform(25, 70)
    for _ in range(rng.integers(6, 18)):
        m |= _ellipse(yy, xx, cy + rng.normal(0, spread_y / 2), cx + rng.normal(0, spread_x / 2),
                      rng.uniform(12, 40), rng.uniform(20, 70), rng.uniform(0, np.pi))
    noise = gaussian_filter(rng.standard_normal((h, w)), rng.uniform(3, 7))
    noise /= noise.std() + 1e-8
    m &= noise > rng.uniform(-1.2, -0.4)      # sun flecks
    return m.astype(np.float64), rng.uniform(2.0, 5.0)


def _vehicle(rng, h, w, cy, cx):
    yy, xx = _grid(h, w)
    L, H = rng.uniform(70, 200), rng.uniform(20, 60)
    skew = rng.uniform(-0.6, 0.6)
    u = xx - cx - skew * (yy - cy)
    v = yy - cy
    r = min(H, L) * 0.35
    qx = np.maximum(np.abs(u) - (L / 2 - r), 0)
    qy = np.maximum(np.abs(v) - (H / 2 - r), 0)
    m = qx ** 2 + qy ** 2 <= r ** 2
    return m.astype(np.float64), rng.uniform(1.5, 4.0)


def _pole(rng, h, w, cy, cx):
    yy, xx = _grid(h, w)
    if rng.random() < 0.5:  # pole: thin long band at an angle
        theta = rng.uniform(-np.pi / 3, np.pi / 3)
        width, length = rng.uniform(6, 18), rng.uniform(200, 520)
        u = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
        v = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
        m = (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)
    else:  # overpass: wide, nearly horizontal band across the road
        theta = rng.uniform(-0.15, 0.15)
        width = rng.uniform(25, 90)
        v = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
        m = np.abs(v) <= width / 2
    return m.astype(np.float64), rng.uniform(1.0, 3.5)


SHAPES = {"tree": _tree, "vehicle": _vehicle, "pole": _pole}


def make_mask(rng, road, stype):
    """Soft mask (H, W) in [0, 1] placed on the road, or None if no valid placement in TRIES draws."""
    h, w = road.shape
    ys, xs = np.nonzero(road)
    if len(ys) == 0:
        return None
    for _ in range(TRIES):
        i = rng.integers(len(ys))
        hard, blur = SHAPES[stype](rng, h, w, float(ys[i]), float(xs[i]))
        m = np.clip(gaussian_filter(hard, blur), 0, 1)
        core = m >= 0.5
        a = core.mean()
        if a < MIN_AREA or a > MAX_AREA:
            continue
        if (core & road).sum() < MIN_ROAD_OVERLAP * core.sum():
            continue
        return m
    return None


def draw_k(rng):
    k = rng.uniform(*K_RANGE)
    return np.array([k, k, min(1.0, k + rng.uniform(0, BLUE_EXTRA))])


def apply_shadow(img, mask, k):
    """img sRGB float (H, W, 3) in [0, 1]; returns the shadowed sRGB image (Eq. 1 in linear RGB)."""
    lin = srgb_to_linear(img)
    out = lin * (1 - mask[..., None] * (1 - k[None, None, :]))
    return linear_to_srgb(out)


def render(img, road, rng, stype):
    """-> (shadowed, mask, k) or None if the shadow can't be placed."""
    m = make_mask(rng, road, stype)
    if m is None:
        return None
    k = draw_k(rng)
    return apply_shadow(img, m, k), m, k
