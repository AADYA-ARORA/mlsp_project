"""Image-quality metrics: PSNR, SSIM, RMSE, overall / inside shadow / outside shadow.

Conventions (fixed before any results were computed):
- Images are float arrays in [0, 1], shape (H, W, 3), sRGB.
- A soft mask M in [0, 1] of shape (H, W) is binarised as inside = M >= MASK_THRESHOLD.
  inside and outside are complements, so together they partition the image.
- PSNR uses peak 1.0 and is capped at PSNR_CAP dB (identical images give the cap).
- SSIM: Gaussian window (sigma 1.5, 11x11), K1=0.01, K2=0.03, computed per channel on
  the SSIM map, then averaged over the pixels of the region and over channels.
- RMSE is reported on the 0-255 scale over the pixels of the region.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

MASK_THRESHOLD = 0.5
PSNR_CAP = 100.0


def region_masks(mask, threshold=MASK_THRESHOLD):
    """Return boolean (all, inside, outside) masks of shape (H, W)."""
    mask = np.asarray(mask, dtype=np.float64)
    inside = mask >= threshold
    return np.ones_like(inside), inside, ~inside


def _check(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    if pred.ndim == 2:
        pred, target = pred[..., None], target[..., None]
    return pred, target


def mse(pred, target, region=None):
    pred, target = _check(pred, target)
    err = (pred - target) ** 2  # (H, W, C)
    if region is None:
        return float(err.mean())
    region = np.asarray(region, dtype=bool)
    if region.sum() == 0:
        return float("nan")
    return float(err[region].mean())


def psnr(pred, target, region=None, cap=PSNR_CAP):
    m = mse(pred, target, region)
    if np.isnan(m):
        return float("nan")
    if m <= 10 ** (-cap / 10):
        return float(cap)
    return float(min(cap, 10 * np.log10(1.0 / m)))


def rmse255(pred, target, region=None):
    m = mse(pred, target, region)
    return float(np.sqrt(m) * 255.0) if not np.isnan(m) else float("nan")


def ssim_map(pred, target, sigma=1.5, truncate=3.5, k1=0.01, k2=0.03):
    """Per-pixel SSIM averaged over channels, shape (H, W). truncate=3.5 -> 11x11 window."""
    pred, target = _check(pred, target)
    c1, c2 = (k1 * 1.0) ** 2, (k2 * 1.0) ** 2
    out = np.zeros(pred.shape[:2])
    for c in range(pred.shape[2]):
        x, y = pred[..., c], target[..., c]
        f = lambda a: gaussian_filter(a, sigma, truncate=truncate, mode="reflect")
        mx, my = f(x), f(y)
        sxx = f(x * x) - mx * mx
        syy = f(y * y) - my * my
        sxy = f(x * y) - mx * my
        out += ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return out / pred.shape[2]


def ssim(pred, target, region=None):
    s = ssim_map(pred, target)
    if region is None:
        return float(s.mean())
    region = np.asarray(region, dtype=bool)
    return float(s[region].mean()) if region.sum() else float("nan")


def all_metrics(pred, target, mask, threshold=MASK_THRESHOLD):
    """Dict with psnr/ssim/rmse for regions all/in/out."""
    regions = dict(zip(("all", "in", "out"), region_masks(mask, threshold)))
    smap = ssim_map(pred, target)
    out = {}
    for name, r in regions.items():
        out[f"psnr_{name}"] = psnr(pred, target, r)
        out[f"ssim_{name}"] = float(smap[r].mean()) if r.sum() else float("nan")
        out[f"rmse_{name}"] = rmse255(pred, target, r)
    return out
