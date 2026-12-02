"""Mask perturbations for the mask-robustness test (S11). The method sees the perturbed mask;
metrics still use the true mask.

Modes: exact | erodeN | dilateN (N px, disk) | noisy | estimated (eval/shadow_mask.py on the shadowed image)
| silt (round 2: pretrained SILT detector, same ROI rule as on CULane, eval/culane_apply.other_mask).
noisy: flip the hard mask inside blobs of smooth noise (|n| > 1.5, sigma 8) within 20 px of the shadow
boundary, then soften with sigma 2. Seeded per image.
"""
import re

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def perturb(mask, shadowed, mode, seed=0):
    if mode == "exact":
        return mask
    hard = mask >= 0.5
    mm = re.fullmatch(r"(erode|dilate)(\d+)", mode)
    if mm:
        op = binary_erosion if mm.group(1) == "erode" else binary_dilation
        return np.clip(gaussian_filter(op(hard, _disk(int(mm.group(2)))).astype(np.float64), 2.0), 0, 1)
    if mode == "noisy":
        rng = np.random.default_rng(seed)
        n = gaussian_filter(rng.standard_normal(mask.shape), 8)
        n /= n.std() + 1e-8
        band = binary_dilation(hard, _disk(20)) & ~binary_erosion(hard, _disk(20))
        flip = (np.abs(n) > 1.5) & band
        return np.clip(gaussian_filter((hard ^ flip).astype(np.float64), 2.0), 0, 1)
    if mode == "estimated":
        from eval.shadow_mask import estimate_mask
        return estimate_mask(shadowed)
    if mode == "silt" or mode.startswith("det:"):
        from eval.culane_apply import other_mask
        return other_mask(shadowed, mode)
    raise ValueError(mode)
