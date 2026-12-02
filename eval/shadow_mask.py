"""Shadow-mask estimator for real images (no GT), used on CULane and for the 'estimated' mask test.

Fixed rule (its one threshold, RATIO, was chosen on the synthetic *val* split):
- linear luminance Y; region of interest = rows below ROI_TOP * H (the road half of a dash-cam frame);
- reference road brightness per row = median of Y over the ROI row, smoothed over rows;
- a pixel is a shadow candidate if Y < RATIO * reference and its blue fraction is at least the
  row's median blue fraction (shadows are lit by bluish skylight);
- clean-up: closing then opening (5 px), drop components smaller than MIN_COMP of the image,
  Gaussian blur (sigma 2) -> soft mask in [0, 1].
Known weakness: dark vehicles and dark asphalt patches are also caught (see S13).
"""
import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, gaussian_filter1d, label

ROI_TOP = 0.45
RATIO = 0.9  # best mean IoU on val over {0.45, 0.5, ..., 0.7, 0.8, 0.9}: 0.140 (P 0.17, R 0.57)
MIN_COMP = 0.002


def _lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def estimate_mask(img, ratio=RATIO, roi_top=ROI_TOP, exclude=None):
    """img (H, W, 3) sRGB float [0, 1] -> soft mask (H, W). exclude: optional bool (H, W) never marked."""
    H, W = img.shape[:2]
    lin = _lin(img)
    Y = lin @ np.array([0.2126, 0.7152, 0.0722])
    bf = lin[..., 2] / (lin.sum(-1) + 1e-6)
    y0 = int(roi_top * H)
    ref = gaussian_filter1d(np.median(Y[y0:], axis=1), 5)
    refb = gaussian_filter1d(np.median(bf[y0:], axis=1), 5)
    cand = np.zeros((H, W), bool)
    cand[y0:] = (Y[y0:] < ratio * ref[:, None]) & (bf[y0:] >= refb[:, None])
    if exclude is not None:
        cand &= ~exclude
    cand = binary_opening(binary_closing(cand, _disk(2)), _disk(2))
    lab, n = label(cand)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= MIN_COMP * H * W
        keep[0] = False
        cand = keep[lab]
    return np.clip(gaussian_filter(cand.astype(np.float64), 2.0), 0, 1)
