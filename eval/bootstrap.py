"""Paired bootstrap over test images for the difference of two methods' per-image scores."""
import numpy as np


def paired_bootstrap(a, b, n_resamples=1000, seed=0, alpha=0.05):
    """CI for mean(a - b). a, b: per-image scores of the same images, same order.

    NaN pairs (e.g. images with no shadow pixels) are dropped before resampling.
    Returns dict(mean_diff, lo, hi, p_le_0) where p_le_0 is the fraction of resampled
    means <= 0 (one-sided evidence that a > b).
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap needs equal-length inputs")
    d = a - b
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "p_le_0": float((means <= 0).mean()), "n": int(len(d))}
