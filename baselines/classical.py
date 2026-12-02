"""Classical baselines B0 (identity), B1 (relighting), B2 (FDA-style amplitude swap).

All take (img, mask): img float (H, W, 3) sRGB in [0, 1], mask soft (H, W) in [0, 1],
and return a float image in [0, 1]. They work in linear RGB, the space in which the
synthetic shadows are rendered (I' = I * (1 - M (1 - k))).

Fixed choices (logged in PROGRESS.md before results):
- inside = M >= 0.5; the reference "road just outside" is a ring from dilating the inside
  region by RING_PX = 15 px, minus the dilated-by-3 region (to skip the soft penumbra).
- B1: per-channel gain g_c = mean_ring_c / mean_inside_c, applied as I * (1 + M (g - 1)).
- B2: crop the inside bounding box; take a same-size reference patch beside it (see
  _reference_patch); use the spectrum of the shadow pixels vs the reference's lit pixels; swap the low-frequency amplitude
  (centred square band of half-size beta * min(h, w)) of the crop's FFT with the
  reference's, keep the crop's phase; blend back with the soft mask. beta is tuned on val.
"""
import numpy as np
from scipy.ndimage import binary_dilation

RING_PX = 15
INNER_PX = 3


def srgb_to_linear(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def ring(inside, outer=RING_PX, inner=INNER_PX):
    return binary_dilation(inside, _disk(outer)) & ~binary_dilation(inside, _disk(inner))


def b0_identity(img, mask):
    return np.clip(np.asarray(img, dtype=np.float64), 0, 1)


def b1_relight(img, mask, eps=1e-4):
    img = np.asarray(img, dtype=np.float64)
    mask = np.clip(np.asarray(mask, dtype=np.float64), 0, 1)
    inside = mask >= 0.5
    if inside.sum() == 0:
        return np.clip(img, 0, 1)
    lin = srgb_to_linear(img)
    rg = ring(inside)
    if rg.sum() == 0:
        rg = ~inside
    g = (lin[rg].mean(0) + eps) / (lin[inside].mean(0) + eps)  # (3,)
    out = lin * (1 + mask[..., None] * (g[None, None, :] - 1))
    return linear_to_srgb(out)


def _bbox(inside):
    ys, xs = np.where(inside)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def _reference_patch(inside, y0, y1, x0, x1):
    """Same-size box beside the shadow: < 5% shadow overlap, smallest vertical shift first (same rows
    = same road depth), then nearest horizontally. (Changed on val from 'least overlap anywhere',
    which often picked sky or buildings: val PSNR_in 16.7 -> 19.7 dB on 60 val images.)"""
    H, W = inside.shape
    h, w = y1 - y0, x1 - x0
    best, best_key = None, None
    for dy in range(-H, H + 1, max(1, h // 4)):
        for dx in range(-W, W + 1, max(1, w // 4)):
            ya, xa = y0 + dy, x0 + dx
            if ya < 0 or xa < 0 or ya + h > H or xa + w > W or (dy == 0 and dx == 0):
                continue
            key = (inside[ya:ya + h, xa:xa + w].mean() > 0.05, abs(dy), abs(dx))
            if best_key is None or key < best_key:
                best, best_key = (ya, xa), key
    return best


def b2_fda(img, mask, beta=0.05):
    img = np.asarray(img, dtype=np.float64)
    mask = np.clip(np.asarray(mask, dtype=np.float64), 0, 1)
    inside = mask >= 0.5
    if inside.sum() == 0:
        return np.clip(img, 0, 1)
    lin = srgb_to_linear(img)
    y0, y1, x0, x1 = _bbox(inside)
    h, w = y1 - y0, x1 - x0
    ref = _reference_patch(inside, y0, y1, x0, x1)
    if ref is None:  # shadow box covers more than half the image in both directions
        return b1_relight(img, mask)
    ya, xa = ref
    src = lin[y0:y1, x0:x1]
    tgt = lin[ya:ya + h, xa:xa + w]
    # spectra of the shadow pixels only / the lit pixels only (the rest of each box is filled with
    # that region's mean), so the swapped DC is "shadowed road" -> "lit road", not a mixture.
    s_in, t_lit = inside[y0:y1, x0:x1], ~inside[ya:ya + h, xa:xa + w]
    srcf = np.where(s_in[..., None], src, src[s_in].mean(0))
    tgtf = np.where(t_lit[..., None], tgt, tgt[t_lit].mean(0)) if t_lit.any() else tgt
    Fs = np.fft.fftshift(np.fft.fft2(srcf, axes=(0, 1)), axes=(0, 1))
    Ft = np.fft.fftshift(np.fft.fft2(tgtf, axes=(0, 1)), axes=(0, 1))
    amp, pha = np.abs(Fs), np.angle(Fs)
    b = max(1, int(np.floor(beta * min(h, w))))
    cy, cx = h // 2, w // 2
    amp[cy - b:cy + b + 1, cx - b:cx + b + 1] = np.abs(Ft)[cy - b:cy + b + 1, cx - b:cx + b + 1]
    rec = np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * pha), axes=(0, 1)), axes=(0, 1)).real
    out = lin.copy()
    m = mask[y0:y1, x0:x1, None]
    out[y0:y1, x0:x1] = m * rec + (1 - m) * src
    return linear_to_srgb(out)


METHODS = {"B0": b0_identity, "B1": b1_relight, "B2": b2_fda}
