"""Step-2 oracle analysis: how well can windowed Fourier edits undo a shadow, given the clean target?

For each window size w (non-overlapping w x w windows on the 640x360 sRGB image, reflect padding;
'global' = one window) and each val image, three oracles that know the clean image C:
- amp:   keep the shadowed image's phase, use C's amplitude           (what f_A alone could reach)
- phase: keep the shadowed amplitude, use C's phase                   (what g_P alone could reach)
- gain:  one scalar gain per window and channel, mean(C) / mean(S)    (a purely local relighting)
PSNR inside / outside the shadow is averaged over images. Uses the val split only.
Output: results/oracle_windows.csv. Usage: python -m osr.oracle
"""
import csv
import os

import numpy as np

from eval.image_metrics import psnr, region_masks
from osr.data import full_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WINDOWS = [8, 16, 32, 64, 128, 0]


def windows(x, w):
    H, W = x.shape[:2]
    wh, ww = (w, w) if w else (H, W)
    ph, pw = (-H) % wh, (-W) % ww
    xp = np.pad(x, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    nh, nw = xp.shape[0] // wh, xp.shape[1] // ww
    return xp.reshape(nh, wh, nw, ww, 3).transpose(0, 2, 4, 1, 3), (H, W, nh, nw, wh, ww)


def unwindows(xw, meta):
    H, W, nh, nw, wh, ww = meta
    return xw.transpose(0, 3, 1, 4, 2).reshape(nh * wh, nw * ww, 3)[:H, :W]


def oracles(s, c, w):
    sw, meta = windows(s, w)
    cw, _ = windows(c, w)
    Fs, Fc = np.fft.rfft2(sw), np.fft.rfft2(cw)
    sz = sw.shape[-2:]
    amp = np.fft.irfft2(np.abs(Fc) * np.exp(1j * np.angle(Fs)), s=sz)
    pha = np.fft.irfft2(np.abs(Fs) * np.exp(1j * np.angle(Fc)), s=sz)
    gain = sw * (cw.mean((-2, -1), keepdims=True) + 1e-6) / (sw.mean((-2, -1), keepdims=True) + 1e-6)
    return {k: np.clip(unwindows(v, meta), 0, 1) for k, v in (("amp", amp), ("phase", pha), ("gain", gain))}


def main():
    items = full_split("val")
    rows = []
    for w in WINDOWS:
        acc = {}
        for _, s, m, c in items:
            _, inside, outside = region_masks(m)
            for k, y in oracles(s, c, w).items():
                acc.setdefault(k + "_in", []).append(psnr(y, c, inside))
                acc.setdefault(k + "_out", []).append(psnr(y, c, outside))
            acc.setdefault("shadowed_in", []).append(psnr(s, c, inside))
        row = dict(window=w if w else "global", n_images=len(items), **{k: round(float(np.mean(v)), 4) for k, v in acc.items()})
        print(row, flush=True)
        rows.append(row)
    out = os.path.join(ROOT, "results", "oracle_windows.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
