"""Toy tests for the classical baselines. Run: python -m pytest -q tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from baselines import classical as C  # noqa: E402
from eval import image_metrics as M  # noqa: E402


def toy(seed=0, k=(0.4, 0.45, 0.5)):
    """Textured 'road' + multiplicative shadow in linear RGB, as in the renderer."""
    rng = np.random.default_rng(seed)
    H, W = 120, 200
    base = np.array([0.35, 0.33, 0.30]) + 0.05 * rng.standard_normal((H, W, 1))
    clean_lin = np.clip(base * np.ones(3), 0.01, 1)
    mask = np.zeros((H, W))
    mask[40:80, 60:140] = 1.0
    sh_lin = clean_lin * (1 - mask[..., None] * (1 - np.array(k)))
    return C.linear_to_srgb(clean_lin), C.linear_to_srgb(sh_lin), mask


class Baselines(unittest.TestCase):
    def test_color_roundtrip(self):
        x = np.linspace(0, 1, 101)
        np.testing.assert_allclose(C.linear_to_srgb(C.srgb_to_linear(x)), x, atol=1e-9)

    def test_identity_and_no_mask(self):
        clean, sh, mask = toy()
        np.testing.assert_allclose(C.b0_identity(sh, mask), sh)
        z = np.zeros_like(mask)
        for f in (C.b1_relight, C.b2_fda):
            np.testing.assert_allclose(f(sh, z), sh)

    def test_ring_outside_shadow(self):
        _, _, mask = toy()
        r = C.ring(mask >= 0.5)
        self.assertFalse((r & (mask >= 0.5)).any())
        self.assertGreater(r.sum(), 0)

    def test_b1_recovers_uniform_shadow(self):
        clean, sh, mask = toy()
        _, i, o = M.region_masks(mask)
        p0 = M.psnr(sh, clean, i)
        p1 = M.psnr(C.b1_relight(sh, mask), clean, i)
        self.assertGreater(p1, p0 + 15)
        np.testing.assert_allclose(C.b1_relight(sh, mask)[o], sh[o], atol=1e-9)

    def test_b2_improves_inside(self):
        clean, sh, mask = toy()
        _, i, o = M.region_masks(mask)
        out = C.b2_fda(sh, mask, beta=0.05)
        self.assertGreater(M.psnr(out, clean, i), M.psnr(sh, clean, i) + 5)
        np.testing.assert_allclose(out[o], sh[o], atol=1e-9)
        self.assertTrue((out >= 0).all() and (out <= 1).all())


if __name__ == "__main__":
    unittest.main()
