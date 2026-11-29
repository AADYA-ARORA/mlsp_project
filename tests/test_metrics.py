"""Unit tests for eval/ on toy inputs. Run: python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval import bootstrap, det_metrics as D, image_metrics as M, lane_metrics as L  # noqa: E402


class ImageMetrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.img = rng.random((40, 60, 3))
        self.mask = np.zeros((40, 60))
        self.mask[10:30, 20:50] = 1.0

    def test_identical_is_capped(self):
        self.assertEqual(M.psnr(self.img, self.img), M.PSNR_CAP)
        self.assertAlmostEqual(M.ssim(self.img, self.img), 1.0, places=6)
        self.assertEqual(M.rmse255(self.img, self.img), 0.0)

    def test_known_psnr(self):
        b = np.clip(self.img + 0.1, None, None)
        self.assertAlmostEqual(M.psnr(b, self.img), 20.0, places=6)  # MSE = 0.01

    def test_regions_partition(self):
        soft = np.random.default_rng(1).random((40, 60))
        a, i, o = M.region_masks(soft)
        self.assertTrue(a.all())
        self.assertFalse((i & o).any())
        self.assertTrue((i | o).all())

    def test_region_mse_combines(self):
        b = self.img.copy()
        b[self.mask > 0.5] += 0.2
        _, i, o = M.region_masks(self.mask)
        self.assertAlmostEqual(M.mse(b, self.img, o), 0.0)
        self.assertAlmostEqual(M.mse(b, self.img, i), 0.04, places=10)
        n_in, n = i.sum(), i.size
        self.assertAlmostEqual(M.mse(b, self.img), 0.04 * n_in / n, places=10)

    def test_all_metrics_keys(self):
        r = M.all_metrics(self.img, self.img, self.mask)
        self.assertEqual(r["psnr_in"], M.PSNR_CAP)
        self.assertEqual(len(r), 9)

    def test_empty_region_nan(self):
        self.assertTrue(np.isnan(M.psnr(self.img, self.img, np.zeros((40, 60), bool))))


class DetMetrics(unittest.TestCase):
    def test_iou(self):
        iou = D.box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10], [20, 20, 30, 30]])
        np.testing.assert_allclose(iou, [[50 / 150, 0.0]])

    def test_hand_made_shadow_example(self):
        # 100x100 image, shadow covers the left half.
        mask = np.zeros((100, 100))
        mask[:, :50] = 1.0
        gt = np.array([[0, 0, 20, 20],     # in shadow, detected
                       [10, 50, 30, 70],   # in shadow, missed
                       [60, 60, 90, 90]])  # outside shadow, missed (not counted)
        det = np.array([[1, 1, 20, 20],    # TP for gt0
                        [30, 20, 45, 40],  # phantom: no GT overlap, fully in shadow
                        [55, 5, 80, 30],   # false positive but outside shadow: not phantom
                        [15, 0, 35, 20]])  # IoU with gt0 = 5*20/(400+400-100)=0.14<0.3, in shadow -> phantom
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        r = D.per_image_shadow_errors(det, scores, gt, mask)
        self.assertEqual(r["gt_in_shadow"], 2)
        self.assertEqual(r["missed_in_shadow"], 1)
        self.assertEqual(r["phantoms"], 2)

    def test_phantom_needs_low_iou(self):
        mask = np.ones((50, 50))
        gt = np.array([[0, 0, 20, 20]])
        det = np.array([[0, 0, 20, 14]])  # IoU 0.7 -> TP, not a phantom
        r = D.per_image_shadow_errors(det, [0.5], gt, mask)
        self.assertEqual(r["phantoms"], 0)
        self.assertEqual(r["missed_in_shadow"], 0)

    def test_ap_perfect_and_half(self):
        gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
        self.assertAlmostEqual(D.average_precision([(gt, [0.9, 0.8], gt)]), 1.0)
        self.assertAlmostEqual(D.average_precision([(gt[:1], [0.9], gt)]), 0.5)
        # a higher-scored FP before the TP: precision 0.5 at recall 0.5
        det = np.array([[50, 50, 60, 60], [0, 0, 10, 10]])
        self.assertAlmostEqual(D.average_precision([(det, [0.9, 0.8], gt)]), 0.25)

    def test_drivable_miou(self):
        acc = D.DrivableIoU()
        gt = np.zeros((4, 4), bool); gt[:2] = True
        acc.update(gt, gt)
        self.assertAlmostEqual(acc.miou(), 1.0)
        acc2 = D.DrivableIoU()
        acc2.update(np.ones((4, 4), bool), gt)
        np.testing.assert_allclose(acc2.ious(), [0.0, 0.5])


class LaneMetrics(unittest.TestCase):
    def lane(self, x0):
        return np.array([[x0, 580.0], [x0 + 100, 400.0], [x0 + 200, 250.0]])

    def test_identical_lanes(self):
        lanes = [self.lane(200), self.lane(900)]
        self.assertEqual(L.image_counts(lanes, lanes), (2, 0, 0))

    def test_shifted_and_missing(self):
        gt = [self.lane(200), self.lane(900)]
        pred = [self.lane(205), self.lane(1300)]  # 5 px shift = TP, far lane = FP
        self.assertEqual(L.image_counts(pred, gt), (1, 1, 1))
        f = L.f1_from_counts(1, 1, 1)
        self.assertAlmostEqual(f["f1"], 0.5)

    def test_empty(self):
        self.assertEqual(L.image_counts([], [self.lane(200)]), (0, 0, 1))
        self.assertEqual(L.image_counts([self.lane(200)], []), (0, 1, 0))


class Bootstrap(unittest.TestCase):
    def test_ci_contains_mean_and_detects_shift(self):
        rng = np.random.default_rng(0)
        b = rng.normal(20, 2, 290)
        a = b + 0.5 + rng.normal(0, 0.3, 290)
        r = bootstrap.paired_bootstrap(a, b)
        self.assertLess(r["lo"], r["mean_diff"])
        self.assertGreater(r["hi"], r["mean_diff"])
        self.assertGreater(r["lo"], 0)
        r0 = bootstrap.paired_bootstrap(b, b)
        self.assertEqual(r0["mean_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
