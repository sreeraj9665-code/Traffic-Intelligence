"""
Guards on the committed camera calibration.

The tests that matter here are not "does it load" but "does it refuse". A
calibration that silently returns a plausible-looking wrong coordinate outside
its valid region is worse than one that is missing, because nothing downstream
can tell.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.camera_calibration import (  # noqa: E402
    CameraCalibration, invertibility_limit, load, load_for)

try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


class TestCalibrationLoads(unittest.TestCase):
    def setUp(self):
        self.cal = load()

    def test_intrinsics_are_plausible(self):
        c = self.cal
        self.assertEqual(tuple(c.resolution), (1920, 1080))
        self.assertAlmostEqual(c.fx / c.fy, 1.0, delta=0.01,
                               msg="square pixels expected on this sensor")
        self.assertLess(abs(c.cx - 960), 200)
        self.assertLess(abs(c.cy - 540), 200)

    def test_mount_height_is_fourteen_feet(self):
        self.assertAlmostEqual(self.cal.mount_height_m, 14 * 0.3048, places=4)

    def test_load_is_cached(self):
        self.assertIs(load(), self.cal)

    def test_resolution_is_not_transferable(self):
        """720p must not silently reuse the 1080p intrinsics."""
        self.assertIsNone(load_for(1280, 720))
        self.assertIs(load_for(1920, 1080), self.cal)


class TestValidityRadius(unittest.TestCase):
    def setUp(self):
        self.cal = load()

    def test_declared_radius_is_within_invertibility_limit(self):
        limit = invertibility_limit(self.cal.D.ravel())
        self.assertIsNotNone(limit)
        self.assertLessEqual(self.cal.max_radius, limit)

    def test_loader_rejects_a_radius_past_the_limit(self):
        bad = dict(self.cal.data)
        bad["validity"] = {"max_normalised_radius": 1.5}
        with self.assertRaises(ValueError):
            CameraCalibration(bad)

    def test_monotonic_polynomial_has_no_limit(self):
        self.assertIsNone(invertibility_limit([0.0, 0.0, 0.0, 0.0]))

    def test_frame_corners_fall_outside(self):
        """The corners are extrapolation; the guard must say so."""
        w, h = self.cal.resolution
        corners = [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]]
        self.assertFalse(self.cal.in_valid_region(corners).any())

    def test_principal_point_has_zero_radius(self):
        r = self.cal.normalised_radius([[self.cal.cx, self.cal.cy]])
        self.assertAlmostEqual(float(r[0]), 0.0, places=9)


@unittest.skipUnless(HAVE_CV2, "cv2 not available")
class TestUndistortion(unittest.TestCase):
    def setUp(self):
        self.cal = load()

    def test_invalid_points_come_back_as_nan(self):
        pts = [[self.cal.cx, self.cal.cy], [0, 0]]
        out, valid = self.cal.undistort_points(pts)
        self.assertTrue(valid[0])
        self.assertFalse(valid[1])
        self.assertTrue(np.isfinite(out[0]).all())
        self.assertTrue(np.isnan(out[1]).all())

    def test_principal_point_is_a_fixed_point(self):
        out, _ = self.cal.undistort_points([[self.cal.cx, self.cal.cy]])
        self.assertAlmostEqual(out[0, 0], self.cal.cx, places=3)
        self.assertAlmostEqual(out[0, 1], self.cal.cy, places=3)

    def test_round_trip_is_exact_inside_the_valid_region(self):
        """distort(undistort(p)) == p, to sub-millipixel, wherever we allow it."""
        c = self.cal
        rs = np.linspace(0.02, c.max_radius, 25)
        pts = np.stack([c.cx + rs * c.fx, np.full_like(rs, c.cy)], axis=1)
        out, valid = c.undistort_points(pts)
        self.assertTrue(valid.all())

        n = (out - [c.cx, c.cy]) / [c.fx, c.fy]
        obj = np.concatenate([n, np.ones((len(n), 1))], axis=1).reshape(-1, 1, 3)
        back, _ = cv2.fisheye.projectPoints(obj, np.zeros((3, 1)),
                                            np.zeros((3, 1)), c.K, c.D)
        err = np.linalg.norm(back.reshape(-1, 2) - pts, axis=1)
        self.assertLess(err.max(), 1e-3)

    def test_track_rejection_is_all_or_nothing(self):
        c = self.cal
        good = [[c.cx, c.cy], [960, 540], [700, 700]]
        mixed = good + [[0, 0]]
        self.assertIsNotNone(c.undistort_track(good))
        self.assertIsNone(c.undistort_track(mixed))

    def test_partial_retention_keeps_only_valid_points(self):
        c = self.cal
        mixed = [[c.cx, c.cy], [960, 540], [700, 700], [0, 0]]
        kept = c.undistort_track(mixed, min_fraction=0.5)
        self.assertEqual(len(kept), 3)
        self.assertTrue(np.isfinite(kept).all())

    def test_rays_are_unit_length(self):
        r = self.cal.ray([[1227, 169], [960, 540], [0, 0]])
        np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
