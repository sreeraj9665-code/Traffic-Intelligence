"""
Tests for the local two-wheeler scale reference and the LCV/UCV, HCV/MAV split.

The invariant that matters most is the accounting one: the subclass rows must
always sum back to the detector class count. A split that quietly loses or
invents vehicles is worse than no split, because every downstream total is built
on those numbers.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core import rbml_classification as RBML  # noqa: E402
from src.core import subclassification as SUB  # noqa: E402
from src.core import vehicle_scale as VS  # noqa: E402

FRAME = (1920, 1080)


def box(cx, cy, w, h=40.0):
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


def probe_field(px_per_metre=50.0, n=40, cls=VS.PROBE_CLASS, start_id=1000,
                xlim=(0.0, 1.0), ylim=(0.0, 1.0)):
    """
    A grid of probe observations covering part of the frame at a uniform scale.

    One observation per track, deliberately: the estimator requires its k
    nearest references to come from several DISTINCT tracks, so a fixture that
    stacked repeats on a few points would be rejected for sparsity and would be
    testing the wrong thing. Real footage gives the same effect naturally,
    because a two-wheeler's observations are spread along its path rather than
    piled on one spot.

    `xlim` / `ylim` are fractions of the frame, for building fields that cover
    only part of it. The default grid is dense enough that the median
    reference distance clears subclassification's MAX_REF_DISTANCE_FRAC gate;
    real footage is denser still (25k probe observations on a 6-minute clip
    against 1.6k here), so the fixture is the conservative case.
    """
    rows, tid = [], start_id
    w = VS.PROBE_LENGTH_M * px_per_metre
    for ix in range(n):
        for iy in range(n):
            fx = xlim[0] + (ix + 0.5) * (xlim[1] - xlim[0]) / n
            fy = ylim[0] + (iy + 0.5) * (ylim[1] - ylim[0]) / n
            rows.append({"frame_index": 0, "timestamp": 0.0, "track_id": tid,
                         "class_name": cls,
                         "box": box(fx * FRAME[0], fy * FRAME[1], w)})
            tid += 1
    return rows


def target(track_id, cls, length_m, px_per_metre=50.0, cx=960.0, cy=540.0, n=8):
    return [{"frame_index": f, "timestamp": f / 30.0, "track_id": track_id,
             "class_name": cls, "box": box(cx, cy, length_m * px_per_metre)}
            for f in range(n)]


class TestScaleReference(unittest.TestCase):
    def test_recovers_a_known_uniform_scale(self):
        ref = VS.LocalScaleReference(probe_field(50.0), FRAME)
        self.assertTrue(ref.usable)
        est = ref.scale_at(960, 540)
        self.assertTrue(est.ok, est.reason)
        self.assertAlmostEqual(est.px_per_metre, 50.0, delta=0.5)

    def test_scale_is_local_not_global(self):
        """Two halves at different scales must not contaminate each other."""
        rows = (probe_field(30.0, start_id=1000, xlim=(0.0, 0.5))
                + probe_field(90.0, start_id=5000, xlim=(0.5, 1.0)))
        ref = VS.LocalScaleReference(rows, FRAME)
        self.assertAlmostEqual(ref.scale_at(200, 540).px_per_metre, 30.0, delta=4.0)
        self.assertAlmostEqual(ref.scale_at(1700, 540).px_per_metre, 90.0, delta=12.0)

    def test_sparse_neighbourhood_is_refused(self):
        """Too few distinct tracks means no answer, not a shaky answer."""
        rows = [{"frame_index": f, "timestamp": 0.0, "track_id": 1,
                 "class_name": VS.PROBE_CLASS, "box": box(300, 300, 100)}
                for f in range(50)]
        ref = VS.LocalScaleReference(rows, FRAME)
        est = ref.scale_at(300, 300)
        self.assertFalse(est.ok)
        self.assertEqual(est.reason, "too_few_distinct_tracks")

    def test_distant_neighbourhood_is_refused(self):
        """Probes on the left of the frame say nothing about the right of it."""
        ref = VS.LocalScaleReference(probe_field(50.0, xlim=(0.0, 0.35)), FRAME)
        self.assertTrue(ref.scale_at(FRAME[0] * 0.2, FRAME[1] / 2).ok)
        far = ref.scale_at(FRAME[0] - 1, FRAME[1] / 2)
        self.assertFalse(far.ok)
        self.assertEqual(far.reason, "no_reference_within_radius")

    def test_only_two_wheelers_are_probes(self):
        """Phase 0 rejected a second probe class; a different class is ignored."""
        ref = VS.LocalScaleReference(probe_field(50.0, cls="Three-wheeler"), FRAME)
        self.assertFalse(ref.usable)
        self.assertEqual(ref.n_probe_observations, 0)

    def test_clipped_boxes_are_excluded(self):
        rows = probe_field(50.0)
        edge = [{"frame_index": 0, "timestamp": 0.0, "track_id": 90000 + i,
                 "class_name": VS.PROBE_CLASS, "box": [0.0, 500.0, 400.0, 540.0]}
                for i in range(20)]
        a = VS.LocalScaleReference(rows, FRAME).n_probe_observations
        b = VS.LocalScaleReference(rows + edge, FRAME).n_probe_observations
        self.assertEqual(a, b)

    def test_batch_matches_single_point(self):
        ref = VS.LocalScaleReference(probe_field(50.0), FRAME)
        pts = np.array([[300.0, 300.0], [960.0, 540.0], [1500.0, 800.0]])
        batch = ref.scale_at_many(pts)
        for p, b in zip(pts, batch):
            s = ref.scale_at(p[0], p[1])
            self.assertEqual(s.ok, b.ok)
            self.assertAlmostEqual(s.px_per_metre, b.px_per_metre, places=6)


class TestMeasurement(unittest.TestCase):
    def setUp(self):
        self.probe = probe_field(50.0)
        self.ref = VS.LocalScaleReference(self.probe, FRAME)

    def test_measures_a_known_length(self):
        rows = self.probe + target(1, "Truck", 8.0)
        m = VS.measure_tracks(rows, self.ref, classes=["Truck"])
        self.assertTrue(m[1].ok, m[1].reason)
        self.assertAlmostEqual(m[1].length_m, 8.0, delta=0.2)

    def test_longer_box_measures_longer(self):
        """Monotonicity is the property the thresholds actually rely on."""
        rows = self.probe + target(1, "Truck", 5.0) + target(2, "Truck", 9.0)
        m = VS.measure_tracks(rows, self.ref, classes=["Truck"])
        self.assertLess(m[1].length_m, m[2].length_m)

    def test_same_vehicle_measures_the_same_at_any_scale(self):
        """
        A 7 m vehicle is 7 m near the camera and 7 m far away.

        This is the depth-invariance property the whole approach rests on, and
        the one a global or row-pooled reference would fail.
        """
        rows = (probe_field(25.0, start_id=1000, ylim=(0.0, 0.5))
                + probe_field(75.0, start_id=5000, ylim=(0.5, 1.0)))
        ref = VS.LocalScaleReference(rows, FRAME)
        rows = rows + target(1, "Truck", 7.0, px_per_metre=25.0, cy=200.0) \
                    + target(2, "Truck", 7.0, px_per_metre=75.0, cy=900.0)
        m = VS.measure_tracks(rows, ref, classes=["Truck"])
        self.assertTrue(m[1].ok and m[2].ok)
        self.assertAlmostEqual(m[1].length_m, m[2].length_m, delta=1.0)

    def test_too_few_samples_is_not_measured(self):
        rows = self.probe + target(1, "Truck", 8.0, n=2)
        m = VS.measure_tracks(rows, self.ref, classes=["Truck"])
        self.assertFalse(m[1].ok)
        self.assertEqual(m[1].reason, "too_few_referenced_samples")


class TestSubclassSplit(unittest.TestCase):
    def setUp(self):
        self.probe = probe_field(50.0)

    def _run(self, targets):
        return SUB.run(self.probe + targets, FRAME)

    def test_ucv_is_the_smaller_vehicle(self):
        """
        Operator definition: UCV < 6 m, LCV >= 6 m.

        The direction is the reverse of the order the categories are normally
        listed in, and it was implemented backwards once. This test exists so it
        cannot happen again silently.
        """
        thr = SUB.LCV_UCV_THRESHOLD_M
        out = self._run(target(1, "LCV", thr - 1.0) + target(2, "LCV", thr + 1.0))
        self.assertEqual(out["by_track"][1], "UCV")
        self.assertEqual(out["by_track"][2], "LCV")

    def test_at_threshold_is_the_larger_class(self):
        """6 m exactly is LCV, not UCV: the boundary is >=, not >."""
        out = self._run(target(1, "LCV", SUB.LCV_UCV_THRESHOLD_M))
        self.assertEqual(out["by_track"][1], "LCV")

    def test_thresholds_match_the_operator_definition(self):
        self.assertEqual(SUB.LCV_UCV_THRESHOLD_M, 6.0)
        self.assertEqual(SUB.HCV_MAV_THRESHOLD_M, 12.0)
        self.assertEqual(SUB.SUBCLASS_RULES["LCV"][:2], ("UCV", "LCV"))
        self.assertEqual(SUB.SUBCLASS_RULES["Truck"][:2], ("HCV", "MAV"))

    def test_truck_splits_into_hcv_and_mav(self):
        thr = SUB.HCV_MAV_THRESHOLD_M
        out = self._run(target(1, "Truck", thr - 2.0) + target(2, "Truck", thr + 2.0))
        self.assertEqual(out["by_track"][1], "HCV")
        self.assertEqual(out["by_track"][2], "MAV")

    def test_other_classes_are_untouched(self):
        out = self._run(target(1, "Bus", 11.0) + target(2, "SUV", 4.5))
        self.assertEqual(out["by_track"], {})

    def test_unmeasurable_vehicle_is_not_guessed(self):
        """No reference nearby -> no label, and it lands in `unmeasured`."""
        lonely = [{"frame_index": f, "timestamp": 0.0, "track_id": 7,
                   "class_name": "Truck", "box": box(960, 540, 400)}
                  for f in range(8)]
        out = SUB.run(lonely, FRAME)
        self.assertEqual(out["by_track"], {})
        self.assertFalse(out["stats"]["usable"])

    def test_stats_report_coverage(self):
        out = self._run(target(1, "Truck", 8.0) + target(2, "LCV", 4.0))
        st = out["stats"]
        self.assertEqual(st["tracks_considered"], 2)
        self.assertEqual(st["tracks_measured"], 2)
        self.assertEqual(st["coverage_pct"], 100.0)
        self.assertEqual(st["probe_class"], "Two-wheeler")


class TestRbmlAccounting(unittest.TestCase):
    """The subclass rows must always sum back to the detector class count."""

    def test_rows_sum_to_detector_counts(self):
        cc = {"LCV": 17, "Truck": 25, "Two-wheeler": 100}
        agg = RBML.aggregate(cc, {"LCV": {"LCV": 12, "UCV": 3},
                                  "Truck": {"HCV": 20, "MAV": 1}})
        self.assertEqual(agg["LCV"] + agg["UCV"] + agg[RBML.C_LCV_UNMEASURED], 17)
        self.assertEqual(agg["HCV"] + agg["MAV"] + agg[RBML.C_TRUCK_UNMEASURED], 25)

    def test_without_subclasses_everything_is_unmeasured(self):
        agg = RBML.aggregate({"LCV": 5, "Truck": 9})
        self.assertEqual(agg[RBML.C_LCV_UNMEASURED], 5)
        self.assertEqual(agg[RBML.C_TRUCK_UNMEASURED], 9)
        self.assertEqual(agg["LCV"] + agg["UCV"] + agg["HCV"] + agg["MAV"], 0)

    def test_overclaiming_subclasses_cannot_inflate_a_total(self):
        agg = RBML.aggregate({"LCV": 2}, {"LCV": {"LCV": 9, "UCV": 9}})
        self.assertEqual(agg["LCV"] + agg["UCV"] + agg[RBML.C_LCV_UNMEASURED], 2)

    def test_group_totals_are_unchanged_by_splitting(self):
        cc = {"LCV": 17, "Truck": 25, "Two-wheeler": 100, "bicycle": 4}
        a = RBML.group_totals(cc)
        self.assertEqual(a["Total"], 142)
        self.assertEqual(RBML.excluded_total(cc), 4)

    def test_category_for_uses_the_measured_label(self):
        self.assertEqual(RBML.category_for("Truck", "MAV"), "MAV")
        self.assertEqual(RBML.category_for("Truck", None), RBML.C_TRUCK_UNMEASURED)
        self.assertEqual(RBML.category_for("Truck", "nonsense"), RBML.C_TRUCK_UNMEASURED)
        self.assertIsNone(RBML.category_for("bicycle"))

    def test_footnotes_carry_threshold_provenance(self):
        notes = " ".join(RBML.footnotes({"lcv_ucv_threshold_m": 6.0,
                                         "hcv_mav_threshold_m": 12.0,
                                         "probe_class": "Two-wheeler",
                                         "probe_length_m": 2.0}))
        self.assertIn("MEASURED metres", notes)
        self.assertIn("multi-axle", notes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
