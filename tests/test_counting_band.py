"""
Backward-compatibility gate and unit tests for the counting band.

The gate is test_band_off_is_inert: with the band off, the live engine must produce
the seven counting summary keys byte-identically to the frozen pre-band baseline in
tests/baseline/. Nothing downstream of counting is allowed to move until it passes.
"""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _stub_missing_dependencies():
    """
    The counting path imports Detection and app_logger, which pull in torch, cv2 and
    PySide6. None of those participate in counting arithmetic. Where they are absent,
    substitute the two src-level modules directly rather than faking three large
    third-party packages. Where they are present, the real modules are used untouched.
    """
    try:
        import src.core.inference_engine  # noqa: F401
    except Exception:
        mod = types.ModuleType("src.core.inference_engine")

        class Detection:
            def __init__(self, box, class_id, class_name, confidence, track_id=None):
                self.box = [float(b) for b in box]
                self.class_id = int(class_id)
                self.class_name = str(class_name)
                self.confidence = float(confidence)
                self.track_id = track_id

        class CUDAOutOfMemoryError(Exception):
            pass

        mod.Detection = Detection
        mod.CUDAOutOfMemoryError = CUDAOutOfMemoryError
        sys.modules["src.core.inference_engine"] = mod

    try:
        import src.utils.logger  # noqa: F401
    except Exception:
        mod = types.ModuleType("src.utils.logger")

        class _NullLogger:
            def __getattr__(self, _name):
                return lambda *a, **k: None

        mod.app_logger = _NullLogger()
        mod.setup_logger = lambda *a, **k: mod.app_logger
        sys.modules["src.utils.logger"] = mod


_stub_missing_dependencies()

from src.core.inference_engine import Detection  # noqa: E402
from src.core import count_decision  # noqa: E402
from src.core.counting_band import (  # noqa: E402
    DIRECTION_FORWARD, DIRECTION_REVERSE, FACE_ENTRY, FACE_EXIT, CountingBand,
)
from src.core.counting_engine import CountingEngine, CountingLine  # noqa: E402
from src.core.duration_baseline import DurationBaselineRegistry  # noqa: E402
from src.core.tracker_engine import TrackerEngine  # noqa: E402
from tests.baseline import counting_engine_pre_band as baseline  # noqa: E402


# --- shared scenario ------------------------------------------------------------
LINE_P1 = (0.0, 300.0)
LINE_P2 = (600.0, 300.0)

# The seven keys VideoWorker.run assembles from counting and every downstream
# report, export and accuracy consumer reads.
SUMMARY_KEYS = (
    "line_summary", "line_class_counts", "forward_class_counts",
    "reverse_class_counts", "total_line_crossings", "total_forward_crossings",
    "total_reverse_crossings",
)


def build_counting_summary(lines):
    """Replicates the summary assembly in video_manager.VideoWorker.run:246-285."""
    line_summary = []
    line_class_counts = {}
    forward_class_counts = {}
    reverse_class_counts = {}
    total_line_crossings = 0
    total_forward_crossings = 0
    total_reverse_crossings = 0

    for line in lines:
        total_line_crossings += line.total_count
        total_forward_crossings += line.forward_count
        total_reverse_crossings += line.reverse_count
        line_summary.append({
            "name": line.name,
            "direction": line.direction,
            "total_count": line.total_count,
            "forward_count": line.forward_count,
            "reverse_count": line.reverse_count,
            "class_counts": dict(line.class_counts),
            "forward_class_counts": dict(line.forward_class_counts),
            "reverse_class_counts": dict(line.reverse_class_counts),
        })
        for cls_name, cnt in line.class_counts.items():
            line_class_counts[cls_name] = line_class_counts.get(cls_name, 0) + cnt
        for cls_name, cnt in line.forward_class_counts.items():
            forward_class_counts[cls_name] = forward_class_counts.get(cls_name, 0) + cnt
        for cls_name, cnt in line.reverse_class_counts.items():
            reverse_class_counts[cls_name] = reverse_class_counts.get(cls_name, 0) + cnt

    return {
        "line_summary": line_summary,
        "line_class_counts": line_class_counts,
        "forward_class_counts": forward_class_counts,
        "reverse_class_counts": reverse_class_counts,
        "total_line_crossings": total_line_crossings,
        "total_forward_crossings": total_forward_crossings,
        "total_reverse_crossings": total_reverse_crossings,
    }


def synthetic_traffic():
    """
    Frames of detections covering the cases that separate the two paths:
    clean crossings both ways, a vehicle that jitters back and forth across the
    line, one that stops short, and one that turns back before reaching it.

    Returns a list of per-frame lists of raw (untracked) Detection objects.
    """
    frames = [[] for _ in range(60)]

    def vehicle(x, y_start, dy, cls, first_frame, n_frames, jitter=()):
        for k in range(n_frames):
            f = first_frame + k
            if f >= len(frames):
                break
            y = y_start + dy * k
            if k < len(jitter):
                y += jitter[k]
            frames[f].append(Detection([x - 15, y - 20, x + 15, y + 20], 0, cls, 0.9))

    # Clean forward crossings (downward = +n, forward).
    vehicle(60, 200.0, 12.0, "Sedan", 0, 22)
    vehicle(140, 180.0, 14.0, "Bus", 2, 22)
    # Clean reverse crossing (upward).
    vehicle(230, 420.0, -13.0, "Truck", 1, 22)
    # Jitters across the line: lands on it repeatedly before committing.
    vehicle(320, 250.0, 6.0, "SUV", 0, 30,
            jitter=(0, 0, 0, 0, 0, 0, 0, 12, -14, 13, -12, 14, 0, 0, 0))
    # Approaches and stops short of the line.
    vehicle(410, 200.0, 6.0, "Hatchback", 0, 14)
    # Approaches then turns back without crossing.
    vehicle(500, 220.0, 10.0, "Two-wheeler", 0, 7)
    vehicle(500, 280.0, -10.0, "Two-wheeler", 7, 8)
    return frames


def run_engine(engine_module, band_half_width=None, frames=None, direction="both"):
    """Drive one engine implementation over the scenario with a real tracker."""
    tracker = TrackerEngine()
    engine = engine_module.CountingEngine()
    kwargs = {}
    if band_half_width is not None and engine_module is not baseline:
        kwargs["band_half_width"] = band_half_width
    line = engine_module.CountingLine("L1", LINE_P1, LINE_P2, direction=direction, **kwargs)
    engine.add_line(line)

    for frame_index, dets in enumerate(frames or synthetic_traffic(), start=1):
        tracked = tracker.update([
            Detection(d.box, d.class_id, d.class_name, d.confidence) for d in dets
        ])
        if engine_module is baseline:
            engine.update(tracked, tracker.get_trails())
        else:
            engine.update(tracked, tracker.get_trails(),
                          frame_index=frame_index, timestamp=frame_index / 30.0)

    if engine_module is not baseline:
        engine.finalise()
    return engine, line


class TestBandOffIsInert(unittest.TestCase):
    """The gate. Nothing downstream moves until this passes."""

    def test_band_off_is_inert(self):
        frames = synthetic_traffic()
        _, base_line = run_engine(baseline, frames=frames)
        _, live_line = run_engine(__import__(
            "src.core.counting_engine", fromlist=["x"]), frames=frames)

        base_summary = build_counting_summary([base_line])
        live_summary = build_counting_summary([live_line])

        for key in SUMMARY_KEYS:
            self.assertEqual(base_summary[key], live_summary[key],
                             f"summary key '{key}' diverged with the band off")
        self.assertEqual(base_summary, live_summary)
        # The scenario must actually count something, or the comparison is vacuous.
        self.assertGreater(base_summary["total_line_crossings"], 0)

    def test_band_off_inert_for_each_direction_mode(self):
        import src.core.counting_engine as live
        frames = synthetic_traffic()
        for direction in ("both", "forward", "reverse"):
            _, base_line = run_engine(baseline, frames=frames, direction=direction)
            _, live_line = run_engine(live, frames=frames, direction=direction)
            self.assertEqual(build_counting_summary([base_line]),
                             build_counting_summary([live_line]),
                             f"diverged with band off, direction={direction}")

    def test_zero_half_width_delegates_to_line(self):
        import src.core.counting_engine as live
        frames = synthetic_traffic()
        _, base_line = run_engine(baseline, frames=frames)
        _, zero_line = run_engine(live, band_half_width=0.0, frames=frames)
        self.assertIsNone(zero_line.band, "h=0 must delegate to the line path")
        self.assertEqual(build_counting_summary([base_line]),
                         build_counting_summary([zero_line]))

    def test_existing_constructor_signature_unchanged(self):
        """Every existing call site passes four positional args and must be unaffected."""
        line = CountingLine("L", (0, 0), (10, 0), "both")
        self.assertIsNone(line.band)
        self.assertEqual(line.total_count, 0)


class TestSmallBandConvergesOnLine(unittest.TestCase):
    """
    h = 0 gives exactness by bypassing the band arithmetic entirely, which means the
    two paths are never compared. These tests compare them.

    A thin band is NOT the right way to do that, for a reason worth stating plainly:
    the line path tests whether the SEGMENT between two consecutive track points
    crosses the line, so it catches a crossing that happens between samples. The band
    tests whether a SAMPLED POINT lies inside the band. A band thinner than the
    per-frame displacement is therefore jumped straight over and the vehicle is never
    evidenced at all -- see test_band_thinner_than_step_is_jumped below.

    So convergence is checked at a band comfortably wider than the per-frame step,
    with the threshold at the centre line, which is what the line path tests for.
    """

    # Fastest vehicle in the scenario moves 14 px/frame; 20 px half-width gives a
    # 40 px band, ~3 samples deep at that speed.
    CONVERGENT_HALF_WIDTH = 20.0

    def _run_pair(self, half_width, threshold):
        import src.core.counting_engine as live
        frames = synthetic_traffic()
        original = count_decision.TRAVERSAL_THRESHOLD
        count_decision.TRAVERSAL_THRESHOLD = threshold
        try:
            _, base_line = run_engine(baseline, frames=frames)
            _, band_line = run_engine(live, band_half_width=half_width, frames=frames)
        finally:
            count_decision.TRAVERSAL_THRESHOLD = original
        return base_line, band_line

    def test_band_matches_line_counts_at_centre_threshold(self):
        base_line, band_line = self._run_pair(self.CONVERGENT_HALF_WIDTH, 0.5)
        self.assertIsNotNone(band_line.band)
        self.assertEqual(base_line.total_count, band_line.total_count,
                         f"band {band_line.total_count} vs line {base_line.total_count}")
        self.assertEqual(base_line.forward_count, band_line.forward_count)
        self.assertEqual(base_line.reverse_count, band_line.reverse_count)
        self.assertEqual(dict(base_line.class_counts), dict(band_line.class_counts))

    def test_band_thinner_than_step_is_jumped(self):
        """
        Documents the constraint on h rather than hiding it: a band thinner than the
        per-frame displacement silently under-counts, because vehicles never land
        inside it. h must be chosen well above the fastest per-frame step at the site.
        """
        _, thin = self._run_pair(1.0, 0.5)
        _, wide = self._run_pair(self.CONVERGENT_HALF_WIDTH, 0.5)
        self.assertLess(thin.total_count, wide.total_count)
        self.assertLess(len(thin.band.evidence_records()),
                        len(wide.band.evidence_records()),
                        "a sub-step band should evidence fewer tracks, not merely count fewer")


class TestBandGeometry(unittest.TestCase):

    def setUp(self):
        self.band = CountingBand(LINE_P1, LINE_P2, half_width=20.0, name="B")

    def test_normal_matches_forward_side_of_line(self):
        # Forward is the side line_side() calls positive, which for this left-to-right
        # line is downward in image coordinates.
        self.assertGreater(self.band.signed_offset((300.0, 320.0)), 0.0)
        self.assertLess(self.band.signed_offset((300.0, 280.0)), 0.0)

    def test_progress_runs_entry_to_exit_in_locked_direction(self):
        h = self.band.half_width
        self.assertAlmostEqual(self.band.progress_for(-h, DIRECTION_FORWARD), 0.0)
        self.assertAlmostEqual(self.band.progress_for(0.0, DIRECTION_FORWARD), 0.5)
        self.assertAlmostEqual(self.band.progress_for(h, DIRECTION_FORWARD), 1.0)
        # Reverse travel mirrors it.
        self.assertAlmostEqual(self.band.progress_for(h, DIRECTION_REVERSE), 0.0)
        self.assertAlmostEqual(self.band.progress_for(-h, DIRECTION_REVERSE), 1.0)

    def test_progress_is_clamped(self):
        self.assertEqual(self.band.progress_for(999.0, DIRECTION_FORWARD), 1.0)
        self.assertEqual(self.band.progress_for(-999.0, DIRECTION_FORWARD), 0.0)

    def test_band_bounded_by_line_extent(self):
        self.assertTrue(self.band.is_inside((300.0, 305.0)))
        self.assertFalse(self.band.is_inside((900.0, 305.0)))
        self.assertFalse(self.band.is_inside((-50.0, 305.0)))


class TestMonotonicProgress(unittest.TestCase):
    """Jitter that reduces instantaneous progress must never reduce max_progress."""

    def test_max_progress_never_decreases(self):
        band = CountingBand(LINE_P1, LINE_P2, half_width=50.0, name="B")
        # Offsets chosen to give progress 0.40 -> 0.10 -> 0.60 -> 1.00
        offsets = [-60.0, -10.0, -40.0, 10.0, 50.0]
        seen = []
        for f, d in enumerate(offsets, start=1):
            y = 300.0 + d
            det = Detection([295, y - 10, 305, y + 10], 0, "Sedan", 0.9)
            det.track_id = 7
            band.update([det], {7: [(300.0, 300.0 + offsets[max(0, f - 2)]), (300.0, y)]},
                        frame_index=f, timestamp=f / 30.0)
            ev = band.evidence.get(7)
            if ev:
                seen.append(round(ev.max_progress, 2))
        self.assertEqual(seen, sorted(seen), f"max_progress decreased: {seen}")
        self.assertAlmostEqual(band.evidence[7].max_progress, 1.0)
        self.assertAlmostEqual(band.evidence[7].final_progress, 1.0)


class TestDurationBaseline(unittest.TestCase):

    def test_no_lane_disables_the_check(self):
        reg = DurationBaselineRegistry()
        stats = reg.judge(None, DIRECTION_FORWARD, 5)
        self.assertFalse(stats.check_active)
        self.assertEqual(stats.inactive_reason, count_decision.REASON_NO_LANE)

    def test_no_lane_reason_distinct_from_small_window(self):
        reg = DurationBaselineRegistry()
        self.assertEqual(reg.judge(None, 1, 5).inactive_reason,
                         count_decision.REASON_NO_LANE)
        self.assertEqual(reg.judge(3, 1, 5).inactive_reason,
                         count_decision.REASON_WINDOW_TOO_SMALL)

    def test_no_lane_durations_are_not_accumulated(self):
        reg = DurationBaselineRegistry()
        for _ in range(40):
            reg.record(None, DIRECTION_FORWARD, 100)
        self.assertEqual(reg.bucket_sizes(), {})

    def test_window_must_be_populated_before_judging(self):
        reg = DurationBaselineRegistry()
        for i in range(14):
            reg.record(1, DIRECTION_FORWARD, 100 + (i % 5))
        self.assertFalse(reg.judge(1, DIRECTION_FORWARD, 2).check_active)
        reg.record(1, DIRECTION_FORWARD, 102)
        self.assertTrue(reg.judge(1, DIRECTION_FORWARD, 2).check_active)

    def test_check_is_one_sided(self):
        reg = DurationBaselineRegistry()
        for i in range(20):
            reg.record(1, DIRECTION_FORWARD, 100 + (i % 5))
        short = reg.judge(1, DIRECTION_FORWARD, 5)
        long_ = reg.judge(1, DIRECTION_FORWARD, 5000)
        self.assertLess(short.z, -count_decision.DURATION_Z)
        self.assertGreater(long_.z, 0.0)
        # A long track is never evidence against a count.
        self.assertEqual(count_decision.decide(
            _Ev(max_progress=1.0, duration_check_active=True, duration_z=long_.z)).verdict,
            count_decision.COUNT)

    def test_buckets_do_not_pool_across_lane_or_direction(self):
        reg = DurationBaselineRegistry()
        for _ in range(20):
            reg.record(1, DIRECTION_FORWARD, 100)
        self.assertFalse(reg.judge(1, DIRECTION_REVERSE, 100).check_active)
        self.assertFalse(reg.judge(2, DIRECTION_FORWARD, 100).check_active)


class _Ev:
    def __init__(self, **kw):
        self.max_progress = 0.0
        self.duration_check_active = False
        self.duration_z = None
        self.direction_cleanliness = None
        self.entered_mid_band = False
        self.duration_inactive_reason = None
        for k, v in kw.items():
            setattr(self, k, v)


class TestDecision(unittest.TestCase):

    def test_three_way_verdicts(self):
        self.assertEqual(count_decision.decide(_Ev(max_progress=0.5)).verdict,
                         count_decision.REJECT)
        self.assertEqual(count_decision.decide(
            _Ev(max_progress=0.95, duration_check_active=True, duration_z=-9.0)).verdict,
            count_decision.UNCERTAIN)
        self.assertEqual(count_decision.decide(_Ev(max_progress=0.95)).verdict,
                         count_decision.COUNT)

    def test_reasons_are_populated(self):
        self.assertIn(count_decision.REASON_NOT_TRAVERSED,
                      count_decision.decide(_Ev(max_progress=0.1)).reasons)
        self.assertIn(count_decision.REASON_SHORT_TRACK, count_decision.decide(
            _Ev(max_progress=1.0, duration_check_active=True, duration_z=-5.0)).reasons)
        self.assertIn(count_decision.REASON_NO_LANE, count_decision.decide(
            _Ev(max_progress=1.0, duration_inactive_reason=count_decision.REASON_NO_LANE)).reasons)

    def test_below_average_is_not_a_signal(self):
        """Normal variation is normal. Only extreme deviation flags."""
        for z in (-0.5, -1.0, -2.0, -3.0, -3.4):
            self.assertEqual(count_decision.decide(
                _Ev(max_progress=1.0, duration_check_active=True, duration_z=z)).verdict,
                count_decision.COUNT, f"z={z} should not be a signal")

    def test_score_in_range_and_ordered(self):
        weak = count_decision.decide(_Ev(max_progress=0.2, direction_cleanliness=0.1))
        strong = count_decision.decide(_Ev(max_progress=1.0, direction_cleanliness=1.0))
        for r in (weak, strong):
            self.assertGreaterEqual(r.score, 0.0)
            self.assertLessEqual(r.score, 1.0)
        self.assertLess(weak.score, strong.score)


class TestReconciliation(unittest.TestCase):

    def test_withdrawn_count_cannot_drive_a_counter_negative(self):
        line = CountingLine("L", LINE_P1, LINE_P2, "both", band_half_width=20.0)
        with self.assertRaises(ValueError):
            line._apply_count(DIRECTION_FORWARD, "Sedan", -1)

    def test_counts_move_on_provisional_then_withdraw(self):
        line = CountingLine("L", LINE_P1, LINE_P2, "both", band_half_width=20.0)
        line._apply_count(DIRECTION_FORWARD, "Sedan", +1)
        self.assertEqual(line.forward_count, 1)
        self.assertEqual(line.class_counts["Sedan"], 1)
        line._apply_count(DIRECTION_FORWARD, "Sedan", -1)
        self.assertEqual(line.forward_count, 0)
        self.assertEqual(line.class_counts["Sedan"], 0)


class TestEvidenceRecord(unittest.TestCase):

    def test_mid_band_entry_is_recorded_not_normalised(self):
        band = CountingBand(LINE_P1, LINE_P2, half_width=40.0, name="B")
        det = Detection([295, 295, 305, 315], 0, "Sedan", 0.9)
        det.track_id = 3
        # First ever observation is already inside the band: no pre-entry window.
        band.update([det], {3: [(300.0, 302.0), (300.0, 305.0)]}, frame_index=1, timestamp=0.0)
        ev = band.evidence[3]
        self.assertTrue(ev.entered_mid_band)
        self.assertEqual(ev.pre_entry_frames, 0)

    def test_sliver_samples_carry_full_boxes(self):
        band = CountingBand(LINE_P1, LINE_P2, half_width=40.0, name="B")
        for f, y in enumerate([250.0, 270.0, 299.0, 301.0, 330.0, 360.0], start=1):
            det = Detection([290, y - 10, 310, y + 10], 0, "Truck", 0.9)
            det.track_id = 5
            prev = 250.0 if f == 1 else None
            band.update([det], {5: [(300.0, prev if prev else y - 20), (300.0, y)]},
                        frame_index=f, timestamp=f / 30.0)
        ev = band.evidence[5]
        self.assertGreater(ev.sliver_sample_count, 0)
        for s in ev.sliver_samples:
            self.assertEqual(len(s.box), 4)
            self.assertLessEqual(abs(s.progress - 0.5), band.sliver_half_width + 1e-9)

    def test_exit_face_recorded(self):
        band = CountingBand(LINE_P1, LINE_P2, half_width=20.0, name="B")
        ys = [260.0, 275.0, 290.0, 300.0, 310.0, 340.0]
        for f, y in enumerate(ys, start=1):
            det = Detection([290, y - 10, 310, y + 10], 0, "Sedan", 0.9)
            det.track_id = 9
            band.update([det], {9: [(300.0, ys[max(0, f - 2)]), (300.0, y)]},
                        frame_index=f, timestamp=f / 30.0)
        ev = band.evidence[9]
        self.assertEqual(ev.locked_direction, DIRECTION_FORWARD)
        self.assertEqual(ev.exit_face, FACE_EXIT)
        self.assertIsNotNone(ev.exit_frame)

    def test_record_serialises_flat(self):
        band = CountingBand(LINE_P1, LINE_P2, half_width=20.0, name="B")
        det = Detection([290, 295, 310, 315], 0, "Bus", 0.9)
        det.track_id = 11
        band.update([det], {11: [(300.0, 280.0), (300.0, 305.0)]}, frame_index=1, timestamp=0.0)
        row = band.evidence[11].to_dict()
        for field in ("track_id", "lane_id", "max_progress", "final_progress",
                      "exit_face", "frames_in_band", "sliver_sample_count",
                      "duration_frames", "duration_z", "duration_check_active",
                      "verdict", "score", "reasons"):
            self.assertIn(field, row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
