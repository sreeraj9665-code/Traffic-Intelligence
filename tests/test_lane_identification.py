import sys
import os
import unittest
import numpy as np
import tempfile
import json
import cv2
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.lane_identification.trajectory_processor import TrajectoryProcessor, RawTrackTrajectory, QualifiedTrack
from src.lane_identification.occupancy_accumulator import OccupancyAccumulator, OccupancyResult
from src.lane_identification.corridor_detector import CorridorDetector, DetectedCorridor
from src.lane_identification.lane_geometry import LaneGeometryEngine, LaneGeometry
from src.lane_identification.lane_validator import LaneValidator, ValidatedLane
from src.lane_identification.lane_detector import LaneDetector


def _generate_synthetic_track(
    track_id: int,
    class_name: str,
    x_start: float,
    y_start: float,
    x_end: float,
    y_end: float,
    num_points: int = 30,
    noise_std: float = 2.0,
    curvature_offset: float = 0.0,
    conf_mean: float = 0.85,
    box_w: float = 40.0,
    box_h: float = 70.0
) -> List[Dict[str, Any]]:
    """Generates synthetic detection logs for a single vehicle track with bounding box center (cx, cy)."""
    t = np.linspace(0.0, 1.0, num_points)
    # Parametric line or curve
    x_line = x_start + t * (x_end - x_start)
    y_line = y_start + t * (y_end - y_start)

    # Add curvature perpendicular to progression if requested
    if abs(curvature_offset) > 1e-3:
        arc = np.sin(t * np.pi) * curvature_offset
        dx = x_end - x_start
        dy = y_end - y_start
        L = np.hypot(dx, dy) + 1e-6
        nx = -dy / L
        ny = dx / L
        x_line += nx * arc
        y_line += ny * arc

    # Add Gaussian noise
    x_noisy = x_line + np.random.normal(0, noise_std, num_points)
    y_noisy = y_line + np.random.normal(0, noise_std, num_points)

    logs = []
    for i in range(num_points):
        cx = float(x_noisy[i])
        cy = float(y_noisy[i])
        # Bounding box centered at (cx, cy)
        box = [cx - box_w / 2.0, cy - box_h / 2.0, cx + box_w / 2.0, cy + box_h / 2.0]
        conf = float(np.clip(np.random.normal(conf_mean, 0.05), 0.1, 0.99))
        logs.append({
            "frame_index": i * 2,  # every 2 frames
            "track_id": track_id,
            "class_name": class_name,
            "confidence": conf,
            "box": box,
            "timestamp": i * 2 / 30.0
        })
    return logs


class TestAutomaticLaneIdentification(unittest.TestCase):
    """
    Comprehensive Falsification / Failure Test Suite for Automatic Lane Identification
    using Bounding-Box Spatial Occupancy.
    Covers Scenarios A through J as specified in the requirements.
    """

    def setUp(self):
        np.random.seed(42)
        self.detector = LaneDetector({"lane_method": "spatial_occupancy"})

    def test_scenario_a_one_lane(self):
        """Scenario A: 100 vehicles following one single corridor -> Exactly 1 lane discovered."""
        logs = []
        for i in range(1, 101):
            # Centerline around x=960, flowing downwards from y=100 to y=950
            x_offset = np.random.normal(0, 8.0)
            logs.extend(_generate_synthetic_track(
                track_id=i,
                class_name="Sedan" if i % 2 == 0 else "Hatchback",
                x_start=960.0 + x_offset,
                y_start=100.0,
                x_end=960.0 + x_offset,
                y_end=950.0,
                num_points=30
            ))

        lanes = self.detector.detect_lanes(logs, video_id="scenario_a")
        self.assertEqual(len(lanes), 1, f"Expected exactly 1 lane, got {len(lanes)}")
        lane = lanes[0]
        self.assertEqual(lane.lane_id, 1)
        self.assertEqual(lane.trajectory_count, 100)
        self.assertGreaterEqual(lane.confidence, 0.80)
        self.assertAlmostEqual(lane.geometry.centerline[0][0], 960.0, delta=25.0)
        # Verify diagnostics
        occ_diag = self.detector.last_diagnostics.get("occupancy", {})
        self.assertEqual(occ_diag.get("total_tracks_accumulated"), 100)
        self.assertGreaterEqual(occ_diag.get("max_occupancy_value", 0), 30)

    def test_scenario_b_three_parallel_lanes(self):
        """Scenario B: Vehicles flowing across 3 parallel corridors -> Exactly 3 lanes discovered."""
        logs = []
        tid = 1
        # 3 lanes at x=400, x=960, x=1500
        for lane_center_x in [400.0, 960.0, 1500.0]:
            for _ in range(15):
                x_offset = np.random.normal(0, 7.0)
                logs.extend(_generate_synthetic_track(
                    track_id=tid,
                    class_name="SUV",
                    x_start=lane_center_x + x_offset,
                    y_start=150.0,
                    x_end=lane_center_x + x_offset,
                    y_end=950.0,
                    num_points=25
                ))
                tid += 1

        lanes = self.detector.detect_lanes(logs, video_id="scenario_b")
        self.assertEqual(len(lanes), 3, f"Expected exactly 3 lanes, got {len(lanes)}")
        # Check centerlines are properly spaced
        centers_x = sorted([l.geometry.centerline[0][0] for l in lanes])
        self.assertAlmostEqual(centers_x[0], 400.0, delta=30.0)
        self.assertAlmostEqual(centers_x[1], 960.0, delta=30.0)
        self.assertAlmostEqual(centers_x[2], 1500.0, delta=30.0)

    def test_scenario_c_curved_road(self):
        """Scenario C: Vehicles following a curved road -> Discovered centerline must preserve curvature."""
        logs = []
        for i in range(1, 20):
            x_offset = np.random.normal(0, 6.0)
            logs.extend(_generate_synthetic_track(
                track_id=i,
                class_name="Car",
                x_start=500.0 + x_offset,
                y_start=100.0,
                x_end=800.0 + x_offset,
                y_end=950.0,
                num_points=35,
                curvature_offset=180.0
            ))

        lanes = self.detector.detect_lanes(logs, video_id="scenario_c")
        self.assertEqual(len(lanes), 1, f"Expected 1 curved lane, got {len(lanes)}")
        lane = lanes[0]
        self.assertTrue(lane.is_curved, "Expected lane to be marked as curved")
        self.assertGreater(lane.geometry.curvature_metric, 0.05, "Curvature metric should be > 0.05 for curved path")

    def test_scenario_d_lane_changing_vehicle(self):
        """Scenario D: A vehicle changing lanes must not create a third false lane."""
        logs = []
        tid = 1
        # Lane 1 at x=600 (10 vehicles)
        for _ in range(10):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Sedan",
                x_start=600.0,
                y_start=100.0,
                x_end=600.0,
                y_end=900.0,
                num_points=25
            ))
            tid += 1

        # Lane 2 at x=1100 (10 vehicles)
        for _ in range(10):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Hatchback",
                x_start=1100.0,
                y_start=100.0,
                x_end=1100.0,
                y_end=900.0,
                num_points=25
            ))
            tid += 1

        # Lane changing vehicle: starts at x=600 and drifts to x=1100
        logs.extend(_generate_synthetic_track(
            track_id=tid,
            class_name="Sedan",
            x_start=600.0,
            y_start=100.0,
            x_end=1100.0,
            y_end=900.0,
            num_points=25
        ))
        tid += 1

        lanes = self.detector.detect_lanes(logs, video_id="scenario_d")
        self.assertEqual(len(lanes), 2, f"Expected exactly 2 lanes (lane-changer must not create Lane 3), got {len(lanes)}")

    def test_scenario_e_only_car_classes_considered(self):
        """Scenario E: Only car types (Sedan, Hatchback, SUV) contribute to lane discovery while non-cars are excluded."""
        logs = []
        tid = 1
        classes = ["2W", "Auto", "Sedan", "Bus", "Truck", "Hatchback", "SUV"]
        for idx, cls in enumerate(classes):
            for _ in range(4):
                logs.extend(_generate_synthetic_track(
                    track_id=tid,
                    class_name=cls,
                    x_start=750.0,
                    y_start=100.0,
                    x_end=750.0,
                    y_end=900.0,
                    num_points=25
                ))
                tid += 1

        lanes = self.detector.detect_lanes(logs, video_id="scenario_e")
        self.assertEqual(len(lanes), 1, f"Expected 1 lane formed by car classes, got {len(lanes)}")
        self.assertEqual(lanes[0].trajectory_count, 12, "12 car-type vehicles (Sedan, Hatchback, SUV) must be counted")
        self.assertEqual(self.detector.last_diagnostics["track_qualification"]["rejected_non_car_classes"], 16)

    def test_scenario_f_heavy_non_cars_excluded(self):
        """Scenario F: Heavy 2W and 3W traffic must be excluded from lane discovery."""
        logs = []
        tid = 1
        # 10 Passenger cars in Lane at x=800
        for _ in range(10):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Sedan",
                x_start=800.0,
                y_start=100.0,
                x_end=800.0,
                y_end=900.0,
                num_points=25
            ))
            tid += 1

        # 30 Two-wheelers and 10 Autos
        for _ in range(30):
            x_off = np.random.normal(0, 10.0)
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Two-wheeler",
                x_start=800.0 + x_off,
                y_start=100.0,
                x_end=800.0 + x_off,
                y_end=900.0,
                num_points=25,
                box_w=20.0,
                box_h=40.0
            ))
            tid += 1

        for _ in range(10):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Three-wheeler",
                x_start=800.0,
                y_start=100.0,
                x_end=800.0,
                y_end=900.0,
                num_points=25,
                box_w=30.0,
                box_h=50.0
            ))
            tid += 1

        lanes = self.detector.detect_lanes(logs, video_id="scenario_f")
        self.assertEqual(len(lanes), 1, f"Expected 1 lane, got {len(lanes)}")
        self.assertAlmostEqual(lanes[0].geometry.centerline[0][0], 800.0, delta=20.0)
        self.assertEqual(lanes[0].trajectory_count, 10, "Only the 10 passenger cars should be counted")
        self.assertEqual(self.detector.last_diagnostics["track_qualification"]["rejected_non_car_classes"], 40)

    def test_scenario_g_non_cars_strictly_rejected(self):
        """Scenario G: Non-car vehicles (Trucks/Buses) are rejected under cars-only mode."""
        logs = []
        tid = 1
        # 8 Trucks and Buses following the corridor at x=650
        for _ in range(8):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Truck" if tid % 2 == 0 else "Bus",
                x_start=650.0,
                y_start=100.0,
                x_end=650.0,
                y_end=900.0,
                num_points=25,
                box_w=60.0,
                box_h=120.0
            ))
            tid += 1

        # Default detector (cars_only=True) should reject all 8 non-cars
        lanes = self.detector.detect_lanes(logs, video_id="scenario_g")
        self.assertEqual(len(lanes), 0, "Expected 0 lanes when only non-car vehicles are present under cars_only mode")
        self.assertEqual(self.detector.last_diagnostics["track_qualification"]["rejected_non_car_classes"], 8)

        # Configured with cars_only=False, it should detect the lane
        all_classes_detector = LaneDetector({"cars_only": False, "lane_method": "spatial_occupancy"})
        lanes_all = all_classes_detector.detect_lanes(logs, video_id="scenario_g_all")
        self.assertEqual(len(lanes_all), 1, "Expected 1 lane when cars_only is False")

    def test_scenario_h_one_anomalous_long_track(self):
        """Scenario H: A single anomalous diagonal track must not create an additional lane."""
        logs = []
        tid = 1
        # Normal lane at x=500 with 12 cars
        for _ in range(12):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="SUV",
                x_start=500.0,
                y_start=100.0,
                x_end=500.0,
                y_end=900.0,
                num_points=25
            ))
            tid += 1

        # 1 Anomalous long track across the diagonal (x=100 to x=1800)
        logs.extend(_generate_synthetic_track(
            track_id=tid,
            class_name="Sedan",
            x_start=100.0,
            y_start=100.0,
            x_end=1800.0,
            y_end=900.0,
            num_points=35
        ))

        lanes = self.detector.detect_lanes(logs, video_id="scenario_h")
        self.assertEqual(len(lanes), 1, f"Single anomalous track must not create an extra lane, got {len(lanes)}")

    def test_scenario_i_two_adjacent_close_lanes(self):
        """Scenario I: Two parallel lanes with clear separation must remain two distinct lanes."""
        logs = []
        tid = 1
        # Lane 1 at x=650
        for _ in range(10):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Sedan",
                x_start=650.0,
                y_start=100.0,
                x_end=650.0,
                y_end=900.0,
                num_points=25,
                noise_std=1.5,
                box_w=35.0
            ))
            tid += 1

        # Lane 2 at x=850 (200 px separation)
        for _ in range(10):
            logs.extend(_generate_synthetic_track(
                track_id=tid,
                class_name="Sedan",
                x_start=850.0,
                y_start=100.0,
                x_end=850.0,
                y_end=900.0,
                num_points=25,
                noise_std=1.5,
                box_w=35.0
            ))
            tid += 1

        lanes = self.detector.detect_lanes(logs, video_id="scenario_i")
        self.assertEqual(len(lanes), 2, f"Expected 2 distinct lanes, got {len(lanes)}")

    def test_scenario_j_temporary_occlusion_and_gap(self):
        """Scenario J: Small trajectory gaps must not distort or create spurious lanes."""
        logs = []
        tid = 1
        for _ in range(10):
            track_logs = _generate_synthetic_track(
                track_id=tid,
                class_name="Car",
                x_start=850.0,
                y_start=100.0,
                x_end=850.0,
                y_end=900.0,
                num_points=25
            )
            # Simulate a 3-frame gap in the middle
            track_logs = track_logs[:10] + track_logs[13:]
            logs.extend(track_logs)
            tid += 1

        lanes = self.detector.detect_lanes(logs, video_id="scenario_j")
        self.assertEqual(len(lanes), 1, f"Expected 1 stable lane, got {len(lanes)}")
        self.assertAlmostEqual(lanes[0].geometry.centerline[0][0], 850.0, delta=15.0)

    def test_lanes_json_and_diagnostics_and_heatmap_export(self):
        """Test export of lanes.json, lane_diagnostics.json, and heatmap PNG."""
        logs = []
        for i in range(1, 10):
            logs.extend(_generate_synthetic_track(
                track_id=i,
                class_name="SUV",
                x_start=600.0,
                y_start=100.0,
                x_end=600.0,
                y_end=900.0,
                num_points=20
            ))

        lanes = self.detector.detect_lanes(logs, video_id="test_export")
        self.assertEqual(len(lanes), 1)

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "lanes.json"
            diag_path = Path(tmp_dir) / "lane_diagnostics.json"
            heatmap_path = Path(tmp_dir) / "lane_occupancy_heatmap.png"

            heatmaps_dir = Path(tmp_dir) / "heatmaps"

            self.detector.export_lanes_json(str(json_path), video_id="test_export")
            self.detector.export_diagnostics_json(str(diag_path))
            self.detector.export_heatmap_image(str(heatmap_path))
            self.detector.export_heatmaps_folder(str(heatmaps_dir))

            self.assertTrue(json_path.exists())
            self.assertTrue(diag_path.exists())
            self.assertTrue(heatmap_path.exists())
            self.assertTrue(heatmaps_dir.exists())

            # Verify categorized heatmaps exist
            expected_heatmaps = [
                "heatmap_all_vehicles.png",
                "heatmap_only_cars.png",
                "heatmap_only_bikes.png",
                "heatmap_only_three_wheelers.png",
                "heatmap_only_heavy_vehicles.png",
                "heatmap_all_lcvs.png",
                "heatmap_all_trucks.png",
                "heatmap_all_buses.png",
            ]
            for h_name in expected_heatmaps:
                h_file = heatmaps_dir / h_name
                self.assertTrue(h_file.exists(), f"Missing categorized heatmap: {h_name}")
                h_img = cv2.imread(str(h_file))
                self.assertIsNotNone(h_img)
                self.assertEqual(h_img.shape[:2], (1080, 1920))

            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.assertEqual(data["video_id"], "test_export")
                self.assertEqual(data["lane_count"], 1)
                lane_obj = data["lanes"][0]
                self.assertIn("centerline_points", lane_obj)
                self.assertIn("lane_boundary_left", lane_obj)
                self.assertIn("lane_boundary_right", lane_obj)
                self.assertIn("confidence", lane_obj)
                self.assertIn("supporting_track_ids", lane_obj)
                self.assertIn("mean_occupancy", lane_obj)

            report_txt = self.detector.format_diagnostic_report_text()
            self.assertIn("AUTOMATIC LANE IDENTIFICATION DIAGNOSTIC REPORT", report_txt)
            self.assertIn("SPATIAL OCCUPANCY", report_txt)
            self.assertIn("Lane 1", report_txt)

            # Check heatmap image has valid content
            heatmap_img = cv2.imread(str(heatmap_path))
            self.assertIsNotNone(heatmap_img)
            self.assertEqual(heatmap_img.shape[0], 1080)
            self.assertEqual(heatmap_img.shape[1], 1920)

    def test_occupancy_accumulator_unit(self):
        """Direct unit test of OccupancyAccumulator including velocity field."""
        acc = OccupancyAccumulator()
        track1 = QualifiedTrack(
            track_id=1,
            class_name="Car",
            bboxes=[[100.0, 100.0, 150.0, 200.0], [100.0, 150.0, 150.0, 250.0]],
            center_points=[(125.0, 150.0), (125.0, 200.0)],
            frame_indices=[1, 2],
            confidences=[0.9, 0.9],
            total_distance=50.0,
            net_distance=50.0,
            duration_frames=2,
            average_confidence=0.9
        )
        track2 = QualifiedTrack(
            track_id=2,
            class_name="Car",
            bboxes=[[100.0, 140.0, 150.0, 240.0]],
            center_points=[(125.0, 190.0)],
            frame_indices=[1],
            confidences=[0.85],
            total_distance=0.0,
            net_distance=0.0,
            duration_frames=1,
            average_confidence=0.85
        )
        res = acc.accumulate([track1, track2], frame_size=(1920, 1080))
        self.assertEqual(res.track_count, 2)
        self.assertEqual(res.max_occupancy, 2)  # In the overlap region, 2 unique tracks
        self.assertGreater(res.total_occupied_pixels, 0)
        # Center core overlap point
        self.assertEqual(res.occupancy_map[190, 125], 2)

        # Verify velocity field is populated
        self.assertEqual(res.vx_sum.shape, (1080, 1920))
        self.assertEqual(res.vy_sum.shape, (1080, 1920))
        self.assertEqual(res.vx_sum.dtype, np.float32)
        self.assertEqual(res.vy_sum.dtype, np.float32)

        # track1 moves downward (dy > 0, dx ≈ 0), so vy_sum should be positive
        # at pixels track1 covered
        # track2 has only 1 point so net motion ≈ 0
        occupied_mask = res.occupancy_map > 0
        self.assertTrue(np.any(res.vy_sum[occupied_mask] != 0.0),
                        "Velocity field should have non-zero values where tracks exist")

    def test_streamline_overlay_renders_blue_pixels(self):
        """Streamline overlay should produce blue-dominant pixels on heatmap for unidirectional traffic."""
        acc = OccupancyAccumulator()

        # Create 10 tracks all flowing top → bottom (strong unidirectional)
        tracks = []
        for i in range(10):
            x_offset = 500.0 + np.random.normal(0, 5)
            pts = [(x_offset, 100.0 + j * 30.0) for j in range(20)]
            bboxes = [[p[0] - 20, p[1] - 35, p[0] + 20, p[1] + 35] for p in pts]
            tracks.append(QualifiedTrack(
                track_id=i + 1,
                class_name="Car",
                bboxes=bboxes,
                center_points=pts,
                frame_indices=list(range(20)),
                confidences=[0.9] * 20,
                total_distance=570.0,
                net_distance=570.0,
                duration_frames=20,
                average_confidence=0.9
            ))

        res = acc.accumulate(tracks, frame_size=(1920, 1080))

        # Generate heatmap WITH streamlines
        heatmap_with = OccupancyAccumulator.generate_heatmap_image(
            res.occupancy_map,
            vx_sum=res.vx_sum,
            vy_sum=res.vy_sum
        )

        # Generate heatmap WITHOUT streamlines
        heatmap_without = OccupancyAccumulator.generate_heatmap_image(
            res.occupancy_map
        )

        # The streamline version should have MORE blue-channel energy than the non-streamline version
        # because the density heatmap has B=0 everywhere, and streamlines add blue
        blue_with = int(np.sum(heatmap_with[:, :, 0].astype(np.int64)))
        blue_without = int(np.sum(heatmap_without[:, :, 0].astype(np.int64)))
        self.assertGreater(blue_with, blue_without,
                           "Streamline overlay should add blue-channel pixels to the heatmap")

        # Verify the heatmap shapes are correct
        self.assertEqual(heatmap_with.shape, (1080, 1920, 3))

    def test_streamline_opposing_traffic_suppressed(self):
        """Opposing traffic flows should cancel out, producing low directional confidence and no streamlines."""
        acc = OccupancyAccumulator()

        # 5 tracks flowing top → bottom at x≈500
        tracks = []
        for i in range(5):
            pts = [(500.0 + np.random.normal(0, 2), 100.0 + j * 30.0) for j in range(20)]
            bboxes = [[p[0] - 20, p[1] - 35, p[0] + 20, p[1] + 35] for p in pts]
            tracks.append(QualifiedTrack(
                track_id=i + 1,
                class_name="Car",
                bboxes=bboxes,
                center_points=pts,
                frame_indices=list(range(20)),
                confidences=[0.9] * 20,
                total_distance=570.0,
                net_distance=570.0,
                duration_frames=20,
                average_confidence=0.9
            ))

        # 5 tracks flowing bottom → top at the SAME x≈500 (opposing!)
        for i in range(5):
            pts = [(500.0 + np.random.normal(0, 2), 700.0 - j * 30.0) for j in range(20)]
            bboxes = [[p[0] - 20, p[1] - 35, p[0] + 20, p[1] + 35] for p in pts]
            tracks.append(QualifiedTrack(
                track_id=i + 6,
                class_name="Car",
                bboxes=bboxes,
                center_points=pts,
                frame_indices=list(range(20)),
                confidences=[0.9] * 20,
                total_distance=570.0,
                net_distance=570.0,
                duration_frames=20,
                average_confidence=0.9
            ))

        res = acc.accumulate(tracks, frame_size=(1920, 1080))

        # In the overlap region (where both groups pass), the velocity vectors
        # should nearly cancel, giving low directional confidence
        occ = res.occupancy_map.astype(np.float32)
        occ_safe = np.where(occ > 0, occ, 1.0)
        mean_vx = res.vx_sum / occ_safe
        mean_vy = res.vy_sum / occ_safe
        conf = np.sqrt(mean_vx ** 2 + mean_vy ** 2)

        # Find overlap region: pixels with occupancy >= 5 (from both groups)
        overlap_mask = res.occupancy_map >= 5
        if np.any(overlap_mask):
            overlap_conf = float(np.mean(conf[overlap_mask]))
            # Opposing traffic should produce low confidence in the overlap zone
            self.assertLess(overlap_conf, 0.6,
                            f"Overlap zone directional confidence should be low for opposing traffic, got {overlap_conf:.3f}")

    def test_streamline_arrow_rendering(self):
        """Verify that directional chevron arrowheads are rendered onto the streamline overlay."""
        # Create a synthetic canvas and draw an arrowhead
        canvas = np.zeros((100, 100, 3), dtype=np.uint8)
        OccupancyAccumulator._draw_arrowhead(
            canvas,
            center_x=50.0,
            center_y=50.0,
            tangent_x=1.0,
            tangent_y=0.0,
            color=(255, 100, 0),
            size=14.0
        )
        # Verify that blue/green pixels were drawn onto the canvas
        self.assertGreater(np.sum(canvas[:, :, 0]), 0, "Arrowhead must paint pixels in blue channel")
        self.assertGreater(np.sum(canvas), 0, "Arrowhead must not be empty")


if __name__ == "__main__":
    unittest.main()

