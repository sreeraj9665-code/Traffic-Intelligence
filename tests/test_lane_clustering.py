import os
import sys
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.lane_identification.clustering_detector import LaneClusteringDetector
from src.lane_identification.lane_detector import LaneDetector


def _generate_synthetic_clustering_tracks(
    lane_center_xs,
    direction="down",
    n_vehicles_per_lane=15,
    class_name="Car",
    y_start=100.0,
    y_end=900.0,
    num_points=25,
    start_track_id=1,
    noise_std=3.0,
    box_w=40.0,
    box_h=70.0
):
    """Generates synthetic detection logs formatted for lane clustering tests."""
    logs = []
    tid = start_track_id

    for lane_x in lane_center_xs:
        for _ in range(n_vehicles_per_lane):
            # Vehicle trajectory
            ys = np.linspace(y_start, y_end, num_points) if direction == "down" else np.linspace(y_end, y_start, num_points)
            xs = lane_x + np.random.normal(0, noise_std, num_points)

            for f_idx, (px, py) in enumerate(zip(xs, ys)):
                logs.append({
                    "frame_index": f_idx,
                    "track_id": tid,
                    "class_name": class_name,
                    "box": [float(px - box_w / 2), float(py - box_h), float(px + box_w / 2), float(py)],
                    "confidence": 0.90
                })
            tid += 1

    return logs, tid


class TestLaneClustering(unittest.TestCase):

    def setUp(self):
        self.detector = LaneClusteringDetector()

    def test_two_parallel_car_lanes(self):
        """Two parallel lanes with sufficient 4W+ traffic should be detected as 2 distinct lanes."""
        logs, _ = _generate_synthetic_clustering_tracks(
            lane_center_xs=[500.0, 800.0],
            direction="down",
            n_vehicles_per_lane=20,
            class_name="Sedan",
            y_start=100.0,
            y_end=950.0
        )

        lanes = self.detector.detect_lanes(logs, video_id="test_two_lanes", frame_size=(1920, 1080))
        self.assertEqual(len(lanes), 2, f"Expected 2 parallel lanes, got {len(lanes)}")
        for l in lanes:
            self.assertGreater(l.trajectory_count, 10)
            self.assertGreater(l.confidence, 0.5)
            self.assertEqual(len(l.geometry.centerline), len(lanes[0].geometry.centerline))

    def test_opposing_two_way_traffic(self):
        """Opposing traffic flows (down and up) should be resolved into distinct direction lanes."""
        logs_down, next_tid = _generate_synthetic_clustering_tracks(
            lane_center_xs=[500.0],
            direction="down",
            n_vehicles_per_lane=18,
            class_name="SUV",
            start_track_id=1
        )
        logs_up, _ = _generate_synthetic_clustering_tracks(
            lane_center_xs=[900.0],
            direction="up",
            n_vehicles_per_lane=18,
            class_name="Hatchback",
            start_track_id=next_tid
        )
        logs = logs_down + logs_up

        lanes = self.detector.detect_lanes(logs, video_id="test_opposing", frame_size=(1920, 1080))
        self.assertEqual(len(lanes), 2, f"Expected 2 opposing lanes, got {len(lanes)}")

        dirs = [l.direction_name for l in lanes]
        self.assertTrue(any("top→bottom" in d or "down" in d.lower() for d in dirs), f"Expected top→bottom direction in {dirs}")
        self.assertTrue(any("bottom→top" in d or "up" in d.lower() for d in dirs), f"Expected bottom→top direction in {dirs}")

    def test_pass2_bike_stream_discovery(self):
        """A dense 2W stream sufficiently separated from car lanes should be discovered as a lane in Pass 2."""
        # 20 cars at x=600
        logs_cars, next_tid = _generate_synthetic_clustering_tracks(
            lane_center_xs=[600.0],
            direction="down",
            n_vehicles_per_lane=20,
            class_name="Sedan",
            start_track_id=1,
            noise_std=2.0
        )
        # 15 bikes at x=1100 (well separated kerbside stream)
        logs_bikes, _ = _generate_synthetic_clustering_tracks(
            lane_center_xs=[1100.0],
            direction="down",
            n_vehicles_per_lane=15,
            class_name="two-wheeler",
            start_track_id=next_tid,
            noise_std=3.0,
            box_w=20.0,
            box_h=35.0
        )
        logs = logs_cars + logs_bikes

        lanes = self.detector.detect_lanes(logs, video_id="test_bike_stream", frame_size=(1920, 1080))
        self.assertEqual(len(lanes), 2, f"Expected 2 lanes (car lane + kerbside bike lane), got {len(lanes)}")

    def test_exports_and_overlay(self):
        """Verify export methods produce valid json, csv, and png files."""
        logs, _ = _generate_synthetic_clustering_tracks(
            lane_center_xs=[600.0],
            direction="down",
            n_vehicles_per_lane=15,
            class_name="Car"
        )
        self.detector.detect_lanes(logs, video_id="test_export", frame_size=(1920, 1080))

        with tempfile.TemporaryDirectory() as tmpdir:
            p_json = os.path.join(tmpdir, "lanes.json")
            p_csv = os.path.join(tmpdir, "track_lane_assignment.csv")
            p_png = os.path.join(tmpdir, "lanes_overlay.png")

            self.detector.export_lanes_json(p_json)
            self.detector.export_track_assignments_csv(p_csv)
            self.detector.export_overlay_image(p_png)

            self.assertTrue(os.path.exists(p_json), "lanes.json must exist")
            self.assertTrue(os.path.exists(p_csv), "track_lane_assignment.csv must exist")
            self.assertTrue(os.path.exists(p_png), "lanes_overlay.png must exist")

            with open(p_json, "r") as f:
                data = json.load(f)
                self.assertIsInstance(data, list)
                self.assertGreater(len(data), 0)

            df = pd.read_csv(p_csv)
            self.assertIn("lane_id", df.columns)
            self.assertIn("track_id", df.columns)

    def test_lane_detector_facade_routing(self):
        """Verify that LaneDetector correctly routes to clustering vs spatial_occupancy."""
        logs, _ = _generate_synthetic_clustering_tracks(
            lane_center_xs=[500.0, 800.0],
            direction="down",
            n_vehicles_per_lane=15,
            class_name="Car"
        )

        # 1. Routing to clustering
        detector_clustering = LaneDetector({"lane_method": "clustering"})
        lanes_c = detector_clustering.detect_lanes(logs, video_id="facade_clustering")
        self.assertEqual(len(lanes_c), 2)
        self.assertEqual(detector_clustering.last_diagnostics.get("method"), "movement_lateral_gmm_clustering")

        # 2. Routing to spatial occupancy
        detector_spatial = LaneDetector({"lane_method": "spatial_occupancy"})
        lanes_s = detector_spatial.detect_lanes(logs, video_id="facade_spatial")
        self.assertEqual(len(lanes_s), 2)
        self.assertEqual(detector_spatial.last_diagnostics.get("method"), "spatial_occupancy")

    def test_draw_lanes_rendering(self):
        """Verify draw_lanes renders overlays without errors onto video frames."""
        logs, _ = _generate_synthetic_clustering_tracks(
            lane_center_xs=[500.0],
            direction="down",
            n_vehicles_per_lane=15,
            class_name="Car"
        )
        lanes = self.detector.detect_lanes(logs, video_id="test_draw", frame_size=(1920, 1080))
        self.assertGreater(len(lanes), 0)

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        rendered = LaneDetector.draw_lanes(frame, lanes, show_boundaries=True, show_badges=True)
        self.assertEqual(rendered.shape, (1080, 1920, 3))
        self.assertGreater(np.sum(rendered), 0, "Rendered image must contain drawn lane elements")


if __name__ == "__main__":
    unittest.main()
