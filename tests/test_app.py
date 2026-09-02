import sys
import os
import site

user_site = os.path.expanduser(r"~\AppData\Roaming\Python\Python310\site-packages")
if os.path.exists(user_site):
    site.addsitedir(user_site)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import unittest
import shutil
import numpy as np
from pathlib import Path

from src.core.classes_manager import ClassesManager
from src.core.model_manager import ModelManager
from src.core.roi_engine import ROIEngine, ROIShape
from src.core.counting_engine import CountingEngine, CountingLine, CountingZone
from src.core.tracker_engine import TrackerEngine
from src.core.analytics_engine import AnalyticsEngine
from src.core.project_manager import ProjectManager
from src.core.inference_engine import Detection
from src.managers.export_manager import ExportManager
from src.managers.report_generator import ReportGenerator
from src.managers.video_manager import prepare_video_output_structure, compute_video_metadata_stem
from src.utils.geo_utils import point_in_polygon, line_intersection

class TestTrafficVisionAI(unittest.TestCase):
    """
    Automated Unit Test Suite for TrafficVision AI core engines and tools.
    """
    def setUp(self):
        self.test_dir = Path("tests/tmp_test_output")
        self.test_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_classes_manager(self):
        cm = ClassesManager("uvh_classes.txt")
        self.assertGreaterEqual(len(cm.classes), 14)
        self.assertIn("Hatchback", cm.classes)
        self.assertIn("Two-wheeler", cm.classes)
        color = cm.get_color("Hatchback")
        self.assertEqual(len(color), 3)

    def test_model_manager(self):
        mm = ModelManager(cache_dir=str(self.test_dir / "models_cache"))
        models = mm.refresh_model_registry()
        self.assertGreaterEqual(len(models), 6)
        
        # Verify YOLOv11, RT-DETRv2, DAMO-YOLO are present
        archs = {m["architecture"] for m in models}
        self.assertIn("YOLOv11", archs)
        self.assertIn("RT-DETRv2", archs)
        self.assertIn("DAMO-YOLO", archs)

    def test_geometry_and_roi(self):
        poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
        self.assertTrue(point_in_polygon((50, 50), poly))
        self.assertFalse(point_in_polygon((150, 50), poly))

        line1 = ((0, 50), (100, 50))
        line2 = ((50, 0), (50, 100))
        intersect = line_intersection(line1, line2)
        self.assertIsNotNone(intersect)
        self.assertEqual(intersect, (50, 50))

        roi_engine = ROIEngine()
        roi_shape = ROIShape("polygon", poly, name="Test Poly")
        roi_engine.add_roi(roi_shape)
        roi_engine.roi_filter_enabled = True

        det_inside = Detection([10, 10, 30, 30], 0, "Hatchback", 0.9)
        det_outside = Detection([200, 200, 250, 250], 0, "Hatchback", 0.9)

        filtered = roi_engine.filter_detections([det_inside, det_outside])
        self.assertEqual(len(filtered), 1)

    def test_tracker_and_line_crossing(self):
        tracker = TrackerEngine()
        line = CountingLine("Test Line", (0, 50), (200, 50), direction="both")
        counting = CountingEngine()
        counting.add_line(line)

        det1 = Detection([40, 10, 60, 30], 0, "Sedan", 0.95)
        tracked1 = tracker.update([det1])
        counting.update(tracked1, tracker.get_trails())

        det2 = Detection([40, 60, 60, 80], 0, "Sedan", 0.95)
        tracked2 = tracker.update([det2])
        counting.update(tracked2, tracker.get_trails())

        self.assertGreater(line.total_count, 0)

    def test_analytics_engine(self):
        ae = AnalyticsEngine()
        det = Detection([10, 10, 50, 50], 0, "Bus", 0.88, track_id=1)
        ae.add_frame_results(1, 1.0, [det], 20.0)

        summary = ae.get_summary_metrics()
        self.assertEqual(summary["total_frames"], 1)
        self.assertEqual(summary["total_detections"], 1)
        self.assertEqual(summary["total_unique_vehicles"], 1)
        self.assertIn("Bus", summary["class_counts"])

    def test_project_manager(self):
        pm = ProjectManager()
        proj_path = pm.create_new_project("Test Project", str(self.test_dir))
        self.assertTrue(os.path.exists(proj_path))

        pm_load = ProjectManager()
        self.assertTrue(pm_load.load_project(proj_path))
        self.assertEqual(pm_load.project_name, "Test Project")

    def test_export_and_report_generator(self):
        summary = {
            "total_frames": 100,
            "elapsed_seconds": 4.5,
            "total_detections": 25,
            "total_unique_vehicles": 10,
            "average_confidence": 89.5,
            "average_fps": 30.0,
            "peak_traffic_frame": 12,
            "peak_traffic_count": 5,
            "class_counts": {"Sedan": 15, "Bus": 10}
        }
        dets_log = [
            {"frame_index": 1, "timestamp": 0.03, "track_id": 1, "class_id": 0, "class_name": "Sedan", "confidence": 0.92, "box": [10, 20, 50, 60], "area": 1600}
        ]

        csv_path = str(self.test_dir / "test_out.csv")
        excel_path = str(self.test_dir / "test_out.xlsx")
        json_path = str(self.test_dir / "test_out.json")
        pdf_path = str(self.test_dir / "test_out.pdf")

        self.assertTrue(ExportManager.export_csv(dets_log, csv_path))
        self.assertTrue(ExportManager.export_excel(summary, dets_log, excel_path))
        self.assertTrue(ExportManager.export_json(summary, dets_log, json_path))
        self.assertTrue(ReportGenerator.generate_pdf_report("Test Project", "Video1.mp4", "YOLOv11-S", summary, pdf_path))

    def test_interactive_canvas_draw_mode(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from src.ui.widgets.interactive_canvas import InteractiveCanvas
        canvas = InteractiveCanvas()
        self.assertEqual(canvas.draw_mode, "select")
        canvas.set_draw_mode("line")
        self.assertEqual(canvas.draw_mode, "line")
        canvas.set_draw_mode("polygon")
        self.assertEqual(canvas.draw_mode, "polygon")

    def test_video_output_structure(self):
        mock_video = self.test_dir / "traffic_sample_01.mp4"
        mock_video.touch()

        out_struct = prepare_video_output_structure(str(mock_video))
        
        # Verify output folder created
        expected_folder = self.test_dir / "traffic_sample_01"
        self.assertEqual(Path(out_struct["output_folder"]).resolve(), expected_folder.resolve())
        self.assertTrue(expected_folder.exists())

        # Verify reports subfolder created
        expected_reports = expected_folder / "reports"
        self.assertEqual(Path(out_struct["reports_folder"]).resolve(), expected_reports.resolve())
        self.assertTrue(expected_reports.exists())

        # Verify paths for original video, annotated video, and reports
        self.assertEqual(Path(out_struct["original_video_dest"]).name, "traffic_sample_01.mp4")
        self.assertEqual(Path(out_struct["annotated_video_dest"]).name, "traffic_sample_01_annotated.mp4")
        self.assertEqual(Path(out_struct["pdf_report_path"]).name, "traffic_sample_01_report.pdf")
        self.assertEqual(Path(out_struct["excel_report_path"]).name, "traffic_sample_01_summary.xlsx")
        self.assertEqual(Path(out_struct["json_report_path"]).name, "traffic_sample_01_data.json")
        self.assertEqual(Path(out_struct["csv_report_path"]).name, "traffic_sample_01_detections.csv")

    def test_video_reports_pipeline_generation(self):
        mock_video = self.test_dir / "junction_east.mp4"
        mock_video.write_bytes(b"dummy video content")

        out_struct = prepare_video_output_structure(str(mock_video))
        
        # Simulate video move
        shutil.move(str(mock_video), out_struct["original_video_dest"])
        self.assertTrue(os.path.exists(out_struct["original_video_dest"]))
        self.assertFalse(mock_video.exists())

        # Simulate report generation in reports/ subfolder
        summary = {
            "total_frames": 50,
            "elapsed_seconds": 2.0,
            "total_detections": 10,
            "total_unique_vehicles": 5,
            "average_confidence": 91.0,
            "average_fps": 25.0,
            "peak_traffic_frame": 5,
            "peak_traffic_count": 3,
            "class_counts": {"Sedan": 3, "Motorcycle": 2}
        }
        dets = [
            {"frame_index": 1, "timestamp": 0.04, "track_id": 1, "class_id": 0, "class_name": "Sedan", "confidence": 0.95, "box": [5, 5, 20, 20], "area": 225}
        ]

        self.assertTrue(ReportGenerator.generate_pdf_report("junction_east", "junction_east.mp4", "UVH-26", summary, out_struct["pdf_report_path"]))
        self.assertTrue(ExportManager.export_excel(summary, dets, out_struct["excel_report_path"]))
        self.assertTrue(ExportManager.export_json(summary, dets, out_struct["json_report_path"]))
        self.assertTrue(ExportManager.export_csv(dets, out_struct["csv_report_path"]))

        # Verify all 4 report files exist in the reports folder
        self.assertTrue(os.path.exists(out_struct["pdf_report_path"]))
        self.assertTrue(os.path.exists(out_struct["excel_report_path"]))
        self.assertTrue(os.path.exists(out_struct["json_report_path"]))
    def test_video_naming_convention(self):
        # 1080p, 60fps, 4min
        stem_1080p = compute_video_metadata_stem(width=1920, height=1080, fps=60.0, frame_count=14400)
        self.assertEqual(stem_1080p, "1080p_60fps_4min")

        # 4K, 30fps, 2min
        stem_4k = compute_video_metadata_stem(width=3840, height=2160, fps=30.0, frame_count=3600)
        self.assertEqual(stem_4k, "4K_30fps_2min")

        # 2.7K, 30fps, 1min
        stem_27k = compute_video_metadata_stem(width=2704, height=1520, fps=30.0, frame_count=1800)
        self.assertEqual(stem_27k, "2.7K_30fps_1min")

        # 2.7K (2720x1530), 29.97fps, 2min
        stem_27k_alt = compute_video_metadata_stem(width=2720, height=1530, fps=29.97, frame_count=3600)
        self.assertEqual(stem_27k_alt, "2.7K_30fps_2min")

        # 720p, 25fps, 30sec
        stem_720p = compute_video_metadata_stem(width=1280, height=720, fps=25.0, frame_count=750)
        self.assertEqual(stem_720p, "720p_25fps_30sec")

        # 1080p, 30fps, 10sec
        stem_short = compute_video_metadata_stem(width=1920, height=1080, fps=30.0, frame_count=300)
        self.assertEqual(stem_short, "1080p_30fps_10sec")

if __name__ == "__main__":
    unittest.main()
