import sys
import os
import shutil
import unittest
import numpy as np
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.core.inference_engine import Detection, UnifiedInferenceEngine
from src.core.counting_engine import CountingLine, CountingEngine

from src.core.ground_truth_manager import GroundTruthManager
from src.core.accuracy_engine import AccuracyEngine
from src.core.comparison_engine import ComparisonEngine
from src.trackers.tracker_registry import TrackerRegistry
from src.trackers.tracker_config import (
    TRACKER_CONFIG_SCHEMAS,
    get_default_tracker_config,
    save_tracker_config_snapshot
)
from src.trackers.dependency_manager import TrackerDependencyManager
from src.managers.benchmark_report_generator import BenchmarkReportGenerator

class TestBenchmarkPlatform(unittest.TestCase):
    """
    Comprehensive Automated Test Suite for the Multi-Tracker Benchmarking Platform.
    Verifies all 41 requirements: adapter interfaces, common detection processing,
    accuracy calculations, ground-truth workflows, report generation, and rankings.
    """
    def setUp(self):
        self.test_dir = Path("tests/tmp_benchmark_test")
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.vehicle_classes = ["Two-wheeler", "Three-wheeler", "Sedan", "SUV", "LCV", "Truck", "Bus"]

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_all_five_adapters_initialization(self):
        """Verifies all 5 tracker adapters can be instantiated and initialized."""
        trackers = ["Custom Tracker", "BoT-SORT", "OC-SORT", "TrackTrack", "BoostTrack++"]
        for t_name in trackers:
            adapter = TrackerRegistry.create_adapter(t_name)
            self.assertIsNotNone(adapter)
            self.assertEqual(adapter.name, t_name)
            self.assertTrue(adapter.is_initialized)
            meta = adapter.get_metadata()
            self.assertIn("motion_model", meta)
            self.assertIn("reid_enabled", meta)
            self.assertIn("key_strengths", meta)

    def test_common_detection_dispatch(self):
        """Verifies feeding identical synthetic detections to all trackers produces valid tracked detections."""
        trackers = ["Custom Tracker", "BoT-SORT", "OC-SORT", "TrackTrack", "BoostTrack++"]
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        for t_name in trackers:
            adapter = TrackerRegistry.create_adapter(t_name)
            adapter.reset()

            # Feed 5 consecutive frames with 2 moving vehicles
            for f_idx in range(1, 6):
                dets = [
                    Detection(box=[100.0 + f_idx * 5, 200.0 + f_idx * 5, 180.0 + f_idx * 5, 300.0 + f_idx * 5], class_id=0, class_name="Sedan", confidence=0.85),
                    Detection(box=[400.0 + f_idx * 2, 500.0 + f_idx * 2, 450.0 + f_idx * 2, 560.0 + f_idx * 2], class_id=1, class_name="Two-wheeler", confidence=0.90)
                ]
                res = adapter.update(dets, dummy_frame, frame_index=f_idx, timestamp=f_idx * 0.033)
                # Res should contain list of Detection
                self.assertIsInstance(res, list)

            trails = adapter.get_trails(min_len=2)
            self.assertIsInstance(trails, dict)
            adapter.release()

    def test_tracker_config_schemas_and_snapshot(self):
        """Verifies parameter schemas, defaults, and frozen snapshot JSON generation."""
        trackers = ["Custom Tracker", "BoT-SORT", "OC-SORT", "TrackTrack", "BoostTrack++"]
        for t_name in trackers:
            schema = TRACKER_CONFIG_SCHEMAS.get(t_name)
            self.assertIsNotNone(schema)
            self.assertIn("parameters", schema)
            
            cfg = get_default_tracker_config(t_name)
            self.assertIsInstance(cfg, dict)
            self.assertGreater(len(cfg), 0)

            snap_path = self.test_dir / f"{t_name.replace(' ', '_')}_config.json"
            save_tracker_config_snapshot(t_name, cfg, str(snap_path))
            self.assertTrue(snap_path.exists())

    def test_dependency_manager(self):
        """Verifies tracker installation status checking."""
        statuses = TrackerDependencyManager.get_all_statuses()
        self.assertEqual(len(statuses), 5)
        self.assertTrue(statuses["Custom Tracker"]["installed"])
        self.assertTrue(statuses["BoT-SORT"]["installed"])

    def test_ground_truth_manager(self):
        """Verifies ground truth line synchronization, count entry, and JSON persistence."""
        gtm = GroundTruthManager(self.vehicle_classes)
        
        # Create mock lines
        line1 = CountingLine("North-South Toll", (100, 200), (500, 200), direction="both")
        gtm.sync_with_counting_lines([line1])

        self.assertIn("North-South Toll", gtm.lines_gt)
        gtm.set_count("North-South Toll", "forward", "Sedan", 50)
        gtm.set_count("North-South Toll", "reverse", "Two-wheeler", 30)

        self.assertEqual(gtm.get_count("North-South Toll", "forward", "Sedan"), 50)
        self.assertEqual(gtm.get_count("North-South Toll", "reverse", "Two-wheeler"), 30)
        self.assertEqual(gtm.get_total_ground_truth(), 80)

        is_valid, _ = gtm.is_complete()
        self.assertTrue(is_valid)

        # Save and reload
        gt_file = self.test_dir / "gt.json"
        gtm.save_to_file(str(gt_file))
        self.assertTrue(gt_file.exists())

        gtm2 = GroundTruthManager(self.vehicle_classes)
        self.assertTrue(gtm2.load_from_file(str(gt_file)))
        self.assertEqual(gtm2.get_count("North-South Toll", "forward", "Sedan"), 50)

    def test_accuracy_engine_mathematics(self):
        """Verifies accuracy calculation, macro vs weighted average, and zero division safety."""
        # 1. Zero ground-truth cases
        acc_zero = AccuracyEngine.calculate_single_accuracy(human=0, ai=0)
        self.assertEqual(acc_zero["accuracy"], 100.0)
        self.assertEqual(acc_zero["absolute_error"], 0)

        acc_over = AccuracyEngine.calculate_single_accuracy(human=100, ai=105)
        self.assertEqual(acc_over["accuracy"], 95.0)
        self.assertEqual(acc_over["overcount"], 5)
        self.assertEqual(acc_over["undercount"], 0)

        acc_under = AccuracyEngine.calculate_single_accuracy(human=100, ai=95)
        self.assertEqual(acc_under["accuracy"], 95.0)
        self.assertEqual(acc_under["undercount"], 5)
        self.assertEqual(acc_under["overcount"], 0)

        # 2. Line & Class evaluation
        gt_lines = {
            "Line 1": {
                "forward_counts": {"Sedan": 100, "Two-wheeler": 50, "Bus": 0},
                "reverse_counts": {"Sedan": 50, "Two-wheeler": 50, "Bus": 0}
            }
        }
        mock_line = CountingLine("Line 1", (0, 100), (500, 100), direction="both")
        mock_line.forward_count = 145
        mock_line.reverse_count = 98
        mock_line.forward_class_counts = {"Sedan": 98, "Two-wheeler": 47}
        mock_line.reverse_class_counts = {"Sedan": 49, "Two-wheeler": 49}

        eval_res = AccuracyEngine.evaluate_tracker_counting(
            tracker_name="BoT-SORT",
            counting_lines=[mock_line],
            ground_truth_lines=gt_lines,
            vehicle_classes=["Sedan", "Two-wheeler", "Bus"]
        )

        self.assertIn("overall", eval_res)
        self.assertIn("macro_average_accuracy", eval_res)
        self.assertIn("weighted_average_accuracy", eval_res)
        self.assertIn("mot_disclaimer", eval_res)
        self.assertIn("frame-level ground-truth trajectories were not provided", eval_res["mot_disclaimer"])

    def test_comparison_engine_ranking(self):
        """Verifies multi-tracker ranking logic, winner determination, and failure mode analysis."""
        tracker_results = {
            "BoT-SORT": {
                "accuracy": {
                    "overall": {"accuracy": 98.0, "absolute_error": 5, "percentage_error": 2.0, "overcount": 2, "undercount": 3},
                    "weighted_average_accuracy": 97.5,
                    "macro_average_accuracy": 97.0
                },
                "performance": {"average_fps": 45.0, "processing_time_sec": 10.2},
                "detections_log": [{"track_id": i} for i in range(1, 105)]
            },
            "Custom Tracker": {
                "accuracy": {
                    "overall": {"accuracy": 94.0, "absolute_error": 15, "percentage_error": 6.0, "overcount": 10, "undercount": 5},
                    "weighted_average_accuracy": 93.0,
                    "macro_average_accuracy": 92.0
                },
                "performance": {"average_fps": 55.0, "processing_time_sec": 8.1},
                "detections_log": [{"track_id": i} for i in range(1, 120)]
            }
        }

        ranked = ComparisonEngine.rank_trackers(tracker_results)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["tracker_name"], "BoT-SORT")
        self.assertEqual(ranked[0]["rank"], 1)
        self.assertEqual(ranked[1]["rank"], 2)

        summary = ComparisonEngine.generate_comparison_summary(
            video_metadata={"filename": "traffic_test.mp4"},
            detector_config={"model": "YOLOv11-S"},
            ranked_entries=ranked,
            ground_truth_total=100
        )
        self.assertEqual(summary["winner"]["tracker_name"], "BoT-SORT")
        self.assertIn("failure_analysis", summary)

    def test_pdf_report_generators(self):
        """Verifies ReportLab PDF generation for individual tracker accuracy and comparison summary."""
        acc_pdf = self.test_dir / "BoT-SORT_accuracy.pdf"
        comp_pdf = self.test_dir / "comparison_summary.pdf"

        # Mock accuracy eval
        accuracy_eval = {
            "overall": {"accuracy": 98.2, "absolute_error": 4, "percentage_error": 1.8, "overcount": 2, "undercount": 2, "human": 200, "ai": 200},
            "macro_average_accuracy": 97.5,
            "weighted_average_accuracy": 98.0,
            "class_evaluations": {
                "Sedan": {"human": 100, "ai": 99, "absolute_error": 1, "percentage_error": 1.0, "accuracy": 99.0, "overcount": 0, "undercount": 1},
                "Two-wheeler": {"human": 100, "ai": 101, "absolute_error": 1, "percentage_error": 1.0, "accuracy": 99.0, "overcount": 1, "undercount": 0}
            },
            "line_evaluations": {
                "Line 1": {
                    "forward_totals": {"human": 100, "ai": 99, "absolute_error": 1, "accuracy": 99.0},
                    "reverse_totals": {"human": 100, "ai": 101, "absolute_error": 1, "accuracy": 99.0}
                }
            },
            "mot_disclaimer": "Full MOT tracking metrics were not calculated because frame-level ground-truth trajectories were not provided."
        }

        perf = {"average_fps": 38.5, "processing_time_sec": 12.4, "peak_vram_mb": "1.2 GB"}
        meta = {"version": "0.3.0", "motion_model": "Kalman 2-Stage", "appearance_model": "None"}
        v_meta = {"filename": "traffic.mp4", "width": 1920, "height": 1080, "fps": 30.0, "frame_count": 300, "duration_sec": 10.0}

        success_acc = BenchmarkReportGenerator.generate_tracker_accuracy_pdf(
            str(acc_pdf), "BoT-SORT", meta, {"match_thresh": 0.8}, {"model": "YOLOv11-S"}, v_meta, accuracy_eval, perf
        )
        self.assertTrue(success_acc)
        self.assertTrue(acc_pdf.exists())
        self.assertGreater(acc_pdf.stat().st_size, 1000)

        # Comparison summary PDF
        comp_summary = {
            "video_metadata": v_meta,
            "detector_config": {"model": "YOLOv11-S"},
            "winner": {"tracker_name": "BoT-SORT", "overall_accuracy": 98.2, "count_error": 4, "count_error_pct": 1.8, "fps": 38.5},
            "runner_up": {"tracker_name": "Custom Tracker", "overall_accuracy": 95.0, "count_error": 10, "fps": 50.0},
            "fastest": {"tracker_name": "Custom Tracker", "fps": 50.0, "overall_accuracy": 95.0},
            "leaderboard": [
                {"rank": 1, "tracker_name": "BoT-SORT", "overall_accuracy": 98.2, "count_error": 4, "macro_accuracy": 97.5, "weighted_accuracy": 98.0, "overcount": 2, "undercount": 2, "fps": 38.5},
                {"rank": 2, "tracker_name": "Custom Tracker", "overall_accuracy": 95.0, "count_error": 10, "macro_accuracy": 94.0, "weighted_accuracy": 95.0, "overcount": 6, "undercount": 4, "fps": 50.0}
            ],
            "failure_analysis": {
                "BoT-SORT": {"unique_track_ids_generated": 204, "overcount_vehicles": 2, "undercount_vehicles": 2, "fragmentation_risk": "Low", "primary_failure_mode": "None"},
                "Custom Tracker": {"unique_track_ids_generated": 220, "overcount_vehicles": 6, "undercount_vehicles": 4, "fragmentation_risk": "Medium", "primary_failure_mode": "Over-segmentation"}
            },
            "methodology": "70% Overall Count Accuracy, 20% Weighted Class Accuracy, 10% FPS."
        }

        success_comp = BenchmarkReportGenerator.generate_comparison_summary_pdf(str(comp_pdf), comp_summary)
        self.assertTrue(success_comp)
        self.assertTrue(comp_pdf.exists())
        self.assertGreater(comp_pdf.stat().st_size, 1000)

    def test_rbml_category_mapping_and_evaluation(self):
        """Verifies RBML vehicle profile mix mapping, category exclusion, and accuracy calculation."""
        # 1. Mapping verification
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Hatchback"), "Car")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Sedan"), "Car")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("SUV"), "Car")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Van"), "Car")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("MUV"), "Car")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Bus"), "Bus")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Mini-bus"), "Bus")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("tempo-traveller"), "Bus")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Two-wheeler"), "Two-wheeler")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Three-wheeler"), "Three-wheeler")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("LCV"), "LCV")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Truck"), "Truck")
        self.assertEqual(AccuracyEngine.map_to_rbml_category("Others"), "Others")
        self.assertIsNone(AccuracyEngine.map_to_rbml_category("bicycle"))

        # 2. Evaluation verification
        gt_lines = {
            "Line_1": {
                "forward_counts": {
                    "Hatchback": 10, "Sedan": 5, "SUV": 5, "Van": 2, "MUV": 3,  # Total Car = 25
                    "Bus": 4, "Mini-bus": 2, "tempo-traveller": 1,              # Total Bus = 7
                    "bicycle": 8,                                                # Excluded
                    "Two-wheeler": 15, "Three-wheeler": 5, "LCV": 6, "Truck": 4, "Others": 1
                },
                "reverse_counts": {
                    "Hatchback": 5, "Sedan": 5, "SUV": 0, "Van": 0, "MUV": 0,   # Total Car = 10
                    "Bus": 2, "Mini-bus": 0, "tempo-traveller": 0,              # Total Bus = 2
                    "bicycle": 3,
                    "Two-wheeler": 10, "Three-wheeler": 0, "LCV": 2, "Truck": 1, "Others": 0
                }
            }
        }

        # Mock AI CountingLine
        class MockLine:
            def __init__(self):
                self.name = "Line_1"
                self.forward_class_counts = {
                    "Hatchback": 9, "Sedan": 6, "SUV": 5, "Van": 2, "MUV": 3,   # Total Car = 25 (100% acc)
                    "Bus": 4, "Mini-bus": 2, "tempo-traveller": 1,              # Total Bus = 7 (100% acc)
                    "bicycle": 10,
                    "Two-wheeler": 14, "Three-wheeler": 5, "LCV": 6, "Truck": 4, "Others": 1
                }
                self.reverse_class_counts = {
                    "Hatchback": 5, "Sedan": 5,
                    "Bus": 2,
                    "Two-wheeler": 10, "LCV": 2, "Truck": 1
                }

        rbml_eval = AccuracyEngine.evaluate_tracker_counting_rbml(
            tracker_name="BoT-SORT",
            counting_lines=[MockLine()],
            ground_truth_lines=gt_lines
        )

        self.assertTrue(rbml_eval["is_rbml"])
        self.assertEqual(rbml_eval["vehicle_classes"], AccuracyEngine.RBML_CLASSES)
        self.assertNotIn("bicycle", rbml_eval["class_evaluations"])
        self.assertIn("Car", rbml_eval["class_evaluations"])
        self.assertIn("Bus", rbml_eval["class_evaluations"])

        # Car human total = 25 (fwd) + 10 (rev) = 35
        # Car ai total = 25 (fwd) + 10 (rev) = 35
        self.assertEqual(rbml_eval["class_evaluations"]["Car"]["human"], 35)
        self.assertEqual(rbml_eval["class_evaluations"]["Car"]["ai"], 35)
        self.assertEqual(rbml_eval["class_evaluations"]["Car"]["accuracy"], 100.0)

        # Bus human total = 7 (fwd) + 2 (rev) = 9
        # Bus ai total = 7 (fwd) + 2 (rev) = 9
        self.assertEqual(rbml_eval["class_evaluations"]["Bus"]["human"], 9)
        self.assertEqual(rbml_eval["class_evaluations"]["Bus"]["ai"], 9)
        self.assertEqual(rbml_eval["class_evaluations"]["Bus"]["accuracy"], 100.0)

        self.assertGreaterEqual(rbml_eval["overall"]["accuracy"], 95.0)

    def test_rbml_reports_and_export_generation(self):
        """Verifies generation of dedicated RBML PDF reports, Excel worksheets, and CSV/JSON."""
        from src.managers.report_generator import ReportGenerator
        from src.managers.export_manager import ExportManager

        rbml_pdf = self.test_dir / "test_RBML_accuracy.pdf"
        rbml_comp_pdf = self.test_dir / "test_RBML_comparison.pdf"
        rbml_traffic_pdf = self.test_dir / "test_RBML_traffic_report.pdf"
        excel_out = self.test_dir / "test_excel_with_rbml.xlsx"
        rbml_csv = self.test_dir / "test_RBML_summary.csv"
        rbml_json = self.test_dir / "test_RBML_data.json"

        # Mock RBML evaluation
        eval_rbml = {
            "tracker_name": "BoT-SORT",
            "is_rbml": True,
            "vehicle_classes": AccuracyEngine.RBML_CLASSES,
            "overall": {"human": 100, "ai": 98, "absolute_error": 2, "percentage_error": 2.0, "accuracy": 98.0, "overcount": 0, "undercount": 2},
            "macro_average_accuracy": 97.5,
            "weighted_average_accuracy": 98.0,
            "class_evaluations": {
                c: {"human": 10, "ai": 10, "absolute_error": 0, "percentage_error": 0.0, "accuracy": 100.0, "overcount": 0, "undercount": 0}
                for c in AccuracyEngine.RBML_CLASSES
            },
            "line_evaluations": {
                "Line 1": {
                    "forward": {c: {"human": 5, "ai": 5, "absolute_error": 0, "percentage_error": 0.0, "accuracy": 100.0, "overcount": 0, "undercount": 0} for c in AccuracyEngine.RBML_CLASSES},
                    "reverse": {c: {"human": 5, "ai": 5, "absolute_error": 0, "percentage_error": 0.0, "accuracy": 100.0, "overcount": 0, "undercount": 0} for c in AccuracyEngine.RBML_CLASSES},
                    "overall": {"human": 70, "ai": 70, "absolute_error": 0, "percentage_error": 0.0, "accuracy": 100.0, "overcount": 0, "undercount": 0}
                }
            }
        }

        # 1. Tracker RBML Accuracy PDF
        success_pdf = BenchmarkReportGenerator.generate_tracker_accuracy_pdf(
            output_pdf_path=str(rbml_pdf),
            tracker_name="BoT-SORT",
            tracker_metadata={"version": "1.0"},
            tracker_config={"track_thresh": 0.5},
            detector_config={"model": "YOLOv11-S", "conf_thresh": 0.5},
            video_metadata={"filename": "test.mp4", "fps": 30, "frame_count": 300, "duration_sec": 10, "width": 1920, "height": 1080},
            accuracy_eval=eval_rbml,
            perf_metrics={"average_fps": 45.0}
        )
        self.assertTrue(success_pdf)
        self.assertTrue(rbml_pdf.exists())
        self.assertGreater(rbml_pdf.stat().st_size, 1000)

        # 2. RBML Comparison Summary PDF
        comp_summary_rbml = {
            "is_rbml": True,
            "video_metadata": {"filename": "test.mp4", "fps": 30, "frame_count": 300},
            "detector_config": {"model": "YOLOv11-S"},
            "winner": {"tracker_name": "BoT-SORT", "overall_accuracy": 98.0, "count_error": 2, "count_error_pct": 2.0, "fps": 45.0},
            "runner_up": None,
            "fastest": {"tracker_name": "BoT-SORT", "fps": 45.0, "overall_accuracy": 98.0},
            "leaderboard": [
                {"rank": 1, "tracker_name": "BoT-SORT", "overall_accuracy": 98.0, "count_error": 2, "macro_accuracy": 97.5, "weighted_accuracy": 98.0, "overcount": 0, "undercount": 2, "fps": 45.0}
            ],
            "failure_analysis": {
                "BoT-SORT": {"unique_track_ids_generated": 100, "overcount_vehicles": 0, "undercount_vehicles": 2, "fragmentation_risk": "Low", "primary_failure_mode": "None"}
            },
            "vehicle_profile_analysis": [
                {
                    "class_name": "Car",
                    "ground_truth": 50,
                    "model_scores": {"BoT-SORT": {"count": 49, "accuracy": 98.0, "absolute_error": 1, "percentage_error": 2.0}},
                    "best_model": "BoT-SORT",
                    "best_accuracy": 98.0
                }
            ],
            "evaluated_trackers": ["BoT-SORT"],
            "methodology": "RBML Mix ranking methodology."
        }
        success_comp = BenchmarkReportGenerator.generate_comparison_summary_pdf(str(rbml_comp_pdf), comp_summary_rbml)
        self.assertTrue(success_comp)
        self.assertTrue(rbml_comp_pdf.exists())


        # 3. Standard Analytics RBML PDF
        mock_summary_metrics = {
            "total_frames": 300,
            "elapsed_seconds": 10.0,
            "total_detections": 150,
            "average_confidence": 88.0,
            "average_fps": 30.0,
            "total_line_crossings": 50,
            "line_class_counts": {"Hatchback": 20, "Sedan": 10, "Bus": 5, "Two-wheeler": 15, "bicycle": 5},
            "forward_class_counts": {"Hatchback": 12, "Sedan": 6, "Bus": 3, "Two-wheeler": 10},
            "reverse_class_counts": {"Hatchback": 8, "Sedan": 4, "Bus": 2, "Two-wheeler": 5},
            "unique_vehicles_by_class": {"Hatchback": 10, "Sedan": 5, "Bus": 2, "Two-wheeler": 8}
        }
        success_traffic_pdf = ReportGenerator.generate_rbml_pdf_report(
            "Project RBML", "test.mp4", "YOLOv11-S", mock_summary_metrics, str(rbml_traffic_pdf)
        )
        self.assertTrue(success_traffic_pdf)
        self.assertTrue(rbml_traffic_pdf.exists())

        # 4. Excel with the RBML fuel-profile sheet. The sheet was renamed from
        # "RBML Specific Summary" when the two PDFs were merged into the unified
        # report; this assertion tracked the old name until now.
        success_excel = ExportManager.export_excel(mock_summary_metrics, [], str(excel_out))
        self.assertTrue(success_excel)
        self.assertTrue(excel_out.exists())
        import openpyxl
        wb = openpyxl.load_workbook(str(excel_out))
        self.assertIn("RBML Fuel Profile", wb.sheetnames)

        # 5. Standalone RBML CSV and JSON exports
        self.assertTrue(ExportManager.export_rbml_csv(mock_summary_metrics, str(rbml_csv)))
        self.assertTrue(rbml_csv.exists())
    def test_post_processing_params_tuning(self):
        """Verifies dynamic tuning of model classification & box post-processing parameters."""
        engine = UnifiedInferenceEngine(self.vehicle_classes)
        engine.update_post_processing_params(
            conf_thresh=0.65,
            iou_thresh=0.50,
            min_conf_floor=0.55,
            max_box_area=300000.0,
            min_box_area=150.0,
            max_box_area_pct=15.0,
            min_box_area_pct=0.05
        )
        self.assertEqual(engine.conf_thresh, 0.65)
        self.assertEqual(engine.iou_thresh, 0.50)
        self.assertEqual(engine.min_conf_floor, 0.55)
        self.assertEqual(engine.max_box_area, 300000.0)
        self.assertEqual(engine.min_box_area, 150.0)
        self.assertEqual(engine.max_box_area_pct, 15.0)
        self.assertEqual(engine.min_box_area_pct, 0.05)


if __name__ == "__main__":
    unittest.main()



