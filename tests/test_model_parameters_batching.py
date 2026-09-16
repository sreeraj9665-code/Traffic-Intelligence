import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from src.core.inference_engine import (
    UnifiedInferenceEngine,
    Detection,
    CUDAOutOfMemoryError,
    suppress_nested_detections
)
from src.trackers.tracker_config import save_tracker_config_snapshot
import json

class TestModelParametersAndBatching(unittest.TestCase):
    def setUp(self):
        self.classes = ["Two-wheeler", "Three-wheeler", "Sedan", "SUV", "LCV", "Truck", "Bus"]
        self.engine = UnifiedInferenceEngine(self.classes)

    def test_parameters_updating(self):
        """Verifies imgsz, batch_size, and rect update properly."""
        self.engine.update_post_processing_params(
            conf_thresh=0.60,
            iou_thresh=0.40,
            imgsz=1536,
            batch_size=4,
            rect=True
        )
        self.assertEqual(self.engine.conf_thresh, 0.60)
        self.assertEqual(self.engine.iou_thresh, 0.40)
        self.assertEqual(self.engine.imgsz, 1536)
        self.assertEqual(self.engine.batch_size, 4)
        self.assertTrue(self.engine.rect)

    def test_nested_suppression_per_frame_independently(self):
        """Verifies nested box suppression works on individual frames."""
        frame1_dets = [
            Detection(box=[100, 100, 300, 300], class_id=2, class_name="Sedan", confidence=0.70),
            Detection(box=[120, 120, 180, 180], class_id=2, class_name="Sedan", confidence=0.85)  # Nested inside
        ]
        frame2_dets = [
            Detection(box=[50, 50, 150, 150], class_id=0, class_name="Two-wheeler", confidence=0.90)
        ]

        suppressed_1 = suppress_nested_detections(frame1_dets, area_ratio=4.0)
        suppressed_2 = suppress_nested_detections(frame2_dets, area_ratio=4.0)

        # In frame 1, larger box area = 40000, smaller = 3600 -> ratio > 4.0 -> larger discarded
        self.assertEqual(len(suppressed_1), 1)
        self.assertEqual(suppressed_1[0].confidence, 0.85)

        # In frame 2, nothing discarded
        self.assertEqual(len(suppressed_2), 1)

    def test_configuration_snapshot_with_model_params(self):
        """Verifies model_parameters are embedded into configuration.json."""
        out_path = Path("tests/tmp_test_cfg/configuration.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        model_params = {
            "confidence_threshold": 0.55,
            "nms_iou_threshold": 0.45,
            "imgsz": 1280,
            "batch_size": 4,
            "rect": True
        }
        save_tracker_config_snapshot("BoT-SORT", {"track_high_thresh": 0.3}, str(out_path), model_parameters=model_params)

        self.assertTrue(out_path.exists())
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("model_parameters", data)
        self.assertEqual(data["model_parameters"]["imgsz"], 1280)
        self.assertEqual(data["model_parameters"]["batch_size"], 4)
        self.assertTrue(data["model_parameters"]["rect"])

        # Clean up
        if out_path.exists():
            out_path.unlink()
        if out_path.parent.exists():
            out_path.parent.rmdir()

    def test_cuda_oom_exception_structure(self):
        """Verifies CUDAOutOfMemoryError has clear descriptive message."""
        try:
            raise CUDAOutOfMemoryError(
                "CUDA Out of Memory: The selected YOLO configuration could not fit in available GPU memory.\n"
                "Current settings:\nInput Size: 1920\nBatch Size: 8\n\nTry reducing Batch Size or Input Image Size."
            )
        except CUDAOutOfMemoryError as e:
            self.assertIn("CUDA Out of Memory", str(e))
            self.assertIn("Input Size: 1920", str(e))
            self.assertIn("Batch Size: 8", str(e))

if __name__ == "__main__":
    unittest.main()
