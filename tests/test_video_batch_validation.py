import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import json
import numpy as np
from src.core.inference_engine import UnifiedInferenceEngine
from src.managers.benchmark_report_generator import BenchmarkReportGenerator

def test_pipeline():
    print("=== Testing YOLO Rectangular & Batched Inference on Real Video ===")
    vid_path = r"test Videos\1080p_30fps_60sec.mp4"
    if not os.path.exists(vid_path):
        print(f"Video {vid_path} not found, searching for mp4...")
        for p in Path("test Videos").glob("*.mp4"):
            vid_path = str(p)
            break
    print(f"Using video: {vid_path}")

    cap = cv2.VideoCapture(vid_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Video source properties: {width}x{height} @ {fps:.1f} FPS")

    # Read 8 consecutive test frames
    frames = []
    for _ in range(8):
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
    cap.release()
    print(f"Read {len(frames)} frames for batch testing.")

    classes = [
        "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck",
        "Three-wheeler", "Two-wheeler", "LCV", "Mini-bus",
        "tempo-traveller", "bicycle", "Van", "Others"
    ]

    engine = UnifiedInferenceEngine(classes, device="cuda", conf_thresh=0.50, iou_thresh=0.45)
    model_info = {
        "id": "YOLOv11-S",
        "architecture": "YOLOv11",
        "local_weight_path": r"models_cache\weights\YOLOv11-S\UVH-26-MV-YOLOv11-S.pt"
    }
    initialized = engine.initialize_model(model_info)
    assert initialized, "Failed to initialize YOLO model"
    print("Model initialized successfully on device:", engine.device)

    # Test 1: Batch = 1 with rect = True, imgsz = 1280
    engine.update_post_processing_params(imgsz=1280, batch_size=1, rect=True)
    res_b1 = []
    for fr in frames:
        dets = engine.process_batch([fr])[0]
        res_b1.append(dets)
    print(f"Batch=1 completed: {len(res_b1)} frame results.")
    for i, d in enumerate(res_b1):
        print(f"  Frame {i+1}: {len(d)} detections")
        for det in d[:2]:
            print(f"    Sample: {det.class_name} ({det.confidence:.2f}) box={det.box}")
            assert 0 <= det.box[0] <= width, "Box X1 out of bounds"
            assert 0 <= det.box[1] <= height, "Box Y1 out of bounds"
            assert 0 <= det.box[2] <= width, "Box X2 out of bounds"
            assert 0 <= det.box[3] <= height, "Box Y2 out of bounds"

    # Test 2: Batch = 2 with rect = True, imgsz = 1280
    engine.update_post_processing_params(imgsz=1280, batch_size=2, rect=True)
    res_b2 = []
    for i in range(0, len(frames), 2):
        chunk = frames[i:i+2]
        chunk_dets = engine.process_batch(chunk)
        res_b2.extend(chunk_dets)
    print(f"Batch=2 completed: {len(res_b2)} frame results.")
    assert len(res_b2) == len(res_b1), f"Frame count mismatch: {len(res_b2)} vs {len(res_b1)}"
    for i in range(len(res_b1)):
        assert len(res_b1[i]) == len(res_b2[i]), f"Detection count mismatch at frame {i}: {len(res_b1[i])} vs {len(res_b2[i])}"

    # Test 3: Batch = 4 with rect = True, imgsz = 1280
    engine.update_post_processing_params(imgsz=1280, batch_size=4, rect=True)
    res_b4 = []
    for i in range(0, len(frames), 4):
        chunk = frames[i:i+4]
        chunk_dets = engine.process_batch(chunk)
        res_b4.extend(chunk_dets)
    print(f"Batch=4 completed: {len(res_b4)} frame results.")
    assert len(res_b4) == len(res_b1), f"Frame count mismatch: {len(res_b4)} vs {len(res_b1)}"
    for i in range(len(res_b1)):
        assert len(res_b1[i]) == len(res_b4[i]), f"Detection count mismatch at frame {i}: {len(res_b1[i])} vs {len(res_b4[i])}"

    # Test 4: Report Generation with new Model Parameters
    print("\nTesting PDF Report Generation with new Model Parameters...")
    out_dir = Path("tests/tmp_report_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker_pdf = str(out_dir / "test_tracker_accuracy.pdf")
    comp_pdf = str(out_dir / "test_comp_summary.pdf")

    v_meta = {"filename": "1080p_30fps_60sec.mp4", "width": width, "height": height, "fps": fps, "frame_count": 8, "duration_sec": 8/fps}
    det_cfg = {
        "model": "YOLOv11-S",
        "conf_thresh": 0.50,
        "iou_thresh": 0.45,
        "imgsz": 1280,
        "batch_size": 4,
        "rect": True,
        "nested_box_area_ratio": 4.0,
        "nested_box_dimension_ratio": 3.0,
        "nested_box_confidence_gap": 0.05
    }
    t_meta = {"motion_model": "Kalman Filter", "appearance_model": "None"}
    acc_eval = {
        "overall": {"human": 20, "ai": 19, "absolute_error": 1, "accuracy": 95.0, "overcount": 0, "undercount": 1, "percentage_error": 5.0},
        "macro_average_accuracy": 94.0,
        "weighted_average_accuracy": 95.0,
        "class_evaluations": {},
        "line_evaluations": {}
    }
    perf = {"average_fps": 32.5, "processing_time_sec": 0.25, "peak_vram_mb": "250 MB"}

    success1 = BenchmarkReportGenerator.generate_tracker_accuracy_pdf(
        tracker_pdf, "BoT-SORT", t_meta, {"track_high_thresh": 0.25}, det_cfg, v_meta, acc_eval, perf
    )
    assert success1 and os.path.exists(tracker_pdf), "Failed to generate tracker accuracy PDF"
    print(f"Generated Tracker PDF: {tracker_pdf} ({os.path.getsize(tracker_pdf)} bytes)")

    comp_summary = {
        "video_metadata": v_meta,
        "detector_config": det_cfg,
        "winner": {"tracker_name": "BoT-SORT", "overall_accuracy": 95.0, "count_error": 1, "count_error_pct": 5.0, "fps": 32.5},
        "runner_up": None,
        "fastest": {"tracker_name": "BoT-SORT", "fps": 32.5, "overall_accuracy": 95.0},
        "leaderboard": [
            {"rank": 1, "tracker_name": "BoT-SORT", "overall_accuracy": 95.0, "count_error": 1, "macro_accuracy": 94.0, "weighted_accuracy": 95.0, "overcount": 0, "undercount": 1, "fps": 32.5}
        ],
        "failure_analysis": {
            "BoT-SORT": {"unique_track_ids_generated": 20, "overcount_vehicles": 0, "undercount_vehicles": 1, "fragmentation_risk": "Low", "primary_failure_mode": "None"}
        },
        "vehicle_profile_analysis": []
    }
    success2 = BenchmarkReportGenerator.generate_comparison_summary_pdf(comp_pdf, comp_summary)
    assert success2 and os.path.exists(comp_pdf), "Failed to generate comparison summary PDF"
    print(f"Generated Comparison PDF: {comp_pdf} ({os.path.getsize(comp_pdf)} bytes)")

    # Clean up test output
    import shutil
    shutil.rmtree(out_dir, ignore_errors=True)
    print("\n>>> ALL VALIDATION CHECKS PASSED PERFECTLY! <<<")

if __name__ == "__main__":
    test_pipeline()
