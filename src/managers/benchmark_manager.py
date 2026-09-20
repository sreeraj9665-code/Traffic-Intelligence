import os
import cv2
import time
import json
import psutil
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from PySide6.QtCore import QThread, Signal


from src.core.inference_engine import UnifiedInferenceEngine, Detection, CUDAOutOfMemoryError
from src.core.counting_engine import CountingEngine, CountingLine
from src.core.ground_truth_manager import GroundTruthManager
from src.core.accuracy_engine import AccuracyEngine
from src.core.comparison_engine import ComparisonEngine
from src.trackers.tracker_registry import TrackerRegistry
from src.trackers.tracker_config import get_default_tracker_config, save_tracker_config_snapshot
from src.managers.video_manager import get_video_metadata_stem
from src.managers.report_generator import ReportGenerator
from src.managers.export_manager import ExportManager
from src.managers.benchmark_report_generator import BenchmarkReportGenerator
from src.utils.image_utils import draw_detections
from src.utils.logger import app_logger

# Folder naming convention mapping required by Section 14
TRACKER_FOLDER_NAMES = {
    "Custom Tracker": "Custom_Tracker",
    "BoT-SORT": "BoT-SORT",
    "OC-SORT": "OC-SORT",
    "TrackTrack": "TrackTrack",
    "BoostTrack++": "BoostTrack++"
}

def _merge_class_counts(dicts):
    """Sum per-class counters across lines."""
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


class BenchmarkWorker(QThread):
    """
    Multi-Tracker Benchmarking Worker executing the scientific comparison pipeline:
    Common Video -> Common Frozen YOLO -> Multiple Independent Trackers ->
    Shared Counting Lines -> Individual Accuracy Evaluations -> Ranked Comparison.
    """
    # Signals for UI progress tracking (Section 33)
    phase_changed = Signal(str, str)  # phase_name, tracker_name
    progress_updated = Signal(str, float, float, int)  # tracker_key, percent, fps, frame_idx
    tracker_completed = Signal(str, dict)  # tracker_name, tracker_results
    tracker_failed = Signal(str, str)  # tracker_name, error_reason
    benchmark_finished = Signal(dict)  # comparison_summary
    error_occurred = Signal(str, str, str)  # title, message, fix
    stage_changed = Signal(str, str)  # stage name, status: running | done | failed

    def __init__(
        self,
        video_path: str,
        selected_trackers: List[str],
        tracker_configs: Dict[str, Dict[str, Any]],
        inference_engine: UnifiedInferenceEngine,
        counting_lines: List[CountingLine],
        ground_truth_manager: GroundTruthManager,
        class_colors: Dict[str, tuple],
        output_base_dir: Optional[str] = None,
        lane_method: str = "clustering"
    ):
        super().__init__()
        self.video_path = video_path
        self.selected_trackers = selected_trackers
        self.tracker_configs = tracker_configs
        self.inference_engine = inference_engine
        self.counting_lines_template = counting_lines
        self.ground_truth_manager = ground_truth_manager
        self.class_colors = class_colors
        self.output_base_dir = output_base_dir
        self.lane_method = lane_method

        self._is_cancelled = False
        self._is_paused = False

    def cancel(self):
        self._is_cancelled = True

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def run(self):
        try:
            self._execute_benchmark()
        except Exception as e:
            app_logger.error(f"Critical error during benchmarking: {e}")
            self.error_occurred.emit("Benchmark Execution Error", str(e), "Check input video and tracker dependencies.")

    def _execute_benchmark(self):
        p_vid = Path(self.video_path).resolve()
        if not p_vid.exists():
            self.error_occurred.emit("Video Not Found", f"Cannot open {self.video_path}", "Select an existing video.")
            return

        stem = get_video_metadata_stem(str(p_vid))
        ext = p_vid.suffix or ".mp4"

        # ----------------------------------------------------
        # STEP 1 & 2: Setup Section 14 Directory Structure & Metadata
        # ----------------------------------------------------
        root_out = Path(self.output_base_dir) if self.output_base_dir else (p_vid.parent / stem)
        root_out.mkdir(parents=True, exist_ok=True)

        orig_src_dir = root_out / "Original_Source"
        common_det_dir = root_out / "Common_Detections"
        comparison_dir = root_out / "Comparison"

        orig_src_dir.mkdir(parents=True, exist_ok=True)
        common_det_dir.mkdir(parents=True, exist_ok=True)
        comparison_dir.mkdir(parents=True, exist_ok=True)

        # Move or link original video into Original_Source
        orig_dest = orig_src_dir / f"{p_vid.name}"
        if p_vid != orig_dest and not orig_dest.exists():
            try:
                shutil.copy2(str(p_vid), str(orig_dest))
            except Exception as e:
                app_logger.warning(f"Could not copy source video to Original_Source: {e}")

        cap = cv2.VideoCapture(str(p_vid))
        if not cap.isOpened():
            self.error_occurred.emit("Video Decode Error", "Could not decode video file with OpenCV.", "Verify video codec.")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = frame_count / fps if fps > 0 else 0.0

        video_metadata = {
            "filename": p_vid.name,
            "stem": stem,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_sec": duration_sec
        }

        # ----------------------------------------------------
        # STEP 3 & 4: Frozen YOLO Detector Common Inference Pass
        # ----------------------------------------------------
        self.phase_changed.emit("DETECTION", "YOLOv11 Detector (Frozen Baseline)")
        app_logger.info(f"Starting Common YOLO detection pass on {p_vid.name}")

        batch_size_val = int(getattr(self.inference_engine, "batch_size", 1))
        imgsz_val = int(getattr(self.inference_engine, "imgsz", 1280))
        rect_val = bool(getattr(self.inference_engine, "rect", True))

        detector_config = {
            "model": getattr(self.inference_engine, "active_model_id", "YOLOv11-S"),
            "conf_thresh": getattr(self.inference_engine, "conf_thresh", 0.50),
            "iou_thresh": getattr(self.inference_engine, "iou_thresh", 0.45),
            "device": getattr(self.inference_engine, "device", "cuda"),
            "imgsz": imgsz_val,
            "batch_size": batch_size_val,
            "rect": rect_val,
            "nested_box_area_ratio": getattr(self.inference_engine, "nested_box_area_ratio", 4.0),
            "nested_box_dimension_ratio": getattr(self.inference_engine, "nested_box_dimension_ratio", 3.0),
            "nested_box_confidence_gap": getattr(self.inference_engine, "nested_box_confidence_gap", 0.05),
        }

        common_detections_by_frame: List[List[Dict[str, Any]]] = []
        raw_frames_cache = []  # For shorter benchmark videos or re-reading from disk
        use_memory_cache = (frame_count > 0 and frame_count <= 600)

        f_idx = 0
        t_det_start = time.time()
        buffer_frames: List[np.ndarray] = []

        def _flush_batch_frames(frames_to_process: List[np.ndarray]) -> bool:
            nonlocal common_detections_by_frame, raw_frames_cache, f_idx
            if not frames_to_process:
                return True
            t0 = time.time()
            try:
                batch_dets = self.inference_engine.process_batch(frames_to_process)
            except CUDAOutOfMemoryError as oom:
                cap.release()
                app_logger.error(f"CUDA Out of Memory in YOLO detection: {oom}")
                self.error_occurred.emit(
                    "CUDA Out of Memory",
                    f"The selected YOLO configuration could not fit in available GPU memory.\n\n"
                    f"Current settings:\nInput Size: {imgsz_val}\nBatch Size: {batch_size_val}\n\n"
                    f"Try reducing Batch Size or Input Image Size.",
                    "Reduce Batch Size to 1 or 2, or lower Input Size (imgsz)."
                )
                return False
            except Exception as ex:
                cap.release()
                err_str = str(ex)
                app_logger.error(f"Detection error in YOLO pass: {err_str}")
                if "out of memory" in err_str.lower():
                    self.error_occurred.emit(
                        "CUDA Out of Memory",
                        f"The selected YOLO configuration could not fit in available GPU memory.\n\n"
                        f"Current settings:\nInput Size: {imgsz_val}\nBatch Size: {batch_size_val}\n\n"
                        f"Try reducing Batch Size or Input Image Size.",
                        "Reduce Batch Size to 1 or 2, or lower Input Size (imgsz)."
                    )
                else:
                    self.error_occurred.emit("Detection Error", f"YOLO detection failed: {ex}", "Check model configuration.")
                return False

            elapsed_b = time.time() - t0
            b_fps = len(frames_to_process) / max(1e-4, elapsed_b)

            for frame_dets in batch_dets:
                serialized = [d.to_dict() for d in frame_dets]
                common_detections_by_frame.append(serialized)

            if use_memory_cache:
                for fr in frames_to_process:
                    raw_frames_cache.append(fr.copy())

            pct = (f_idx / frame_count * 100.0) if frame_count > 0 else 0.0
            self.progress_updated.emit("YOLO Detection", pct, b_fps, f_idx)
            return True

        while cap.isOpened() and not self._is_cancelled:
            while self._is_paused and not self._is_cancelled:
                time.sleep(0.1)
            if self._is_cancelled:
                break

            ret, frame = cap.read()
            if not ret:
                break

            f_idx += 1
            buffer_frames.append(frame)

            if len(buffer_frames) >= batch_size_val:
                success = _flush_batch_frames(buffer_frames)
                buffer_frames = []
                if not success:
                    return

        # Flush any remaining frames at end of stream
        if buffer_frames and not self._is_cancelled:
            success = _flush_batch_frames(buffer_frames)
            buffer_frames = []
            if not success:
                return

        cap.release()

        if self._is_cancelled:
            return

        det_duration = time.time() - t_det_start

        # Save Common Detections JSON (Section 14)
        common_det_json = common_det_dir / f"{stem}_detections.json"
        with open(common_det_json, "w", encoding="utf-8") as f:
            json.dump({
                "video": video_metadata,
                "detector_config": detector_config,
                "frames_count": len(common_detections_by_frame),
                "detections_by_frame": common_detections_by_frame
            }, f, indent=2)
        app_logger.info(f"Saved common detections to {common_det_json}")

        # ----------------------------------------------------
        # STEP 5, 6, 7, 8: Dispatch to Each Selected Tracker
        # ----------------------------------------------------
        tracker_results: Dict[str, Dict[str, Any]] = {}

        for tracker_name in self.selected_trackers:
            if self._is_cancelled:
                break

            folder_name = TRACKER_FOLDER_NAMES.get(tracker_name, tracker_name.replace(" ", "_"))
            t_dir = root_out / folder_name
            t_dir.mkdir(parents=True, exist_ok=True)

            self.phase_changed.emit("TRACKING", tracker_name)
            app_logger.info(f"Executing tracker benchmark for: {tracker_name}")

            # Instantiate Adapter
            try:
                cfg = self.tracker_configs.get(tracker_name) or get_default_tracker_config(tracker_name)
                adapter = TrackerRegistry.create_adapter(tracker_name, cfg)
            except Exception as e:
                err_msg = f"Failed to instantiate {tracker_name}: {e}"
                app_logger.error(err_msg)
                self.tracker_failed.emit(tracker_name, err_msg)
                continue

            # Save configuration snapshot JSON with model parameters (Section 29, 35)
            model_params_snapshot = {
                "confidence_threshold": detector_config.get("conf_thresh", 0.55),
                "nms_iou_threshold": detector_config.get("iou_thresh", 0.45),
                "imgsz": detector_config.get("imgsz", 1280),
                "batch_size": detector_config.get("batch_size", 1),
                "rect": detector_config.get("rect", True)
            }
            save_tracker_config_snapshot(tracker_name, cfg, str(t_dir / "configuration.json"), model_parameters=model_params_snapshot)

            # Clone counting lines for this specific tracker
            tracker_counting_engine = CountingEngine()
            for l in self.counting_lines_template:
                # The clone is positional, so anything past the first four args has to
                # be carried explicitly or the band is silently dropped and this path
                # benchmarks the line while the UI shows a band.
                tracker_counting_engine.add_line(
                    CountingLine(l.name, l.p1, l.p2, l.direction,
                                 band_half_width=getattr(l, "band_half_width", 0.0),
                                 fps=fps)
                )

            # Video Writer for this tracker's annotated video (Section 28)
            annotated_vid_path = str(t_dir / f"{stem}_annotated{ext}")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(annotated_vid_path, fourcc, fps, (width, height))

            # Performance monitoring
            t_start = time.time()
            frame_times = []
            tracker_detections_log: List[Dict[str, Any]] = []

            # Re-open video capture if not cached in memory
            stream_cap = None
            if not use_memory_cache:
                stream_cap = cv2.VideoCapture(str(p_vid))

            tracker_success = True
            t_frame_idx = 0

            for frame_idx, raw_det_dicts in enumerate(common_detections_by_frame, 1):
                if self._is_cancelled:
                    break

                while self._is_paused and not self._is_cancelled:
                    time.sleep(0.1)

                t_frame_idx = frame_idx
                t_f0 = time.time()

                # Get frame image
                if use_memory_cache and (frame_idx - 1) < len(raw_frames_cache):
                    curr_frame = raw_frames_cache[frame_idx - 1]
                elif stream_cap:
                    ret_s, curr_frame = stream_cap.read()
                    if not ret_s:
                        break
                else:
                    break

                # Convert raw detection dicts back into standard Detection instances
                dets_for_tracker = [
                    Detection(
                        box=d["box"],
                        class_id=d["class_id"],
                        class_name=d["class_name"],
                        confidence=d["confidence"]
                    ) for d in raw_det_dicts
                ]

                # Run tracker adapter
                try:
                    tracked_dets = adapter.update(
                        dets_for_tracker,
                        curr_frame,
                        frame_index=frame_idx,
                        timestamp=(frame_idx / fps),
                        video_id=stem
                    )
                except Exception as ex:
                    app_logger.error(f"Error during {tracker_name} frame update: {ex}")
                    tracker_success = False
                    self.tracker_failed.emit(tracker_name, str(ex))
                    break

                # Update shared counting line logic
                tracker_counting_engine.update(tracked_dets, adapter.get_trails(),
                                               frame_index=frame_idx,
                                               timestamp=(frame_idx / fps))

                # Log detections
                for td in tracked_dets:
                    tracker_detections_log.append({
                        "frame_index": frame_idx,
                        "timestamp": frame_idx / fps,
                        "track_id": td.track_id,
                        "class_id": td.class_id,
                        "class_name": td.class_name,
                        "confidence": td.confidence,
                        "box": td.box,
                        "area": (td.box[2] - td.box[0]) * (td.box[3] - td.box[1])
                    })

                # Measure frame throughput
                t_f_end = time.time()
                frame_times.append(t_f_end - t_f0)
                current_fps = 1.0 / max(1e-4, t_f_end - t_f0)

                # Render annotated video frame
                annotated_frame = draw_detections(
                    curr_frame,
                    tracked_dets,
                    self.class_colors,
                    show_labels=True,
                    show_confidence=True,
                    trails=adapter.get_trails(),
                    counting_lines=tracker_counting_engine.lines
                )

                # Overlay Tracker Name & Watermark (Section 28)
                cv2.putText(
                    annotated_frame,
                    f"Tracker: {tracker_name} | Frame: {frame_idx} | {current_fps:.1f} FPS",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                if writer:
                    writer.write(annotated_frame)

                pct_t = (frame_idx / len(common_detections_by_frame) * 100.0)
                self.progress_updated.emit(tracker_name, pct_t, current_fps, frame_idx)

            if stream_cap:
                stream_cap.release()
            if writer:
                writer.release()

            if not tracker_success or self._is_cancelled:
                adapter.release()
                continue

            # Performance stats
            total_t_proc = time.time() - t_start
            avg_t_fps = len(frame_times) / total_t_proc if total_t_proc > 0 else 0.0
            peak_fps = (1.0 / min(frame_times)) if frame_times and min(frame_times) > 0 else avg_t_fps
            min_fps = (1.0 / max(frame_times)) if frame_times and max(frame_times) > 0 else avg_t_fps

            perf_stats = {
                "processing_time_sec": total_t_proc,
                "average_fps": avg_t_fps,
                "peak_fps": peak_fps,
                "min_fps": min_fps,
                "peak_vram_mb": "CUDA Active" if detector_config["device"] == "cuda" else "N/A",
                "host_ram_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
            }

            # ----------------------------------------------------
            # STEP 9: Compute Accuracy Evaluation
            # ----------------------------------------------------
            v_classes = self.ground_truth_manager.vehicle_classes
            accuracy_eval = AccuracyEngine.evaluate_tracker_counting(
                tracker_name=tracker_name,
                counting_lines=tracker_counting_engine.lines,
                ground_truth_lines=self.ground_truth_manager.lines_gt,
                vehicle_classes=v_classes
            )

            # Generate Standard Files required by Section 14 & 29:
            # 1. SOURCE_data.json
            summary_metrics = {
                "total_frames": t_frame_idx,
                "elapsed_seconds": round(total_t_proc, 2),
                "total_detections": len(tracker_detections_log),
                "average_fps": round(avg_t_fps, 1),
                "average_confidence": round(float(np.mean([d['confidence'] for d in tracker_detections_log])) * 100, 1) if tracker_detections_log else 0.0,
                "total_line_crossings": sum(l.total_count for l in tracker_counting_engine.lines),
                "total_forward_crossings": sum(l.forward_count for l in tracker_counting_engine.lines),
                "total_reverse_crossings": sum(l.reverse_count for l in tracker_counting_engine.lines),
                "line_summary": [{
                    "name": l.name,
                    "direction": l.direction,
                    "total_count": l.total_count,
                    "forward_count": l.forward_count,
                    "reverse_count": l.reverse_count,
                    "class_counts": dict(l.class_counts),
                    "forward_class_counts": dict(l.forward_class_counts),
                    "reverse_class_counts": dict(l.reverse_class_counts)
                } for l in tracker_counting_engine.lines],
                "line_class_counts": _merge_class_counts(
                    [l.class_counts for l in tracker_counting_engine.lines]),
                "forward_class_counts": _merge_class_counts(
                    [l.forward_class_counts for l in tracker_counting_engine.lines]),
                "reverse_class_counts": _merge_class_counts(
                    [l.reverse_class_counts for l in tracker_counting_engine.lines]),
                "crossing_events": [e for l in tracker_counting_engine.lines
                                    for e in getattr(l, "crossing_events", [])],
            }

            # Length-based subclassification (LCV/UCV, HCV/MAV), post-loop over the
            # completed detections log - it needs every two-wheeler in the video to
            # build its local scale reference.
            summary_metrics["subclassification"] = {}
            try:
                from src.core import subclassification
                summary_metrics["subclassification"] = subclassification.run(
                    tracker_detections_log,
                    (video_metadata.get("width", 1920), video_metadata.get("height", 1080)))
            except Exception as sub_ex:
                app_logger.warning(f"Subclassification failed for {tracker_name}: {sub_ex}")

            # Automatic Lane Identification (lanes.json, track_lane_assignment.csv, lanes_overlay.png, etc.)
            discovered_lanes: List[Any] = []
            try:
                self.stage_changed.emit("Lane Identification", "running")
                from src.lane_identification.lane_detector import LaneDetector
                lane_detector = LaneDetector({"lane_method": getattr(self, "lane_method", "clustering")})
                discovered_lanes = lane_detector.detect_lanes(
                    tracker_detections_log,
                    video_id=stem,
                    frame_size=(video_metadata.get("width", 1920), video_metadata.get("height", 1080))
                )
                from src.core import lane_attribution
                _lane_stats = lane_attribution.attribute_crossings(
                    [e for l in tracker_counting_engine.lines
                       for e in getattr(l, "crossing_events", [])],
                    lane_detector)
                lane_attribution.attribute_band_evidence(
                    tracker_counting_engine.lines, lane_detector)
                summary_metrics["lane_attribution"] = _lane_stats
                summary_metrics["lanes"] = lane_detector.to_lanes_json_dict(
                    video_id=stem).get("lanes", [])

                lane_detector.export_lanes_json(str(t_dir / "lanes.json"), video_id=stem)
                lane_detector.export_track_assignments_csv(str(t_dir / "track_lane_assignment.csv"))
                lane_detector.export_diagnostics_json(str(t_dir / "lane_diagnostics.json"))
                summary_metrics["lane_images"] = ExportManager.export_lane_images(
                    lane_detector, str(t_dir / "lane_images"))
                self.stage_changed.emit("Lane Identification", "done")
            except Exception as lane_ex:
                app_logger.warning(f"Automatic Lane Identification encountered an issue for {tracker_name}: {lane_ex}")
                self.stage_changed.emit("Lane Identification", "failed")

            # Exported after lane attribution, so the reports carry lane_id on every
            # crossing rather than a column of nulls.
            ExportManager.export_json(summary_metrics, tracker_detections_log, str(t_dir / f"{stem}_data.json"))
            ExportManager.export_csv(tracker_detections_log, str(t_dir / f"{stem}_detections.csv"))
            ExportManager.export_excel(summary_metrics, tracker_detections_log, str(t_dir / f"{stem}_summary.xlsx"))

            # Second-pass: overlay discovered lanes onto the annotated video
            if discovered_lanes:
                try:
                    from src.lane_identification.lane_detector import LaneDetector as _LD
                    _lane_src = annotated_vid_path
                    _lane_tmp = str(t_dir / f"{stem}_annotated_lanes_tmp{ext}")
                    _cap_lane = cv2.VideoCapture(_lane_src)
                    if _cap_lane.isOpened():
                        _lw = int(_cap_lane.get(cv2.CAP_PROP_FRAME_WIDTH))
                        _lh = int(_cap_lane.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        _lfps = _cap_lane.get(cv2.CAP_PROP_FPS) or fps
                        _lane_writer = cv2.VideoWriter(_lane_tmp, fourcc, _lfps, (_lw, _lh))
                        while True:
                            ret_l, frame_l = _cap_lane.read()
                            if not ret_l:
                                break
                            frame_l = _LD.draw_lanes(frame_l, discovered_lanes, show_boundaries=True, show_badges=True)
                            _lane_writer.write(frame_l)
                        _cap_lane.release()
                        _lane_writer.release()
                        # Replace original annotated video with the lane-overlaid version
                        try:
                            os.replace(_lane_tmp, _lane_src)
                            app_logger.info(f"Lane overlays burned into annotated video: {_lane_src}")
                        except Exception as _rep_ex:
                            app_logger.warning(f"Could not replace annotated video with lane overlay: {_rep_ex}")
                    else:
                        _cap_lane.release()
                except Exception as lane_vid_ex:
                    app_logger.warning(f"Failed to overlay lanes onto annotated video for {tracker_name}: {lane_vid_ex}")

            # 2. Existing standard report PDF (SOURCE_report.pdf)
            ReportGenerator.generate_pdf_report(
                project_name=f"TrafficVision Benchmark — {tracker_name}",
                input_name=stem,
                model_name=f"{detector_config['model']} + {tracker_name}",
                summary_metrics=summary_metrics,
                output_pdf_path=str(t_dir / f"{stem}_report.pdf")
            )

            # 3. SOURCE_accuracy.json (Section 30)
            acc_json_path = t_dir / f"{stem}_accuracy.json"
            with open(acc_json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "tracker": tracker_name,
                    "video": video_metadata,
                    "accuracy": accuracy_eval,
                    "performance": perf_stats
                }, f, indent=4)

            # 4. SOURCE_accuracy.pdf (Section 21)
            BenchmarkReportGenerator.generate_tracker_accuracy_pdf(
                output_pdf_path=str(t_dir / f"{stem}_accuracy.pdf"),
                tracker_name=tracker_name,
                tracker_metadata=adapter.get_metadata(),
                tracker_config=cfg,
                detector_config=detector_config,
                video_metadata=video_metadata,
                accuracy_eval=accuracy_eval,
                perf_metrics=perf_stats
            )

            # 5. SOURCE_RBML_accuracy.pdf & SOURCE_RBML_accuracy.json (RBML Specific Report)
            accuracy_eval_rbml = AccuracyEngine.evaluate_tracker_counting_rbml(
                tracker_name=tracker_name,
                counting_lines=tracker_counting_engine.lines,
                ground_truth_lines=self.ground_truth_manager.lines_gt
            )

            acc_rbml_json_path = t_dir / f"{stem}_RBML_accuracy.json"
            with open(acc_rbml_json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "tracker": tracker_name,
                    "video": video_metadata,
                    "accuracy": accuracy_eval_rbml,
                    "performance": perf_stats
                }, f, indent=4)

            BenchmarkReportGenerator.generate_tracker_accuracy_pdf(
                output_pdf_path=str(t_dir / f"{stem}_RBML_accuracy.pdf"),
                tracker_name=tracker_name,
                tracker_metadata=adapter.get_metadata(),
                tracker_config=cfg,
                detector_config=detector_config,
                video_metadata=video_metadata,
                accuracy_eval=accuracy_eval_rbml,
                perf_metrics=perf_stats
            )

            res_obj = {
                "tracker_name": tracker_name,
                "folder_path": str(t_dir),
                "annotated_video": annotated_vid_path,
                "accuracy": accuracy_eval,
                "accuracy_rbml": accuracy_eval_rbml,
                "performance": perf_stats,
                "summary_metrics": summary_metrics,
                "detections_log": tracker_detections_log
            }

            tracker_results[tracker_name] = res_obj
            self.tracker_completed.emit(tracker_name, res_obj)
            adapter.release()

        # ----------------------------------------------------
        # STEP 10: Multi-Tracker Comparison & Ranking (Section 22, 23)
        # ----------------------------------------------------
        if not tracker_results:
            self.error_occurred.emit("Benchmark Incomplete", "None of the selected trackers executed successfully.", "Check dependencies.")
            return

        self.phase_changed.emit("COMPARISON", "Compiling Overall Benchmark Comparison")
        ranked_entries = ComparisonEngine.rank_trackers(tracker_results, use_rbml=False)
        gt_total = self.ground_truth_manager.get_total_ground_truth()

        comparison_summary = ComparisonEngine.generate_comparison_summary(
            video_metadata=video_metadata,
            detector_config=detector_config,
            ranked_entries=ranked_entries,
            ground_truth_total=gt_total,
            is_rbml=False
        )

        # Generate standard SOURCE_comparison_summary.pdf in Comparison/
        comp_pdf_path = str(comparison_dir / f"{stem}_comparison_summary.pdf")
        BenchmarkReportGenerator.generate_comparison_summary_pdf(comp_pdf_path, comparison_summary)
        comparison_summary["comparison_pdf_path"] = comp_pdf_path
        comparison_summary["root_output_folder"] = str(root_out)

        # Save summary JSON in Comparison folder
        with open(comparison_dir / f"{stem}_comparison_summary.json", "w", encoding="utf-8") as f:
            json.dump({
                "video": video_metadata,
                "detector": detector_config,
                "leaderboard": [{
                    k: v for k, v in entry.items() if k != "data"
                } for entry in ranked_entries],
                "failure_analysis": comparison_summary["failure_analysis"]
            }, f, indent=4)

        # Generate RBML Comparison Summary & PDF
        ranked_entries_rbml = ComparisonEngine.rank_trackers(tracker_results, use_rbml=True)
        comparison_summary_rbml = ComparisonEngine.generate_comparison_summary(
            video_metadata=video_metadata,
            detector_config=detector_config,
            ranked_entries=ranked_entries_rbml,
            ground_truth_total=gt_total,
            is_rbml=True
        )
        comp_rbml_pdf_path = str(comparison_dir / f"{stem}_comparison_summary_RBML.pdf")
        BenchmarkReportGenerator.generate_comparison_summary_pdf(comp_rbml_pdf_path, comparison_summary_rbml)
        comparison_summary["comparison_rbml_pdf_path"] = comp_rbml_pdf_path
        comparison_summary["comparison_rbml_summary"] = comparison_summary_rbml

        with open(comparison_dir / f"{stem}_comparison_summary_RBML.json", "w", encoding="utf-8") as f:
            json.dump({
                "video": video_metadata,
                "detector": detector_config,
                "is_rbml": True,
                "leaderboard": [{
                    k: v for k, v in entry.items() if k != "data"
                } for entry in ranked_entries_rbml],
                "failure_analysis": comparison_summary_rbml["failure_analysis"]
            }, f, indent=4)

        app_logger.info(f"Benchmark completed successfully for video {stem}. Winner: {comparison_summary['winner']['tracker_name']}")
        self.benchmark_finished.emit(comparison_summary)



class DetectionVideoWorker(QThread):
    """
    Dedicated background worker thread for generating a Detection-Only Annotated Video.
    Outputs strictly classification bounding boxes, labels, and confidence scores
    WITHOUT any tracking, IDs, trails, or counting lines, saved directly into the
    Original_Source directory alongside the original video.
    """
    progress_updated = Signal(float, float, int)  # pct, fps, frame_idx
    frame_rendered = Signal(np.ndarray)  # preview frame
    video_generated = Signal(str, int, float)  # output_path, total_frames, elapsed_sec
    error_occurred = Signal(str, str, str)  # problem, reason, fix

    def __init__(self, video_path: str, inference_engine: UnifiedInferenceEngine,
                 classes_manager: Any, output_base_dir: Optional[str] = None):
        super().__init__()
        self.video_path = video_path
        self.inference_engine = inference_engine
        self.classes_manager = classes_manager
        self.output_base_dir = output_base_dir
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        p_vid = Path(self.video_path).resolve()
        if not p_vid.exists():
            self.error_occurred.emit("File Not Found", f"Video file {self.video_path} does not exist.", "Select a valid video.")
            return

        stem = get_video_metadata_stem(str(p_vid))
        root_out = Path(self.output_base_dir) if self.output_base_dir else (p_vid.parent / stem)
        orig_src_dir = root_out / "Original_Source"
        orig_src_dir.mkdir(parents=True, exist_ok=True)

        # Copy original video into Original_Source if not present
        orig_dest = orig_src_dir / f"{p_vid.name}"
        if p_vid != orig_dest and not orig_dest.exists():
            try:
                shutil.copy2(str(p_vid), str(orig_dest))
            except Exception as e:
                app_logger.warning(f"Could not copy source video to Original_Source: {e}")

        output_video_path = str(orig_src_dir / f"{stem}_detections_only.mp4")

        cap = cv2.VideoCapture(str(p_vid))
        if not cap.isOpened():
            self.error_occurred.emit("Video Decode Error", "Could not open video with OpenCV.", "Verify video codec.")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        if not out_writer.isOpened():
            cap.release()
            self.error_occurred.emit("Video Writer Error", "Could not initialize OpenCV VideoWriter for MP4.", "Ensure write permissions.")
            return

        app_logger.info(f"Generating detection-only annotated video to: {output_video_path}")
        f_idx = 0
        t_start = time.time()

        class_colors = getattr(self.classes_manager, "class_colors", {})

        while cap.isOpened() and not self._is_cancelled:
            ret, frame = cap.read()
            if not ret:
                break

            f_idx += 1
            t0 = time.time()

            # Pure detection pass with active post-processing filters
            dets = self.inference_engine.process_image(frame)

            # Draw purely bounding boxes, class labels, and confidence (ZERO tracking, ZERO trails, ZERO lines)
            annotated_frame = draw_detections(
                image=frame,
                detections=dets,
                class_colors=class_colors,
                show_labels=True,
                show_confidence=True,
                trails=None,
                counting_lines=None,
                rois=None,
                debug_mode=False
            )

            out_writer.write(annotated_frame)

            elapsed_f = time.time() - t0
            cur_fps = 1.0 / max(1e-4, elapsed_f)
            pct = (f_idx / total_frames * 100.0) if total_frames > 0 else 0.0

            if f_idx % 2 == 0:
                self.progress_updated.emit(pct, cur_fps, f_idx)
                self.frame_rendered.emit(annotated_frame)

        cap.release()
        out_writer.release()

        total_elapsed = time.time() - t_start
        if self._is_cancelled:
            app_logger.info("Detection video generation cancelled by user.")
            return

        app_logger.info(f"Successfully generated detection-only video ({f_idx} frames in {total_elapsed:.1f}s): {output_video_path}")
        self.progress_updated.emit(100.0, 0.0, f_idx)
        self.video_generated.emit(output_video_path, f_idx, total_elapsed)

