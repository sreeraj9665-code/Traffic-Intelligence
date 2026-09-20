import os
import cv2
import time
import shutil
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List
from PySide6.QtCore import QThread, Signal, QObject

from src.core.inference_engine import UnifiedInferenceEngine, Detection
from src.core.tracker_engine import TrackerEngine
from src.core.roi_engine import ROIEngine
from src.core.counting_engine import CountingEngine
from src.core.analytics_engine import AnalyticsEngine
from src.managers.report_generator import ReportGenerator
from src.managers.export_manager import ExportManager
from src.utils.image_utils import draw_detections
from src.utils.logger import app_logger


def compute_video_metadata_stem(width: int, height: int, fps: float, frame_count: int) -> str:
    """
    Computes a standardized stem name from video dimensions, framerate, and duration.
    Naming Convention: Resolution_FPS_VideoLength (e.g. 1080p_60fps_4min, 4K_30fps_2min, 2.7K_30fps_1min)
    """
    if width <= 0 or height <= 0:
        return "Video"

    # 1. Resolution classification
    if width >= 3600 or height >= 2000:
        res_label = "4K"
    elif (2600 <= width <= 2900) or (1500 <= height <= 1600):
        res_label = "2.7K"
    elif (2400 <= width < 2600) or (1400 <= height < 1500):
        res_label = "1440p"
    elif (1800 <= width < 2400) or (1000 <= height < 1400):
        res_label = "1080p"
    elif (1200 <= width < 1800) or (700 <= height < 1000):
        res_label = "720p"
    elif (600 <= width < 1200) or (450 <= height < 700):
        res_label = "480p"
    elif 340 <= height < 450:
        res_label = "360p"
    else:
        res_label = f"{height}p"

    # 2. FPS
    fps_val = max(1.0, float(fps))
    fps_int = int(round(fps_val))
    fps_label = f"{fps_int}fps"

    # 3. Video Length / Duration
    duration_sec = frame_count / fps_val if frame_count > 0 else 0.0
    if duration_sec < 60:
        dur_label = f"{max(1, int(round(duration_sec)))}sec"
    else:
        mins = int(duration_sec // 60)
        secs = int(round(duration_sec % 60))
        if secs == 0 or secs < 5:
            dur_label = f"{mins}min"
        elif secs >= 55:
            dur_label = f"{mins + 1}min"
        else:
            dur_label = f"{mins}min{secs}sec"

    return f"{res_label}_{fps_label}_{dur_label}"


def get_video_metadata_stem(video_path: str) -> str:
    """
    Extracts metadata from a video file and formats as Resolution_FPS_Length.
    Falls back to Path(video_path).stem if video cannot be decoded.
    """
    p = Path(video_path)
    if not p.exists() or p.stat().st_size == 0:
        return p.stem

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return p.stem

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if width == 0 or height == 0:
        return p.stem

    return compute_video_metadata_stem(width, height, fps, frame_count)


def prepare_video_output_structure(video_path: str) -> Dict[str, str]:
    """
    Prepares the structured output directory for a video with Resolution_FPS_Length naming:
    [Parent]/[Resolution_FPS_Length]/
        ├── [Resolution_FPS_Length].[ext]               (renamed original video)
        ├── [Resolution_FPS_Length]_annotated.[ext]     (annotated video)
        └── reports/                                    (all test reports)
            ├── [Resolution_FPS_Length]_report.pdf
            ├── [Resolution_FPS_Length]_summary.xlsx
            ├── [Resolution_FPS_Length]_data.json
            └── [Resolution_FPS_Length]_detections.csv
    """
    p = Path(video_path).resolve()
    stem = get_video_metadata_stem(str(p))
    ext = p.suffix if p.suffix else ".mp4"
    parent_dir = p.parent

    # If current parent dir already matches the stem name, avoid nested duplicates
    if parent_dir.name.lower() == stem.lower():
        output_dir = parent_dir
    else:
        output_dir = parent_dir / stem

    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    return {
        "source_video_path": str(p),
        "output_folder": str(output_dir),
        "original_video_dest": str(output_dir / f"{stem}{ext}"),
        "annotated_video_dest": str(output_dir / f"{stem}_annotated{ext}"),
        "reports_folder": str(reports_dir),
        "pdf_report_path": str(reports_dir / f"{stem}_report.pdf"),
        "excel_report_path": str(reports_dir / f"{stem}_summary.xlsx"),
        "json_report_path": str(reports_dir / f"{stem}_data.json"),
        "csv_report_path": str(reports_dir / f"{stem}_detections.csv"),
    }


class VideoWorker(QThread):
    """
    Background worker thread for processing video files or live stream previews
    without locking up the PySide6 UI thread.
    """
    frame_processed = Signal(np.ndarray, list, int, float, float)  # annotated_frame, detections, frame_idx, fps, progress_percent
    stage_changed = Signal(str, str)  # stage name, status: running | done | failed
    processing_finished = Signal(dict)  # analytics_summary
    error_occurred = Signal(str, str, str)  # problem, reason, fix

    def __init__(self, video_path: str, inference_engine: UnifiedInferenceEngine,
                 tracker_engine: TrackerEngine, roi_engine: ROIEngine,
                 counting_engine: CountingEngine, analytics_engine: AnalyticsEngine,
                 class_colors: dict, output_video_path: Optional[str] = None,
                 project_name: Optional[str] = None, model_name: Optional[str] = None):
        super().__init__()
        self.video_path = video_path
        self.inference_engine = inference_engine
        self.tracker_engine = tracker_engine
        self.roi_engine = roi_engine
        self.counting_engine = counting_engine
        self.analytics_engine = analytics_engine
        self.class_colors = class_colors
        self.project_name = project_name
        self.model_name = model_name

        self.output_structure = prepare_video_output_structure(video_path)
        self.output_video_path = output_video_path or self.output_structure["annotated_video_dest"]

        self._is_paused = False
        self._is_cancelled = False
        self.target_fps = 30.0

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        if not os.path.exists(self.video_path):
            self.error_occurred.emit("Video File Not Found", f"The specified path '{self.video_path}' does not exist.", "Select a valid video file.")
            return

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error_occurred.emit("Video Open Error", "OpenCV could not open or decode the video codec.", "Ensure required codecs are installed or convert video to standard MP4.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_path = self.output_video_path or self.output_structure["annotated_video_dest"]
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, video_fps, (width, height))
        app_logger.info(f"Saving annotated video output to {out_path}")

        frame_idx = 0
        self.analytics_engine.reset()
        self.tracker_engine.reset()

        while cap.isOpened() and not self._is_cancelled:
            while self._is_paused and not self._is_cancelled:
                time.sleep(0.1)

            if self._is_cancelled:
                break

            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.time()
            frame_idx += 1

            # 1. Inference
            raw_dets = self.inference_engine.process_image(frame)
            
            # 2. ROI Filter
            filtered_dets = self.roi_engine.filter_detections(raw_dets)
            
            # 3. Persistent Tracker (Kalman / Association)
            tracked_dets = self.tracker_engine.update(filtered_dets)
            
            # 4. Line Crossing & Zone Count
            self.counting_engine.update(tracked_dets, self.tracker_engine.get_trails(),
                                        frame_index=frame_idx,
                                        timestamp=(frame_idx / max(1.0, video_fps)))
            
            t1 = time.time()
            inf_time_ms = (t1 - t0) * 1000.0

            # 5. Analytics update
            self.analytics_engine.add_frame_results(frame_idx, t1, tracked_dets, inf_time_ms)

            # 6. Render frame with annotations, counting lines, and ROIs
            annotated_frame = draw_detections(
                frame, tracked_dets, self.class_colors,
                show_labels=True, show_confidence=True,
                trails=self.tracker_engine.get_trails(),
                counting_lines=self.counting_engine.lines,
                rois=self.roi_engine.rois
            )

            if writer:
                writer.write(annotated_frame)

            progress = (frame_idx / total_frames * 100.0) if total_frames > 0 else 0.0
            fps = 1000.0 / max(1.0, inf_time_ms)
            
            self.frame_processed.emit(annotated_frame, tracked_dets, frame_idx, fps, progress)

        cap.release()
        if writer:
            writer.release()

        summary = self.analytics_engine.get_summary_metrics()
        
        line_summary = []
        line_class_counts = {}
        forward_class_counts = {}
        reverse_class_counts = {}
        total_line_crossings = 0
        total_forward_crossings = 0
        total_reverse_crossings = 0

        for line in self.counting_engine.lines:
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
                "reverse_class_counts": dict(line.reverse_class_counts)
            })

            for cls_name, cnt in line.class_counts.items():
                line_class_counts[cls_name] = line_class_counts.get(cls_name, 0) + cnt
            for cls_name, cnt in line.forward_class_counts.items():
                forward_class_counts[cls_name] = forward_class_counts.get(cls_name, 0) + cnt
            for cls_name, cnt in line.reverse_class_counts.items():
                reverse_class_counts[cls_name] = reverse_class_counts.get(cls_name, 0) + cnt

        # Per-crossing audit rows, flattened across every line. Phase A of the
        # reporting work: lane, subclass and band-verdict tables all join on this.
        crossing_events = []
        for line in self.counting_engine.lines:
            crossing_events.extend(getattr(line, "crossing_events", []))
        summary["crossing_events"] = crossing_events

        # Length-based subclassification (LCV/UCV, HCV/MAV). Runs post-loop over
        # the same completed detections log the lane pass uses, because it needs
        # every two-wheeler in the video to build its local scale reference - the
        # per-frame loop has only the current frame.
        summary["subclassification"] = {}
        try:
            from src.core import subclassification
            summary["subclassification"] = subclassification.run(
                self.analytics_engine.detection_history, (width, height))
            st = summary["subclassification"].get("stats", {})
            app_logger.info(
                "Subclassification measured %s of %s tracks (%s%%) against %s probe tracks"
                % (st.get("tracks_measured", 0), st.get("tracks_considered", 0),
                   st.get("coverage_pct", 0), st.get("probe_tracks", 0)))
        except Exception as sub_ex:
            app_logger.warning("Subclassification failed: %s" % sub_ex)

        # Lane discovery runs here, post-loop, over the completed detections log -
        # the same way the benchmark path does it. There is no lane during the
        # per-frame loop, so every lane figure in the report comes from this pass.
        summary["lanes"] = []
        summary["lane_attribution"] = {}
        try:
            self.stage_changed.emit("Lane Identification", "running")
            from src.lane_identification.lane_detector import LaneDetector
            from src.core import lane_attribution

            lane_detector = LaneDetector({"lane_method": "clustering"})
            discovered = lane_detector.detect_lanes(
                self.analytics_engine.detection_history,
                video_id=Path(self.video_path).stem,
                frame_size=(width, height)
            )
            summary["lanes"] = lane_detector.to_lanes_json_dict(
                video_id=Path(self.video_path).stem).get("lanes", [])
            summary["lane_attribution"] = lane_attribution.attribute_crossings(
                crossing_events, lane_detector)
            lane_attribution.attribute_band_evidence(
                self.counting_engine.lines, lane_detector)

            lanes_dir = Path(self.output_structure["reports_folder"])
            lane_detector.export_lanes_json(str(lanes_dir / "lanes.json"),
                                            video_id=Path(self.video_path).stem)
            lane_detector.export_track_assignments_csv(
                str(lanes_dir / "track_lane_assignment.csv"))
            summary["lane_images"] = ExportManager.export_lane_images(
                lane_detector, str(lanes_dir / "lane_images"))
            app_logger.info("Lane identification found %d lanes" % len(discovered))
            self.stage_changed.emit("Lane Identification", "done")
        except Exception as lane_ex:
            app_logger.warning("Lane identification failed: %s" % lane_ex)
            self.stage_changed.emit("Lane Identification", "failed")

        summary["line_summary"] = line_summary
        summary["line_class_counts"] = line_class_counts
        summary["forward_class_counts"] = forward_class_counts
        summary["reverse_class_counts"] = reverse_class_counts
        summary["total_line_crossings"] = total_line_crossings
        summary["total_forward_crossings"] = total_forward_crossings
        summary["total_reverse_crossings"] = total_reverse_crossings

        # 1. Move original video file to target folder if not already there
        orig_src = Path(self.video_path).resolve()
        orig_dest = Path(self.output_structure["original_video_dest"]).resolve()
        if orig_src != orig_dest:
            try:
                if orig_dest.exists() and not os.path.samefile(str(orig_src), str(orig_dest)):
                    orig_dest.unlink()
                shutil.move(str(orig_src), str(orig_dest))
                self.video_path = str(orig_dest)
                app_logger.info(f"Moved original video to {orig_dest}")
            except Exception as e:
                app_logger.warning(f"Could not move original video to output directory: {e}")

        # 2. Automatically generate all test reports in reports/ folder
        report_name = self.project_name or orig_src.stem
        model_label = self.model_name or "UVH-26"
        dets_log = self.analytics_engine.detection_history

        try:
            ReportGenerator.generate_pdf_report(
                report_name, orig_src.name, model_label, summary, self.output_structure["pdf_report_path"]
            )
        except Exception as e:
            app_logger.error(f"Auto PDF generation error: {e}")

        try:
            ExportManager.export_excel(summary, dets_log, self.output_structure["excel_report_path"])
        except Exception as e:
            app_logger.error(f"Auto Excel generation error: {e}")

        try:
            ExportManager.export_json(summary, dets_log, self.output_structure["json_report_path"])
        except Exception as e:
            app_logger.error(f"Auto JSON generation error: {e}")

        try:
            ExportManager.export_csv(dets_log, self.output_structure["csv_report_path"])
        except Exception as e:
            app_logger.error(f"Auto CSV generation error: {e}")

        # 3. Attach all paths to summary
        summary["output_folder"] = self.output_structure["output_folder"]
        summary["output_video_path"] = out_path
        summary["original_video_path"] = str(orig_dest)
        summary["reports_folder"] = self.output_structure["reports_folder"]
        summary["pdf_report_path"] = self.output_structure["pdf_report_path"]
        summary["excel_report_path"] = self.output_structure["excel_report_path"]
        summary["json_report_path"] = self.output_structure["json_report_path"]
        summary["csv_report_path"] = self.output_structure["csv_report_path"]

        self.processing_finished.emit(summary)




class VideoManager:
    """
    Manages video loading, playback state, and background processing workers.
    """
    SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}

    def __init__(self):
        self.current_video_path: Optional[str] = None
        self.active_worker: Optional[VideoWorker] = None

    def is_supported_video(self, file_path: str) -> bool:
        ext = Path(file_path).suffix.lower()
        return ext in self.SUPPORTED_EXTENSIONS
