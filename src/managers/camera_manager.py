import cv2
import time
import numpy as np
from typing import Optional, List
from PySide6.QtCore import QThread, Signal

from src.core.inference_engine import UnifiedInferenceEngine
from src.core.tracker_engine import TrackerEngine
from src.core.roi_engine import ROIEngine
from src.core.counting_engine import CountingEngine
from src.core.analytics_engine import AnalyticsEngine
from src.utils.image_utils import draw_detections
from src.utils.logger import app_logger

class CameraWorker(QThread):
    """
    Background worker thread for capturing and performing real-time inference
    on Webcam (index 0, 1...), USB Camera, or RTSP/IP camera streams.
    """
    frame_ready = Signal(np.ndarray, list, float, float, float)  # frame, detections, current_fps, det_fps, latency_ms
    connection_status = Signal(bool, str)  # is_connected, status_message
    error_occurred = Signal(str, str, str)

    def __init__(self, camera_source: str, inference_engine: UnifiedInferenceEngine,
                 tracker_engine: TrackerEngine, roi_engine: ROIEngine,
                 counting_engine: CountingEngine, analytics_engine: AnalyticsEngine,
                 class_colors: dict):
        super().__init__()
        self.camera_source = camera_source  # Can be "0", "1", or "rtsp://..."
        self.inference_engine = inference_engine
        self.tracker_engine = tracker_engine
        self.roi_engine = roi_engine
        self.counting_engine = counting_engine
        self.analytics_engine = analytics_engine
        self.class_colors = class_colors
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        # Convert integer indices if camera source is digit
        source = int(self.camera_source) if self.camera_source.isdigit() else self.camera_source
        
        app_logger.info(f"Connecting to camera stream source: {source}")
        self.connection_status.emit(False, f"Connecting to {source}...")

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.connection_status.emit(False, "Failed to connect to camera source")
            self.error_occurred.emit("Camera Connection Failed", f"Could not connect to camera source '{source}'.", "Check camera permissions, USB connection, or RTSP URL syntax.")
            return

        self.connection_status.emit(True, "Live Camera Stream Connected")

        frame_count = 0
        t_start = time.time()

        while self._running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                app_logger.warning("Camera stream interrupted. Attempting reconnection...")
                self.connection_status.emit(False, "Reconnecting camera stream...")
                time.sleep(1.0)
                cap.open(source)
                continue

            t0 = time.time()
            frame_count += 1

            # Run inference pipeline
            raw_dets = self.inference_engine.process_image(frame)
            filtered_dets = self.roi_engine.filter_detections(raw_dets)
            tracked_dets = self.tracker_engine.update(filtered_dets)
            self.counting_engine.update(tracked_dets, self.tracker_engine.get_trails(),
                                        frame_index=frame_count,
                                        timestamp=(time.time() - t_start))

            t1 = time.time()
            latency_ms = (t1 - t0) * 1000.0
            det_fps = 1000.0 / max(1.0, latency_ms)
            
            elapsed = t1 - t_start
            current_fps = frame_count / max(0.1, elapsed)

            self.analytics_engine.add_frame_results(frame_count, t1, tracked_dets, latency_ms)

            annotated_frame = draw_detections(
                frame, tracked_dets, self.class_colors,
                show_labels=True, show_confidence=True,
                trails=self.tracker_engine.get_trails()
            )

            self.frame_ready.emit(annotated_frame, tracked_dets, current_fps, det_fps, latency_ms)
            time.sleep(0.01)  # Yield CPU

        cap.release()
        self.connection_status.emit(False, "Camera Stream Disconnected")
