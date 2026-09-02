from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QLabel,
                             QLineEdit, QComboBox, QGroupBox, QSplitter)
from PySide6.QtCore import Qt, Signal
import numpy as np

from src.ui.widgets.interactive_canvas import InteractiveCanvas
from src.ui.widgets.metric_card import MetricCard
from src.managers.camera_manager import CameraWorker
from src.utils.logger import app_logger

class CameraView(QWidget):
    """
    Live Camera Stream View supporting Webcams (index 0, 1), USB capture cards,
    RTSP/IP security camera streams, and real-time FPS/latency telemetry HUD.
    """
    def __init__(self, inference_engine, tracker_engine, roi_engine, counting_engine, analytics_engine, classes_manager, parent=None):
        super().__init__(parent)
        self.inference_engine = inference_engine
        self.tracker_engine = tracker_engine
        self.roi_engine = roi_engine
        self.counting_engine = counting_engine
        self.analytics_engine = analytics_engine
        self.classes_manager = classes_manager

        self.worker: Optional[CameraWorker] = None

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Stream Configuration Panel
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(12)

        # Camera Source Selection
        group_src = QGroupBox("Camera Source Selection")
        src_layout = QVBoxLayout(group_src)

        self.combo_cam = QComboBox()
        self.combo_cam.addItems(["Webcam / USB Camera (Index 0)", "USB Camera (Index 1)", "Custom RTSP / IP Stream URL"])
        self.combo_cam.currentIndexChanged.connect(self._on_source_type_changed)
        src_layout.addWidget(self.combo_cam)

        self.txt_rtsp_url = QLineEdit()
        self.txt_rtsp_url.setPlaceholderText("rtsp://admin:password@192.168.1.100:554/stream1")
        self.txt_rtsp_url.setVisible(False)
        src_layout.addWidget(self.txt_rtsp_url)

        left_layout.addWidget(group_src)

        # Connect / Disconnect Buttons
        btn_box = QHBoxLayout()
        self.btn_connect = QPushButton("📹 Connect Stream")
        self.btn_connect.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold;")
        self.btn_connect.clicked.connect(self._start_camera_stream)

        self.btn_stop = QPushButton("⏹ Disconnect")
        self.btn_stop.clicked.connect(self._stop_camera_stream)

        btn_box.addWidget(self.btn_connect)
        btn_box.addWidget(self.btn_stop)
        left_layout.addLayout(btn_box)

        # Telemetry HUD Metric Cards
        self.card_fps = MetricCard("Current Stream FPS", "0.0 FPS", "Real-Time Camera Frame Rate", "#38BDF8")
        self.card_det_fps = MetricCard("Inference Speed", "0.0 FPS", "Model Processing Performance", "#4ADE80")
        self.card_latency = MetricCard("Processing Latency", "0.0 ms", "Frame Pipeline Latency", "#F59E0B")

        left_layout.addWidget(self.card_fps)
        left_layout.addWidget(self.card_det_fps)
        left_layout.addWidget(self.card_latency)
        left_layout.addStretch()

        top_splitter.addWidget(left_panel)

        # Center Live Camera Stream Canvas
        self.canvas = InteractiveCanvas()
        top_splitter.addWidget(self.canvas)

        top_splitter.setSizes([280, 900])
        main_layout.addWidget(top_splitter)

    def _on_source_type_changed(self, index: int):
        self.txt_rtsp_url.setVisible(index == 2)

    def _start_camera_stream(self):
        if self.worker is not None:
            return

        idx = self.combo_cam.currentIndex()
        if idx == 0:
            src = "0"
        elif idx == 1:
            src = "1"
        else:
            src = self.txt_rtsp_url.text().strip()
            if not src:
                return

        self.worker = CameraWorker(
            camera_source=src,
            inference_engine=self.inference_engine,
            tracker_engine=self.tracker_engine,
            roi_engine=self.roi_engine,
            counting_engine=self.counting_engine,
            analytics_engine=self.analytics_engine,
            class_colors=self.classes_manager.class_colors
        )
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.start()
        app_logger.info(f"Started camera stream worker for source {src}")

    def _on_frame_ready(self, frame: np.ndarray, detections: list, stream_fps: float, det_fps: float, latency_ms: float):
        self.canvas.set_image(frame)
        self.card_fps.set_value(f"{stream_fps:.1f} FPS")
        self.card_det_fps.set_value(f"{det_fps:.1f} FPS")
        self.card_latency.set_value(f"{latency_ms:.1f} ms")

    def _stop_camera_stream(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
            app_logger.info("Camera stream disconnected")
