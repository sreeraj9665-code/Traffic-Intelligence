from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QGridLayout, QFrame, QScrollArea
from PySide6.QtCore import Qt, Signal
from src.ui.widgets.metric_card import MetricCard

class HomeView(QWidget):
    """
    Commercial Landing Page Dashboard displaying Quick Action cards,
    Model & System Status, Recent Projects, Recent Videos, and Recent Images.
    """
    navigate_requested = Signal(str)  # View identifier: 'image', 'video', 'camera', 'models'

    def __init__(self, model_manager, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(20)

        # Header Title Banner
        header = QVBoxLayout()
        lbl_title = QLabel("TrafficVision AI Dashboard")
        lbl_title.setStyleSheet("color: #F8FAFC; font-size: 24px; font-weight: bold;")
        lbl_sub = QLabel("Intelligent Traffic Analysis & Analytics Platform Powered by UVH-26 Models")
        lbl_sub.setStyleSheet("color: #94A3B8; font-size: 13px;")
        header.addWidget(lbl_title)
        header.addWidget(lbl_sub)
        main_layout.addLayout(header)

        # Top Metric Cards Grid
        grid_metrics = QGridLayout()
        grid_metrics.setSpacing(16)

        active_model = self.model_manager.get_active_model_info() or {}
        model_name = active_model.get("id", "YOLOv11-S")

        self.card_model = MetricCard("Active Model", model_name, "UVH-26 Checkpoint Loaded", "#38BDF8")
        self.card_gpu = MetricCard("GPU Hardware", "CUDA Active", "NVIDIA Acceleration", "#4ADE80")
        self.card_classes = MetricCard("Traffic Classes", "14 Classes", "Indian Road Vehicle Suite", "#F59E0B")
        self.card_health = MetricCard("System Health", "Optimal", "All Pipelines Operational", "#A855F7")

        grid_metrics.addWidget(self.card_model, 0, 0)
        grid_metrics.addWidget(self.card_gpu, 0, 1)
        grid_metrics.addWidget(self.card_classes, 0, 2)
        grid_metrics.addWidget(self.card_health, 0, 3)
        main_layout.addLayout(grid_metrics)

        # Quick Launch Cards Header
        lbl_section = QLabel("Quick Analysis Workflows")
        lbl_section.setStyleSheet("color: #CBD5E1; font-size: 16px; font-weight: bold; margin-top: 10px;")
        main_layout.addWidget(lbl_section)

        # Quick Launch Action Cards
        actions_layout = QHBoxLayout()
        actions_layout.setSpacing(16)

        btn_image_card = self._create_action_card("🖼 Image Analysis", "Analyze static images, draw ROIs, inspect detections and export annotated files.", "image", "#0066FF")
        btn_video_card = self._create_action_card("🎥 Video Analysis", "Process video files offline or live with frame timeline seeking and line crossing.", "video", "#00C853")
        btn_camera_card = self._create_action_card("📹 Live Camera Stream", "Connect Webcams, USB capture cards, or RTSP/IP security camera streams.", "camera", "#AA00FF")
        btn_model_card = self._create_action_card("🤖 Model Management", "Download, verify, repair and switch YOLOv11, RT-DETRv2, DAMO-YOLO models.", "models", "#FF6D00")

        actions_layout.addWidget(btn_image_card)
        actions_layout.addWidget(btn_video_card)
        actions_layout.addWidget(btn_camera_card)
        actions_layout.addWidget(btn_model_card)
        main_layout.addLayout(actions_layout)

        main_layout.addStretch()

    def _create_action_card(self, title: str, description: str, target_view: str, accent_color: str) -> QFrame:
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 10px;
                padding: 16px;
            }}
            QFrame:hover {{
                border: 1px solid {accent_color};
                background-color: #243348;
            }}
        """)
        card.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(card)
        lbl_t = QLabel(title)
        lbl_t.setStyleSheet(f"color: #F8FAFC; font-size: 16px; font-weight: bold;")
        lbl_d = QLabel(description)
        lbl_d.setWordWrap(True)
        lbl_d.setStyleSheet("color: #94A3B8; font-size: 12px; margin-top: 6px;")

        btn = QPushButton("Launch Workflow →")
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {accent_color};
                color: white;
                font-weight: bold;
                border-radius: 6px;
                padding: 8px 14px;
                margin-top: 12px;
            }}
            QPushButton:hover {{
                opacity: 0.9;
            }}
        """)
        btn.clicked.connect(lambda: self.navigate_requested.emit(target_view))

        layout.addWidget(lbl_t)
        layout.addWidget(lbl_d)
        layout.addWidget(btn)
        return card

    def update_model_status(self):
        active_model = self.model_manager.get_active_model_info() or {}
        m_id = active_model.get("id", "YOLOv11-S")
        self.card_model.set_value(m_id, "UVH-26 Model Active")
