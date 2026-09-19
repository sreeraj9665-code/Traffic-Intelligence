import os
import cv2
import time
import subprocess
import numpy as np
from typing import Dict, Any, List, Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QCheckBox, QGroupBox, QGridLayout, QScrollArea, QProgressBar,
    QMessageBox, QFrame, QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QSplitter, QRadioButton, QButtonGroup, QInputDialog,
    QSizePolicy, QDoubleSpinBox, QSpinBox, QComboBox, QSlider
)
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QColor

from src.ui.widgets.interactive_canvas import InteractiveCanvas
from src.ui.widgets.timeline_widget import TimelineWidget
from src.ui.widgets.crop_card import CropCard
from src.core.counting_engine import CountingEngine, CountingLine
from src.core.ground_truth_manager import GroundTruthManager
from src.trackers.tracker_registry import TrackerRegistry
from src.trackers.tracker_config import TRACKER_CONFIG_SCHEMAS, get_default_tracker_config
from src.trackers.dependency_manager import TrackerDependencyManager
from src.managers.video_manager import get_video_metadata_stem, VideoWorker
from src.managers.benchmark_manager import BenchmarkWorker, DetectionVideoWorker

from src.ui.dialogs.tracker_config_dialog import TrackerConfigDialog
from src.ui.dialogs.ground_truth_dialog import GroundTruthDialog
from src.ui.dialogs.install_tracker_dialog import InstallTrackerDialog
from src.ui.dialogs.experiment_mode_dialog import ExperimentModeDialog
from src.utils.image_utils import draw_detections
from src.utils.logger import app_logger


class TrackerCard(QFrame):
    """
    Spacious, beautifully styled Tracker Card adhering to Section 6:
    - Large checkable header with tracker name
    - Algorithm category badge & installation status pill
    - Multi-line descriptive narrative (no clipping or text squishing)
    - Key architectural highlight pills
    - Monospace parameters preview
    - Dedicated parameter configuration button
    """
    config_changed = Signal(str, dict)

    ALGO_BADGES = {
        "Custom Tracker": ("Centroid + IoU", "#38BDF8", "#0C4A6E"),
        "BoT-SORT": ("GMC + ReID Fusion", "#A78BFA", "#4C1D95"),
        "OC-SORT": ("Momentum + Inertia", "#FBBF24", "#78350F"),
        "TrackTrack": ("High-Rate Velocity", "#F472B6", "#831843"),
        "BoostTrack++": ("Shape Similarity", "#FB923C", "#7C2D12")
    }

    HIGHLIGHTS = {
        "Custom Tracker": ["Deterministic Centroid", "Streak Confirmation", "Zero GPU Overhead"],
        "BoT-SORT": ["Proximity Distance Gating", "Optional ReID", "Camera Motion Comp"],
        "OC-SORT": ["Momentum Direction", "Trajectory Smoothing", "Curve Road Stability"],
        "TrackTrack": ["Velocity Guidance", "Fast Frame Rate", "Traffic Dense Flow"],
        "BoostTrack++": ["Aspect Ratio Weighting", "Scale Similarity", "Adaptive Confidence"]
    }

    def __init__(self, tracker_name: str, parent=None):
        super().__init__(parent)
        self.tracker_name = tracker_name
        self.schema = TRACKER_CONFIG_SCHEMAS.get(tracker_name, {})
        self.config = get_default_tracker_config(tracker_name)

        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumHeight(240)
        self.setStyleSheet("""
            TrackerCard {
                background-color: #111827;
                border: 1px solid #1F2937;
                border-radius: 12px;
            }
            TrackerCard:hover {
                border: 1px solid #0284C7;
                background-color: #131F37;
            }
        """)

        self._build_ui()
        self.refresh_status()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        # Top Header Row: Checkbox + Algorithm Badge + Status Pill
        top_row = QHBoxLayout()
        self.chk_enable = QCheckBox(f"  {self.tracker_name}")
        self.chk_enable.setStyleSheet("""
            QCheckBox {
                font-size: 15px;
                font-weight: bold;
                color: #F9FAFB;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid #4B5563;
                background-color: #1F2937;
            }
            QCheckBox::indicator:checked {
                background-color: #0284C7;
                border-color: #38BDF8;
            }
        """)
        self.chk_enable.setChecked(self.tracker_name in ["Custom Tracker", "BoT-SORT"])

        badge_text, badge_fg, badge_bg = self.ALGO_BADGES.get(
            self.tracker_name, ("Tracker", "#94A3B8", "#1E293B")
        )
        lbl_algo_badge = QLabel(badge_text)
        lbl_algo_badge.setStyleSheet(f"""
            font-size: 10.5px;
            font-weight: bold;
            color: {badge_fg};
            background-color: {badge_bg};
            padding: 3px 8px;
            border-radius: 6px;
        """)

        self.lbl_status = QLabel("Checking...")
        self.lbl_status.setStyleSheet("""
            font-size: 10px;
            font-weight: bold;
            padding: 3px 8px;
            border-radius: 6px;
        """)

        top_row.addWidget(self.chk_enable)
        top_row.addWidget(lbl_algo_badge)
        top_row.addStretch()
        top_row.addWidget(self.lbl_status)
        layout.addLayout(top_row)

        # Version & Family Subtitle
        lbl_ver = QLabel(f"Version {self.schema.get('version', '1.0.0')} • Production Certified")
        lbl_ver.setStyleSheet("color: #6B7280; font-size: 11px; font-weight: 500;")
        layout.addWidget(lbl_ver)

        # Description (Naturally word-wrapped without vertical squishing)
        lbl_desc = QLabel(self.schema.get("description", ""))
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #9CA3AF; font-size: 12px; line-height: 1.4;")
        layout.addWidget(lbl_desc)

        # Feature Highlights Tags
        tags_box = QHBoxLayout()
        tags_box.setSpacing(6)
        for tag in self.HIGHLIGHTS.get(self.tracker_name, []):
            t_lbl = QLabel(f"• {tag}")
            t_lbl.setStyleSheet("""
                background-color: #1F2937;
                color: #CBD5E1;
                font-size: 10px;
                padding: 2px 7px;
                border-radius: 4px;
                border: 1px solid #374151;
            """)
            tags_box.addWidget(t_lbl)
        tags_box.addStretch()
        layout.addLayout(tags_box)

        # Active Parameters Preview Box
        self.lbl_params = QLabel()
        self.lbl_params.setStyleSheet("""
            background-color: #0B101E;
            color: #38BDF8;
            font-family: Consolas, monospace;
            font-size: 10.5px;
            padding: 6px 10px;
            border-radius: 6px;
            border: 1px solid #1E293B;
        """)
        layout.addWidget(self.lbl_params)
        self._update_params_preview()

        # Action Button: Configure
        btn_box = QHBoxLayout()
        self.btn_configure = QPushButton("⚙ Configure Parameters")
        self.btn_configure.setStyleSheet("""
            QPushButton {
                background-color: #1F2937;
                color: #E5E7EB;
                font-size: 11.5px;
                font-weight: 600;
                padding: 6px 14px;
                border-radius: 6px;
                border: 1px solid #374151;
            }
            QPushButton:hover {
                background-color: #374151;
                border-color: #0284C7;
                color: white;
            }
        """)
        self.btn_configure.clicked.connect(self._open_config_dialog)
        btn_box.addWidget(self.btn_configure)
        btn_box.addStretch()
        layout.addLayout(btn_box)

    def refresh_status(self):
        is_inst, status, _ = TrackerDependencyManager.check_tracker_status(self.tracker_name)
        if is_inst:
            self.lbl_status.setText("● Ready")
            self.lbl_status.setStyleSheet("color: #34D399; background-color: #064E3B; padding: 3px 8px; border-radius: 6px;")
            self.chk_enable.setEnabled(True)
        else:
            self.lbl_status.setText("○ Not Installed")
            self.lbl_status.setStyleSheet("color: #F87171; background-color: #450A0A; padding: 3px 8px; border-radius: 6px;")

    def _update_params_preview(self):
        parts = []
        for k, v in list(self.config.items())[:3]:
            parts.append(f"{k}: {v}")
        summary = " | ".join(parts)
        if len(self.config) > 3:
            summary += f" | +{len(self.config) - 3} more"
        self.lbl_params.setText(summary)

    def _open_config_dialog(self):
        dlg = TrackerConfigDialog(self.tracker_name, self.config, self)
        if dlg.exec():
            self.config = dlg.get_config()
            self._update_params_preview()
            self.config_changed.emit(self.tracker_name, self.config)

    def is_selected(self) -> bool:
        return self.chk_enable.isChecked()

    def set_selected(self, val: bool):
        self.chk_enable.setChecked(val)


class TrackerBenchmarkView(QWidget):
    """
    End-to-End Multi-Tracker Traffic Analytics & Benchmarking Hub.
    Consolidates the complete Video Analytics Studio (interactive canvas,
    directional counting lines, timeline player, class metrics) with
    Human Ground-Truth verification, spacious multi-tracker selection,
    real-time multi-progress bars, and an empirical leaderboard.
    All enclosed in a smooth vertical scrolling layout.
    """
    def __init__(
        self,
        ground_truth_manager: GroundTruthManager,
        inference_engine=None,
        counting_engine=None,
        classes_manager=None,
        parent=None
    ):
        super().__init__(parent)
        self.gt_manager = ground_truth_manager
        self.inference_engine = inference_engine
        self.counting_engine = counting_engine if counting_engine is not None else CountingEngine()
        self.classes_manager = classes_manager

        self.tracker_cards: Dict[str, TrackerCard] = {}
        self.last_results: Optional[Dict[str, Any]] = None
        self.current_video_path: Optional[str] = None
        self.last_frame: Optional[np.ndarray] = None
        # Band half-width h in absolute pixels. 0 = band off, which is the pure
        # line-crossing path every existing benchmark number was measured on.
        self.band_half_width: int = 0
        self.benchmark_worker: Optional[BenchmarkWorker] = None
        self.single_worker: Optional[VideoWorker] = None
        self.det_video_worker: Optional[DetectionVideoWorker] = None


        # Video stream playback timer
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_step)
        self.cap_preview: Optional[cv2.VideoCapture] = None
        self.preview_frame_idx = 0
        self.preview_total_frames = 0
        self.preview_fps = 25.0

        self._init_ui()

    def _init_ui(self):
        # Root Layout with main vertical scroll area
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: #0A0F1D;
            }
            QScrollBar:vertical {
                background: #0F172A;
                width: 10px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background: #334155;
                min-height: 25px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical:hover {
                background: #0284C7;
            }
        """)

        container = QWidget()
        container.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        container.setMinimumWidth(0)
        container.setStyleSheet("background-color: #0A0F1D; color: #F8FAFC;")
        self.content_layout = QVBoxLayout(container)
        self.content_layout.setContentsMargins(24, 20, 24, 30)
        self.content_layout.setSpacing(22)

        # ----------------------------------------------------
        # 1. Top Hero Header Bar
        # ----------------------------------------------------
        self._build_top_header()

        # ----------------------------------------------------
        # 2. Section 1: Complete Video Analytics & Counting Line Studio
        # ----------------------------------------------------
        self._build_video_analytics_studio()

        # ----------------------------------------------------
        # 3. Section 2: Model Classification & Post-Processing Parameters
        # ----------------------------------------------------
        self._build_model_classification_params_section()

        # ----------------------------------------------------
        # 4. Section 3: Ground Truth Traffic Verification & Dataset Split
        # ----------------------------------------------------
        self._build_ground_truth_section()

        # ----------------------------------------------------
        # 5. Section 4: Tracking Algorithms Selection Cards
        # ----------------------------------------------------
        self._build_tracker_selection_section()

        # ----------------------------------------------------
        # 6. Section 5: Benchmark Execution & Real-Time Progress Studio
        # ----------------------------------------------------
        self._build_execution_and_progress_section()

        # ----------------------------------------------------
        # 7. Section 6: Comparison Dashboard & Empirical Leaderboard
        # ----------------------------------------------------
        self._build_results_dashboard_section()


        scroll_area.setWidget(container)
        root_layout.addWidget(scroll_area)

    def _build_top_header(self):
        header_card = QFrame()
        header_card.setStyleSheet("""
            QFrame {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 12px;
                padding: 14px;
            }
        """)
        h_layout = QHBoxLayout(header_card)
        h_layout.setContentsMargins(14, 10, 14, 10)

        info_box = QVBoxLayout()
        lbl_title = QLabel("🏁 Multi-Tracker Traffic Analytics & Benchmarking Hub")
        lbl_title.setStyleSheet("font-size: 20px; font-weight: bold; color: #F8FAFC;")
        lbl_sub = QLabel(
            "End-to-End Traffic Video Analytics, Interactive Counting Lines, "
            "Human Ground-Truth Verification, and Multi-Tracker Empirical Benchmark"
        )
        lbl_sub.setStyleSheet("font-size: 12px; color: #94A3B8; margin-top: 2px;")
        info_box.addWidget(lbl_title)
        info_box.addWidget(lbl_sub)
        h_layout.addLayout(info_box)
        h_layout.addStretch()

        # Action Pills
        btn_deps = QPushButton("📦 Tracker Dependencies")
        btn_deps.setStyleSheet("""
            QPushButton {
                background-color: #1E293B; color: #38BDF8; font-weight: 600;
                border: 1px solid #334155; border-radius: 6px; padding: 8px 14px; font-size: 12px;
            }
            QPushButton:hover { background-color: #334155; }
        """)
        btn_deps.clicked.connect(self._open_deps_dialog)

        btn_grid = QPushButton("🔬 Grid Experiment")
        btn_grid.setStyleSheet("""
            QPushButton {
                background-color: #312E81; color: #C7D2FE; font-weight: 600;
                border: 1px solid #4338CA; border-radius: 6px; padding: 8px 14px; font-size: 12px;
            }
            QPushButton:hover { background-color: #4338CA; }
        """)
        btn_grid.clicked.connect(self._open_experiment_dialog)

        btn_console = QPushButton("🖥 Live Console Mode")
        btn_console.setStyleSheet("""
            QPushButton {
                background-color: #0369A1; color: #E0F2FE; font-weight: 600;
                border: 1px solid #0284C7; border-radius: 6px; padding: 8px 14px; font-size: 12px;
            }
            QPushButton:hover { background-color: #0284C7; }
        """)
        btn_console.clicked.connect(self._open_console_dialog)

        h_layout.addWidget(btn_deps)
        h_layout.addWidget(btn_grid)
        h_layout.addWidget(btn_console)
        self.content_layout.addWidget(header_card)

    def _open_console_dialog(self):
        from src.ui.dialogs.console_log_dialog import ConsoleLogDialog
        dlg = ConsoleLogDialog.get_instance(self)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _build_video_analytics_studio(self):

        """Full Video Analytics Studio with Interactive Canvas, Timeline, Lines, and Tables."""
        grp_studio = QGroupBox("1. Video Analytics & Counting Line Studio")
        grp_studio.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 14px; color: #38BDF8;
                border: 1px solid #1E293B; border-radius: 12px;
                margin-top: 10px; padding-top: 14px; background-color: #0E1626;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 16px; padding: 0 6px; }
        """)
        studio_layout = QVBoxLayout(grp_studio)
        studio_layout.setContentsMargins(16, 16, 16, 16)
        studio_layout.setSpacing(12)

        # Video Loader Bar
        vid_bar = QHBoxLayout()
        self.btn_load_vid = QPushButton("📹 Load Video File...")
        self.btn_load_vid.setStyleSheet("""
            QPushButton {
                background-color: #0284C7; color: white; font-weight: bold;
                border-radius: 6px; padding: 8px 16px; font-size: 12.5px;
            }
            QPushButton:hover { background-color: #0369A1; }
        """)
        self.btn_load_vid.clicked.connect(self._open_video_dialog)

        self.btn_clear_vid = QPushButton("🗑 Clear Video")
        self.btn_clear_vid.setStyleSheet("""
            QPushButton {
                background-color: #1F2937; color: #EF4444; font-weight: bold;
                border: 1px solid #374151; border-radius: 6px; padding: 8px 14px; font-size: 12px;
            }
            QPushButton:hover { background-color: #374151; }
        """)
        self.btn_clear_vid.clicked.connect(self._clear_video)

        self.lbl_vid_status = QLabel("No video loaded. Click 'Load Video File' to begin.")
        self.lbl_vid_status.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 500;")

        self.lbl_vid_specs = QLabel("")
        self.lbl_vid_specs.setStyleSheet("""
            background-color: #111827; color: #10B981; font-family: monospace;
            font-size: 11px; padding: 4px 10px; border-radius: 6px; border: 1px solid #1F2937;
        """)
        self.lbl_vid_specs.setVisible(False)

        vid_bar.addWidget(self.btn_load_vid)
        vid_bar.addWidget(self.btn_clear_vid)
        vid_bar.addWidget(self.lbl_vid_status)
        vid_bar.addStretch()
        vid_bar.addWidget(self.lbl_vid_specs)
        studio_layout.addLayout(vid_bar)

        # 1. Full-Width Video Canvas & Timeline Scrubber
        self.canvas = InteractiveCanvas()
        self.canvas.setMinimumHeight(420)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.detection_clicked.connect(self._on_detection_clicked)
        self.canvas.roi_created.connect(self._on_roi_or_line_created)
        studio_layout.addWidget(self.canvas)

        self.timeline = TimelineWidget()
        self.timeline.play_toggled.connect(self._on_timeline_play_toggled)
        self.timeline.seek_requested.connect(self._on_timeline_seek)
        studio_layout.addWidget(self.timeline)

        # 2. Studio Dashboard Underneath Video (Responsive Grid / Columns)
        dash_layout = QHBoxLayout()
        dash_layout.setSpacing(14)

        # Column 1: Line Tools & Direction Legend Box
        col1 = QFrame()
        col1.setStyleSheet("background-color: #111827; border: 1px solid #1F2937; border-radius: 8px; padding: 10px;")
        col1_layout = QVBoxLayout(col1)
        col1_layout.setContentsMargins(10, 8, 10, 8)
        col1_layout.setSpacing(8)

        lbl_tools = QLabel("Counting Line Setup")
        lbl_tools.setStyleSheet("font-size: 12.5px; font-weight: bold; color: #E2E8F0;")
        col1_layout.addWidget(lbl_tools)

        btn_draw_line = QPushButton("✍ Draw Counting Line")
        btn_draw_line.setStyleSheet("""
            QPushButton {
                background-color: #2563EB; color: white; font-weight: bold;
                border-radius: 6px; padding: 8px 12px; font-size: 12px;
            }
            QPushButton:hover { background-color: #1D4ED8; }
        """)
        btn_draw_line.clicked.connect(lambda: self.canvas.set_draw_mode("line"))
        col1_layout.addWidget(btn_draw_line)

        line_btn_box = QHBoxLayout()
        btn_edit_line = QPushButton("✏ Edit")
        btn_edit_line.setStyleSheet("background-color: #1E293B; color: #E2E8F0; padding: 5px 8px; border-radius: 4px;")
        btn_edit_line.clicked.connect(self._edit_selected_line)

        btn_del_line = QPushButton("🗑 Delete")
        btn_del_line.setStyleSheet("background-color: #1E293B; color: #EF4444; padding: 5px 8px; border-radius: 4px;")
        btn_del_line.clicked.connect(self._delete_selected_line)

        btn_clear_lines = QPushButton("🧹 Clear All")
        btn_clear_lines.setStyleSheet("background-color: #1E293B; color: #94A3B8; padding: 5px 8px; border-radius: 4px;")
        btn_clear_lines.clicked.connect(self._clear_all_lines)

        line_btn_box.addWidget(btn_edit_line)
        line_btn_box.addWidget(btn_del_line)
        line_btn_box.addWidget(btn_clear_lines)
        col1_layout.addLayout(line_btn_box)

        # Counting Band width. The band turns the drawn line into a finite-width
        # region and makes traversal a percentage rather than a yes/no crossing.
        self.lbl_band_width = QLabel("Band width h: OFF (line crossing)")
        self.lbl_band_width.setStyleSheet("color: #C084FC; font-size: 11px; font-weight: bold;")
        col1_layout.addWidget(self.lbl_band_width)

        self.slider_band_width = QSlider(Qt.Orientation.Horizontal)
        self.slider_band_width.setMinimum(0)
        self.slider_band_width.setMaximum(200)
        self.slider_band_width.setSingleStep(1)
        self.slider_band_width.setPageStep(5)
        self.slider_band_width.setValue(self.band_half_width)
        self.slider_band_width.setToolTip(
            "Half-width h of the counting band, in pixels. 0 disables the band."
            "\n\n"
            "The band samples points rather than testing segment crossings, so a "
            "band thinner than one frame of vehicle motion is jumped over and the "
            "vehicle is never evidenced. h must be at least ~5x the fastest "
            "per-frame displacement (roughly 60-70px at 12-14 px/frame) or "
            "vehicles will be under-counted."
        )
        self.slider_band_width.valueChanged.connect(self._on_band_width_changed)
        col1_layout.addWidget(self.slider_band_width)

        # Direction Visual Legend Box
        dir_legend = QFrame()
        dir_legend.setStyleSheet("background-color: #0B101E; border: 1px solid #1E293B; border-radius: 6px; padding: 6px;")
        dl_layout = QVBoxLayout(dir_legend)
        dl_layout.setContentsMargins(6, 4, 6, 4)
        dl_layout.setSpacing(2)
        lbl_dir_title = QLabel("Direction Indicator Guide:")
        lbl_dir_title.setStyleSheet("color: #94A3B8; font-size: 10px; font-weight: bold;")
        lbl_fwd_desc = QLabel("🟢 Emerald Arrow = FORWARD (A ➜ B)")
        lbl_fwd_desc.setStyleSheet("color: #10B981; font-size: 10.5px; font-weight: bold;")
        lbl_rev_desc = QLabel("🟠 Orange Arrow = REVERSE (B ➜ A)")
        lbl_rev_desc.setStyleSheet("color: #F97316; font-size: 10.5px; font-weight: bold;")
        dl_layout.addWidget(lbl_dir_title)
        dl_layout.addWidget(lbl_fwd_desc)
        dl_layout.addWidget(lbl_rev_desc)
        col1_layout.addWidget(dir_legend)
        col1_layout.addStretch()
        dash_layout.addWidget(col1, stretch=3)

        # Column 2: Counting Lines Live Table
        col2 = QFrame()
        col2.setStyleSheet("background-color: #111827; border: 1px solid #1F2937; border-radius: 8px; padding: 10px;")
        col2_layout = QVBoxLayout(col2)
        col2_layout.setContentsMargins(10, 8, 10, 8)
        col2_layout.setSpacing(8)

        lbl_tbl_title = QLabel("Configured Lines & Live Crossings")
        lbl_tbl_title.setStyleSheet("font-size: 12.5px; font-weight: bold; color: #E2E8F0;")
        col2_layout.addWidget(lbl_tbl_title)

        self.table_counters = QTableWidget(0, 4)
        self.table_counters.setHorizontalHeaderLabels(["Line Name", "Direction", "FWD", "REV"])
        self.table_counters.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table_counters.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table_counters.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table_counters.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table_counters.setStyleSheet("""
            QTableWidget {
                background-color: #0B101E; color: #F8FAFC; border: 1px solid #1E293B;
                gridline-color: #1E293B; border-radius: 6px; font-size: 11px;
            }
            QHeaderView::section {
                background-color: #0F172A; color: #94A3B8; font-weight: bold;
                border: 1px solid #1E293B; padding: 4px;
            }
        """)
        self.table_counters.setFixedHeight(140)
        col2_layout.addWidget(self.table_counters)
        dash_layout.addWidget(col2, stretch=4)

        # Column 3: Vehicle Class Counts & Crop Inspection Card
        col3 = QFrame()
        col3.setStyleSheet("background-color: #111827; border: 1px solid #1F2937; border-radius: 8px; padding: 10px;")
        col3_layout = QVBoxLayout(col3)
        col3_layout.setContentsMargins(10, 8, 10, 8)
        col3_layout.setSpacing(8)

        lbl_classes = QLabel("Vehicle Class Breakdown")
        lbl_classes.setStyleSheet("font-size: 12.5px; font-weight: bold; color: #E2E8F0;")
        col3_layout.addWidget(lbl_classes)

        self.table_classes = QTableWidget(0, 2)
        self.table_classes.setHorizontalHeaderLabels(["Vehicle Category", "Count"])
        self.table_classes.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table_classes.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table_classes.setStyleSheet("""
            QTableWidget {
                background-color: #0B101E; color: #F8FAFC; border: 1px solid #1E293B;
                gridline-color: #1E293B; border-radius: 6px; font-size: 11px;
            }
            QHeaderView::section {
                background-color: #0F172A; color: #94A3B8; font-weight: bold;
                border: 1px solid #1E293B; padding: 4px;
            }
        """)
        self.table_classes.setFixedHeight(140)
        col3_layout.addWidget(self.table_classes)

        self.crop_card = CropCard()
        col3_layout.addWidget(self.crop_card)
        dash_layout.addWidget(col3, stretch=3)

        studio_layout.addLayout(dash_layout)
        self.content_layout.addWidget(grp_studio)

    def _build_model_classification_params_section(self):
        """
        Section 2: Model Classification & Post-Processing Parameters.
        Enables interactive tuning of detector confidence thresholds, bounding box area limits,
        and tracking association gating. Includes a button to generate a Detection-Only Annotated
        Video saved into the Original_Source directory.
        """
        self.grp_model_params = QGroupBox("2. Model Classification & Post-Processing Parameters")
        self.grp_model_params.setStyleSheet("""
            QGroupBox {
                font-size: 14px; font-weight: bold; color: #38BDF8;
                border: 1px solid #1E293B; border-radius: 12px;
                margin-top: 10px; padding-top: 16px; background-color: #0E1626;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 16px; padding: 0 8px; }
        """)
        params_layout = QVBoxLayout(self.grp_model_params)
        params_layout.setContentsMargins(18, 16, 18, 16)
        params_layout.setSpacing(14)

        lbl_desc = QLabel(
            "Configure neural network detection confidence, non-maximum suppression, "
            "bounding box area thresholds, and tracking association rules. "
            "Click <b>'🎬 Generate Detection-Only Annotated Video'</b> to process all frames with bounding boxes "
            "and 14 UVH-26 vehicle classifications (without tracking trails or IDs) into the <b>Original_Source</b> folder."
        )
        lbl_desc.setStyleSheet("color: #94A3B8; font-size: 12px;")
        lbl_desc.setWordWrap(True)
        params_layout.addWidget(lbl_desc)

        # 2-Card Grid for Parameters
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(16)

        card_style = """
            QFrame {
                background-color: #111827;
                border: 1px solid #1F2937;
                border-radius: 8px;
                padding: 14px;
            }
        """

        spin_style = """
            QDoubleSpinBox, QSpinBox {
                background-color: #0F172A;
                color: #F8FAFC;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 5px 8px;
                font-weight: 600;
            }
            QDoubleSpinBox:focus, QSpinBox:focus {
                border-color: #0284C7;
            }
        """

        # Card 1: Detection & Confidence Thresholds
        card1 = QFrame()
        card1.setStyleSheet(card_style)
        c1_layout = QVBoxLayout(card1)
        c1_layout.setSpacing(10)
        lbl_c1 = QLabel("🎯 Neural Network Detection Thresholds")
        lbl_c1.setStyleSheet("color: #38BDF8; font-size: 13px; font-weight: bold;")
        c1_layout.addWidget(lbl_c1)

        # conf_thresh
        h_conf = QHBoxLayout()
        lbl_conf = QLabel("Confidence Threshold:")
        lbl_conf.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_conf_thresh = QDoubleSpinBox()
        self.spin_conf_thresh.setStyleSheet(spin_style)
        self.spin_conf_thresh.setRange(0.10, 0.95)
        self.spin_conf_thresh.setSingleStep(0.05)
        self.spin_conf_thresh.setValue(getattr(self.inference_engine, "conf_thresh", 0.55))
        self.spin_conf_thresh.setToolTip("Active detection threshold passed to YOLO/RT-DETR inference.")
        h_conf.addWidget(lbl_conf)
        h_conf.addWidget(self.spin_conf_thresh)
        c1_layout.addLayout(h_conf)

        # min_conf_floor
        h_floor = QHBoxLayout()
        lbl_floor = QLabel("Confidence Prune Floor:")
        lbl_floor.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_conf_floor = QDoubleSpinBox()
        self.spin_conf_floor.setStyleSheet(spin_style)
        self.spin_conf_floor.setRange(0.05, 0.90)
        self.spin_conf_floor.setSingleStep(0.05)
        self.spin_conf_floor.setValue(getattr(self.inference_engine, "min_conf_floor", 0.50))
        self.spin_conf_floor.setToolTip("Hard cutoff floor pruning all detections below this confidence value.")
        h_floor.addWidget(lbl_floor)
        h_floor.addWidget(self.spin_conf_floor)
        c1_layout.addLayout(h_floor)

        # iou_thresh
        h_iou = QHBoxLayout()
        lbl_iou = QLabel("NMS IoU Threshold:")
        lbl_iou.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_iou_thresh = QDoubleSpinBox()
        self.spin_iou_thresh.setStyleSheet(spin_style)
        self.spin_iou_thresh.setRange(0.10, 0.95)
        self.spin_iou_thresh.setSingleStep(0.05)
        self.spin_iou_thresh.setValue(getattr(self.inference_engine, "iou_thresh", 0.45))
        self.spin_iou_thresh.setToolTip("Non-Maximum Suppression (NMS) intersection-over-union overlap threshold.")
        h_iou.addWidget(lbl_iou)
        h_iou.addWidget(self.spin_iou_thresh)
        c1_layout.addLayout(h_iou)

        # imgsz (YOLO Input Image Size)
        h_imgsz = QHBoxLayout()
        lbl_imgsz = QLabel("YOLO Input Size (`imgsz`):")
        lbl_imgsz.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.combo_imgsz = QComboBox()
        self.combo_imgsz.setStyleSheet(spin_style)
        self.combo_imgsz.setEditable(True)
        self.combo_imgsz.addItems(["640", "768", "960", "1280", "1536", "1920"])
        self.combo_imgsz.setCurrentText(str(getattr(self.inference_engine, "imgsz", 1280)))
        self.combo_imgsz.setToolTip("YOLO inference dimension. With rectangular inference enabled, 16:9 native aspect ratio is preserved.")
        h_imgsz.addWidget(lbl_imgsz)
        h_imgsz.addWidget(self.combo_imgsz)
        c1_layout.addLayout(h_imgsz)

        # batch_size
        h_batch = QHBoxLayout()
        lbl_batch = QLabel("Batch Size:")
        lbl_batch.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.combo_batch_size = QComboBox()
        self.combo_batch_size.setStyleSheet(spin_style)
        self.combo_batch_size.setEditable(True)
        self.combo_batch_size.addItems(["1", "2", "4", "8", "16"])
        self.combo_batch_size.setCurrentText(str(getattr(self.inference_engine, "batch_size", 1)))
        self.combo_batch_size.setToolTip("Number of video frames batched together for GPU inference. Detections remain strictly per-frame.")
        h_batch.addWidget(lbl_batch)
        h_batch.addWidget(self.combo_batch_size)
        c1_layout.addLayout(h_batch)

        # rect badge / status
        lbl_rect = QLabel("📐 Rectangular Inference: Enabled (rect=True)")
        lbl_rect.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: 600; padding: 2px 0;")
        lbl_rect.setToolTip("Eliminates ~44% wasted letterbox gray padding on 16:9 widescreen video while preserving true vehicle dimensions.")
        c1_layout.addWidget(lbl_rect)

        c1_layout.addStretch()
        cards_layout.addWidget(card1, stretch=1)

        # Card 2: Bounding Box Area Gating (% of Total Frame Area)
        card2 = QFrame()
        card2.setStyleSheet(card_style)
        c2_layout = QVBoxLayout(card2)
        c2_layout.setSpacing(10)

        lbl_c2 = QLabel("📐 Bounding Box Area Gating (% of Frame Area)")
        lbl_c2.setStyleSheet("color: #34D399; font-size: 13px; font-weight: bold;")
        c2_layout.addWidget(lbl_c2)

        # Video source calibration indicator
        self.lbl_area_source_info = QLabel("📐 Source: 1920 × 1080 (Default 1080p | 2,073,600 px² total)")
        self.lbl_area_source_info.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: 600; padding: 2px 0;")
        c2_layout.addWidget(self.lbl_area_source_info)

        # max_area_pct
        h_max_pct = QHBoxLayout()
        lbl_max_pct = QLabel("Max Box Area:")
        lbl_max_pct.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_max_area_pct = QDoubleSpinBox()
        self.spin_max_area_pct.setStyleSheet(spin_style)
        self.spin_max_area_pct.setRange(0.10, 100.0)
        self.spin_max_area_pct.setSingleStep(0.5)
        self.spin_max_area_pct.setDecimals(2)
        self.spin_max_area_pct.setSuffix(" %")
        self.spin_max_area_pct.setValue(getattr(self.inference_engine, "max_box_area_pct", 12.0))
        self.spin_max_area_pct.setToolTip("Discards detections whose area exceeds this percentage of the frame area.")
        self.spin_max_area_pct.valueChanged.connect(self._update_area_calculations)

        self.lbl_max_area_calc = QLabel("≈ 248,832 px²")
        self.lbl_max_area_calc.setStyleSheet("color: #34D399; font-size: 12px; font-weight: bold; min-width: 120px;")
        self.lbl_max_area_calc.setToolTip("Auto-calculated pixel area based on source video resolution.")

        h_max_pct.addWidget(lbl_max_pct)
        h_max_pct.addWidget(self.spin_max_area_pct)
        h_max_pct.addWidget(self.lbl_max_area_calc)
        c2_layout.addLayout(h_max_pct)

        # min_area_pct
        h_min_pct = QHBoxLayout()
        lbl_min_pct = QLabel("Min Box Area:")
        lbl_min_pct.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_min_area_pct = QDoubleSpinBox()
        self.spin_min_area_pct.setStyleSheet(spin_style)
        self.spin_min_area_pct.setRange(0.0, 20.0)
        self.spin_min_area_pct.setSingleStep(0.05)
        self.spin_min_area_pct.setDecimals(2)
        self.spin_min_area_pct.setSuffix(" %")
        self.spin_min_area_pct.setValue(getattr(self.inference_engine, "min_box_area_pct", 0.0))
        self.spin_min_area_pct.setToolTip("Discards tiny pixel noise detections below this percentage of the frame area.")
        self.spin_min_area_pct.valueChanged.connect(self._update_area_calculations)

        self.lbl_min_area_calc = QLabel("≈ 0 px²")
        self.lbl_min_area_calc.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: bold; min-width: 120px;")
        self.lbl_min_area_calc.setToolTip("Auto-calculated pixel area based on source video resolution.")

        h_min_pct.addWidget(lbl_min_pct)
        h_min_pct.addWidget(self.spin_min_area_pct)
        h_min_pct.addWidget(self.lbl_min_area_calc)
        c2_layout.addLayout(h_min_pct)

        c2_layout.addStretch()
        cards_layout.addWidget(card2, stretch=1)

        # Card 3: Nested Bounding-Box Suppression (Same-Class Containment)
        card3 = QFrame()
        card3.setStyleSheet(card_style)
        c3_layout = QVBoxLayout(card3)
        c3_layout.setSpacing(10)

        lbl_c3 = QLabel("📦 Nested Bounding-Box Suppression")
        lbl_c3.setStyleSheet("color: #F59E0B; font-size: 13px; font-weight: bold;")
        c3_layout.addWidget(lbl_c3)

        lbl_c3_info = QLabel("Filters same-class 100% contained boxes before tracking.")
        lbl_c3_info.setStyleSheet("color: #94A3B8; font-size: 11px; padding: 2px 0;")
        c3_layout.addWidget(lbl_c3_info)

        # nested_box_area_ratio
        h_area_ratio = QHBoxLayout()
        lbl_area_ratio = QLabel("Nested Box Area Ratio:")
        lbl_area_ratio.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_nested_area_ratio = QDoubleSpinBox()
        self.spin_nested_area_ratio.setStyleSheet(spin_style)
        self.spin_nested_area_ratio.setRange(1.0, 20.0)
        self.spin_nested_area_ratio.setSingleStep(0.5)
        self.spin_nested_area_ratio.setDecimals(1)
        self.spin_nested_area_ratio.setSuffix(" ×")
        self.spin_nested_area_ratio.setValue(getattr(self.inference_engine, "nested_box_area_ratio", 4.0))
        self.spin_nested_area_ratio.setToolTip("If the larger same-class contained box has at least this many times the area of the smaller box, discard the larger box.")
        h_area_ratio.addWidget(lbl_area_ratio)
        h_area_ratio.addWidget(self.spin_nested_area_ratio)
        c3_layout.addLayout(h_area_ratio)

        # nested_box_dim_ratio
        h_dim_ratio = QHBoxLayout()
        lbl_dim_ratio = QLabel("Nested Box Dimension Ratio:")
        lbl_dim_ratio.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_nested_dim_ratio = QDoubleSpinBox()
        self.spin_nested_dim_ratio.setStyleSheet(spin_style)
        self.spin_nested_dim_ratio.setRange(1.0, 15.0)
        self.spin_nested_dim_ratio.setSingleStep(0.5)
        self.spin_nested_dim_ratio.setDecimals(1)
        self.spin_nested_dim_ratio.setSuffix(" ×")
        self.spin_nested_dim_ratio.setValue(getattr(self.inference_engine, "nested_box_dimension_ratio", 3.0))
        self.spin_nested_dim_ratio.setToolTip("If either corresponding dimension (width OR height) of the larger box exceeds this ratio compared to the smaller box, discard the larger box.")
        h_dim_ratio.addWidget(lbl_dim_ratio)
        h_dim_ratio.addWidget(self.spin_nested_dim_ratio)
        c3_layout.addLayout(h_dim_ratio)

        # nested_box_conf_gap
        h_conf_gap = QHBoxLayout()
        lbl_conf_gap = QLabel("Nested Box Confidence Gap:")
        lbl_conf_gap.setStyleSheet("color: #E2E8F0; font-size: 12px;")
        self.spin_nested_conf_gap = QDoubleSpinBox()
        self.spin_nested_conf_gap.setStyleSheet(spin_style)
        self.spin_nested_conf_gap.setRange(0.0, 50.0)
        self.spin_nested_conf_gap.setSingleStep(1.0)
        self.spin_nested_conf_gap.setDecimals(1)
        self.spin_nested_conf_gap.setSuffix(" %")
        curr_conf_gap = getattr(self.inference_engine, "nested_box_confidence_gap", 0.05)
        self.spin_nested_conf_gap.setValue(curr_conf_gap * 100.0 if curr_conf_gap <= 1.0 else curr_conf_gap)
        self.spin_nested_conf_gap.setToolTip("If confidence differs by more than this percentage, discard the lower-confidence detection; otherwise keep both.")
        h_conf_gap.addWidget(lbl_conf_gap)
        h_conf_gap.addWidget(self.spin_nested_conf_gap)
        c3_layout.addLayout(h_conf_gap)

        cards_layout.addWidget(card3, stretch=1)

        params_layout.addLayout(cards_layout)

        # Lane Identification Algorithm Selector Card
        lane_card = QFrame()
        lane_card.setStyleSheet("""
            QFrame {
                background-color: #0B132B; border: 1px solid #1E293B;
                border-radius: 8px; padding: 10px; margin-top: 4px;
            }
        """)
        lane_layout = QHBoxLayout(lane_card)
        lane_layout.setContentsMargins(12, 8, 12, 8)
        lane_layout.setSpacing(16)

        lbl_lane_icon = QLabel("🛣️ Lane Identification Algorithm:")
        lbl_lane_icon.setStyleSheet("color: #38BDF8; font-size: 13px; font-weight: bold;")
        lane_layout.addWidget(lbl_lane_icon)

        self.combo_lane_method = QComboBox()
        self.combo_lane_method.setStyleSheet("""
            QComboBox {
                background-color: #1E293B; color: #F8FAFC; border: 1px solid #38BDF8;
                border-radius: 6px; padding: 6px 14px; font-size: 12px; font-weight: bold; min-width: 320px;
            }
            QComboBox::drop-down { border: none; }
            QComboBox QAbstractItemView {
                background-color: #0F172A; color: white; selection-background-color: #0284C7;
            }
        """)
        self.combo_lane_method.addItem("🚀 Movement & Lateral GMM Clustering (Superior / Recommended)", "clustering")
        self.combo_lane_method.addItem("📊 Spatial Occupancy & Corridor Valleys (Classic BBox Method)", "spatial_occupancy")
        self.combo_lane_method.setToolTip(
            "Select the lane identification algorithm to execute on tracking trajectories.\n"
            "• Movement & Lateral GMM Clustering: Discovers lanes via trajectory movements, tied-variance GMM with BIC, and 2W/3W kerbside stream passes.\n"
            "• Spatial Occupancy: Classic method accumulating bounding box pixels into occupancy heatmaps with valley cutting."
        )
        lane_layout.addWidget(self.combo_lane_method)
        lane_layout.addStretch()

        params_layout.addWidget(lane_card)

        # Action Buttons Row
        act_row = QHBoxLayout()
        act_row.setSpacing(10)

        btn_apply_params = QPushButton("💾 Apply Parameters")
        btn_apply_params.setStyleSheet("""
            QPushButton {
                background-color: #0284C7; color: white; font-weight: bold;
                border-radius: 6px; padding: 9px 18px; font-size: 12px;
            }
            QPushButton:hover { background-color: #0369A1; }
        """)
        btn_apply_params.clicked.connect(lambda: self._apply_classification_parameters(show_dialog=True))
        act_row.addWidget(btn_apply_params)

        btn_reset_params = QPushButton("↺ Reset Defaults")
        btn_reset_params.setStyleSheet("""
            QPushButton {
                background-color: #1F2937; color: #CBD5E1; font-weight: 600;
                border: 1px solid #374151; border-radius: 6px; padding: 9px 16px; font-size: 12px;
            }
            QPushButton:hover { background-color: #374151; color: white; }
        """)
        btn_reset_params.clicked.connect(self._reset_classification_parameters)
        act_row.addWidget(btn_reset_params)

        act_row.addStretch()

        self.btn_gen_det_video = QPushButton("🎬 Generate Detection-Only Annotated Video")
        self.btn_gen_det_video.setStyleSheet("""
            QPushButton {
                background-color: #6366F1; color: white; font-weight: bold;
                border-radius: 6px; padding: 9px 20px; font-size: 12px;
            }
            QPushButton:hover { background-color: #4F46E5; }
            QPushButton:disabled { background-color: #374151; color: #6B7280; }
        """)
        self.btn_gen_det_video.setToolTip(
            "Stitches all detection frames (boxes + 14 UVH-26 classes + confidence) without tracking into a video "
            "and places it in the Original_Source folder."
        )
        self.btn_gen_det_video.clicked.connect(self._generate_detection_only_video)
        act_row.addWidget(self.btn_gen_det_video)

        params_layout.addLayout(act_row)

        # Generation Progress Bar (collapsible)
        self.progress_det_box = QFrame()
        self.progress_det_box.setStyleSheet("background-color: #0F172A; border: 1px solid #1E293B; border-radius: 8px; padding: 10px;")
        self.progress_det_box.setVisible(False)
        p_layout = QVBoxLayout(self.progress_det_box)
        p_layout.setContentsMargins(8, 8, 8, 8)
        p_layout.setSpacing(6)

        self.lbl_det_p_status = QLabel("Generating Detection-Only Annotated Video...")
        self.lbl_det_p_status.setStyleSheet("color: #38BDF8; font-size: 12px; font-weight: bold;")
        p_layout.addWidget(self.lbl_det_p_status)

        self.pbar_det_video = QProgressBar()
        self.pbar_det_video.setStyleSheet("""
            QProgressBar {
                background-color: #111827; border: 1px solid #374151; border-radius: 4px;
                height: 14px; text-align: center; color: white; font-size: 10px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6366F1, stop:1 #38BDF8);
                border-radius: 3px;
            }
        """)
        p_layout.addWidget(self.pbar_det_video)
        params_layout.addWidget(self.progress_det_box)

        self.content_layout.addWidget(self.grp_model_params)
        self._update_area_calculations()

    def _update_area_calculations(self):
        """
        Auto-calculates the pixel equivalents for max and min bounding box areas
        in real time based on the active source video resolution.
        """
        w = getattr(self, "video_width", 1920)
        h = getattr(self, "video_height", 1080)
        has_video = hasattr(self, "video_width") and self.video_width > 0 and self.video_height > 0
        total_frame_area = float(w * h)

        max_pct = self.spin_max_area_pct.value() if hasattr(self, "spin_max_area_pct") else 12.0
        min_pct = self.spin_min_area_pct.value() if hasattr(self, "spin_min_area_pct") else 0.0

        max_px = (max_pct / 100.0) * total_frame_area
        min_px = (min_pct / 100.0) * total_frame_area

        if hasattr(self, "lbl_max_area_calc"):
            self.lbl_max_area_calc.setText(f"≈ {int(max_px):,} px²")
        if hasattr(self, "lbl_min_area_calc"):
            self.lbl_min_area_calc.setText(f"≈ {int(min_px):,} px²")

        if hasattr(self, "lbl_area_source_info"):
            if has_video:
                self.lbl_area_source_info.setText(
                    f"📐 Source: <b>{w} × {h}</b> ({int(total_frame_area):,} px² total frame area)"
                )
            else:
                self.lbl_area_source_info.setText(
                    f"📐 Source: <b>1920 × 1080</b> (Default 1080p | {int(total_frame_area):,} px² total - Auto-calibrates when video loads)"
                )

    def _apply_classification_parameters(self, show_dialog: bool = True):
        conf_val = self.spin_conf_thresh.value()
        floor_val = self.spin_conf_floor.value()
        iou_val = self.spin_iou_thresh.value()
        max_pct = self.spin_max_area_pct.value()
        min_pct = self.spin_min_area_pct.value()
        nested_area_ratio = self.spin_nested_area_ratio.value() if hasattr(self, "spin_nested_area_ratio") else 4.0
        nested_dim_ratio = self.spin_nested_dim_ratio.value() if hasattr(self, "spin_nested_dim_ratio") else 3.0
        nested_conf_gap = self.spin_nested_conf_gap.value() if hasattr(self, "spin_nested_conf_gap") else 5.0

        try:
            imgsz_val = int(self.combo_imgsz.currentText().strip())
        except Exception:
            imgsz_val = 1280

        try:
            batch_val = max(1, int(self.combo_batch_size.currentText().strip()))
        except Exception:
            batch_val = 1

        w = getattr(self, "video_width", 1920)
        h = getattr(self, "video_height", 1080)
        total_frame_area = float(w * h)
        max_px = (max_pct / 100.0) * total_frame_area
        min_px = (min_pct / 100.0) * total_frame_area

        self.inference_engine.update_post_processing_params(
            conf_thresh=conf_val,
            iou_thresh=iou_val,
            min_conf_floor=floor_val,
            max_box_area=max_px,
            min_box_area=min_px,
            max_box_area_pct=max_pct,
            min_box_area_pct=min_pct,
            nested_box_area_ratio=nested_area_ratio,
            nested_box_dimension_ratio=nested_dim_ratio,
            nested_box_confidence_gap=nested_conf_gap,
            imgsz=imgsz_val,
            batch_size=batch_val,
            rect=True
        )

        app_logger.info(
            f"Applied Model Classification Parameters: Conf={conf_val:.2f}, Floor={floor_val:.2f}, "
            f"IoU={iou_val:.2f}, imgsz={imgsz_val}, batch={batch_val}, rect=True, "
            f"MaxArea={max_pct:.2f}% ({int(max_px):,} px²), MinArea={min_pct:.2f}% ({int(min_px):,} px²), "
            f"NestedAreaRatio={nested_area_ratio:.1f}×, NestedDimRatio={nested_dim_ratio:.1f}×, NestedConfGap={nested_conf_gap:.1f}%"
        )
        if show_dialog:
            QMessageBox.information(
                self, "Parameters Updated",
                f"Model Classification & Post-Processing parameters successfully applied!\n\n"
                f"• Confidence Threshold: {conf_val:.2f} (Prune Floor: {floor_val:.2f})\n"
                f"• NMS IoU: {iou_val:.2f}\n"
                f"• Input Size (`imgsz`): {imgsz_val} px (Rectangular Inference: rect=True)\n"
                f"• Batch Size: {batch_val} frame(s)\n"
                f"• Max Bounding Area: {max_pct:.2f}% of frame (≈ {int(max_px):,} px²)\n"
                f"• Min Bounding Area: {min_pct:.2f}% of frame (≈ {int(min_px):,} px²)\n"
                f"• Nested Box Area Ratio: {nested_area_ratio:.1f}× (Larger Box Discard Threshold)\n"
                f"• Nested Box Dimension Ratio: {nested_dim_ratio:.1f}× (Width or Height Discard Threshold)\n"
                f"• Nested Box Confidence Gap: {nested_conf_gap:.1f}% (Lower-Confidence Discard Threshold)\n"
                f"• Frame Resolution: {w} × {h} ({int(total_frame_area):,} px²)"
            )

    def _reset_classification_parameters(self):
        self.spin_conf_thresh.setValue(0.55)
        self.spin_conf_floor.setValue(0.50)
        self.spin_iou_thresh.setValue(0.45)
        self.spin_max_area_pct.setValue(12.0)
        self.spin_min_area_pct.setValue(0.0)
        if hasattr(self, "combo_imgsz"):
            self.combo_imgsz.setCurrentText("1280")
        if hasattr(self, "combo_batch_size"):
            self.combo_batch_size.setCurrentText("1")
        if hasattr(self, "spin_nested_area_ratio"):
            self.spin_nested_area_ratio.setValue(4.0)
        if hasattr(self, "spin_nested_dim_ratio"):
            self.spin_nested_dim_ratio.setValue(3.0)
        if hasattr(self, "spin_nested_conf_gap"):
            self.spin_nested_conf_gap.setValue(5.0)
        self._update_area_calculations()
        self._apply_classification_parameters(show_dialog=False)
        QMessageBox.information(self, "Defaults Restored", "Model Classification & Post-Processing parameters reset to recommended benchmarks.")


    def _generate_detection_only_video(self):
        if not self.current_video_path or not os.path.exists(self.current_video_path):
            QMessageBox.warning(self, "No Video Loaded", "Please load a video in Studio first before generating an annotated video.")
            return

        self._apply_classification_parameters(show_dialog=False)

        self.btn_gen_det_video.setEnabled(False)
        self.progress_det_box.setVisible(True)
        self.pbar_det_video.setValue(0)
        self.lbl_det_p_status.setText(f"Generating detection-only video for: {os.path.basename(self.current_video_path)}...")

        self.det_video_worker = DetectionVideoWorker(
            video_path=self.current_video_path,
            inference_engine=self.inference_engine,
            classes_manager=self.classes_manager
        )
        self.det_video_worker.progress_updated.connect(self._on_det_video_progress)
        self.det_video_worker.frame_rendered.connect(self._render_canvas_frame)
        self.det_video_worker.video_generated.connect(self._on_det_video_generated)
        self.det_video_worker.error_occurred.connect(self._on_det_video_error)
        self.det_video_worker.start()

    def _on_det_video_progress(self, pct: float, fps: float, f_idx: int):
        self.pbar_det_video.setValue(int(pct))
        self.lbl_det_p_status.setText(f"Processing frame {f_idx} | {fps:.1f} FPS | {pct:.1f}%")

    def _on_det_video_generated(self, output_path: str, frames: int, elapsed_sec: float):
        self.btn_gen_det_video.setEnabled(True)
        self.pbar_det_video.setValue(100)
        self.lbl_det_p_status.setText(f"Completed! {frames} frames processed in {elapsed_sec:.1f}s.")

        msg = QMessageBox(self)
        msg.setWindowTitle("Detection Video Created")
        msg.setText(
            f"<b>Detection-Only Annotated Video Successfully Created!</b><br><br>"
            f"Saved alongside the original video in <b>Original_Source/</b>:<br>"
            f"<code>{output_path}</code><br><br>"
            f"Total Frames: <b>{frames}</b> | Time: <b>{elapsed_sec:.1f}s</b>"
        )
        btn_open = msg.addButton("🎬 Open Video", QMessageBox.ButtonRole.AcceptRole)
        btn_folder = msg.addButton("📁 Open Folder", QMessageBox.ButtonRole.ActionRole)
        msg.addButton(QMessageBox.StandardButton.Close)

        msg.exec()

        if msg.clickedButton() == btn_open:
            import subprocess
            if os.name == 'nt':
                os.startfile(output_path)
            else:
                subprocess.Popen(['xdg-open', output_path])
        elif msg.clickedButton() == btn_folder:
            import subprocess
            folder = os.path.dirname(output_path)
            if os.name == 'nt':
                os.startfile(folder)
            else:
                subprocess.Popen(['xdg-open', folder])

    def _on_det_video_error(self, problem: str, reason: str, fix: str):
        self.btn_gen_det_video.setEnabled(True)
        self.progress_det_box.setVisible(False)
        QMessageBox.critical(self, problem, f"{reason}\n\nSuggested Fix:\n{fix}")

    def _build_ground_truth_section(self):
        """Ground Truth Human Traffic Verification Card."""
        gt_card = QFrame()
        gt_card.setStyleSheet("""
            QFrame {
                background-color: #0E1626; border: 1px solid #1E293B;
                border-radius: 12px; padding: 14px;
            }
        """)
        gt_layout = QHBoxLayout(gt_card)
        gt_layout.setContentsMargins(16, 12, 16, 12)
        gt_layout.setSpacing(14)

        info_box = QVBoxLayout()
        lbl_gt_title = QLabel("3. Ground Truth & Dataset Verification (Sections 15, 16 & 26)")
        lbl_gt_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #38BDF8;")
        self.lbl_gt_status = QLabel("⚠️ Human Ground-Truth not yet verified for configured counting lines.")
        self.lbl_gt_status.setStyleSheet("font-size: 12px; color: #FBBF24;")
        lbl_gt_classes = QLabel(
            "<b>14 Target Classes:</b> Hatchback, Sedan, SUV, MUV, Bus, Truck, Three-wheeler, Two-wheeler, LCV, Mini-bus, tempo-traveller, bicycle, Van, Others"
        )
        lbl_gt_classes.setStyleSheet("font-size: 11px; color: #94A3B8; margin-top: 2px;")
        info_box.addWidget(lbl_gt_title)
        info_box.addWidget(self.lbl_gt_status)
        info_box.addWidget(lbl_gt_classes)
        gt_layout.addLayout(info_box)


        gt_layout.addStretch()

        # Split dropdown
        lbl_split = QLabel("Dataset Partition:")
        lbl_split.setStyleSheet("font-size: 12px; color: #94A3B8; font-weight: 600;")
        self.combo_split = QRadioButton()  # Placeholder styling
        gt_layout.addWidget(lbl_split)

        from PySide6.QtWidgets import QComboBox
        self.combo_dataset_split = QComboBox()
        self.combo_dataset_split.addItems(["TRAINING / TUNING", "VALIDATION", "FINAL TEST"])
        self.combo_dataset_split.setStyleSheet("""
            background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155;
            border-radius: 6px; padding: 6px 10px; font-size: 11.5px;
        """)
        self.combo_dataset_split.currentTextChanged.connect(self._on_split_changed)
        gt_layout.addWidget(self.combo_dataset_split)

        # Ground Truth Action Buttons
        btn_edit_gt = QPushButton("📋 Edit Ground Truth Matrix...")
        btn_edit_gt.setStyleSheet("""
            QPushButton {
                background-color: #0284C7; color: white; font-weight: bold;
                border-radius: 6px; padding: 8px 16px; font-size: 12px;
            }
            QPushButton:hover { background-color: #0369A1; }
        """)
        btn_edit_gt.clicked.connect(self._open_gt_dialog)
        gt_layout.addWidget(btn_edit_gt)

        self.content_layout.addWidget(gt_card)

    def _build_tracker_selection_section(self):
        """Spacious Tracker Selection Cards Grid (Fixing overlapping texts)."""
        grp_trackers = QGroupBox("3. Select Tracking Algorithms to Benchmark (Section 1 & 6)")
        grp_trackers.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 14px; color: #38BDF8;
                border: 1px solid #1E293B; border-radius: 12px;
                margin-top: 10px; padding-top: 14px; background-color: #0E1626;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 16px; padding: 0 6px; }
        """)
        t_layout = QVBoxLayout(grp_trackers)
        t_layout.setContentsMargins(16, 16, 16, 16)
        t_layout.setSpacing(14)

        # Top Shortcuts Bar
        sel_bar = QHBoxLayout()
        lbl_hint = QLabel("Select any combination of the 6 algorithms to benchmark under identical frozen YOLO detections:")
        lbl_hint.setStyleSheet("font-size: 12px; color: #94A3B8;")
        sel_bar.addWidget(lbl_hint)
        sel_bar.addStretch()

        btn_sel_all = QPushButton("Select All 6")
        btn_sel_all.setStyleSheet("background-color: #1E293B; color: #CBD5E1; border: 1px solid #334155; padding: 5px 12px; border-radius: 4px; font-size: 11px;")
        btn_sel_all.clicked.connect(lambda: self._set_all_selected(True))

        btn_desel_all = QPushButton("Deselect All")
        btn_desel_all.setStyleSheet("background-color: #1E293B; color: #CBD5E1; border: 1px solid #334155; padding: 5px 12px; border-radius: 4px; font-size: 11px;")
        btn_desel_all.clicked.connect(lambda: self._set_all_selected(False))

        sel_bar.addWidget(btn_sel_all)
        sel_bar.addWidget(btn_desel_all)
        t_layout.addLayout(sel_bar)

        # 2-Column Spacious Grid (Fits any display width without horizontal scrolling)
        grid = QGridLayout()
        grid.setSpacing(16)

        all_trackers = ["Custom Tracker", "BoT-SORT", "OC-SORT", "TrackTrack", "BoostTrack++"]
        for idx, t_name in enumerate(all_trackers):
            card = TrackerCard(t_name, self)
            self.tracker_cards[t_name] = card
            row, col = divmod(idx, 2)
            grid.addWidget(card, row, col)

        t_layout.addLayout(grid)
        self.content_layout.addWidget(grp_trackers)

    def _build_execution_and_progress_section(self):
        """Execution controls, live multi-tracker progress bars, and status indicator."""
        grp_exec = QGroupBox("4. Benchmark Execution & Real-Time Progress Studio (Section 33)")
        grp_exec.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 14px; color: #38BDF8;
                border: 1px solid #1E293B; border-radius: 12px;
                margin-top: 10px; padding-top: 14px; background-color: #0E1626;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 16px; padding: 0 6px; }
        """)
        exec_layout = QVBoxLayout(grp_exec)
        exec_layout.setContentsMargins(16, 16, 16, 16)
        exec_layout.setSpacing(12)

        # Prominent Action Bar
        action_bar = QHBoxLayout()
        self.btn_run_benchmark = QPushButton("▶ Run Multi-Tracker Benchmark")
        self.btn_run_benchmark.setStyleSheet("""
            QPushButton {
                background-color: #059669; color: white; font-weight: bold;
                border-radius: 8px; padding: 10px 24px; font-size: 14px;
            }
            QPushButton:hover { background-color: #047857; }
        """)
        self.btn_run_benchmark.clicked.connect(self._start_benchmark)

        self.btn_cancel_benchmark = QPushButton("⏹ Cancel Benchmark")
        self.btn_cancel_benchmark.setStyleSheet("""
            QPushButton {
                background-color: #DC2626; color: white; font-weight: bold;
                border-radius: 8px; padding: 10px 18px; font-size: 13px;
            }
            QPushButton:hover { background-color: #B91C1C; }
            QPushButton:disabled { background-color: #374151; color: #6B7280; }
        """)
        self.btn_cancel_benchmark.setEnabled(False)
        self.btn_cancel_benchmark.clicked.connect(self._cancel_benchmark)

        self.lbl_exec_phase = QLabel("Status: Ready to execute benchmark.")
        self.lbl_exec_phase.setStyleSheet("font-size: 13px; color: #94A3B8; font-weight: bold;")

        action_bar.addWidget(self.btn_run_benchmark)
        action_bar.addWidget(self.btn_cancel_benchmark)
        action_bar.addStretch()
        action_bar.addWidget(self.lbl_exec_phase)
        exec_layout.addLayout(action_bar)

        # Progress Bars Stack
        self.progress_bars: Dict[str, QProgressBar] = {}
        self.prog_labels: Dict[str, QLabel] = {}

        # 1. Common Frozen YOLO Detection Progress Row
        self._create_progress_row("YOLO Detection (Frozen)", exec_layout, color="#38BDF8")

        # 2. Individual Tracker Progress Rows
        for t_name in ["Custom Tracker", "BoT-SORT", "OC-SORT", "TrackTrack", "BoostTrack++"]:
            self._create_progress_row(t_name, exec_layout, color="#34D399")

        # 3. Lane Identification. It runs post-loop as one blocking call inside
        # LaneDetector, which this code must not modify, so there is no percentage
        # to report - the bar runs indeterminate while it works rather than faking
        # a number.
        self._create_progress_row("Lane Identification", exec_layout, color="#C084FC")

        self.content_layout.addWidget(grp_exec)

    def _create_progress_row(self, label: str, parent_layout: QVBoxLayout, color: str = "#0284C7"):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(170)
        lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #E2E8F0;")

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: #111827; border: 1px solid #1F2937; border-radius: 5px;
                text-align: center; color: white; font-size: 11px; font-weight: bold; height: 18px;
            }}
            QProgressBar::chunk {{ background-color: {color}; border-radius: 4px; }}
        """)

        lbl_fps = QLabel("0.0 FPS")
        lbl_fps.setFixedWidth(80)
        lbl_fps.setStyleSheet("font-size: 11px; color: #94A3B8; font-weight: 500;")

        row.addWidget(lbl)
        row.addWidget(bar)
        row.addWidget(lbl_fps)
        parent_layout.addLayout(row)

        self.progress_bars[label] = bar
        self.prog_labels[label] = lbl_fps

    def _build_results_dashboard_section(self):
        """Multi-Tracker Comparison Dashboard & Results Leaderboard (Section 34)."""
        self.grp_results = QGroupBox("5. Multi-Tracker Comparison Dashboard & Empirical Leaderboard (Section 34)")
        self.grp_results.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 14px; color: #10B981;
                border: 1px solid #1E293B; border-radius: 12px;
                margin-top: 10px; padding-top: 14px; background-color: #0E1626;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 16px; padding: 0 6px; }
        """)
        res_layout = QVBoxLayout(self.grp_results)
        res_layout.setContentsMargins(16, 16, 16, 16)
        res_layout.setSpacing(14)

        # Winner Podium
        self.lbl_winner_card = QLabel("Execute a benchmark run to compute empirical rankings and declare the winner.")
        self.lbl_winner_card.setStyleSheet("""
            background-color: #111827; color: #F8FAFC; border: 1px solid #1F2937;
            border-radius: 8px; padding: 12px; font-size: 13px; font-weight: bold;
        """)
        res_layout.addWidget(self.lbl_winner_card)

        # Leaderboard Table
        self.table_leaderboard = QTableWidget(0, 8)
        self.table_leaderboard.setHorizontalHeaderLabels([
            "Rank", "Tracking Algorithm", "Overall Count Accuracy", "Net Error", "% Error", "Macro Acc", "Weighted Acc", "Average FPS"
        ])
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table_leaderboard.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        self.table_leaderboard.setStyleSheet("""
            QTableWidget {
                background-color: #111827; color: #F8FAFC; border: 1px solid #1F2937;
                gridline-color: #1F2937; border-radius: 8px; font-size: 12px;
            }
            QHeaderView::section {
                background-color: #0F172A; color: #94A3B8; font-weight: bold;
                border: 1px solid #1F2937; padding: 6px;
            }
        """)
        self.table_leaderboard.setFixedHeight(180)
        res_layout.addWidget(self.table_leaderboard)

        # Quick Open Action Buttons
        act_box = QHBoxLayout()
        self.btn_open_comp_pdf = QPushButton("📄 Open Comparison Summary PDF")
        self.btn_open_comp_pdf.setStyleSheet("""
            QPushButton {
                background-color: #0284C7; color: white; font-weight: bold;
                border-radius: 6px; padding: 8px 16px; font-size: 12px;
            }
            QPushButton:hover { background-color: #0369A1; }
            QPushButton:disabled { background-color: #374151; color: #6B7280; }
        """)
        self.btn_open_comp_pdf.setEnabled(False)
        self.btn_open_comp_pdf.clicked.connect(self._open_comparison_pdf)

        self.btn_open_folder = QPushButton("📁 Open Full Output Directory")
        self.btn_open_folder.setStyleSheet("""
            QPushButton {
                background-color: #1F2937; color: white; font-weight: bold;
                border: 1px solid #374151; border-radius: 6px; padding: 8px 16px; font-size: 12px;
            }
            QPushButton:hover { background-color: #374151; }
            QPushButton:disabled { background-color: #1F2937; color: #4B5563; }
        """)
        self.btn_open_folder.setEnabled(False)
        self.btn_open_folder.clicked.connect(self._open_output_folder)

        act_box.addWidget(self.btn_open_comp_pdf)
        act_box.addWidget(self.btn_open_folder)
        act_box.addStretch()
        res_layout.addLayout(act_box)

        self.content_layout.addWidget(self.grp_results)

    # ----------------------------------------------------
    # Video Loading & Studio Playback Methods
    # ----------------------------------------------------
    def _open_video_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "", "Videos (*.mp4 *.avi *.mov *.mkv *.wmv)"
        )
        if path:
            self.load_video_file(path)

    def load_video_file(self, file_path: str):
        if not os.path.exists(file_path):
            return

        self.current_video_path = file_path
        app_logger.info(f"Loaded video into Benchmark View: {file_path}")

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            QMessageBox.warning(self, "Video Error", "Could not decode video file.")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.video_width = width
        self.video_height = height
        self.preview_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.preview_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = self.preview_total_frames / self.preview_fps if self.preview_fps > 0 else 0.0

        ret, frame = cap.read()
        if ret:
            self.last_frame = frame
            self._render_canvas_frame(frame)
            self.timeline.update_timeline(0, self.preview_total_frames, self.preview_fps, 0.0)

        cap.release()

        # Auto-calibrate bounding box area gating to active video dimensions
        if hasattr(self, "_update_area_calculations"):
            self._update_area_calculations()

        # Update Status Labels
        fname = os.path.basename(file_path)
        self.lbl_vid_status.setText(f"Active Video: <b>{fname}</b>")
        self.lbl_vid_status.setStyleSheet("color: #10B981; font-size: 12px; font-weight: bold;")

        self.lbl_vid_specs.setText(f"{width}x{height} | {self.preview_fps:.1f} FPS | {self.preview_total_frames} frames | {duration:.1f}s")
        self.lbl_vid_specs.setVisible(True)

        # Synchronize counting lines with Ground Truth Manager
        self.gt_manager.sync_with_counting_lines(self.counting_engine.lines)
        self._update_gt_status_label()
        self._update_counters_table()


    def set_video_path(self, video_path: str):
        if video_path and video_path != self.current_video_path:
            self.load_video_file(video_path)

    def _clear_video(self):
        self.play_timer.stop()
        if self.cap_preview:
            self.cap_preview.release()
            self.cap_preview = None

        self.current_video_path = None
        self.last_frame = None
        self.canvas.clear()
        self.lbl_vid_status.setText("No video loaded. Click 'Load Video File' to begin.")
        self.lbl_vid_status.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.lbl_vid_specs.setVisible(False)

    def _render_canvas_frame(self, frame: np.ndarray):
        ann = draw_detections(
            frame, [], self.classes_manager.class_colors if self.classes_manager else {},
            counting_lines=self.counting_engine.lines
        )
        self.canvas.set_image(ann)

    def _on_timeline_play_toggled(self, playing: bool):
        if playing:
            if not self.current_video_path or not os.path.exists(self.current_video_path):
                self.timeline.btn_play.setChecked(False)
                return

            if not self.cap_preview or not self.cap_preview.isOpened():
                self.cap_preview = cv2.VideoCapture(self.current_video_path)
                self.cap_preview.set(cv2.CAP_PROP_POS_FRAMES, self.preview_frame_idx)

            interval = int(1000.0 / max(10.0, self.preview_fps))
            self.play_timer.start(interval)
        else:
            self.play_timer.stop()

    def _on_play_step(self):
        if not self.cap_preview:
            self.play_timer.stop()
            return

        ret, frame = self.cap_preview.read()
        if not ret:
            self.play_timer.stop()
            self.timeline.btn_play.setChecked(False)
            self.preview_frame_idx = 0
            if self.cap_preview:
                self.cap_preview.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return

        self.preview_frame_idx += 1
        self.last_frame = frame
        self._render_canvas_frame(frame)
        pct = (self.preview_frame_idx / max(1, self.preview_total_frames)) * 100.0
        self.timeline.update_timeline(self.preview_frame_idx, self.preview_total_frames, self.preview_fps, pct)

    def _on_timeline_seek(self, target_frame: int):
        if not self.current_video_path:
            return
        if not self.cap_preview or not self.cap_preview.isOpened():
            self.cap_preview = cv2.VideoCapture(self.current_video_path)

        self.cap_preview.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = self.cap_preview.read()
        if ret:
            self.preview_frame_idx = target_frame
            self.last_frame = frame
            self._render_canvas_frame(frame)
            pct = (target_frame / max(1, self.preview_total_frames)) * 100.0
            self.timeline.update_timeline(target_frame, self.preview_total_frames, self.preview_fps, pct)

    # ----------------------------------------------------
    # Counting Line Tools & Drawing Handlers
    # ----------------------------------------------------
    def _on_roi_or_line_created(self, roi):
        if roi.shape_type == "line":
            (x1, y1), (x2, y2) = roi.points[0], roi.points[1]
            default_name = f"Line #{len(self.counting_engine.lines) + 1}"
            line_name, ok = QInputDialog.getText(self, "Name Counting Line", "Enter name for this counting line:", text=default_name)
            if not ok or not line_name.strip():
                line_name = default_name
            else:
                line_name = line_name.strip()

            direction, ok_dir = QInputDialog.getItem(
                self, "Select Counting Direction",
                f"Direction for '{line_name}':\n• Green arrow = FORWARD\n• Orange arrow = REVERSE",
                ["both", "forward", "reverse"], current=0, editable=False
            )
            if not ok_dir:
                direction = "both"

            line = CountingLine(line_name, (x1, y1), (x2, y2), direction=direction,
                                band_half_width=float(self.band_half_width))
            self.counting_engine.add_line(line)
            self.gt_manager.sync_with_counting_lines(self.counting_engine.lines)

            self._update_counters_table()
            self._update_gt_status_label()
            if self.last_frame is not None:
                self._render_canvas_frame(self.last_frame)

    def _on_band_width_changed(self, value: int):
        """
        Apply h to every existing line and to lines drawn afterwards.

        Rebuilding a band discards the evidence gathered at the old width, so this
        is blocked while a benchmark is in flight rather than silently resetting
        the counting state mid-run.
        """
        if self.benchmark_worker is not None or self.single_worker is not None:
            self.slider_band_width.setValue(self.band_half_width)
            return

        self.band_half_width = int(value)
        if self.band_half_width <= 0:
            self.lbl_band_width.setText("Band width h: OFF (line crossing)")
        else:
            self.lbl_band_width.setText(f"Band width h: {self.band_half_width} px")

        self.counting_engine.set_band_half_width(float(self.band_half_width))
        if self.last_frame is not None:
            self._render_canvas_frame(self.last_frame)

    def _edit_selected_line(self):
        lines = self.counting_engine.lines
        if not lines:
            return

        selected = self.table_counters.currentRow()
        target_line = lines[selected] if (0 <= selected < len(lines)) else lines[0]

        new_name, ok = QInputDialog.getText(self, "Edit Line Name", f"Rename '{target_line.name}':", text=target_line.name)
        if ok and new_name.strip():
            target_line.name = new_name.strip()

        dirs = ["both", "forward", "reverse"]
        curr_idx = dirs.index(target_line.direction) if target_line.direction in dirs else 0
        new_dir, ok_dir = QInputDialog.getItem(
            self, "Edit Line Direction",
            f"Select direction for '{target_line.name}':\n• Green arrow = FORWARD\n• Orange arrow = REVERSE",
            dirs, current=curr_idx, editable=False
        )
        if ok_dir:
            target_line.direction = new_dir.lower()

        self.gt_manager.sync_with_counting_lines(self.counting_engine.lines)
        self._update_counters_table()
        self._update_gt_status_label()
        if self.last_frame is not None:
            self._render_canvas_frame(self.last_frame)

    def _delete_selected_line(self):
        lines = self.counting_engine.lines
        if not lines:
            return

        selected = self.table_counters.currentRow()
        target_line = lines[selected] if (0 <= selected < len(lines)) else lines[-1]
        self.counting_engine.remove_line(target_line.name)
        self.gt_manager.sync_with_counting_lines(self.counting_engine.lines)

        self._update_counters_table()
        self._update_gt_status_label()
        if self.last_frame is not None:
            self._render_canvas_frame(self.last_frame)

    def _clear_all_lines(self):
        if self.counting_engine.lines:
            self.counting_engine.clear_lines()
            self.gt_manager.sync_with_counting_lines([])
            self._update_counters_table()
            self._update_gt_status_label()
            if self.last_frame is not None:
                self._render_canvas_frame(self.last_frame)

    def _update_counters_table(self):
        lines = self.counting_engine.lines
        self.table_counters.setRowCount(len(lines))
        for r_idx, l in enumerate(lines):
            self.table_counters.setItem(r_idx, 0, QTableWidgetItem(f"📍 {l.name}"))
            self.table_counters.setItem(r_idx, 1, QTableWidgetItem(l.direction.upper()))
            self.table_counters.setItem(r_idx, 2, QTableWidgetItem(str(l.forward_count)))
            self.table_counters.setItem(r_idx, 3, QTableWidgetItem(str(l.reverse_count)))

    def _update_class_table(self, class_counts: Dict[str, int]):
        self.table_classes.setRowCount(len(class_counts))
        for r_idx, (c_name, c_cnt) in enumerate(class_counts.items()):
            self.table_classes.setItem(r_idx, 0, QTableWidgetItem(c_name))
            self.table_classes.setItem(r_idx, 1, QTableWidgetItem(str(c_cnt)))

    def _on_detection_clicked(self, detection):
        if self.crop_card and hasattr(detection, "box"):
            self.crop_card.set_crop(self.last_frame, detection.box, detection)

    # ----------------------------------------------------
    # Ground Truth & Selection Management
    # ----------------------------------------------------
    def _on_split_changed(self, text: str):
        self.gt_manager.dataset_split = text

    def _update_gt_status_label(self):
        lines = self.counting_engine.lines
        if not lines:
            self.lbl_gt_status.setText("No counting lines drawn on the video yet. Draw counting lines above first.")
            self.lbl_gt_status.setStyleSheet("color: #94A3B8; font-size: 12px;")
            return

        is_valid, msg = self.gt_manager.is_complete()
        total_gt = self.gt_manager.get_total_ground_truth()
        if is_valid:
            self.lbl_gt_status.setText(f"✅ Ground-Truth Verified: {total_gt} total vehicles accounted across {len(lines)} line(s). Ready for benchmark!")
            self.lbl_gt_status.setStyleSheet("color: #10B981; font-size: 12px; font-weight: bold;")
        else:
            self.lbl_gt_status.setText(f"⚠️ {msg} Click 'Edit Ground Truth Matrix' to enter human counts.")
            self.lbl_gt_status.setStyleSheet("color: #FBBF24; font-size: 12px; font-weight: bold;")

    def _open_gt_dialog(self):
        self.gt_manager.sync_with_counting_lines(self.counting_engine.lines)
        dlg = GroundTruthDialog(self.gt_manager, self)
        if dlg.exec():
            self.combo_dataset_split.setCurrentText(self.gt_manager.dataset_split)
            self._update_gt_status_label()

    def _open_deps_dialog(self):
        dlg = InstallTrackerDialog(self)
        dlg.exec()
        for card in self.tracker_cards.values():
            card.refresh_status()

    def _open_experiment_dialog(self):
        duration = (self.preview_total_frames / self.preview_fps) if self.preview_fps > 0 else 60.0
        dlg = ExperimentModeDialog(video_duration_sec=duration, parent=self)
        dlg.exec()

    def _set_all_selected(self, state: bool):
        for card in self.tracker_cards.values():
            card.set_selected(state)

    def get_selected_trackers(self) -> List[str]:
        return [name for name, card in self.tracker_cards.items() if card.is_selected()]

    def get_tracker_configs(self) -> Dict[str, Dict[str, Any]]:
        return {name: card.config for name, card in self.tracker_cards.items()}

    # ----------------------------------------------------
    # Benchmark Execution Pipeline
    # ----------------------------------------------------
    def _start_benchmark(self):
        if not self.current_video_path or not os.path.exists(self.current_video_path):
            QMessageBox.warning(self, "No Video", "Please load a valid video file in the studio first.")
            return

        selected = self.get_selected_trackers()
        if not selected:
            QMessageBox.warning(self, "No Trackers Selected", "Please select at least one tracker algorithm to evaluate.")
            return

        lines = self.counting_engine.lines
        if not lines:
            QMessageBox.warning(
                self, "No Counting Lines",
                "Please configure at least one Counting Line on the video first to benchmark traffic counting accuracy."
            )
            return

        self.gt_manager.sync_with_counting_lines(lines)
        valid, msg = self.gt_manager.is_complete()
        if not valid:
            dlg = GroundTruthDialog(self.gt_manager, self)
            if not dlg.exec():
                return
            self._update_gt_status_label()

        # Stop local preview player if running
        self.play_timer.stop()
        self.timeline.btn_play.setChecked(False)

        # Ensure latest classification & nested suppression parameters are applied to engine
        self._apply_classification_parameters(show_dialog=False)

        # Prepare UI for execution
        self.btn_run_benchmark.setEnabled(False)
        self.btn_cancel_benchmark.setEnabled(True)
        for bar in self.progress_bars.values():
            bar.setValue(0)

        selected_lane_method = "clustering"
        if hasattr(self, "combo_lane_method"):
            selected_lane_method = self.combo_lane_method.currentData() or "clustering"

        self.benchmark_worker = BenchmarkWorker(
            video_path=self.current_video_path,
            selected_trackers=selected,
            tracker_configs=self.get_tracker_configs(),
            inference_engine=self.inference_engine,
            counting_lines=lines,
            ground_truth_manager=self.gt_manager,
            class_colors=self.classes_manager.class_colors if self.classes_manager else {},
            lane_method=selected_lane_method
        )

        self.benchmark_worker.phase_changed.connect(self.set_phase)
        self.benchmark_worker.stage_changed.connect(self.set_stage)
        self.benchmark_worker.progress_updated.connect(self.update_progress)
        self.benchmark_worker.tracker_failed.connect(lambda t, reason: app_logger.warning(f"Tracker {t} failed: {reason}"))
        self.benchmark_worker.benchmark_finished.connect(self._on_benchmark_completed)
        self.benchmark_worker.error_occurred.connect(self._on_benchmark_error)

        self.benchmark_worker.start()

    def _cancel_benchmark(self):
        if self.benchmark_worker:
            self.benchmark_worker.cancel()
            self.lbl_exec_phase.setText("Status: Cancelling benchmark...")
            self.btn_cancel_benchmark.setEnabled(False)

    def set_phase(self, phase: str, tracker_name: str):
        self.lbl_exec_phase.setText(f"Active Phase: {phase} — {tracker_name}")

    def update_progress(self, key: str, percent: float, fps: float, frame_idx: int):
        # Normalize key for YOLO
        prog_key = "YOLO Detection (Frozen)" if "YOLO" in key else key
        if prog_key in self.progress_bars:
            self.progress_bars[prog_key].setValue(int(percent))
        if prog_key in self.prog_labels:
            self.prog_labels[prog_key].setText(f"{fps:.1f} FPS")

    def set_stage(self, stage: str, status: str):
        """
        Drive an indeterminate bar for a stage that reports no percentage.
        status: running | done | failed.
        """
        bar = self.progress_bars.get(stage)
        lbl = self.prog_labels.get(stage)
        if bar is None:
            return
        if status == "running":
            bar.setRange(0, 0)            # Qt's busy indicator
            if lbl: lbl.setText("working...")
        else:
            bar.setRange(0, 100)
            bar.setValue(100 if status == "done" else 0)
            if lbl: lbl.setText("done" if status == "done" else "failed")

    def _on_benchmark_completed(self, summary: dict):
        self.btn_run_benchmark.setEnabled(True)
        self.btn_cancel_benchmark.setEnabled(False)
        self.lbl_exec_phase.setText("Status: Benchmark completed successfully! All reports generated.")
        self.display_benchmark_results(summary)
        QMessageBox.information(
            self,
            "Benchmark Complete",
            f"Multi-Tracker Benchmark completed!\n\nWinner: {summary.get('winner', {}).get('tracker_name', 'N/A')}\n"
            f"Overall Count Accuracy: {summary.get('winner', {}).get('overall_accuracy', 0.0):.1f}%\n\n"
            f"All per-tracker reports and comparison summary PDF generated in:\n{summary.get('root_output_folder', '')}"
        )

    def _on_benchmark_error(self, title: str, msg: str, fix: str):
        self.btn_run_benchmark.setEnabled(True)
        self.btn_cancel_benchmark.setEnabled(False)
        self.lbl_exec_phase.setText(f"Status: Error — {title}")
        QMessageBox.critical(self, title, f"{msg}\n\nSuggested Fix:\n{fix}")

    def display_benchmark_results(self, summary: Dict[str, Any]):
        self.last_results = summary
        winner = summary.get("winner", {})
        runner_up = summary.get("runner_up", {})
        leaderboard = summary.get("leaderboard", [])

        if winner:
            ru_text = f" | 🥈 Runner-Up: {runner_up.get('tracker_name')}" if runner_up else ""
            self.lbl_winner_card.setText(
                f"🏆 <b>EMPIRICAL WINNER: {winner.get('tracker_name')}</b>{ru_text}<br>"
                f"• Overall Counting Accuracy: <b>{winner.get('overall_accuracy', 0.0):.1f}%</b><br>"
                f"• Absolute Count Error: <b>{winner.get('count_error', 0)} vehicles ({winner.get('count_error_pct', 0.0):.1f}%)</b><br>"
                f"• Processing Throughput: <b>{winner.get('fps', 0.0)} FPS</b>"
            )

        self.table_leaderboard.setRowCount(len(leaderboard))
        for r_idx, row in enumerate(leaderboard):
            self.table_leaderboard.setItem(r_idx, 0, QTableWidgetItem(str(row.get("rank", "-"))))
            self.table_leaderboard.setItem(r_idx, 1, QTableWidgetItem(row.get("tracker_name", "")))
            self.table_leaderboard.setItem(r_idx, 2, QTableWidgetItem(f"{row.get('overall_accuracy', 0.0):.1f}%"))
            self.table_leaderboard.setItem(r_idx, 3, QTableWidgetItem(str(row.get("count_error", 0))))
            self.table_leaderboard.setItem(r_idx, 4, QTableWidgetItem(f"{row.get('count_error_pct', 0.0):.1f}%"))
            self.table_leaderboard.setItem(r_idx, 5, QTableWidgetItem(f"{row.get('macro_accuracy', 0.0):.1f}%"))
            self.table_leaderboard.setItem(r_idx, 6, QTableWidgetItem(f"{row.get('weighted_accuracy', 0.0):.1f}%"))
            self.table_leaderboard.setItem(r_idx, 7, QTableWidgetItem(f"{row.get('fps', 0.0):.1f}"))

        self.btn_open_comp_pdf.setEnabled(bool(summary.get("comparison_pdf_path")))
        self.btn_open_folder.setEnabled(bool(summary.get("root_output_folder")))

    def _open_comparison_pdf(self):
        if self.last_results and self.last_results.get("comparison_pdf_path"):
            path = self.last_results["comparison_pdf_path"]
            if os.path.exists(path):
                os.startfile(path)

    def _open_output_folder(self):
        if self.last_results and self.last_results.get("root_output_folder"):
            folder = self.last_results["root_output_folder"]
            if os.path.exists(folder):
                os.startfile(folder)
