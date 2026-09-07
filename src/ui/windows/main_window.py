import os
from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
                             QStackedWidget, QLabel, QFileDialog, QMenuBar, QMenu, QMessageBox)
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QIcon

from src.core.model_manager import ModelManager
from src.core.classes_manager import ClassesManager
from src.core.inference_engine import UnifiedInferenceEngine
from src.core.tracker_engine import TrackerEngine
from src.core.roi_engine import ROIEngine
from src.core.counting_engine import CountingEngine
from src.core.analytics_engine import AnalyticsEngine
from src.core.project_manager import ProjectManager

from src.managers.system_monitor import SystemMonitorWorker

from src.ui.widgets.system_bar import SystemStatusBar
from src.ui.views.home_view import HomeView
from src.ui.views.image_view import ImageView
from src.ui.views.video_view import VideoView
from src.ui.views.camera_view import CameraView
from src.ui.views.analytics_view import AnalyticsView
from src.ui.views.inspector_view import InspectorView
from src.ui.views.models_view import ModelsView
from src.ui.views.settings_view import SettingsView
from src.ui.views.tracker_benchmark_view import TrackerBenchmarkView
from src.ui.views.tracker_docs_view import TrackerDocsView
from src.ui.dialogs.export_dialog import ExportDialog
from src.core.ground_truth_manager import GroundTruthManager

from src.utils.logger import app_logger

class MainWindow(QMainWindow):
    """
    TrafficVision AI Central Main Window with commercial dark theme sidebar,
    stacked view views (Home, Image, Video, Camera, Analytics, Inspector, Models, Settings),
    menu bar, and real-time hardware telemetry status bar.
    """
    DARK_STYLE = """
        QMainWindow {
            background-color: #0F172A;
            color: #F8FAFC;
            font-family: 'Segoe UI', Arial, sans-serif;
        }
        #Sidebar {
            background-color: #0B1329;
            border-right: 1px solid #1E293B;
            min-width: 220px;
            max-width: 220px;
        }
        #SidebarNavBtn {
            background-color: transparent;
            color: #94A3B8;
            border: None;
            text-align: left;
            padding: 10px 16px;
            font-size: 13px;
            font-weight: 600;
            border-radius: 6px;
        }
        #SidebarNavBtn:hover {
            background-color: #1E293B;
            color: #F8FAFC;
        }
        #SidebarNavBtn[active="true"] {
            background-color: #0066FF;
            color: #FFFFFF;
        }
        QMenuBar {
            background-color: #0B1329;
            color: #CBD5E1;
            border-bottom: 1px solid #1E293B;
        }
        QMenuBar::item:selected {
            background-color: #1E293B;
            color: #F8FAFC;
        }
        QMenu {
            background-color: #1E293B;
            color: #F8FAFC;
            border: 1px solid #334155;
        }
        QMenu::item:selected {
            background-color: #0066FF;
        }
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TrafficVision AI - Intelligent Indian Traffic Analysis Platform")
        self.resize(1440, 900)
        self.setStyleSheet(self.DARK_STYLE)

        # Initialize Backend Core Engines & Managers
        self.classes_manager = ClassesManager("uvh_classes.txt")
        self.model_manager = ModelManager()
        self.project_manager = ProjectManager()

        active_model = self.model_manager.get_active_model_info() or {}
        self.inference_engine = UnifiedInferenceEngine(
            class_names=self.classes_manager.classes,
            device="cuda"
        )
        if active_model and active_model.get("downloaded"):
            self.inference_engine.initialize_model(active_model)

        self.tracker_engine = TrackerEngine()
        self.roi_engine = ROIEngine()
        self.counting_engine = CountingEngine()
        self.analytics_engine = AnalyticsEngine()
        self.ground_truth_manager = GroundTruthManager(self.classes_manager.classes)

        # UI Setup
        self._setup_menu_bar()

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Sidebar Panel
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(12, 16, 12, 16)
        sb_layout.setSpacing(8)

        # App Logo & Branding
        lbl_logo = QLabel("🚘 TrafficVision AI")
        lbl_logo.setStyleSheet("color: #F8FAFC; font-size: 18px; font-weight: bold; padding-bottom: 12px;")
        sb_layout.addWidget(lbl_logo)

        # Navigation Buttons
        self.nav_buttons = {}
        nav_items = [
            ("home", "🏠 Home Dashboard"),
            ("image", "🖼 Image Analysis"),
            ("video", "🎥 Video Analysis"),
            ("benchmark", "🏁 Tracker Benchmark"),
            ("tracker_docs", "📚 Tracker Docs"),
            ("camera", "📹 Live Camera Stream"),
            ("analytics", "📊 Traffic Analytics"),
            ("inspector", "🔍 Detection Inspector"),
            ("models", "🤖 Model Hub"),
            ("settings", "⚙ Settings")
        ]

        for key, text in nav_items:
            btn = QPushButton(text)
            btn.setObjectName("SidebarNavBtn")
            btn.clicked.connect(lambda _, k=key: self.switch_view(k))
            self.nav_buttons[key] = btn
            sb_layout.addWidget(btn)

        sb_layout.addStretch()

        btn_console = QPushButton("🖥 Live Console Mode")
        btn_console.setStyleSheet("background-color: #1E293B; color: #38BDF8; font-weight: bold; border: 1px solid #334155; padding: 10px; border-radius: 6px; margin-bottom: 6px;")
        btn_console.clicked.connect(self._open_console_dialog)
        sb_layout.addWidget(btn_console)

        btn_export_all = QPushButton("💾 Export Results...")
        btn_export_all.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold; padding: 10px; border-radius: 6px;")
        btn_export_all.clicked.connect(self._open_export_dialog)
        sb_layout.addWidget(btn_export_all)

        main_layout.addWidget(sidebar)


        # Stacked Views Container
        self.stacked_widget = QStackedWidget()
        self.views = {
            "home": HomeView(self.model_manager),
            "image": ImageView(self.inference_engine, self.classes_manager, self.roi_engine),
            "video": VideoView(self.inference_engine, self.tracker_engine, self.roi_engine, self.counting_engine, self.analytics_engine, self.classes_manager),
            "benchmark": TrackerBenchmarkView(self.ground_truth_manager, self.inference_engine, self.counting_engine, self.classes_manager),
            "tracker_docs": TrackerDocsView(),
            "camera": CameraView(self.inference_engine, self.tracker_engine, self.roi_engine, self.counting_engine, self.analytics_engine, self.classes_manager),
            "analytics": AnalyticsView(self.analytics_engine),
            "inspector": InspectorView(self.analytics_engine, self.classes_manager),
            "models": ModelsView(self.model_manager),
            "settings": SettingsView()
        }

        self.views["home"].navigate_requested.connect(self.switch_view)
        self.views["models"].active_model_changed.connect(self._on_active_model_changed)
        self.views["settings"].settings_changed.connect(self._on_settings_changed)

        for key, view in self.views.items():
            self.stacked_widget.addWidget(view)

        main_layout.addWidget(self.stacked_widget)

        # Status Bar
        self.status_bar = SystemStatusBar()
        self.setStatusBar(self.status_bar)

        # Start System Monitor Thread
        self.sys_monitor = SystemMonitorWorker()
        self.sys_monitor.metrics_updated.connect(self.status_bar.update_metrics)
        self.sys_monitor.start()

        self.switch_view("home")

    def _setup_menu_bar(self):
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("File")
        act_new = QAction("New Project", self)
        act_new.triggered.connect(self._new_project)
        act_open = QAction("Open Project (.tvproj)", self)
        act_open.triggered.connect(self._open_project)
        act_save = QAction("Save Project", self)
        act_save.triggered.connect(self._save_project)
        act_exit = QAction("Exit Application", self)
        act_exit.triggered.connect(self.close)

        file_menu.addAction(act_new)
        file_menu.addAction(act_open)
        file_menu.addAction(act_save)
        file_menu.addSeparator()
        file_menu.addAction(act_exit)

        export_menu = menubar.addMenu("Export")
        act_exp = QAction("Export Analysis Data...", self)
        act_exp.triggered.connect(self._open_export_dialog)
        export_menu.addAction(act_exp)

        help_menu = menubar.addMenu("Help")
        act_about = QAction("About TrafficVision AI", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    def switch_view(self, key: str):
        if key in self.views:
            for k, btn in self.nav_buttons.items():
                btn.setProperty("active", "true" if k == key else "false")
                btn.style().unpolish(btn)
                btn.style().polish(btn)

            idx = list(self.views.keys()).index(key)
            self.stacked_widget.setCurrentIndex(idx)
            
            if key == "benchmark":
                # Automatically sync current video and counting lines from video view
                if "video" in self.views:
                    v_view = self.views["video"]
                    vid_path = getattr(v_view, "current_video_path", None)
                    if vid_path:
                        self.views["benchmark"].set_video_path(vid_path)
                    if hasattr(v_view, "counting_engine") and v_view.counting_engine.lines:
                        self.ground_truth_manager.sync_with_counting_lines(v_view.counting_engine.lines)
                        self.views["benchmark"].counting_engine = v_view.counting_engine
            elif key == "analytics":
                self.views["analytics"].refresh_analytics()
            elif key == "inspector":
                self.views["inspector"].filter_detections()

    def _open_console_dialog(self):
        from src.ui.dialogs.console_log_dialog import ConsoleLogDialog
        dlg = ConsoleLogDialog.get_instance(self)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_active_model_changed(self, model_id: str):

        meta = self.model_manager.get_model_info(model_id)
        if meta and meta.get("downloaded"):
            self.inference_engine.initialize_model(meta)
            self.status_bar.set_active_model_name(model_id)
            self.views["home"].update_model_status()

    def _on_settings_changed(self, settings: dict):
        self.inference_engine.update_thresholds(settings["conf_threshold"], settings["iou_threshold"])
        self.inference_engine.set_device(settings["device"])
        app_logger.info("Applied updated settings to inference engine")

    def _open_export_dialog(self):
        summary = self.analytics_engine.get_summary_metrics()

        line_summary = []
        line_class_counts = {}
        forward_class_counts = {}
        reverse_class_counts = {}
        total_line_crossings = 0
        total_forward_crossings = 0
        total_reverse_crossings = 0

        counting_lines = self.counting_engine.lines
        if not counting_lines and "video" in self.views and hasattr(self.views["video"], "counting_engine"):
            counting_lines = self.views["video"].counting_engine.lines

        for line in counting_lines:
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

        summary["line_summary"] = line_summary
        summary["line_class_counts"] = line_class_counts
        summary["forward_class_counts"] = forward_class_counts
        summary["reverse_class_counts"] = reverse_class_counts
        summary["total_line_crossings"] = total_line_crossings
        summary["total_forward_crossings"] = total_forward_crossings
        summary["total_reverse_crossings"] = total_reverse_crossings

        log = self.analytics_engine.detection_history
        model_name = self.model_manager.active_model_id or "YOLOv11-S"
        default_dir = ""
        if "video" in self.views and getattr(self.views["video"], "current_video_path", None):
            from src.managers.video_manager import prepare_video_output_structure
            default_dir = prepare_video_output_structure(self.views["video"].current_video_path)["reports_folder"]
        elif self.project_manager.project_dir:
            default_dir = self.project_manager.project_dir

        dlg = ExportDialog(self.project_manager.project_name, model_name, summary, log, default_dir=default_dir, parent=self)
        dlg.exec()



    def _new_project(self):
        project_dir = QFileDialog.getExistingDirectory(self, "Select Project Directory")
        if project_dir:
            self.project_manager.create_new_project("New Traffic Analysis Project", project_dir)
            QMessageBox.information(self, "Project Created", f"New project initialized in {project_dir}")

    def _open_project(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Project File", "", "TrafficVision Project (*.tvproj)")
        if file_path:
            if self.project_manager.load_project(file_path):
                QMessageBox.information(self, "Project Loaded", f"Successfully loaded project '{self.project_manager.project_name}'")

    def _save_project(self):
        if not self.project_manager.project_path:
            self._new_project()
        else:
            self.project_manager.save_project()

    def _show_about(self):
        QMessageBox.about(self, "About TrafficVision AI",
            "<b>TrafficVision AI</b> v1.0<br>"
            "Production-Grade Intelligent Indian Traffic Analysis Platform.<br>"
            "Powered by UVH-26 Model Suite (YOLOv11, RT-DETRv2, DAMO-YOLO)."
        )
