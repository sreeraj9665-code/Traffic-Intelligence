import os
import cv2
import numpy as np
from typing import Any, Optional

from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QLabel,
                             QFileDialog, QSplitter, QGroupBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QRadioButton, QButtonGroup)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent

from src.ui.widgets.interactive_canvas import InteractiveCanvas
from src.ui.widgets.timeline_widget import TimelineWidget
from src.ui.widgets.crop_card import CropCard
from src.managers.video_manager import VideoManager, VideoWorker
from src.core.counting_engine import CountingLine, CountingZone
from src.utils.image_utils import draw_detections, crop_detection
from src.utils.logger import app_logger


class VideoView(QWidget):
    """
    Video Analysis View supporting Drag-and-drop, Video player timeline,
    offline batch processing, live preview mode, directional line crossing,
    zone density metrics, and crop inspection.
    """
    def __init__(self, inference_engine, tracker_engine, roi_engine, counting_engine, analytics_engine, classes_manager, parent=None):
        super().__init__(parent)
        self.inference_engine = inference_engine
        self.tracker_engine = tracker_engine
        self.roi_engine = roi_engine
        self.counting_engine = counting_engine
        self.analytics_engine = analytics_engine
        self.classes_manager = classes_manager
        self.video_manager = VideoManager()

        self.setAcceptDrops(True)
        self.worker: Optional[VideoWorker] = None
        self.current_video_path: Optional[str] = None
        self.last_frame: Optional[np.ndarray] = None

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Controls Panel
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(12)

        # Video Load & Clear Buttons
        v_box = QHBoxLayout()
        self.btn_load_video = QPushButton("📹 Load Video")
        self.btn_load_video.setStyleSheet("background-color: #2563EB; color: white; font-weight: bold;")
        self.btn_load_video.clicked.connect(self._open_video_dialog)

        self.btn_clear_video = QPushButton("🗑 Clear Video")
        self.btn_clear_video.setStyleSheet("background-color: #DC2626; color: white; font-weight: bold;")
        self.btn_clear_video.clicked.connect(self._clear_video)

        v_box.addWidget(self.btn_load_video)
        v_box.addWidget(self.btn_clear_video)
        left_layout.addLayout(v_box)

        # Processing Mode Selector
        group_mode = QGroupBox("Processing Mode")
        mode_layout = QVBoxLayout(group_mode)
        self.rb_offline = QRadioButton("Offline Processing & Export")
        self.rb_live = QRadioButton("Live Frame Preview Stream")
        self.rb_live.setChecked(True)
        mode_layout.addWidget(self.rb_offline)
        mode_layout.addWidget(self.rb_live)
        left_layout.addWidget(group_mode)

        # Control Buttons (Start, Pause, Cancel)
        ctrl_box = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start")
        self.btn_start.setStyleSheet("background-color: #059669; color: white; font-weight: bold;")
        self.btn_start.clicked.connect(self._start_processing)

        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_pause.clicked.connect(self._toggle_pause)

        self.btn_cancel = QPushButton("⏹ Cancel")
        self.btn_cancel.clicked.connect(self._cancel_processing)

        ctrl_box.addWidget(self.btn_start)
        ctrl_box.addWidget(self.btn_pause)
        ctrl_box.addWidget(self.btn_cancel)
        left_layout.addLayout(ctrl_box)

        # Multi-Tracker Benchmark Shortcut Button
        self.btn_benchmark = QPushButton("🏁 Benchmark Multi-Trackers...")
        self.btn_benchmark.setStyleSheet("background-color: #6366F1; color: white; font-weight: bold; padding: 6px;")
        self.btn_benchmark.clicked.connect(self._open_benchmark_flow)
        left_layout.addWidget(self.btn_benchmark)

        # Counting Line Tools
        group_line = QGroupBox("Counting Line Tools")
        line_layout = QVBoxLayout(group_line)
        
        btn_add_line = QPushButton("✍ Draw Counting Line")
        btn_add_line.setStyleSheet("background-color: #0284C7; color: white; font-weight: bold;")
        btn_add_line.clicked.connect(lambda: self.canvas.set_draw_mode("line"))
        line_layout.addWidget(btn_add_line)

        line_sub_box = QHBoxLayout()
        btn_edit_line = QPushButton("✏ Edit")
        btn_edit_line.clicked.connect(self._edit_selected_line)

        btn_del_line = QPushButton("🗑 Delete")
        btn_del_line.clicked.connect(self._delete_selected_line)

        btn_clear_lines = QPushButton("🧹 Clear All")
        btn_clear_lines.clicked.connect(self._clear_all_lines)

        line_sub_box.addWidget(btn_edit_line)
        line_sub_box.addWidget(btn_del_line)
        line_sub_box.addWidget(btn_clear_lines)
        line_layout.addLayout(line_sub_box)
        left_layout.addWidget(group_line)

        # Line / Zone Counters Table
        self.table_counters = QTableWidget(0, 3)
        self.table_counters.setHorizontalHeaderLabels(["Counter Name", "Direction", "Total Count"])
        self.table_counters.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_counters.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        left_layout.addWidget(self.table_counters)


        top_splitter.addWidget(left_panel)

        # Center Video Preview Canvas
        self.canvas = InteractiveCanvas()
        self.canvas.detection_clicked.connect(self._on_detection_clicked)
        self.canvas.roi_created.connect(self._on_roi_or_line_created)
        top_splitter.addWidget(self.canvas)

        # Right Crop Card Inspector
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.crop_card = CropCard()
        right_layout.addWidget(self.crop_card)
        right_layout.addStretch()
        top_splitter.addWidget(right_panel)

        top_splitter.setSizes([260, 700, 240])
        main_layout.addWidget(top_splitter)

        # Bottom Timeline Bar Widget
        self.timeline = TimelineWidget()
        self.timeline.play_toggled.connect(self._on_timeline_play_toggled)
        main_layout.addWidget(self.timeline)

    def _open_video_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Video File", "", "Videos (*.mp4 *.avi *.mov *.mkv *.flv *.wmv)")
        if file_path:
            self.load_video_file(file_path)

    def load_video_file(self, file_path: str):
        if not os.path.exists(file_path):
            return
        self.current_video_path = file_path
        app_logger.info(f"Loaded video file: {file_path}")
        
        # Read first frame to preview in canvas
        cap = cv2.VideoCapture(file_path)
        ret, frame = cap.read()
        if ret:
            self.last_frame = frame
            self.canvas.set_image(frame)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.timeline.update_timeline(0, total_frames, 0.0, 0.0)
        cap.release()

    def _start_processing(self):
        if not self.current_video_path or self.worker is not None:
            return

        from src.managers.video_manager import prepare_video_output_structure
        out_struct = prepare_video_output_structure(self.current_video_path)
        output_path = None

        if self.rb_offline.isChecked():
            output_path, _ = QFileDialog.getSaveFileName(
                self, "Save Output Video", out_struct["annotated_video_dest"], "MP4 Video (*.mp4)"
            )
            if not output_path:
                return

        self.worker = VideoWorker(
            video_path=self.current_video_path,
            inference_engine=self.inference_engine,
            tracker_engine=self.tracker_engine,
            roi_engine=self.roi_engine,
            counting_engine=self.counting_engine,
            analytics_engine=self.analytics_engine,
            class_colors=self.classes_manager.class_colors,
            output_video_path=output_path
        )
        self.worker.frame_processed.connect(self._on_frame_processed)
        self.worker.processing_finished.connect(self._on_processing_finished)
        self.worker.start()
        app_logger.info("Started background video processing worker thread")

    def _on_frame_processed(self, annotated_frame: np.ndarray, detections: list, frame_idx: int, fps: float, progress: float):
        self.last_frame = annotated_frame
        self.last_detections = detections
        self.canvas.set_image(annotated_frame)
        self.timeline.update_timeline(frame_idx, 1000, fps, progress)
        self._update_counter_table()

    def _on_processing_finished(self, summary: dict):
        self.worker = None
        out_folder = summary.get("output_folder", "")
        out_vid = summary.get("output_video_path", "")
        orig_vid = summary.get("original_video_path", "")
        if orig_vid and os.path.exists(orig_vid):
            self.current_video_path = orig_vid
            if hasattr(self, "video_manager"):
                self.video_manager.current_video_path = orig_vid

        reports_dir = summary.get("reports_folder", "")
        pdf_path = summary.get("pdf_report_path", "")
        unique_veh = summary.get("total_unique_vehicles", 0)
        line_crossings = summary.get("total_line_crossings", 0)

        app_logger.info(f"Video processing finished: {unique_veh} unique vehicles tracked. Output saved to {out_folder}")

        from PySide6.QtWidgets import QMessageBox
        msg = QMessageBox(self)
        msg.setWindowTitle("Video Analysis Complete")
        msg.setText(
            f"🎉 <b>Video Analysis Complete!</b><br><br>"
            f"• <b>Unique Vehicles Tracked:</b> {unique_veh}<br>"
            f"• <b>Line Crossings:</b> {line_crossings}<br><br>"
            f"📁 <b>Analysis Folder:</b><br>{out_folder}<br><br>"
            f"📹 <b>Annotated Video:</b><br>{out_vid}<br><br>"
            f"📊 <b>Reports Folder (PDF, Excel, JSON, CSV):</b><br>{reports_dir}"
        )
        msg.setIcon(QMessageBox.Icon.Information)
        btn_folder = msg.addButton("📂 Open Folder", QMessageBox.ButtonRole.ActionRole)
        btn_video = msg.addButton("📹 Play Video", QMessageBox.ButtonRole.ActionRole)
        btn_pdf = msg.addButton("📄 View PDF Report", QMessageBox.ButtonRole.ActionRole)
        msg.addButton(QMessageBox.StandardButton.Ok)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked == btn_folder and os.path.exists(out_folder):
            os.startfile(out_folder)
        elif clicked == btn_video and os.path.exists(out_vid):
            os.startfile(out_vid)
        elif clicked == btn_pdf and os.path.exists(pdf_path):
            os.startfile(pdf_path)


    def _toggle_pause(self):
        if self.worker:
            if self.worker._is_paused:
                self.worker.resume()
                self.btn_pause.setText("⏸ Pause")
            else:
                self.worker.pause()
                self.btn_pause.setText("▶ Resume")

    def _cancel_processing(self):
        if self.worker:
            self.worker.cancel()
            self.worker = None

    def _open_benchmark_flow(self):
        w = self.window()
        if hasattr(w, "switch_view"):
            w.switch_view("benchmark")
        else:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "Tracker Benchmark", "Switch to the 'Tracker Benchmark' view in the left sidebar to run multi-tracker evaluation.")


    def _on_timeline_play_toggled(self, playing: bool):
        if playing and not self.worker:
            self._start_processing()
        elif not playing and self.worker:
            self.worker.pause()

    def _clear_video(self):
        if self.worker:
            self.worker.cancel()
            self.worker = None

        self.current_video_path = None
        self.last_frame = None
        self.last_detections = []
        self.canvas.clear()
        self.tracker_engine.reset()
        self.analytics_engine.reset()
        self.counting_engine.reset()
        self._update_counter_table()
        app_logger.info("Unloaded and cleared current video analysis state.")

    def _edit_selected_line(self):
        selected = self.table_counters.currentRow()
        lines = self.counting_engine.lines
        if not lines:
            QMessageBox.information(self, "Edit Line", "No counting lines currently exist.")
            return

        # Find which line is selected
        target_line = None
        if selected >= 0 and selected < self.table_counters.rowCount():
            item_text = self.table_counters.item(selected, 0).text()
            clean_name = item_text.replace("📍 ", "").strip()
            for l in lines:
                if l.name == clean_name:
                    target_line = l
                    break

        if not target_line:
            target_line = lines[0]

        from PySide6.QtWidgets import QInputDialog
        new_name, ok = QInputDialog.getText(self, "Edit Line Name", f"Rename '{target_line.name}':", text=target_line.name)
        if ok and new_name.strip():
            target_line.name = new_name.strip()

        dirs = ["both", "forward", "reverse"]
        curr_idx = dirs.index(target_line.direction) if target_line.direction in dirs else 0
        new_dir, ok_dir = QInputDialog.getItem(
            self, 
            "Edit Line Direction", 
            f"Select direction for '{target_line.name}':\n• Green arrow = FORWARD\n• Orange arrow = REVERSE", 
            ["both", "forward", "reverse"], 
            current=curr_idx, 
            editable=False
        )
        if ok_dir:
            target_line.direction = new_dir.lower()

        self._update_counter_table()
        if self.last_frame is not None:
            ann = draw_detections(
                self.last_frame, [], self.classes_manager.class_colors,
                counting_lines=self.counting_engine.lines,
                rois=self.roi_engine.rois
            )
            self.canvas.set_image(ann)

    def _delete_selected_line(self):
        selected = self.table_counters.currentRow()
        lines = self.counting_engine.lines
        if not lines:
            return

        target_line = None
        if selected >= 0 and selected < self.table_counters.rowCount():
            item_text = self.table_counters.item(selected, 0).text()
            clean_name = item_text.replace("📍 ", "").strip()
            for l in lines:
                if l.name == clean_name:
                    target_line = l
                    break

        if not target_line and lines:
            target_line = lines[-1]

        if target_line:
            self.counting_engine.remove_line(target_line.name)
            self._update_counter_table()
            if self.last_frame is not None:
                ann = draw_detections(
                    self.last_frame, [], self.classes_manager.class_colors,
                    counting_lines=self.counting_engine.lines,
                    rois=self.roi_engine.rois
                )
                self.canvas.set_image(ann)

    def _clear_all_lines(self):
        if self.counting_engine.lines:
            self.counting_engine.clear_lines()
            self._update_counter_table()
            if self.last_frame is not None:
                ann = draw_detections(
                    self.last_frame, [], self.classes_manager.class_colors,
                    counting_lines=self.counting_engine.lines,
                    rois=self.roi_engine.rois
                )
                self.canvas.set_image(ann)

    def _on_roi_or_line_created(self, roi):
        if roi.shape_type == "line":
            (x1, y1), (x2, y2) = roi.points[0], roi.points[1]
            default_name = f"Counting Line #{len(self.counting_engine.lines) + 1}"
            from PySide6.QtWidgets import QInputDialog
            line_name, ok = QInputDialog.getText(self, "Name Counting Line", "Enter name for this counting line:", text=default_name)
            if not ok or not line_name.strip():
                line_name = default_name
            else:
                line_name = line_name.strip()

            direction, ok_dir = QInputDialog.getItem(
                self, 
                "Select Counting Direction", 
                f"Direction for '{line_name}':\n• Green arrow = FORWARD\n• Orange arrow = REVERSE", 
                ["both", "forward", "reverse"], 
                current=0, 
                editable=False
            )
            if not ok_dir:
                direction = "both"

            line = CountingLine(line_name, (x1, y1), (x2, y2), direction=direction)
            self.counting_engine.add_line(line)
        else:
            self.roi_engine.add_roi(roi)

        self._update_counter_table()
        if self.last_frame is not None:
            ann = draw_detections(
                self.last_frame, [], self.classes_manager.class_colors,
                counting_lines=self.counting_engine.lines,
                rois=self.roi_engine.rois
            )
            self.canvas.set_image(ann)



    def _update_counter_table(self):
        lines = self.counting_engine.lines
        summary = self.analytics_engine.get_summary_metrics()
        total_unique = summary.get("total_unique_vehicles", 0)
        class_counts = summary.get("class_counts", {})
        curr_dets = len(getattr(self, "last_detections", []))

        rows = []
        rows.append(("🚗 Total Unique Vehicles", "Live Tracked", str(total_unique)))
        rows.append(("⚡ Active On Screen", "Current Frame", str(curr_dets)))

        for line in lines:
            rows.append((f"📍 {line.name}", line.direction.capitalize(), str(line.total_count)))

        for cls_name, count in class_counts.items():
            if count > 0:
                rows.append((f"  ↳ {cls_name}", "Class Count", str(count)))

        self.table_counters.setRowCount(len(rows))
        for r_idx, (name, mode, val) in enumerate(rows):
            item0 = QTableWidgetItem(name)
            item1 = QTableWidgetItem(mode)
            item2 = QTableWidgetItem(val)
            item2.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table_counters.setItem(r_idx, 0, item0)
            self.table_counters.setItem(r_idx, 1, item1)
            self.table_counters.setItem(r_idx, 2, item2)


    def _on_detection_clicked(self, det: Any):
        box = getattr(det, "box", None) if hasattr(det, "box") else (det.get("box") if isinstance(det, dict) else None)
        if self.last_frame is not None and box:
            crop = crop_detection(self.last_frame, box)
            self.crop_card.set_detection_crop(crop, det)


    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if self.video_manager.is_supported_video(file_path):
                self.load_video_file(file_path)
                break
