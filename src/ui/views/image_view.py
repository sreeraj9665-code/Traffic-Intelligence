import os
import cv2
import numpy as np
from typing import Any

from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QLabel,
                             QFileDialog, QCheckBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QSplitter, QGroupBox, QSpinBox, QDoubleSpinBox)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent

from src.ui.widgets.interactive_canvas import InteractiveCanvas
from src.ui.widgets.crop_card import CropCard
from src.managers.image_manager import ImageManager
from src.utils.image_utils import draw_detections, crop_detection
from src.utils.logger import app_logger

class ImageView(QWidget):
    """
    Image Analysis View supporting Drag and Drop, Interactive Canvas Zoom/Pan,
    Bounding Box Toggles, Object Count Statistics, ROI Tools, and Export.
    """
    def __init__(self, inference_engine, classes_manager, roi_engine, parent=None):
        super().__init__(parent)
        self.inference_engine = inference_engine
        self.classes_manager = classes_manager
        self.roi_engine = roi_engine
        self.image_manager = ImageManager()

        self.setAcceptDrops(True)
        self.current_detections = []
        self.raw_image = None

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Controls Panel
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(12)

        # File Load & Run Buttons
        btn_box = QHBoxLayout()
        self.btn_load = QPushButton("📁 Load Image")
        self.btn_load.clicked.connect(self._open_image_dialog)
        self.btn_run = QPushButton("⚡ Run Inference")
        self.btn_run.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold;")
        self.btn_run.clicked.connect(self.run_inference)

        btn_box.addWidget(self.btn_load)
        btn_box.addWidget(self.btn_run)
        left_layout.addLayout(btn_box)

        # Display Toggles Group
        group_toggles = QGroupBox("Display Controls")
        group_layout = QVBoxLayout(group_toggles)
        
        self.chk_boxes = QCheckBox("Show Bounding Boxes")
        self.chk_boxes.setChecked(True)
        self.chk_boxes.toggled.connect(self._update_display)

        self.chk_labels = QCheckBox("Show Class Labels")
        self.chk_labels.setChecked(True)
        self.chk_labels.toggled.connect(self._update_display)

        self.chk_conf = QCheckBox("Show Confidence %")
        self.chk_conf.setChecked(True)
        self.chk_conf.toggled.connect(self._update_display)

        self.chk_roi = QCheckBox("Filter Inside ROI Only")
        self.chk_roi.toggled.connect(self._on_roi_toggled)

        group_layout.addWidget(self.chk_boxes)
        group_layout.addWidget(self.chk_labels)
        group_layout.addWidget(self.chk_conf)
        group_layout.addWidget(self.chk_roi)
        left_layout.addWidget(group_toggles)

        # ROI Drawing Mode Tools
        group_roi = QGroupBox("ROI Tools")
        roi_layout = QHBoxLayout(group_roi)
        btn_rect = QPushButton("Rect")
        btn_rect.clicked.connect(lambda: self.canvas.set_draw_mode("rectangle"))
        btn_poly = QPushButton("Poly")
        btn_poly.clicked.connect(lambda: self.canvas.set_draw_mode("polygon"))
        btn_clear_roi = QPushButton("Clear")
        btn_clear_roi.clicked.connect(self.clear_rois)

        roi_layout.addWidget(btn_rect)
        roi_layout.addWidget(btn_poly)
        roi_layout.addWidget(btn_clear_roi)
        left_layout.addWidget(group_roi)

        # Object Count Table
        self.table_counts = QTableWidget(0, 2)
        self.table_counts.setHorizontalHeaderLabels(["Vehicle Class", "Count"])
        self.table_counts.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        left_layout.addWidget(self.table_counts)

        # Export Button
        self.btn_export = QPushButton("💾 Export Annotated Image")
        self.btn_export.clicked.connect(self._export_annotated_image)
        left_layout.addWidget(self.btn_export)

        splitter.addWidget(left_panel)

        # Center Interactive Canvas
        self.canvas = InteractiveCanvas()
        self.canvas.detection_clicked.connect(self._on_detection_clicked)
        self.canvas.roi_created.connect(self.roi_engine.add_roi)
        splitter.addWidget(self.canvas)

        # Right Crop Inspector Card
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.crop_card = CropCard()
        right_layout.addWidget(self.crop_card)
        right_layout.addStretch()
        splitter.addWidget(right_panel)

        splitter.setSizes([260, 700, 240])
        main_layout.addWidget(splitter)

    def _open_image_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.jpg *.jpeg *.png *.bmp *.tiff)")
        if file_path:
            self.load_image_file(file_path)

    def load_image_file(self, file_path: str):
        img = self.image_manager.load_image(file_path)
        if img is not None:
            self.raw_image = img
            self.canvas.set_image(img)
            self.current_detections.clear()
            self.table_counts.setRowCount(0)
            self.run_inference()

    def run_inference(self):
        if self.raw_image is None:
            return

        dets = self.inference_engine.process_image(self.raw_image)
        filtered = self.roi_engine.filter_detections(dets)
        self.current_detections = [d.to_dict() for d in filtered]
        
        self._update_display()
        self._update_counts_table()

    def _update_display(self):
        self.canvas.show_boxes = self.chk_boxes.isChecked()
        self.canvas.show_labels = self.chk_labels.isChecked()
        self.canvas.show_confidence = self.chk_conf.isChecked()
        self.canvas.set_detections(self.current_detections, self.classes_manager.class_colors)

    def _update_counts_table(self):
        counts = {}
        for det in self.current_detections:
            c = det.get("class_name", "Object")
            counts[c] = counts.get(c, 0) + 1

        self.table_counts.setRowCount(len(counts))
        for row, (cls_name, cnt) in enumerate(counts.items()):
            self.table_counts.setItem(row, 0, QTableWidgetItem(cls_name))
            self.table_counts.setItem(row, 1, QTableWidgetItem(str(cnt)))

    def _on_detection_clicked(self, det: Any):
        box = getattr(det, "box", None) if hasattr(det, "box") else (det.get("box") if isinstance(det, dict) else None)
        if self.raw_image is not None and box:
            crop = crop_detection(self.raw_image, box)
            self.crop_card.set_detection_crop(crop, det)


    def _on_roi_toggled(self, checked: bool):
        self.roi_engine.roi_filter_enabled = checked
        if self.raw_image is not None:
            self.run_inference()

    def clear_rois(self):
        self.roi_engine.clear_rois()
        if self.raw_image is not None:
            self.run_inference()

    def _export_annotated_image(self):
        if self.raw_image is None:
            return
        out_path, _ = QFileDialog.getSaveFileName(self, "Save Annotated Image", "annotated_image.jpg", "JPEG Image (*.jpg);;PNG Image (*.png)")
        if out_path:
            annotated = draw_detections(self.raw_image, self.current_detections, self.classes_manager.class_colors)
            cv2.imwrite(out_path, annotated)
            app_logger.info(f"Saved annotated image to {out_path}")

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if self.image_manager.is_supported_image(file_path):
                self.load_image_file(file_path)
                break
