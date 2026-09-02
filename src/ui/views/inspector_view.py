from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QLabel,
                             QLineEdit, QComboBox, QDoubleSpinBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QGroupBox, QSplitter)
from PySide6.QtCore import Qt, Signal
import numpy as np

from src.ui.widgets.crop_card import CropCard
from src.utils.logger import app_logger

class InspectorView(QWidget):
    """
    Detection Inspector & Search View allowing multi-parameter filtering
    (Vehicle Class, Confidence, Frame Range, Object ID) and detailed crop inspection.
    """
    def __init__(self, analytics_engine, classes_manager, parent=None):
        super().__init__(parent)
        self.analytics_engine = analytics_engine
        self.classes_manager = classes_manager

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(12)

        # Header Title
        lbl_title = QLabel("Detection Search & Crop Inspector")
        lbl_title.setStyleSheet("color: #F8FAFC; font-size: 20px; font-weight: bold;")
        main_layout.addWidget(lbl_title)

        # Search Filters Header Box
        group_filters = QGroupBox("Filter Controls")
        group_filters.setStyleSheet("QGroupBox { color: #CBD5E1; font-weight: bold; border: 1px solid #334155; border-radius: 8px; }")
        filter_layout = QHBoxLayout(group_filters)

        filter_layout.addWidget(QLabel("Vehicle Class:"))
        self.combo_class = QComboBox()
        self.combo_class.addItem("All Classes")
        for c in self.classes_manager.classes:
            self.combo_class.addItem(c)
        self.combo_class.currentIndexChanged.connect(self.filter_detections)
        filter_layout.addWidget(self.combo_class)

        filter_layout.addWidget(QLabel("Min Confidence:"))
        self.spin_min_conf = QDoubleSpinBox()
        self.spin_min_conf.setRange(0.0, 1.0)
        self.spin_min_conf.setSingleStep(0.05)
        self.spin_min_conf.setValue(0.20)
        self.spin_min_conf.valueChanged.connect(self.filter_detections)
        filter_layout.addWidget(self.spin_min_conf)

        filter_layout.addWidget(QLabel("Track ID Search:"))
        self.txt_search_id = QLineEdit()
        self.txt_search_id.setPlaceholderText("Filter by Track ID #")
        self.txt_search_id.textChanged.connect(self.filter_detections)
        filter_layout.addWidget(self.txt_search_id)

        btn_refresh = QPushButton("🔍 Filter Detections")
        btn_refresh.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold;")
        btn_refresh.clicked.connect(self.filter_detections)
        filter_layout.addWidget(btn_refresh)

        main_layout.addWidget(group_filters)

        # Content Splitter: Log Table (Left) + Crop Inspector (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.table_log = QTableWidget(0, 6)
        self.table_log.setHorizontalHeaderLabels(["Frame #", "Timestamp (s)", "Track ID", "Class Name", "Confidence", "Area (px²)"])
        self.table_log.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_log.itemSelectionChanged.connect(self._on_table_row_selected)
        splitter.addWidget(self.table_log)

        right_panel = QWidget()
        r_layout = QVBoxLayout(right_panel)
        self.crop_card = CropCard()
        r_layout.addWidget(self.crop_card)
        r_layout.addStretch()
        splitter.addWidget(right_panel)

        splitter.setSizes([800, 300])
        main_layout.addWidget(splitter)

    def filter_detections(self):
        log = self.analytics_engine.detection_history
        selected_cls = self.combo_class.currentText()
        min_conf = self.spin_min_conf.value()
        search_id = self.txt_search_id.text().strip()

        filtered = []
        for det in log:
            if selected_cls != "All Classes" and det["class_name"] != selected_cls:
                continue
            if det["confidence"] < min_conf:
                continue
            if search_id and str(det.get("track_id", "")) != search_id:
                continue
            filtered.append(det)

        self.table_log.setRowCount(len(filtered))
        for row, det in enumerate(filtered):
            self.table_log.setItem(row, 0, QTableWidgetItem(str(det["frame_index"])))
            self.table_log.setItem(row, 1, QTableWidgetItem(f"{det['timestamp']:.2f}"))
            self.table_log.setItem(row, 2, QTableWidgetItem(f"#{det['track_id']}" if det['track_id'] is not None else "N/A"))
            self.table_log.setItem(row, 3, QTableWidgetItem(det["class_name"]))
            self.table_log.setItem(row, 4, QTableWidgetItem(f"{det['confidence']*100:.1f}%"))
            self.table_log.setItem(row, 5, QTableWidgetItem(f"{int(det['area']):,}"))
            self.table_log.item(row, 0).setData(Qt.ItemDataRole.UserRole, det)

    def _on_table_row_selected(self):
        selected = self.table_log.selectedItems()
        if not selected:
            return
        row = selected[0].row()
        item = self.table_log.item(row, 0)
        if item:
            det = item.data(Qt.ItemDataRole.UserRole)
            if det:
                self.crop_card.set_detection_crop(None, det)
