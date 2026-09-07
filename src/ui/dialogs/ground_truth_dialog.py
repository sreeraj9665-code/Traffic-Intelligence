from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTableWidget,
    QTableWidgetItem, QPushButton, QComboBox, QHeaderView,
    QMessageBox, QFileDialog, QGroupBox, QSpinBox
)
from PySide6.QtCore import Qt
from src.core.ground_truth_manager import GroundTruthManager

class GroundTruthDialog(QDialog):
    """
    Dedicated Human Ground-Truth Traffic Verification Dialog (Sections 15 & 16).
    Enables user to enter human-verified counts per counting line, direction, and vehicle class.
    """
    def __init__(self, ground_truth_manager: GroundTruthManager, parent=None):
        super().__init__(parent)
        self.gt_manager = ground_truth_manager
        self.setWindowTitle("Ground Truth / Human Traffic Verification")
        self.resize(850, 600)
        self.setStyleSheet("""
            QDialog { background-color: #0F172A; color: #F8FAFC; }
            QLabel { color: #CBD5E1; font-size: 12px; }
            QGroupBox { font-weight: bold; color: #38BDF8; border: 1px solid #334155; margin-top: 10px; padding-top: 10px; }
            QTableWidget {
                background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155;
                gridline-color: #475569; selection-background-color: #0284C7;
            }
            QHeaderView::section {
                background-color: #0B1329; color: #94A3B8; font-weight: bold;
                padding: 6px; border: 1px solid #334155;
            }
            QPushButton { border-radius: 4px; padding: 6px 14px; font-weight: bold; }
        """)

        self._build_ui()
        self._populate_table()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # Header Info
        lbl_title = QLabel("📋 Ground Truth Traffic Verification")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC;")
        layout.addWidget(lbl_title)

        lbl_desc = QLabel(
            "Enter the human-verified traffic counts for each configured counting line and flow direction. "
            "These numbers form the ground-truth benchmark to mathematically evaluate tracking accuracy."
        )
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #94A3B8; font-size: 11px;")
        layout.addWidget(lbl_desc)

        # Dataset Split selector (Section 26)
        split_box = QHBoxLayout()
        lbl_split = QLabel("Dataset Partition (Section 26):")
        self.combo_split = QComboBox()
        self.combo_split.addItems(["TRAINING / TUNING", "VALIDATION", "FINAL TEST"])
        self.combo_split.setCurrentText(self.gt_manager.dataset_split)
        self.combo_split.setStyleSheet("background-color: #1E293B; color: #F8FAFC; padding: 4px 8px;")
        split_box.addWidget(lbl_split)
        split_box.addWidget(self.combo_split)
        split_box.addStretch()

        btn_import_mot = QPushButton("📂 Import MOT Trajectory GT (Optional)")
        btn_import_mot.setStyleSheet("background-color: #334155; color: #CBD5E1; font-size: 11px;")
        btn_import_mot.clicked.connect(self._import_mot_file)
        split_box.addWidget(btn_import_mot)
        layout.addLayout(split_box)

        # 14 Target Model Classification Profiles Info Banner
        lbl_classes_info = QLabel(
            "<b>14 Ground-Truth Vehicle Profiles:</b> "
            "Hatchback, Sedan, SUV, MUV, Bus, Truck, Three-wheeler, Two-wheeler, "
            "LCV, Mini-bus, tempo-traveller, bicycle, Van, Others. "
            "<i>(Hover over any class column header to see real-world vehicle examples)</i>"
        )
        lbl_classes_info.setStyleSheet("color: #38BDF8; font-size: 11px; padding: 2px 0;")
        lbl_classes_info.setWordWrap(True)
        layout.addWidget(lbl_classes_info)

        # Main Table of Lines and Classes
        self.table = QTableWidget()
        layout.addWidget(self.table)

        # Action Buttons
        btn_box = QHBoxLayout()
        btn_reset = QPushButton("Reset to Zeros")
        btn_reset.setStyleSheet("background-color: #475569; color: white;")
        btn_reset.clicked.connect(self._reset_zeros)

        btn_save_file = QPushButton("💾 Export to JSON")
        btn_save_file.setStyleSheet("background-color: #0284C7; color: white;")
        btn_save_file.clicked.connect(self._export_json)

        btn_load_file = QPushButton("📂 Load from JSON")
        btn_load_file.setStyleSheet("background-color: #0284C7; color: white;")
        btn_load_file.clicked.connect(self._load_json)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet("background-color: #334155; color: #CBD5E1;")
        btn_cancel.clicked.connect(self.reject)

        btn_confirm = QPushButton("Confirm Ground Truth")
        btn_confirm.setStyleSheet("background-color: #10B981; color: white;")
        btn_confirm.clicked.connect(self._on_confirm)

        btn_box.addWidget(btn_reset)
        btn_box.addWidget(btn_save_file)
        btn_box.addWidget(btn_load_file)
        btn_box.addStretch()
        btn_box.addWidget(btn_cancel)
        btn_box.addWidget(btn_confirm)
        layout.addLayout(btn_box)

    def _populate_table(self):
        lines_data = self.gt_manager.lines_gt
        classes = self.gt_manager.vehicle_classes

        # Rows = each line x 2 directions (FORWARD and REVERSE)
        total_rows = len(lines_data) * 2
        total_cols = len(classes) + 3

        self.table.setRowCount(total_rows)
        self.table.setColumnCount(total_cols)

        headers = ["Counting Line", "Direction", "Coordinates"] + classes
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)

        # Set helpful tooltip descriptions for each class column header
        desc_map = getattr(self.gt_manager, "CLASS_DESCRIPTIONS", {})
        for c_idx, c_name in enumerate(classes):
            col = 3 + c_idx
            header_item = self.table.horizontalHeaderItem(col)
            if header_item and c_name in desc_map:
                header_item.setToolTip(f"{c_name}:\n{desc_map[c_name]}")

        row_idx = 0
        for l_name, l_info in lines_data.items():
            coords = f"{l_info.get('coordinates', [(0,0),(0,0)])}"


            # Row 1: FORWARD
            self.table.setItem(row_idx, 0, QTableWidgetItem(l_name))
            self.table.setItem(row_idx, 1, QTableWidgetItem("FORWARD (A➜B)"))
            self.table.setItem(row_idx, 2, QTableWidgetItem(coords))
            fwd_counts = l_info.get("forward_counts", {})
            for c_idx, c_name in enumerate(classes):
                val = fwd_counts.get(c_name, 0)
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row_idx, 3 + c_idx, item)

            # Row 2: REVERSE
            self.table.setItem(row_idx + 1, 0, QTableWidgetItem(l_name))
            self.table.setItem(row_idx + 1, 1, QTableWidgetItem("REVERSE (B➜A)"))
            self.table.setItem(row_idx + 1, 2, QTableWidgetItem(coords))
            rev_counts = l_info.get("reverse_counts", {})
            for c_idx, c_name in enumerate(classes):
                val = rev_counts.get(c_name, 0)
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row_idx + 1, 3 + c_idx, item)

            row_idx += 2

    def _read_table_to_manager(self):
        lines_data = self.gt_manager.lines_gt
        classes = self.gt_manager.vehicle_classes

        row_idx = 0
        for l_name in lines_data.keys():
            # FORWARD
            for c_idx, c_name in enumerate(classes):
                item = self.table.item(row_idx, 3 + c_idx)
                val = int(item.text().strip()) if item and item.text().strip().isdigit() else 0
                self.gt_manager.set_count(l_name, "forward", c_name, val)

            # REVERSE
            for c_idx, c_name in enumerate(classes):
                item = self.table.item(row_idx + 1, 3 + c_idx)
                val = int(item.text().strip()) if item and item.text().strip().isdigit() else 0
                self.gt_manager.set_count(l_name, "reverse", c_name, val)

            row_idx += 2

        self.gt_manager.dataset_split = self.combo_split.currentText()

    def _reset_zeros(self):
        for r in range(self.table.rowCount()):
            for c in range(3, self.table.columnCount()):
                item = self.table.item(r, c)
                if item:
                    item.setText("0")

    def _export_json(self):
        self._read_table_to_manager()
        path, _ = QFileDialog.getSaveFileName(self, "Export Ground Truth JSON", "ground_truth.json", "JSON (*.json)")
        if path:
            self.gt_manager.save_to_file(path)
            QMessageBox.information(self, "Exported", f"Saved ground truth to {path}")

    def _load_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Ground Truth JSON", "", "JSON (*.json)")
        if path and self.gt_manager.load_from_file(path):
            self.combo_split.setCurrentText(self.gt_manager.dataset_split)
            self._populate_table()
            QMessageBox.information(self, "Loaded", f"Loaded ground truth from {path}")

    def _import_mot_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import MOT Ground Truth File", "", "Text/CSV (*.txt *.csv)")
        if path:
            if self.gt_manager.import_mot_ground_truth(path):
                QMessageBox.information(self, "MOT Imported", f"Loaded {len(self.gt_manager.mot_trajectories)} frame trajectories for MOT evaluation.")
            else:
                QMessageBox.warning(self, "Import Failed", "Could not parse MOT ground-truth format.")

    def _on_confirm(self):
        self._read_table_to_manager()
        valid, msg = self.gt_manager.is_complete()
        if not valid:
            QMessageBox.warning(self, "Incomplete", msg)
            return
        self.accept()
