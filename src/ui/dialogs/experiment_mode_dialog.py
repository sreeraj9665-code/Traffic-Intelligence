from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QLineEdit, QPushButton, QGroupBox, QMessageBox
)
from typing import Dict, Any, List

class ExperimentModeDialog(QDialog):
    """
    Advanced Parameter Experiment Mode Dialog conforming to Section 25:
    - User specifies parameter ranges/grids for hyperparameter benchmarking
    - Pre-calculates total configurations and estimated runtime
    - Requires explicit user confirmation to prevent accidental massive runs
    """
    def __init__(self, video_duration_sec: float, parent=None):
        super().__init__(parent)
        self.video_duration = max(10.0, video_duration_sec)
        self.setWindowTitle("Advanced Benchmark Mode — Parameter Grid Experiment")
        self.resize(620, 480)
        self.setStyleSheet("""
            QDialog { background-color: #0F172A; color: #F8FAFC; }
            QLabel { color: #CBD5E1; font-size: 12px; }
            QGroupBox { font-weight: bold; color: #38BDF8; border: 1px solid #334155; margin-top: 10px; padding-top: 10px; }
            QLineEdit, QComboBox {
                background-color: #1E293B; color: #F8FAFC; border: 1px solid #475569;
                border-radius: 4px; padding: 4px 8px; font-size: 12px;
            }
            QPushButton { border-radius: 4px; padding: 6px 14px; font-weight: bold; }
        """)

        self._build_ui()
        self._recompute_combinations()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        lbl_title = QLabel("🔬 Parameter Grid Experiment Mode")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC;")
        layout.addWidget(lbl_title)

        lbl_desc = QLabel(
            "Configure parameter search spaces to benchmark tracking stability across different parameter sweeps. "
            "To prevent accidental massive runs, the system calculates the exact number of experiment runs and estimated duration."
        )
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #94A3B8; font-size: 11px;")
        layout.addWidget(lbl_desc)

        # Tracker Selection
        t_box = QHBoxLayout()
        t_box.addWidget(QLabel("Target Tracker:"))
        self.combo_tracker = QComboBox()
        self.combo_tracker.addItems(["BoT-SORT", "OC-SORT", "Custom Tracker", "BoostTrack++", "TrackTrack"])
        t_box.addWidget(self.combo_tracker)
        t_box.addStretch()
        layout.addLayout(t_box)

        # Range Inputs
        grp = QGroupBox("Grid Sweep Definition (comma-separated values)")
        g_layout = QVBoxLayout(grp)

        self.input_p1 = QLineEdit("0.20, 0.30, 0.40")
        self.input_p1.textChanged.connect(self._recompute_combinations)
        g_layout.addWidget(QLabel("Primary Association Cutoff (e.g. track_high_thresh):"))
        g_layout.addWidget(self.input_p1)

        self.input_p2 = QLineEdit("20, 30, 60")
        self.input_p2.textChanged.connect(self._recompute_combinations)
        g_layout.addWidget(QLabel("Track Buffer / Lifespan (Frames):"))
        g_layout.addWidget(self.input_p2)

        self.input_p3 = QLineEdit("0.60, 0.75, 0.85")
        self.input_p3.textChanged.connect(self._recompute_combinations)
        g_layout.addWidget(QLabel("Match / IoU Overlap Cutoff:"))
        g_layout.addWidget(self.input_p3)

        layout.addWidget(grp)

        # Estimate Card
        self.grp_est = QGroupBox("Experiment Estimation (Section 25 Safety Check)")
        est_layout = QVBoxLayout(self.grp_est)
        self.lbl_total_configs = QLabel("Total Configurations: 27")
        self.lbl_total_configs.setStyleSheet("font-size: 14px; color: #10B981; font-weight: bold;")
        self.lbl_est_time = QLabel("Estimated Processing Time: 0.8 hours")
        self.lbl_est_time.setStyleSheet("font-size: 13px; color: #F59E0B;")
        est_layout.addWidget(self.lbl_total_configs)
        est_layout.addWidget(self.lbl_est_time)
        layout.addWidget(self.grp_est)

        # Action Buttons
        btn_box = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet("background-color: #334155; color: #CBD5E1;")
        btn_cancel.clicked.connect(self.reject)

        btn_confirm = QPushButton("Confirm & Prepare Experiment")
        btn_confirm.setStyleSheet("background-color: #0284C7; color: white;")
        btn_confirm.clicked.connect(self._on_confirm)

        btn_box.addStretch()
        btn_box.addWidget(btn_cancel)
        btn_box.addWidget(btn_confirm)
        layout.addLayout(btn_box)

    def _recompute_combinations(self):
        v1 = [x.strip() for x in self.input_p1.text().split(",") if x.strip()]
        v2 = [x.strip() for x in self.input_p2.text().split(",") if x.strip()]
        v3 = [x.strip() for x in self.input_p3.text().split(",") if x.strip()]

        total = len(v1) * len(v2) * len(v3)
        self.total_configs = max(1, total)

        # Estimated runtime based on video duration at ~35 FPS
        est_sec_per_run = self.video_duration * 0.8
        total_hours = (self.total_configs * est_sec_per_run) / 3600.0

        self.lbl_total_configs.setText(f"Total Configurations: {self.total_configs}")
        if total_hours >= 1.0:
            self.lbl_est_time.setText(f"Estimated Processing Time: {total_hours:.1f} hours")
        else:
            self.lbl_est_time.setText(f"Estimated Processing Time: {max(1, int(total_hours * 60))} minutes")

    def _on_confirm(self):
        msg = f"You are about to queue {self.total_configs} experiment configurations for {self.combo_tracker.currentText()}.\n\nDo you want to proceed?"
        ret = QMessageBox.question(self, "Confirm Experiment Execution", msg, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ret == QMessageBox.StandardButton.Yes:
            self.accept()
