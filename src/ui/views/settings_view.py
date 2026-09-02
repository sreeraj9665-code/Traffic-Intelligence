from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QComboBox, QDoubleSpinBox, QCheckBox, QLineEdit, QFileDialog,
                             QGroupBox, QMessageBox)
from PySide6.QtCore import Qt, Signal
import torch
from src.utils.logger import app_logger

class SettingsView(QWidget):
    """
    Settings View for configuring Theme, Language, Execution Device (GPU/CPU),
    Confidence & IoU Thresholds, Default Output Folder, and Autosave Interval.
    """
    settings_changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(16)

        # Header Title
        lbl_title = QLabel("Application Settings & Configuration")
        lbl_title.setStyleSheet("color: #F8FAFC; font-size: 20px; font-weight: bold;")
        main_layout.addWidget(lbl_title)

        # Hardware & Inference Group
        group_hw = QGroupBox("Hardware Acceleration & Inference Thresholds")
        group_hw.setStyleSheet("QGroupBox { color: #CBD5E1; font-weight: bold; border: 1px solid #334155; border-radius: 8px; }")
        hw_layout = QVBoxLayout(group_hw)

        h1 = QHBoxLayout()
        h1.addWidget(QLabel("Execution Target Device:"))
        self.combo_device = QComboBox()
        self.combo_device.addItem("CUDA (NVIDIA GPU Acceleration)" if torch.cuda.is_available() else "CUDA (Not Available)")
        self.combo_device.addItem("CPU (Standard Processing)")
        h1.addWidget(self.combo_device)
        hw_layout.addLayout(h1)

        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Confidence Threshold:"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.01, 1.0)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.35)

        h2.addWidget(self.spin_conf)

        h2.addWidget(QLabel("IoU NMS Threshold:"))
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.01, 1.0)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.45)
        h2.addWidget(self.spin_iou)
        hw_layout.addLayout(h2)

        main_layout.addWidget(group_hw)

        # Appearance & Localization Group
        group_ui = QGroupBox("Appearance & Theme")
        group_ui.setStyleSheet("QGroupBox { color: #CBD5E1; font-weight: bold; border: 1px solid #334155; border-radius: 8px; }")
        ui_layout = QVBoxLayout(group_ui)

        h3 = QHBoxLayout()
        h3.addWidget(QLabel("UI Color Theme:"))
        self.combo_theme = QComboBox()
        self.combo_theme.addItems(["Dark Mode (Commercial)", "Light Mode"])
        h3.addWidget(self.combo_theme)

        h3.addWidget(QLabel("Interface Language:"))
        self.combo_lang = QComboBox()
        self.combo_lang.addItems(["English (US)", "Hindi (हिन्दी)", "Tamil (தமிழ்)", "Telugu (తెలుగు)"])
        h3.addWidget(self.combo_lang)
        ui_layout.addLayout(h3)

        main_layout.addWidget(group_ui)

        # Output Directories & Autosave Group
        group_out = QGroupBox("Output Storage & Project Autosave")
        group_out.setStyleSheet("QGroupBox { color: #CBD5E1; font-weight: bold; border: 1px solid #334155; border-radius: 8px; }")
        out_layout = QVBoxLayout(group_out)

        h4 = QHBoxLayout()
        h4.addWidget(QLabel("Default Output Directory:"))
        self.txt_out_dir = QLineEdit()
        self.txt_out_dir.setText(r"C:\TrafficVision_Exports")
        h4.addWidget(self.txt_out_dir)
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse_output_dir)
        h4.addWidget(btn_browse)
        out_layout.addLayout(h4)

        self.chk_autosave = QCheckBox("Enable Background Project Autosave")
        self.chk_autosave.setChecked(True)
        out_layout.addWidget(self.chk_autosave)

        main_layout.addWidget(group_out)

        # Save Settings Button
        btn_save = QPushButton("💾 Save Settings & Apply Changes")
        btn_save.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold; padding: 10px;")
        btn_save.clicked.connect(self._save_settings)
        main_layout.addWidget(btn_save)

        main_layout.addStretch()

    def _browse_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Default Output Directory")
        if d:
            self.txt_out_dir.setText(d)

    def _save_settings(self):
        device = "cuda" if "CUDA" in self.combo_device.currentText() else "cpu"
        settings = {
            "device": device,
            "conf_threshold": self.spin_conf.value(),
            "iou_threshold": self.spin_iou.value(),
            "theme": self.combo_theme.currentText(),
            "language": self.combo_lang.currentText(),
            "output_directory": self.txt_out_dir.text(),
            "autosave": self.chk_autosave.isChecked()
        }
        self.settings_changed.emit(settings)
        QMessageBox.information(self, "Settings Saved", "Application settings updated successfully.")
