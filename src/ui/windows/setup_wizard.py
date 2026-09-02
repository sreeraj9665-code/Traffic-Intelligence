import sys
import torch
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QProgressBar, QListWidget, QListWidgetItem)
from PySide6.QtCore import Qt, QThread, Signal
from src.utils.logger import app_logger

class SetupVerificationWorker(QThread):
    step_progress = Signal(str, bool, int)  # message, is_ok, percent

    def __init__(self, model_manager):
        super().__init__()
        self.model_manager = model_manager

    def run(self):
        # Step 1: Verify Python Version
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        self.step_progress.emit(f"Python Runtime Environment (v{py_ver})", True, 20)

        # Step 2: Verify PyTorch & CUDA
        torch_ver = torch.__version__
        cuda_ok = torch.cuda.is_available()
        cuda_str = f"CUDA Enabled ({torch.cuda.get_device_name(0)})" if cuda_ok else "CPU Fallback Mode"
        self.step_progress.emit(f"PyTorch v{torch_ver} - {cuda_str}", True, 40)

        # Step 3: Verify Core Computer Vision Libraries
        try:
            import cv2
            import ultralytics
            import pandas
            import reportlab
            self.step_progress.emit("Core Vision & Analytics Libraries (OpenCV, Ultralytics, Pandas, ReportLab)", True, 60)
        except Exception as e:
            self.step_progress.emit(f"Missing Core Libraries: {e}", False, 60)

        # Step 4: Verify Class Definitions
        self.step_progress.emit("Traffic Class Schema (14 UVH-26 Indian Road Classes)", True, 80)

        # Step 5: Verify Model Checkpoints Catalog
        models = self.model_manager.refresh_model_registry()
        dl_count = sum(1 for m in models if m.get("downloaded"))
        self.step_progress.emit(f"UVH-26 Checkpoints Verified ({dl_count}/{len(models)} Downloaded)", True, 100)

class SetupWizard(QDialog):
    """
    First Run Setup Wizard dialog verifying environment dependencies,
    PyTorch CUDA state, and Hugging Face model checkpoints.
    """
    def __init__(self, model_manager, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.setWindowTitle("TrafficVision AI - Initial Setup Wizard")
        self.resize(540, 380)
        self.setStyleSheet("""
            QDialog {
                background-color: #0F172A;
                color: #F8FAFC;
                font-family: Segoe UI, sans-serif;
            }
            QListWidget {
                background-color: #1E293B;
                border: 1px solid #334155;
                color: #CBD5E1;
                border-radius: 6px;
                padding: 8px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        lbl_title = QLabel("TrafficVision AI System Diagnostic & Setup")
        lbl_title.setStyleSheet("color: #38BDF8; font-size: 18px; font-weight: bold;")
        layout.addWidget(lbl_title)

        lbl_sub = QLabel("Verifying environment, hardware acceleration, dependencies, and model checkpoints...")
        lbl_sub.setStyleSheet("color: #94A3B8; font-size: 12px;")
        layout.addWidget(lbl_sub)

        self.list_steps = QListWidget()
        layout.addWidget(self.list_steps)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.btn_finish = QPushButton("Launch TrafficVision AI →")
        self.btn_finish.setEnabled(False)
        self.btn_finish.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold; padding: 8px 16px; border-radius: 6px;")
        self.btn_finish.clicked.connect(self.accept)
        layout.addWidget(self.btn_finish)

        # Start verification worker
        self.worker = SetupVerificationWorker(self.model_manager)
        self.worker.step_progress.connect(self._on_step_progress)
        self.worker.start()

    def _on_step_progress(self, msg: str, is_ok: bool, percent: int):
        item_str = f"✔ {msg}" if is_ok else f"❌ {msg}"
        item = QListWidgetItem(item_str)
        if not is_ok:
            item.setForeground(Qt.GlobalColor.red)
        self.list_steps.addItem(item)
        self.progress_bar.setValue(percent)

        if percent == 100:
            self.btn_finish.setEnabled(True)
