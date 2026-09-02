from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit, QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QFont
from src.utils.logger import app_logger

class ErrorDialog(QDialog):
    """
    Commercial software error handler dialog.
    Presents structured problem description, technical reason, and suggested fix.
    Provides Copy Error Details and Save Log options without exposing raw stack traces.
    """
    def __init__(self, problem: str, reason: str, suggested_fix: str, raw_trace: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("TrafficVision AI - Diagnostics")
        self.resize(520, 360)
        self.setStyleSheet("""
            QDialog {
                background-color: #0F172A;
                color: #F8FAFC;
                font-family: Segoe UI, sans-serif;
            }
            QLabel {
                font-size: 13px;
            }
            QTextEdit {
                background-color: #1E293B;
                border: 1px solid #334155;
                color: #CBD5E1;
                border-radius: 6px;
                font-family: Consolas, monospace;
                font-size: 11px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        # Header Title
        lbl_problem = QLabel(f"⚠️ {problem}")
        lbl_problem.setStyleSheet("color: #EF4444; font-size: 18px; font-weight: bold;")
        layout.addWidget(lbl_problem)

        # Technical Reason
        lbl_reason_header = QLabel("Technical Reason:")
        lbl_reason_header.setStyleSheet("color: #94A3B8; font-weight: bold;")
        lbl_reason = QLabel(reason)
        lbl_reason.setWordWrap(True)
        lbl_reason.setStyleSheet("color: #E2E8F0; background-color: #1E293B; padding: 10px; border-radius: 6px; border: 1px solid #334155;")
        layout.addWidget(lbl_reason_header)
        layout.addWidget(lbl_reason)

        # Suggested Fix
        lbl_fix_header = QLabel("Suggested Fix:")
        lbl_fix_header.setStyleSheet("color: #38BDF8; font-weight: bold;")
        lbl_fix = QLabel(suggested_fix)
        lbl_fix.setWordWrap(True)
        lbl_fix.setStyleSheet("color: #E2E8F0; background-color: #1E293B; padding: 10px; border-radius: 6px; border: 1px solid #334155;")
        layout.addWidget(lbl_fix_header)
        layout.addWidget(lbl_fix)

        self.raw_trace = raw_trace

        # Action Buttons
        btn_box = QHBoxLayout()
        btn_copy = QPushButton("📋 Copy Error Details")
        btn_copy.clicked.connect(self._copy_error)

        btn_dismiss = QPushButton("OK")
        btn_dismiss.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold; padding: 6px 16px;")
        btn_dismiss.clicked.connect(self.accept)

        btn_box.addWidget(btn_copy)
        btn_box.addStretch()
        btn_box.addWidget(btn_dismiss)
        layout.addLayout(btn_box)

    def _copy_error(self):
        text = f"Problem: {self.windowTitle()}\nTrace:\n{self.raw_trace}"
        QApplication.clipboard().setText(text)
        app_logger.info("Copied error details to clipboard")
