import os
import sys
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QCheckBox, QComboBox, QLineEdit, QFileDialog, QMessageBox
)
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QFont, QTextCursor

from src.utils.logger import log_emitter, app_logger

class ConsoleLogDialog(QDialog):
    """
    Live Interactive Console & Terminal Debugger Window.
    Provides real-time streaming of application, tracker, and benchmark logs
    with color coding, auto-scrolling, level filtering, and search capabilities.
    """
    _instance = None

    @classmethod
    def get_instance(cls, parent=None):
        if cls._instance is None:
            cls._instance = cls(parent)
        return cls._instance

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🖥 TrafficVision AI — Live Debug Console")
        self.resize(850, 520)
        self.setMinimumSize(600, 350)
        self.setStyleSheet("""
            QDialog {
                background-color: #0B0F19;
                color: #F3F4F6;
                font-family: 'Segoe UI', sans-serif;
            }
            QGroupBox {
                border: 1px solid #1F2937;
                border-radius: 6px;
                margin-top: 6px;
            }
        """)

        self.auto_scroll = True
        self.current_filter_level = "ALL"
        self.search_query = ""

        self._build_ui()
        log_emitter.log_message.connect(self._append_log)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # Header Toolbar
        tb_layout = QHBoxLayout()

        lbl_title = QLabel("🖥 Terminal & Benchmark Log Stream")
        lbl_title.setStyleSheet("color: #38BDF8; font-size: 15px; font-weight: bold;")
        tb_layout.addWidget(lbl_title)

        tb_layout.addStretch()

        # Level Filter ComboBox
        lbl_filter = QLabel("Level:")
        lbl_filter.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        tb_layout.addWidget(lbl_filter)

        self.cbo_level = QComboBox()
        self.cbo_level.addItems(["ALL", "INFO", "WARNING", "ERROR", "DEBUG"])
        self.cbo_level.setStyleSheet("""
            QComboBox {
                background-color: #111827;
                color: #F3F4F6;
                border: 1px solid #374151;
                border-radius: 4px;
                padding: 4px 8px;
            }
        """)
        self.cbo_level.currentTextChanged.connect(self._on_filter_changed)
        tb_layout.addWidget(self.cbo_level)

        # Search LineEdit
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("🔍 Filter logs...")
        self.txt_search.setStyleSheet("""
            QLineEdit {
                background-color: #111827;
                color: #F3F4F6;
                border: 1px solid #374151;
                border-radius: 4px;
                padding: 4px 8px;
                width: 140px;
            }
        """)
        self.txt_search.textChanged.connect(self._on_search_changed)
        tb_layout.addWidget(self.txt_search)

        # Auto Scroll Checkbox
        self.chk_autoscroll = QCheckBox("Auto-scroll")
        self.chk_autoscroll.setChecked(True)
        self.chk_autoscroll.setStyleSheet("color: #D1D5DB; font-size: 12px;")
        self.chk_autoscroll.toggled.connect(self._on_autoscroll_toggled)
        tb_layout.addWidget(self.chk_autoscroll)

        layout.addLayout(tb_layout)

        # Console Text Display
        self.txt_console = QTextEdit()
        self.txt_console.setReadOnly(True)
        font = QFont("Consolas", 10)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.txt_console.setFont(font)
        self.txt_console.setStyleSheet("""
            QTextEdit {
                background-color: #030712;
                color: #38BDF8;
                border: 1px solid #1F2937;
                border-radius: 6px;
                padding: 10px;
                selection-background-color: #1E3A8A;
            }
        """)
        layout.addWidget(self.txt_console)

        # Bottom Action Bar
        action_layout = QHBoxLayout()

        btn_copy = QPushButton("📋 Copy Logs")
        btn_copy.setStyleSheet("""
            QPushButton {
                background-color: #1F2937;
                color: #F3F4F6;
                border: 1px solid #374151;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #374151;
            }
        """)
        btn_copy.clicked.connect(self._copy_logs)
        action_layout.addWidget(btn_copy)

        btn_save = QPushButton("💾 Save Log File...")
        btn_save.setStyleSheet("""
            QPushButton {
                background-color: #1F2937;
                color: #F3F4F6;
                border: 1px solid #374151;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #374151;
            }
        """)
        btn_save.clicked.connect(self._save_log_file)
        action_layout.addWidget(btn_save)

        btn_clear = QPushButton("🧹 Clear Console")
        btn_clear.setStyleSheet("""
            QPushButton {
                background-color: #7F1D1D;
                color: #FEE2E2;
                border: 1px solid #991B1B;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #991B1B;
            }
        """)
        btn_clear.clicked.connect(self._clear_console)
        action_layout.addWidget(btn_clear)

        action_layout.addStretch()

        btn_close = QPushButton("Close")
        btn_close.setStyleSheet("""
            QPushButton {
                background-color: #374151;
                color: #F3F4F6;
                border-radius: 4px;
                padding: 6px 14px;
            }
            QPushButton:hover {
                background-color: #4B5563;
            }
        """)
        btn_close.clicked.connect(self.hide)
        action_layout.addWidget(btn_close)

        layout.addLayout(action_layout)

    @Slot(str, str)
    def _append_log(self, message: str, level: str):
        level_upper = level.upper()

        if self.current_filter_level != "ALL" and self.current_filter_level != level_upper:
            return

        if self.search_query and self.search_query.lower() not in message.lower():
            return

        # HTML Color Formatting
        if "ERROR" in level_upper or "CRITICAL" in level_upper:
            color = "#F87171"  # Soft Red
        elif "WARN" in level_upper:
            color = "#FBBF24"  # Amber Yellow
        elif "DEBUG" in level_upper:
            color = "#9CA3AF"  # Gray
        elif "SUCCESS" in level_upper or "[OK]" in message:
            color = "#34D399"  # Emerald Green
        else:
            color = "#38BDF8"  # Cyan / Sky Blue

        escaped_msg = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        html_line = f"<div style='color: {color}; margin-bottom: 2px;'>{escaped_msg}</div>"

        self.txt_console.append(html_line)

        if self.auto_scroll:
            cursor = self.txt_console.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self.txt_console.setTextCursor(cursor)

    def _on_filter_changed(self, text: str):
        self.current_filter_level = text

    def _on_search_changed(self, text: str):
        self.search_query = text

    def _on_autoscroll_toggled(self, checked: bool):
        self.auto_scroll = checked

    def _copy_logs(self):
        plain_text = self.txt_console.toPlainText()
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(plain_text)
        QMessageBox.information(self, "Copied", "Console log copied to clipboard.")

    def _clear_console(self):
        self.txt_console.clear()

    def _save_log_file(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Console Log", "console_debug.log", "Log Files (*.log *.txt)")
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(self.txt_console.toPlainText())
                QMessageBox.information(self, "Saved", f"Console log saved to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save log file: {e}")
