from PySide6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QLabel
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QColor

class MetricCard(QFrame):
    """
    Commercial dashboard stat metric card displaying title, primary value,
    unit badge, and secondary subtitle string.
    """
    def __init__(self, title: str, value: str = "0", subtitle: str = "", accent_color: str = "#0066FF", parent=None):
        super().__init__(parent)
        self.setObjectName("MetricCard")
        self.setStyleSheet(f"""
            #MetricCard {{
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 12px;
            }}
            #MetricCard:hover {{
                border: 1px solid {accent_color};
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(4)

        # Title Label
        self.lbl_title = QLabel(title.upper())
        self.lbl_title.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: bold; letter-spacing: 0.5px;")

        # Primary Value Label
        self.lbl_value = QLabel(value)
        self.lbl_value.setStyleSheet(f"color: {accent_color}; font-size: 24px; font-weight: bold;")

        # Subtitle Label
        self.lbl_subtitle = QLabel(subtitle)
        self.lbl_subtitle.setStyleSheet("color: #64748B; font-size: 11px;")

        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_value)
        layout.addWidget(self.lbl_subtitle)

    def set_value(self, value: str, subtitle: str = None):
        self.lbl_value.setText(value)
        if subtitle is not None:
            self.lbl_subtitle.setText(subtitle)
