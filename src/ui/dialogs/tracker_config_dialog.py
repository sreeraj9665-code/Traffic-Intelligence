from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QCheckBox, QComboBox, QPushButton, QFormLayout, QScrollArea,
    QWidget, QGroupBox, QSpinBox, QDoubleSpinBox, QToolTip
)
from PySide6.QtCore import Qt
from typing import Dict, Any
from src.trackers.tracker_config import TRACKER_CONFIG_SCHEMAS

class TrackerConfigDialog(QDialog):
    """
    Dedicated Tracker Configuration Dialog conforming to Section 7:
    - Independent settings per tracker (no generic configuration)
    - Name, Current value, Default value, Valid range, Explanation,
      Recommended range, and Tooltip/help text.
    """
    def __init__(self, tracker_name: str, current_config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.tracker_name = tracker_name
        self.config = dict(current_config)
        self.schema = TRACKER_CONFIG_SCHEMAS.get(tracker_name, {})
        self.editors = {}

        self.setWindowTitle(f"Configure Tracker — {tracker_name}")
        self.resize(600, 520)
        self.setStyleSheet("""
            QDialog { background-color: #0F172A; color: #F8FAFC; }
            QLabel { color: #CBD5E1; font-size: 12px; }
            QGroupBox { font-weight: bold; color: #38BDF8; border: 1px solid #334155; margin-top: 10px; padding-top: 10px; }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #1E293B; color: #F8FAFC; border: 1px solid #475569;
                border-radius: 4px; padding: 4px 8px; font-size: 12px;
            }
            QPushButton { border-radius: 4px; padding: 6px 14px; font-weight: bold; }
        """)

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # Header Info
        lbl_title = QLabel(f"⚙ {self.schema.get('display_name', self.tracker_name)} Settings")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC;")
        layout.addWidget(lbl_title)

        lbl_desc = QLabel(self.schema.get("description", ""))
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #94A3B8; font-size: 11px;")
        layout.addWidget(lbl_desc)

        # Scrollable form of parameters
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        container = QWidget()
        form_layout = QVBoxLayout(container)
        form_layout.setSpacing(10)

        params = self.schema.get("parameters", {})
        for p_key, p_info in params.items():
            grp = QGroupBox(p_info.get("label", p_key))
            grp_layout = QVBoxLayout(grp)

            # Help & explanation text
            lbl_exp = QLabel(p_info.get("explanation", ""))
            lbl_exp.setWordWrap(True)
            lbl_exp.setStyleSheet("color: #94A3B8; font-size: 10.5px;")
            grp_layout.addWidget(lbl_exp)

            rec = p_info.get("recommended")
            if rec:
                lbl_rec = QLabel(f"Recommended Range: <b>{rec}</b>")
                lbl_rec.setStyleSheet("color: #10B981; font-size: 10.5px;")
                grp_layout.addWidget(lbl_rec)

            val = self.config.get(p_key, p_info.get("default"))
            p_type = p_info.get("type")

            ctrl_box = QHBoxLayout()

            if p_type == "float":
                rng = p_info.get("range", [0.0, 1.0])
                editor = QDoubleSpinBox()
                editor.setRange(rng[0], rng[1])
                editor.setSingleStep(0.05)
                editor.setDecimals(2)
                editor.setValue(float(val))
                editor.setToolTip(p_info.get("tooltip", ""))
                ctrl_box.addWidget(editor)
                self.editors[p_key] = ("float", editor)

            elif p_type == "int":
                rng = p_info.get("range", [1, 100])
                editor = QSpinBox()
                editor.setRange(rng[0], rng[1])
                editor.setValue(int(val))
                editor.setToolTip(p_info.get("tooltip", ""))
                ctrl_box.addWidget(editor)
                self.editors[p_key] = ("int", editor)

            elif p_type == "bool":
                editor = QCheckBox("Enable feature")
                editor.setChecked(bool(val))
                editor.setToolTip(p_info.get("tooltip", ""))
                ctrl_box.addWidget(editor)
                self.editors[p_key] = ("bool", editor)

            elif p_type == "choice":
                editor = QComboBox()
                opts = p_info.get("options", [])
                for opt in opts:
                    editor.addItem(opt)
                if str(val) in opts:
                    editor.setCurrentText(str(val))
                editor.setToolTip(p_info.get("tooltip", ""))
                ctrl_box.addWidget(editor)
                self.editors[p_key] = ("choice", editor)

            # Reset to default button
            def_val = p_info.get("default")
            btn_def = QPushButton(f"Default ({def_val})")
            btn_def.setStyleSheet("background-color: #334155; color: #CBD5E1; font-size: 10px; padding: 2px 6px;")
            btn_def.clicked.connect(lambda checked=False, k=p_key, dv=def_val: self._reset_field(k, dv))
            ctrl_box.addWidget(btn_def)
            ctrl_box.addStretch()

            grp_layout.addLayout(ctrl_box)
            form_layout.addWidget(grp)

        scroll.setWidget(container)
        layout.addWidget(scroll)

        # Action Buttons
        btn_box = QHBoxLayout()
        btn_reset_all = QPushButton("Reset All to Defaults")
        btn_reset_all.setStyleSheet("background-color: #475569; color: white;")
        btn_reset_all.clicked.connect(self._reset_all_defaults)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet("background-color: #334155; color: #CBD5E1;")
        btn_cancel.clicked.connect(self.reject)

        btn_save = QPushButton("Save Configuration")
        btn_save.setStyleSheet("background-color: #0284C7; color: white;")
        btn_save.clicked.connect(self._on_save)

        btn_box.addWidget(btn_reset_all)
        btn_box.addStretch()
        btn_box.addWidget(btn_cancel)
        btn_box.addWidget(btn_save)
        layout.addLayout(btn_box)

    def _reset_field(self, key: str, default_val: Any):
        if key in self.editors:
            etype, widget = self.editors[key]
            if etype in ["float", "int"]:
                widget.setValue(default_val)
            elif etype == "bool":
                widget.setChecked(bool(default_val))
            elif etype == "choice":
                widget.setCurrentText(str(default_val))

    def _reset_all_defaults(self):
        params = self.schema.get("parameters", {})
        for k, p_info in params.items():
            self._reset_field(k, p_info.get("default"))

    def _on_save(self):
        for k, (etype, widget) in self.editors.items():
            if etype == "float":
                self.config[k] = round(widget.value(), 2)
            elif etype == "int":
                self.config[k] = widget.value()
            elif etype == "bool":
                self.config[k] = widget.isChecked()
            elif etype == "choice":
                self.config[k] = widget.currentText()
        self.accept()

    def get_config(self) -> Dict[str, Any]:
        return self.config
