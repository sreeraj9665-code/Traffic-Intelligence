from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QCheckBox, QFileDialog, QGroupBox, QMessageBox)
from PySide6.QtCore import Qt
from src.managers.export_manager import ExportManager
from src.managers.report_generator import ReportGenerator

class ExportDialog(QDialog):
    """
    Export Options Dialog allowing user to select export formats:
    CSV Data Log, Formatted Excel Spreadsheet, JSON Data, Publication PDF Report,
    and Annotated Images/Videos.
    """
    def __init__(self, project_name: str, model_name: str, summary_metrics: dict, detections_log: list, default_dir: str = "", parent=None):
        super().__init__(parent)
        self.project_name = project_name
        self.model_name = model_name
        self.summary_metrics = summary_metrics
        self.detections_log = detections_log
        self.default_dir = default_dir

        self.setWindowTitle("Export Traffic Analysis Results")
        self.resize(420, 320)
        self.setStyleSheet("""
            QDialog {
                background-color: #0F172A;
                color: #F8FAFC;
                font-family: Segoe UI, sans-serif;
            }
            QGroupBox {
                color: #CBD5E1;
                font-weight: bold;
                border: 1px solid #334155;
                border-radius: 8px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        lbl_title = QLabel("Select Export Formats")
        lbl_title.setStyleSheet("color: #F8FAFC; font-size: 18px; font-weight: bold;")
        layout.addWidget(lbl_title)

        group = QGroupBox("Formats")
        g_layout = QVBoxLayout(group)

        self.chk_csv = QCheckBox("CSV Detection Log (*.csv)")
        self.chk_csv.setChecked(True)

        self.chk_excel = QCheckBox("Excel Multi-Sheet Summary (*.xlsx)")
        self.chk_excel.setChecked(True)

        self.chk_json = QCheckBox("JSON COCO/TrafficVision Format (*.json)")
        self.chk_json.setChecked(True)

        self.chk_pdf = QCheckBox("Unified PDF Report - detector classes + RBML profile, per line and per lane (*.pdf)")
        self.chk_pdf.setChecked(True)

        self.chk_rbml = QCheckBox("RBML machine-readable exports (*_RBML_summary.csv, *_RBML_data.json)")
        self.chk_rbml.setChecked(True)
        self.chk_rbml.setStyleSheet("color: #38BDF8; font-weight: bold;")

        g_layout.addWidget(self.chk_csv)
        g_layout.addWidget(self.chk_excel)
        g_layout.addWidget(self.chk_json)
        g_layout.addWidget(self.chk_pdf)
        g_layout.addWidget(self.chk_rbml)
        layout.addWidget(group)

        btn_box = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)

        btn_export = QPushButton("💾 Export Files...")
        btn_export.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold; padding: 8px 16px; border-radius: 6px;")
        btn_export.clicked.connect(self._run_export)

        btn_box.addWidget(btn_cancel)
        btn_box.addWidget(btn_export)
        layout.addLayout(btn_box)

    def _run_export(self):
        export_dir = QFileDialog.getExistingDirectory(self, "Select Export Directory", self.default_dir or "")
        if not export_dir:
            return

        base = self.project_name.lower().replace(" ", "_")

        if self.chk_csv.isChecked():
            ExportManager.export_csv(self.detections_log, f"{export_dir}/{base}_detections.csv")

        if self.chk_excel.isChecked():
            ExportManager.export_excel(self.summary_metrics, self.detections_log, f"{export_dir}/{base}_summary.xlsx")

        if self.chk_json.isChecked():
            ExportManager.export_json(self.summary_metrics, self.detections_log, f"{export_dir}/{base}_data.json")

        if self.chk_pdf.isChecked():
            ReportGenerator.generate_pdf_report(
                self.project_name, "Traffic Stream", self.model_name,
                self.summary_metrics, f"{export_dir}/{base}_report.pdf"
            )

        if self.chk_rbml.isChecked():
            # The RBML report is now a section of the unified PDF, so a separate
            # PDF is not written - it would be the same document under another
            # name. The RBML machine-readable exports still stand alone.
            ExportManager.export_rbml_csv(self.summary_metrics, f"{export_dir}/{base}_RBML_summary.csv")
            ExportManager.export_rbml_json(self.summary_metrics, f"{export_dir}/{base}_RBML_data.json")

        QMessageBox.information(self, "Export Complete", f"Successfully exported selected analysis files to {export_dir}")

        self.accept()
