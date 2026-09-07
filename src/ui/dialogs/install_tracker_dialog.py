from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTableWidget,
    QTableWidgetItem, QPushButton, QHeaderView, QTextEdit,
    QProgressBar, QMessageBox
)
from PySide6.QtCore import Qt, QTimer
from src.trackers.dependency_manager import TrackerDependencyManager

class InstallTrackerDialog(QDialog):
    """
    Tracker Dependency Management and Installation Dialog (Section 3).
    Displays real-time installation status of all 6 trackers and allows
    the user to explicitly install or repair required packages.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tracker Installation & Dependency Status")
        self.resize(750, 520)
        self.setStyleSheet("""
            QDialog { background-color: #0F172A; color: #F8FAFC; }
            QLabel { color: #CBD5E1; font-size: 12px; }
            QTableWidget {
                background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155;
                gridline-color: #475569;
            }
            QHeaderView::section {
                background-color: #0B1329; color: #94A3B8; font-weight: bold;
                padding: 6px; border: 1px solid #334155;
            }
            QTextEdit {
                background-color: #0B1329; color: #38BDF8; font-family: Consolas, monospace;
                font-size: 11px; border: 1px solid #334155;
            }
            QPushButton { border-radius: 4px; padding: 6px 14px; font-weight: bold; }
        """)

        self.install_process = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._read_install_output)

        self._build_ui()
        self._refresh_status_table()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        lbl_title = QLabel("📦 Tracker Installation & Runtime Status")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC;")
        layout.addWidget(lbl_title)

        lbl_desc = QLabel(
            "Inspect and repair the runtime dependencies required for each of the six tracking algorithms. "
            "Dependencies are never installed silently during video processing."
        )
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #94A3B8; font-size: 11px;")
        layout.addWidget(lbl_desc)

        # Status Table
        self.table = QTableWidget(6, 4)
        self.table.setHorizontalHeaderLabels(["Tracker Algorithm", "Status", "Details", "Action"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)

        # Output Log Console
        lbl_log = QLabel("Installation Progress Log:")
        layout.addWidget(lbl_log)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFixedHeight(140)
        layout.addWidget(self.txt_log)

        # Buttons
        btn_box = QHBoxLayout()
        btn_refresh = QPushButton("🔄 Refresh Status")
        btn_refresh.setStyleSheet("background-color: #334155; color: white;")
        btn_refresh.clicked.connect(self._refresh_status_table)

        btn_install_all = QPushButton("⚡ Install / Repair All Trackers")
        btn_install_all.setStyleSheet("background-color: #0284C7; color: white;")
        btn_install_all.clicked.connect(lambda: self._trigger_install("All"))

        btn_close = QPushButton("Close")
        btn_close.setStyleSheet("background-color: #475569; color: white;")
        btn_close.clicked.connect(self.accept)

        btn_box.addWidget(btn_refresh)
        btn_box.addWidget(btn_install_all)
        btn_box.addStretch()
        btn_box.addWidget(btn_close)
        layout.addLayout(btn_box)

    def _refresh_status_table(self):
        statuses = TrackerDependencyManager.get_all_statuses()
        trackers = list(statuses.keys())

        for row, t_name in enumerate(trackers):
            info = statuses[t_name]
            is_inst = info["installed"]

            # Name
            item_name = QTableWidgetItem(t_name)
            self.table.setItem(row, 0, item_name)

            # Status Tag
            status_text = "✅ Installed" if is_inst else "❌ Not Installed"
            item_status = QTableWidgetItem(status_text)
            item_status.setForeground(Qt.GlobalColor.green if is_inst else Qt.GlobalColor.red)
            self.table.setItem(row, 1, item_status)

            # Details
            item_det = QTableWidgetItem(info["details"])
            self.table.setItem(row, 2, item_det)

            # Action Button
            btn_act = QPushButton("Repair" if is_inst else "Install")
            btn_act.setStyleSheet("background-color: #0284C7; color: white; padding: 2px 8px; font-size: 11px;")
            btn_act.clicked.connect(lambda ch=False, name=t_name: self._trigger_install(name))
            self.table.setCellWidget(row, 3, btn_act)

    def _trigger_install(self, tracker_name: str):
        if self.install_process and self.install_process.poll() is None:
            QMessageBox.warning(self, "Installation in Progress", "An installation process is currently running.")
            return

        self.txt_log.append(f"\n>>> Starting installation for: {tracker_name} ...\n")
        self.install_process = TrackerDependencyManager.install_dependencies_for(tracker_name)
        self.timer.start(250)

    def _read_install_output(self):
        if not self.install_process:
            self.timer.stop()
            return

        line = self.install_process.stdout.readline()
        if line:
            self.txt_log.append(line.rstrip())
            self.txt_log.verticalScrollBar().setValue(self.txt_log.verticalScrollBar().maximum())

        if self.install_process.poll() is not None:
            # Process finished
            remaining = self.install_process.stdout.read()
            if remaining:
                self.txt_log.append(remaining)
            self.timer.stop()
            ret_code = self.install_process.returncode
            if ret_code == 0:
                self.txt_log.append("\n✅ Installation completed successfully!\n")
            else:
                self.txt_log.append(f"\n❌ Installation exited with error code {ret_code}.\n")
            self._refresh_status_table()
