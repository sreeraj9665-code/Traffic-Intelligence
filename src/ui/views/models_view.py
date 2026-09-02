from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QScrollArea, QFrame, QGridLayout, QProgressBar, QMessageBox)
from PySide6.QtCore import Qt, Signal, QThread
from src.utils.logger import app_logger

class ModelCard(QFrame):
    """
    Card widget representing an individual model checkpoint (YOLOv11, RT-DETRv2, DAMO-YOLO).
    Displays Model Name, Architecture, Checkpoint Size, Version, Speed, Description, Download status,
    and action buttons (Download, Delete, Verify, Repair, Switch Active Model).
    """
    model_action_requested = Signal(str, str)  # action ('download', 'delete', 'verify', 'switch'), model_id

    def __init__(self, model_info: dict, is_active: bool = False, parent=None):
        super().__init__(parent)
        self.model_info = model_info
        self.model_id = model_info["id"]

        self.setObjectName("ModelCard")
        border_color = "#0066FF" if is_active else "#334155"
        bg_color = "#1E293B" if not is_active else "#1E3A8A"

        self.setStyleSheet(f"""
            #ModelCard {{
                background-color: {bg_color};
                border: 2px solid {border_color};
                border-radius: 10px;
                padding: 16px;
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Header Row: Title & Active Badge
        h_top = QHBoxLayout()
        lbl_name = QLabel(model_info["name"])
        lbl_name.setStyleSheet("color: #F8FAFC; font-size: 16px; font-weight: bold;")
        h_top.addWidget(lbl_name)

        if is_active:
            lbl_active = QLabel(" ACTIVE MODEL ")
            lbl_active.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold; border-radius: 4px; padding: 2px 6px; font-size: 10px;")
            h_top.addWidget(lbl_active)
        h_top.addStretch()
        layout.addLayout(h_top)

        # Description
        lbl_desc = QLabel(model_info.get("description", ""))
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #94A3B8; font-size: 11px;")
        layout.addWidget(lbl_desc)

        # Specs Grid
        grid_specs = QGridLayout()
        grid_specs.setSpacing(6)

        lbl_arch = QLabel(f"Architecture: {model_info.get('architecture')}")
        lbl_size = QLabel(f"Size: {model_info.get('size_mb')} MB")
        lbl_speed = QLabel(f"Speed: {model_info.get('inference_speed')}")
        lbl_status = QLabel(f"Status: {model_info.get('download_status')}")

        spec_style = "color: #CBD5E1; font-size: 11px;"
        lbl_arch.setStyleSheet(spec_style)
        lbl_size.setStyleSheet(spec_style)
        lbl_speed.setStyleSheet(spec_style)
        
        status_color = "#4ADE80" if model_info.get("downloaded") else "#F59E0B"
        lbl_status.setStyleSheet(f"color: {status_color}; font-size: 11px; font-weight: bold;")

        grid_specs.addWidget(lbl_arch, 0, 0)
        grid_specs.addWidget(lbl_size, 0, 1)
        grid_specs.addWidget(lbl_speed, 1, 0)
        grid_specs.addWidget(lbl_status, 1, 1)
        layout.addLayout(grid_specs)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Action Buttons Row
        btn_layout = QHBoxLayout()

        if not model_info.get("downloaded"):
            btn_dl = QPushButton("📥 Download Checkpoint")
            btn_dl.setStyleSheet("background-color: #0066FF; color: white; font-weight: bold;")
            btn_dl.clicked.connect(lambda: self.model_action_requested.emit("download", self.model_id))
            btn_layout.addWidget(btn_dl)
        else:
            btn_switch = QPushButton("✔ Switch Active")
            btn_switch.setEnabled(not is_active)
            btn_switch.setStyleSheet("background-color: #059669; color: white; font-weight: bold;")
            btn_switch.clicked.connect(lambda: self.model_action_requested.emit("switch", self.model_id))

            btn_verify = QPushButton("🔍 Verify")
            btn_verify.clicked.connect(lambda: self.model_action_requested.emit("verify", self.model_id))

            btn_del = QPushButton("🗑 Delete")
            btn_del.setStyleSheet("background-color: #DC2626; color: white;")
            btn_del.clicked.connect(lambda: self.model_action_requested.emit("delete", self.model_id))

            btn_layout.addWidget(btn_switch)
            btn_layout.addWidget(btn_verify)
            btn_layout.addWidget(btn_del)

        layout.addLayout(btn_layout)

class ModelDownloadWorker(QThread):
    progress = Signal(float)
    finished = Signal(bool, str)

    def __init__(self, model_manager, model_id, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.model_id = model_id

    def run(self):
        def on_progress(pct):
            self.progress.emit(pct)

        success = self.model_manager.download_model(self.model_id, progress_callback=on_progress)
        self.finished.emit(success, self.model_id)

class ModelsView(QWidget):
    """
    Model Management Hub View. Automatically lists UVH-26 repository models,
    handles asynchronous download/delete/verify/update actions, and switches active model.
    """
    active_model_changed = Signal(str)

    def __init__(self, model_manager, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.active_workers = {}

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)

        # Header Title Banner
        h_box = QHBoxLayout()
        lbl_title = QLabel("UVH-26 Model Repository Hub")
        lbl_title.setStyleSheet("color: #F8FAFC; font-size: 20px; font-weight: bold;")
        h_box.addWidget(lbl_title)

        btn_refresh = QPushButton("🔄 Refresh HF Repository")
        btn_refresh.clicked.connect(self.refresh_cards)
        h_box.addWidget(btn_refresh)
        main_layout.addLayout(h_box)

        # Scroll Area for Model Cards
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background-color: transparent; }")

        self.card_container = QWidget()
        self.grid_cards = QGridLayout(self.card_container)
        self.grid_cards.setSpacing(16)
        scroll.setWidget(self.card_container)

        main_layout.addWidget(scroll)
        self.cards_map = {}
        self.refresh_cards()

    def refresh_cards(self):
        # Clear existing cards
        for i in reversed(range(self.grid_cards.count())):
            widget = self.grid_cards.itemAt(i).widget()
            if widget:
                widget.deleteLater()

        self.cards_map.clear()
        models = self.model_manager.refresh_model_registry()
        active_id = self.model_manager.active_model_id

        for idx, m_info in enumerate(models):
            is_act = (m_info["id"] == active_id)
            card = ModelCard(m_info, is_active=is_act)
            card.model_action_requested.connect(self._handle_model_action)
            self.cards_map[m_info["id"]] = card
            row = idx // 2
            col = idx % 2
            self.grid_cards.addWidget(card, row, col)

    def _handle_model_action(self, action: str, model_id: str):
        if action == "download":
            card = self.cards_map.get(model_id)
            if card:
                card.progress_bar.setVisible(True)
                card.progress_bar.setValue(0)

            worker = ModelDownloadWorker(self.model_manager, model_id)
            self.active_workers[model_id] = worker

            def on_prog(pct):
                if card:
                    card.progress_bar.setValue(int(pct))

            def on_done(success, m_id):
                if card:
                    card.progress_bar.setVisible(False)
                if success:
                    QMessageBox.information(self, "Download Complete", f"Successfully downloaded checkpoint for {m_id}.")
                else:
                    QMessageBox.warning(self, "Download Failed", f"Failed to download checkpoint for {m_id}.")
                self.active_workers.pop(m_id, None)
                self.refresh_cards()

            worker.progress.connect(on_prog)
            worker.finished.connect(on_done)
            worker.start()

        elif action == "delete":
            self.model_manager.delete_model(model_id)
            self.refresh_cards()
        elif action == "verify":
            ok, msg = self.model_manager.verify_model(model_id)
            QMessageBox.information(self, "Model Verification", f"Model {model_id}: {msg}")
        elif action == "switch":
            self.model_manager.set_active_model(model_id)
            self.refresh_cards()
            self.active_model_changed.emit(model_id)

