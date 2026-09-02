from PySide6.QtWidgets import QStatusBar, QLabel, QWidget, QHBoxLayout, QFrame
from PySide6.QtCore import Qt

class SystemStatusBar(QStatusBar):
    """
    Commercial status bar containing live hardware resource gauges
    (CPU %, RAM %, GPU %, VRAM MB, Disk %, Inference FPS).
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("""
            QStatusBar {
                background-color: #0F172A;
                border-top: 1px solid #1E293B;
                color: #94A3B8;
                font-size: 11px;
            }
        """)

        # Hardware gauge widgets
        self.lbl_model_status = QLabel("Model: YOLOv11-S (Ready)")
        self.lbl_model_status.setStyleSheet("color: #38BDF8; font-weight: bold; padding-right: 12px;")

        self.lbl_gpu = QLabel("GPU: --%")
        self.lbl_vram = QLabel("VRAM: -- / -- MB")
        self.lbl_cpu = QLabel("CPU: --%")
        self.lbl_ram = QLabel("RAM: --%")
        self.lbl_fps = QLabel("FPS: 0.0")

        gauge_style = "color: #CBD5E1; font-weight: bold; background-color: #1E293B; padding: 2px 8px; border-radius: 4px;"
        self.lbl_gpu.setStyleSheet(gauge_style)
        self.lbl_vram.setStyleSheet(gauge_style)
        self.lbl_cpu.setStyleSheet(gauge_style)
        self.lbl_ram.setStyleSheet(gauge_style)
        self.lbl_fps.setStyleSheet("color: #4ADE80; font-weight: bold; background-color: #1E293B; padding: 2px 8px; border-radius: 4px;")

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(4, 2, 8, 2)
        layout.setSpacing(8)

        layout.addWidget(self.lbl_model_status)
        layout.addWidget(self.lbl_gpu)
        layout.addWidget(self.lbl_vram)
        layout.addWidget(self.lbl_cpu)
        layout.addWidget(self.lbl_ram)
        layout.addWidget(self.lbl_fps)

        self.addPermanentWidget(container)

    def set_active_model_name(self, name: str):
        self.lbl_model_status.setText(f"Model: {name}")

    def update_metrics(self, metrics: dict):
        cpu = metrics.get("cpu_percent", 0)
        ram = metrics.get("ram_percent", 0)
        gpu = metrics.get("gpu_percent", 0)
        vram_u = metrics.get("vram_used_mb", 0)
        vram_t = metrics.get("vram_total_mb", 0)

        self.lbl_cpu.setText(f"CPU: {cpu:.1f}%")
        self.lbl_ram.setText(f"RAM: {ram:.1f}%")
        self.lbl_gpu.setText(f"GPU: {gpu:.1f}%")
        self.lbl_vram.setText(f"VRAM: {vram_u}/{vram_t} MB")

    def update_fps(self, fps: float):
        self.lbl_fps.setText(f"FPS: {fps:.1f}")
