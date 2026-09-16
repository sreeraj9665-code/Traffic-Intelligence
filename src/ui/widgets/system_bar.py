from PySide6.QtWidgets import QStatusBar, QLabel, QWidget, QHBoxLayout, QFrame
from PySide6.QtCore import Qt

class SystemStatusBar(QStatusBar):
    """
    Commercial status bar containing live hardware resource gauges:
    - GPU Core Utilization (%)
    - VRAM Used / Total (MB)
    - GPU Temperature (°C)
    - Real-time Power Draw & Dynamically Detected Power Limit (W / W)
    - CPU %, RAM %, Inference FPS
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
        self.lbl_temp = QLabel("Temp: -- °C")
        self.lbl_power = QLabel("Power: -- / -- W")
        self.lbl_cpu = QLabel("CPU: --%")
        self.lbl_ram = QLabel("RAM: --%")
        self.lbl_fps = QLabel("FPS: 0.0")

        self.normal_style = "color: #CBD5E1; font-weight: bold; background-color: #1E293B; padding: 2px 8px; border-radius: 4px;"
        self.warning_style = "color: #FEF08A; font-weight: bold; background-color: #854D0E; padding: 2px 8px; border-radius: 4px;"
        self.critical_style = "color: #FEE2E2; font-weight: bold; background-color: #991B1B; padding: 2px 8px; border-radius: 4px;"

        self.lbl_gpu.setStyleSheet(self.normal_style)
        self.lbl_vram.setStyleSheet(self.normal_style)
        self.lbl_temp.setStyleSheet(self.normal_style)
        self.lbl_power.setStyleSheet(self.normal_style)
        self.lbl_cpu.setStyleSheet(self.normal_style)
        self.lbl_ram.setStyleSheet(self.normal_style)
        self.lbl_fps.setStyleSheet("color: #4ADE80; font-weight: bold; background-color: #1E293B; padding: 2px 8px; border-radius: 4px;")

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(4, 2, 8, 2)
        layout.setSpacing(8)

        layout.addWidget(self.lbl_model_status)
        layout.addWidget(self.lbl_gpu)
        layout.addWidget(self.lbl_vram)
        layout.addWidget(self.lbl_temp)
        layout.addWidget(self.lbl_power)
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
        temp_c = metrics.get("gpu_temp_c")
        power_w = metrics.get("gpu_power_w")
        power_limit_w = metrics.get("gpu_power_limit_w")

        self.lbl_cpu.setText(f"CPU: {cpu:.1f}%")
        self.lbl_ram.setText(f"RAM: {ram:.1f}%")
        self.lbl_gpu.setText(f"GPU: {gpu:.1f}%")

        if vram_t > 0:
            self.lbl_vram.setText(f"VRAM: {vram_u}/{vram_t} MB")
            # Highlight VRAM if > 90% full
            if (vram_u / max(1, vram_t)) > 0.90:
                self.lbl_vram.setStyleSheet(self.warning_style)
            else:
                self.lbl_vram.setStyleSheet(self.normal_style)
        else:
            self.lbl_vram.setText("VRAM: N/A")
            self.lbl_vram.setStyleSheet(self.normal_style)

        # Temperature display & visual status handling
        if temp_c is not None:
            self.lbl_temp.setText(f"Temp: {temp_c:.0f} °C")
            if temp_c >= 87.0:  # NVIDIA target temperature specification threshold
                self.lbl_temp.setStyleSheet(self.critical_style)
            elif temp_c >= 80.0:  # High load warning
                self.lbl_temp.setStyleSheet(self.warning_style)
            else:
                self.lbl_temp.setStyleSheet(self.normal_style)
        else:
            self.lbl_temp.setText("Temp: N/A")
            self.lbl_temp.setStyleSheet(self.normal_style)

        # Power draw & dynamic limit display
        if power_w is not None:
            if power_limit_w is not None and power_limit_w > 0:
                self.lbl_power.setText(f"Power: {power_w:.1f} W / {power_limit_w:.0f} W")
                if power_w >= (0.95 * power_limit_w):
                    self.lbl_power.setStyleSheet(self.warning_style)
                else:
                    self.lbl_power.setStyleSheet(self.normal_style)
            else:
                self.lbl_power.setText(f"Power: {power_w:.1f} W / N/A")
                self.lbl_power.setStyleSheet(self.normal_style)
        else:
            self.lbl_power.setText("Power: N/A")
            self.lbl_power.setStyleSheet(self.normal_style)

    def update_fps(self, fps: float):
        self.lbl_fps.setText(f"FPS: {fps:.1f}")
