import time
import psutil
import torch
from PySide6.QtCore import QThread, Signal
from src.utils.logger import app_logger

class SystemMonitorWorker(QThread):
    """
    Background thread periodically polling CPU, RAM, GPU, VRAM, and Disk usage telemetry.
    """
    metrics_updated = Signal(dict)

    def __init__(self, interval_sec: float = 1.0):
        super().__init__()
        self.interval_sec = interval_sec
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        while self._running:
            try:
                cpu_percent = psutil.cpu_percent(interval=None)
                ram_info = psutil.virtual_memory()
                ram_percent = ram_info.percent
                ram_used_gb = round(ram_info.used / (1024 ** 3), 2)
                ram_total_gb = round(ram_info.total / (1024 ** 3), 2)

                disk_info = psutil.disk_usage('/')
                disk_percent = disk_info.percent

                gpu_name = "N/A"
                gpu_percent = 0.0
                vram_used_mb = 0
                vram_total_mb = 0

                if torch.cuda.is_available():
                    try:
                        gpu_name = torch.cuda.get_device_name(0)
                        vram_used_mb = int(torch.cuda.memory_allocated(0) / (1024 ** 2))
                        vram_total_mb = int(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2))
                        gpu_percent = round((vram_used_mb / max(1, vram_total_mb)) * 100.0, 1)
                    except Exception:
                        pass

                metrics = {
                    "cpu_percent": cpu_percent,
                    "ram_percent": ram_percent,
                    "ram_used_gb": ram_used_gb,
                    "ram_total_gb": ram_total_gb,
                    "disk_percent": disk_percent,
                    "gpu_name": gpu_name,
                    "gpu_percent": gpu_percent,
                    "vram_used_mb": vram_used_mb,
                    "vram_total_mb": vram_total_mb
                }
                self.metrics_updated.emit(metrics)
            except Exception as e:
                app_logger.warning(f"Error reading system metrics: {e}")

            time.sleep(self.interval_sec)
