import time
import psutil
import torch
from typing import Optional
from PySide6.QtCore import QThread, Signal
from src.utils.logger import app_logger

# Try importing pynvml for real-time NVIDIA telemetry
_NVML_AVAILABLE = False
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_AVAILABLE = True
except Exception as _e:
    _NVML_AVAILABLE = False
    app_logger.info(f"NVML telemetry not available on startup: {_e}")


class SystemMonitorWorker(QThread):
    """
    Background thread periodically polling CPU, RAM, Disk, and NVIDIA GPU telemetry:
    - GPU Core Compute Utilization (%)
    - VRAM Used & Total (MB)
    - GPU Temperature (°C)
    - GPU Real-time Power Draw (W)
    - Dynamically detected GPU Power Limit (W)
    """
    metrics_updated = Signal(dict)

    def __init__(self, interval_sec: float = 1.0):
        super().__init__()
        self.interval_sec = interval_sec
        self._running = True
        self._nvml_initialized = _NVML_AVAILABLE
        self._nvml_handle = None
        self._logged_telemetry_error = False

        if self._nvml_initialized:
            try:
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception as ex:
                self._nvml_initialized = False
                app_logger.warning(f"Failed to get NVML handle for GPU index 0: {ex}")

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
                gpu_temp_c: Optional[float] = None
                gpu_power_w: Optional[float] = None
                gpu_power_limit_w: Optional[float] = None

                # 1. Attempt hardware-level NVML telemetry
                if self._nvml_initialized and self._nvml_handle:
                    try:
                        gpu_name = pynvml.nvmlDeviceGetName(self._nvml_handle)
                        if isinstance(gpu_name, bytes):
                            gpu_name = gpu_name.decode("utf-8")

                        util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                        gpu_percent = float(util.gpu)

                        mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                        vram_used_mb = int(mem.used / (1024 ** 2))
                        vram_total_mb = int(mem.total / (1024 ** 2))

                        gpu_temp_c = float(pynvml.nvmlDeviceGetTemperature(self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU))
                        gpu_power_w = round(pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle) / 1000.0, 1)

                        # Dynamically query active or max power limit reported by the system
                        gpu_power_limit_w = self._query_nvml_power_limit(self._nvml_handle)
                    except Exception as nvml_err:
                        if not self._logged_telemetry_error:
                            app_logger.warning(f"NVML polling error, falling back to torch.cuda: {nvml_err}")
                            self._logged_telemetry_error = True

                # 2. Fallback to PyTorch CUDA if NVML didn't populate memory/name
                if vram_total_mb == 0 and torch.cuda.is_available():
                    try:
                        gpu_name = torch.cuda.get_device_name(0)
                        vram_used_mb = int(torch.cuda.memory_allocated(0) / (1024 ** 2))
                        vram_total_mb = int(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2))
                        gpu_percent = round((vram_used_mb / max(1, vram_total_mb)) * 100.0, 1)
                    except Exception as cuda_err:
                        if not self._logged_telemetry_error:
                            app_logger.warning(f"Torch CUDA telemetry error: {cuda_err}")
                            self._logged_telemetry_error = True

                metrics = {
                    "cpu_percent": cpu_percent,
                    "ram_percent": ram_percent,
                    "ram_used_gb": ram_used_gb,
                    "ram_total_gb": ram_total_gb,
                    "disk_percent": disk_percent,
                    "gpu_name": gpu_name,
                    "gpu_percent": gpu_percent,
                    "vram_used_mb": vram_used_mb,
                    "vram_total_mb": vram_total_mb,
                    "gpu_temp_c": gpu_temp_c,
                    "gpu_power_w": gpu_power_w,
                    "gpu_power_limit_w": gpu_power_limit_w
                }
                self.metrics_updated.emit(metrics)
            except Exception as e:
                app_logger.warning(f"Error reading system metrics: {e}")

            time.sleep(self.interval_sec)

    def _query_nvml_power_limit(self, handle) -> Optional[float]:
        """
        Dynamically queries the GPU power limit reported by NVIDIA drivers/system.
        Never hardcodes a generic model limit.
        """
        # Try Enforced Power Limit (the active TGP cap)
        try:
            val = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle)
            if val and val > 0:
                return round(val / 1000.0, 1)
        except Exception:
            pass

        # Try Management Limit Constraints (max hardware constraint)
        try:
            limits = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)
            if limits and len(limits) > 1 and limits[1] > 0:
                return round(limits[1] / 1000.0, 1)
        except Exception:
            pass

        # Try Default Power Limit
        try:
            val = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(handle)
            if val and val > 0:
                return round(val / 1000.0, 1)
        except Exception:
            pass

        # Try standard Power Management Limit
        try:
            val = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
            if val and val > 0:
                return round(val / 1000.0, 1)
        except Exception:
            pass

        return None
