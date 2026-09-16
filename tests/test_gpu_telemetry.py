import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.managers.system_monitor import SystemMonitorWorker

class TestGPUTelemetry(unittest.TestCase):
    def test_system_monitor_query(self):
        worker = SystemMonitorWorker(interval_sec=0.1)
        self.assertIsNotNone(worker)
        # Test NVML power limit query if handle available
        if worker._nvml_initialized and worker._nvml_handle:
            limit = worker._query_nvml_power_limit(worker._nvml_handle)
            # Should be a positive float or None, never negative
            if limit is not None:
                self.assertGreater(limit, 0.0)
                print(f"Dynamically detected GPU Power Limit: {limit} W")

if __name__ == "__main__":
    unittest.main()
