import sys
import subprocess
import importlib.util
from typing import Dict, Any, Tuple
from src.utils.logger import app_logger

class TrackerDependencyManager:
    """
    Manages dependency inspection and explicit user-driven installation
    for external tracking libraries as required by Section 3.
    Strictly guarantees:
    - NO silent package installations during video processing.
    - Transparent reporting of module availability.
    - Graceful degradation if a tracker's dependencies are missing.
    """

    @staticmethod
    def is_package_available(package_name: str) -> bool:
        """
        Checks if a Python package or module is importable without loading large models.
        """
        try:
            return importlib.util.find_spec(package_name) is not None
        except (ModuleNotFoundError, ValueError, AttributeError):
            return False

    @classmethod
    def check_tracker_status(cls, tracker_name: str) -> Tuple[bool, str, str]:
        """
        Returns (is_installed, status_label, details_or_missing_pkg)
        """
        if tracker_name == "Custom Tracker":
            return True, "Installed", "Built-in pure-Python tracking engine"

        elif tracker_name == "BoT-SORT":
            if cls.is_package_available("ultralytics") or cls.is_package_available("boxmot"):
                return True, "Installed", "Available via Ultralytics / BoxMOT"
            return False, "Not Installed", "Requires: ultralytics or boxmot"

        elif tracker_name == "OC-SORT":
            if cls.is_package_available("boxmot") or cls.is_package_available("ocsort") or cls.is_package_available("scipy"):
                return True, "Installed", "Available (Native Kalman/IoU & BoxMOT)"
            return False, "Not Installed", "Requires: boxmot or scipy/filterpy"

        elif tracker_name == "TrackTrack":
            if cls.is_package_available("boxmot") or cls.is_package_available("torch"):
                return True, "Installed", "Available (PyTorch velocity guidance)"
            return False, "Not Installed", "Requires: PyTorch and scipy"

        elif tracker_name == "BoostTrack++":
            if cls.is_package_available("boxmot") or cls.is_package_available("scipy"):
                return True, "Installed", "Available (BoostTrack core)"
            return False, "Not Installed", "Requires: boxmot or scipy"

        return False, "Unknown", "Unrecognized tracker identifier"

    @classmethod
    def get_all_statuses(cls) -> Dict[str, Dict[str, Any]]:
        """
        Returns status dictionary for all 5 trackers.
        """
        trackers = ["Custom Tracker", "BoT-SORT", "OC-SORT", "TrackTrack", "BoostTrack++"]
        res = {}
        for t in trackers:
            installed, status, msg = cls.check_tracker_status(t)
            res[t] = {
                "installed": installed,
                "status": status,
                "details": msg
            }
        return res

    @staticmethod
    def install_dependencies_for(tracker_name: str) -> subprocess.Popen:
        """
        Launches an explicit pip install process in the current Python environment
        for the specified tracker dependencies. Never called implicitly during processing.
        """
        pkg_map = {
            "BoT-SORT": ["lap>=0.5.12", "ultralytics>=8.0.0", "scipy>=1.10.0"],
            "OC-SORT": ["scipy>=1.10.0", "filterpy>=1.4.5"],
            "TrackTrack": ["torch>=2.0.0", "scipy>=1.10.0"],
            "BoostTrack++": ["scipy>=1.10.0", "lap>=0.5.12"],
            "All": ["lap>=0.5.12", "scipy>=1.10.0", "supervision>=0.18.0", "ultralytics>=8.0.0", "filterpy>=1.4.5"]
        }
        packages = pkg_map.get(tracker_name, pkg_map["All"])
        cmd = [sys.executable, "-m", "pip", "install"] + packages
        app_logger.info(f"User requested explicit installation of {tracker_name} dependencies: {' '.join(cmd)}")
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        return process
