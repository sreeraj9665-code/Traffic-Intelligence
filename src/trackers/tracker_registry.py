from typing import Dict, List, Type, Optional
from src.trackers.base_adapter import BaseTrackerAdapter
from src.trackers.custom_adapter import CustomTrackerAdapter
from src.trackers.botsort_adapter import BoTSORTAdapter
from src.trackers.ocsort_adapter import OCSORTAdapter
from src.trackers.tracktrack_adapter import TrackTrackAdapter
from src.trackers.boosttrack_adapter import BoostTrackAdapter
from src.trackers.tracker_config import TRACKER_CONFIG_SCHEMAS, get_default_tracker_config
from src.trackers.dependency_manager import TrackerDependencyManager

class TrackerRegistry:
    """
    Central registry and factory for tracking algorithms.
    """
    _ADAPTERS: Dict[str, Type[BaseTrackerAdapter]] = {
        "Custom Tracker": CustomTrackerAdapter,
        "BoT-SORT": BoTSORTAdapter,
        "OC-SORT": OCSORTAdapter,
        "TrackTrack": TrackTrackAdapter,
        "BoostTrack++": BoostTrackAdapter
    }

    @classmethod
    def get_supported_trackers(cls) -> List[str]:
        return list(cls._ADAPTERS.keys())

    @classmethod
    def create_adapter(cls, tracker_name: str, config: Optional[Dict] = None) -> BaseTrackerAdapter:
        adapter_cls = cls._ADAPTERS.get(tracker_name)
        if not adapter_cls:
            raise ValueError(f"Unknown tracker name: '{tracker_name}'. Supported: {cls.get_supported_trackers()}")
        adapter = adapter_cls()
        cfg = config if config is not None else get_default_tracker_config(tracker_name)
        adapter.initialize(cfg)
        return adapter

    @classmethod
    def get_schema(cls, tracker_name: str) -> Dict:
        return TRACKER_CONFIG_SCHEMAS.get(tracker_name, {})

    @classmethod
    def get_status(cls, tracker_name: str) -> Dict:
        return TrackerDependencyManager.check_tracker_status(tracker_name)
