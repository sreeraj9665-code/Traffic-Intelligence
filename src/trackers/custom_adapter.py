import numpy as np
from typing import List, Dict, Any, Tuple
from src.core.inference_engine import Detection
from src.core.tracker_engine import SimpleTracker
from src.trackers.base_adapter import BaseTrackerAdapter, TrackedObject
from src.utils.geo_utils import bbox_bottom_center

class CustomTrackerAdapter(BaseTrackerAdapter):
    """
    Adapter for the existing Custom Tracker (SimpleTracker).
    Preserves 100% of existing behavior and logic:
    - Centroid Euclidean matching with max_distance threshold
    - min_hits confirmation streak
    - max_disappeared frame deletion
    - Track-level majority voting for class stability
    """
    def __init__(self):
        super().__init__(name="Custom Tracker", version="1.0.0")
        self.tracker: SimpleTracker = None

    def initialize(self, config: Dict[str, Any]) -> bool:
        self.config = config
        max_dist = float(config.get("max_distance", 85.0))
        min_hits = int(config.get("min_hits", 2))
        max_disp = int(config.get("max_disappeared", 6))
        self.tracker = SimpleTracker(max_disappeared=max_disp, max_distance=max_dist, min_hits=min_hits)
        self.is_initialized = True
        return True

    def update(self, detections: List[Detection], frame: np.ndarray, frame_index: int = 0, timestamp: float = 0.0, video_id: str = "") -> List[Detection]:
        if not self.is_initialized or self.tracker is None:
            self.initialize({})

        # Process detections with internal SimpleTracker
        confirmed = self.tracker.update(detections)

        # Sync trails
        self.trails = {
            tid: pts for tid, pts in self.tracker.history.items()
            if self.tracker.hit_streak.get(tid, 0) >= self.tracker.min_hits
            and self.tracker.disappeared.get(tid, 0) == 0
        }
        return confirmed

    def reset(self):
        super().reset()
        if self.tracker:
            self.tracker.reset()

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "motion_model": "Euclidean bottom-center centroid displacement",
            "appearance_model": "None (spatial proximity only)",
            "reid_enabled": False,
            "camera_motion_comp": False,
            "key_strengths": "Ultra lightweight, zero GPU overhead, fast recovery on linear roads",
            "limitations": "Susceptible to ID jumps under complex occlusions or dense overlapping clusters"
        }
