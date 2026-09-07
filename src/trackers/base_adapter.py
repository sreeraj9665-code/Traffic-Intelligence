import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Any, Optional
from src.core.inference_engine import Detection

@dataclass
class TrackedObject:
    """
    Standard normalized track output schema across ALL tracking algorithms.
    As required by Section 5 of the Benchmark Specification:
    If a field is unsupported by a specific tracker, store None rather than inventing data.
    """
    video_id: str
    tracker_name: str
    frame_index: int
    timestamp: float
    track_id: Optional[int]
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    center_x: float
    center_y: float
    area: float
    velocity_x: Optional[float] = None
    velocity_y: Optional[float] = None
    direction: Optional[str] = None
    lane: Optional[str] = None
    counted: bool = False
    counting_line_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseTrackerAdapter(ABC):
    """
    Common tracker interface required by Section 4.
    Every tracker (Custom, BoT-SORT, OC-SORT, TrackTrack, BoostTrack++)
    implements this identical interface so the rest of the application remains modular.
    """
    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.config: Dict[str, Any] = {}
        self.is_initialized: bool = False
        self.trails: Dict[int, List[Tuple[float, float]]] = {}  # track_id -> [(cx, cy), ...]

    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> bool:
        """
        Initializes tracker internal state with user-specified configuration.
        """
        pass

    @abstractmethod
    def update(self, detections: List[Detection], frame: np.ndarray, frame_index: int = 0, timestamp: float = 0.0, video_id: str = "") -> List[Detection]:
        """
        Processes precomputed common detections for a frame.
        Updates internal tracker states and returns standard Detection instances
        with assigned track_id and locked class_name.
        """
        pass

    def get_tracks(self) -> List[Any]:
        """
        Returns active confirmed tracks for the current frame.
        """
        return []

    def get_trails(self, min_len: int = 2) -> Dict[int, List[Tuple[float, float]]]:
        """
        Returns trajectory history of measured bottom-center coordinates
        for confirmed active tracks.
        """
        return {tid: pts for tid, pts in self.trails.items() if len(pts) >= min_len}

    @abstractmethod
    def reset(self):
        """
        Clears all active tracks, memory buffers, and ID states.
        """
        self.trails.clear()

    def release(self):
        """
        Releases any underlying GPU or C++ tracker resources.
        """
        self.reset()

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """
        Returns tracker metadata, version, feature support, and documentation summary.
        """
        pass
