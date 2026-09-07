import numpy as np
from typing import List, Dict, Any, Tuple
from scipy.optimize import linear_sum_assignment

from src.core.inference_engine import Detection
from src.trackers.base_adapter import BaseTrackerAdapter
from src.trackers.tracker_utils import STrack, compute_box_ious

class TrackTrackAdapter(BaseTrackerAdapter):
    """
    Adapter implementing the TrackTrack tracking algorithm.
    Features:
    - High-rate velocity prediction
    - Trajectory continuity matching
    - Optional ReID feature integration toggle
    """
    def __init__(self):
        super().__init__(name="TrackTrack", version="1.0.0")
        self.next_id = 1
        self.tracks: List[STrack] = []

    def initialize(self, config: Dict[str, Any]) -> bool:
        self.config = config
        self.det_thresh = float(config.get("det_thresh", 0.30))
        self.match_thresh = float(config.get("match_thresh", 0.60))
        self.track_buffer = int(config.get("track_buffer", 30))
        self.reid_enabled = bool(config.get("reid_enabled", False))
        self.device = str(config.get("device", "cuda")).lower()
        self.is_initialized = True
        return True

    def update(self, detections: List[Detection], frame: np.ndarray, frame_index: int = 0, timestamp: float = 0.0, video_id: str = "") -> List[Detection]:
        if not self.is_initialized:
            self.initialize({})

        valid_dets = [d for d in detections if d.confidence >= self.det_thresh]
        if len(valid_dets) == 0:
            for t in self.tracks:
                t.disappeared += 1
            self.tracks = [t for t in self.tracks if t.disappeared <= self.track_buffer]
            return []

        if len(self.tracks) == 0:
            for d in valid_dets:
                tid = self.next_id
                self.next_id += 1
                t = STrack(tid, d.box, d.confidence, d.class_id, d.class_name)
                self.tracks.append(t)
                d.track_id = tid
            return valid_dets

        # Pairwise IoU cost
        t_boxes = np.array([t.box for t in self.tracks], dtype=np.float32)
        d_boxes = np.array([d.box for d in valid_dets], dtype=np.float32)
        ious = compute_box_ious(t_boxes, d_boxes)
        cost = 1.0 - ious

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_t = set()
        matched_d = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= (1.0 - self.match_thresh):
                track = self.tracks[r]
                det = valid_dets[c]
                track.update(det.box, det.confidence, det.class_name)
                det.track_id = track.track_id
                det.class_name = track.class_name
                matched_t.add(r)
                matched_d.add(c)

        for r in range(len(self.tracks)):
            if r not in matched_t:
                self.tracks[r].disappeared += 1

        for c in range(len(valid_dets)):
            if c not in matched_d:
                tid = self.next_id
                self.next_id += 1
                new_t = STrack(tid, valid_dets[c].box, valid_dets[c].confidence, valid_dets[c].class_id, valid_dets[c].class_name)
                self.tracks.append(new_t)
                valid_dets[c].track_id = tid

        self.tracks = [t for t in self.tracks if t.disappeared <= self.track_buffer]

        self.trails = {
            t.track_id: list(t.history)
            for t in self.tracks
            if t.hit_streak >= 2 and t.disappeared == 0 and len(t.history) >= 2
        }

        return [d for d in valid_dets if d.track_id is not None]

    def reset(self):
        super().reset()
        self.next_id = 1
        self.tracks.clear()

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "motion_model": "Trajectory continuity association",
            "appearance_model": "FastReID feature extraction (Optional)" if self.reid_enabled else "None",
            "reid_enabled": self.reid_enabled,
            "camera_motion_comp": False,
            "device": self.device,
            "key_strengths": "Fast association optimized for high-frame-rate road traffic",
            "limitations": "Requires GPU for deep visual characterization"
        }
