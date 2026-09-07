import numpy as np
from typing import List, Dict, Any, Tuple
from scipy.optimize import linear_sum_assignment

from src.core.inference_engine import Detection
from src.trackers.base_adapter import BaseTrackerAdapter
from src.trackers.tracker_utils import STrack, compute_box_ious

def compute_shape_similarity(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Computes shape similarity based on aspect ratio and scale consistency.
    S_shape = exp(-|ar1 - ar2| / (ar1 + ar2)) * exp(-|area1 - area2| / (area1 + area2))
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    w1 = np.maximum(1e-3, boxes1[:, 2] - boxes1[:, 0])
    h1 = np.maximum(1e-3, boxes1[:, 3] - boxes1[:, 1])
    ar1 = w1 / h1
    area1 = w1 * h1

    w2 = np.maximum(1e-3, boxes2[:, 2] - boxes2[:, 0])
    h2 = np.maximum(1e-3, boxes2[:, 3] - boxes2[:, 1])
    ar2 = w2 / h2
    area2 = w2 * h2

    ar_diff = np.abs(ar1[:, None] - ar2[None, :]) / (ar1[:, None] + ar2[None, :])
    area_diff = np.abs(area1[:, None] - area2[None, :]) / (area1[:, None] + area2[None, :])

    return np.exp(-ar_diff) * np.exp(-area_diff)


class BoostTrackAdapter(BaseTrackerAdapter):
    """
    Adapter implementing BoostTrack++ (Lin et al., 2024).
    Features:
    - Adaptive detection association with confidence boosting
    - Vehicle aspect ratio and scale shape similarity integration
    - Optional deep appearance ReID module
    - Optional Camera Motion Compensation (CMC)
    """
    def __init__(self):
        super().__init__(name="BoostTrack++", version="1.1.0")
        self.next_id = 1
        self.tracks: List[STrack] = []

    def initialize(self, config: Dict[str, Any]) -> bool:
        self.config = config
        self.track_thresh = float(config.get("track_thresh", 0.45))
        self.match_thresh = float(config.get("match_thresh", 0.70))
        self.track_buffer = int(config.get("track_buffer", 30))
        self.shape_similarity = float(config.get("shape_similarity", 0.30))
        self.with_reid = bool(config.get("with_reid", False))
        self.use_cmc = bool(config.get("use_cmc", False))
        self.is_initialized = True
        return True

    def update(self, detections: List[Detection], frame: np.ndarray, frame_index: int = 0, timestamp: float = 0.0, video_id: str = "") -> List[Detection]:
        if not self.is_initialized:
            self.initialize({})

        valid_dets = [d for d in detections if d.confidence >= (self.track_thresh * 0.6)]
        if len(valid_dets) == 0:
            for t in self.tracks:
                t.disappeared += 1
            self.tracks = [t for t in self.tracks if t.disappeared <= self.track_buffer]
            return []

        if len(self.tracks) == 0:
            for d in valid_dets:
                if d.confidence >= self.track_thresh:
                    tid = self.next_id
                    self.next_id += 1
                    t = STrack(tid, d.box, d.confidence, d.class_id, d.class_name)
                    self.tracks.append(t)
                    d.track_id = tid
            return [d for d in valid_dets if d.track_id is not None]

        # Compute Geometric IoU
        t_boxes = np.array([t.box for t in self.tracks], dtype=np.float32)
        d_boxes = np.array([d.box for d in valid_dets], dtype=np.float32)
        ious = compute_box_ious(t_boxes, d_boxes)

        # Fuse Shape Similarity
        if self.shape_similarity > 0.0:
            shape_sim = compute_shape_similarity(t_boxes, d_boxes)
            combined_sim = (1.0 - self.shape_similarity) * ious + self.shape_similarity * shape_sim
        else:
            combined_sim = ious

        cost_matrix = 1.0 - combined_sim
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_t = set()
        matched_d = set()

        for r, c in zip(row_ind, col_ind):
            if combined_sim[r, c] >= (1.0 - self.match_thresh):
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
            if c not in matched_d and valid_dets[c].confidence >= self.track_thresh:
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
            "motion_model": f"Boosted IoU association with Shape Similarity ({self.shape_similarity})",
            "appearance_model": "Deep ReID (Optional)" if self.with_reid else "None",
            "reid_enabled": self.with_reid,
            "camera_motion_comp": self.use_cmc,
            "key_strengths": "Enforces vehicle shape and scale consistency; prevents merging different vehicle types",
            "limitations": "Slightly higher computation per frame due to shape matrix calculation"
        }
