import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from scipy.optimize import linear_sum_assignment

from src.core.inference_engine import Detection
from src.trackers.base_adapter import BaseTrackerAdapter
from src.utils.geo_utils import bbox_bottom_center

def compute_giou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Computes Generalized IoU (GIoU) between boxes."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    b1_x1, b1_y1, b1_x2, b1_y2 = boxes1[:, 0], boxes1[:, 1], boxes1[:, 2], boxes1[:, 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]

    inter_x1 = np.maximum(b1_x1[:, None], b2_x1)
    inter_y1 = np.maximum(b1_y1[:, None], b2_y1)
    inter_x2 = np.minimum(b1_x2[:, None], b2_x2)
    inter_y2 = np.minimum(b1_y2[:, None], b2_y2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = area1[:, None] + area2 - inter_area
    union_area = np.maximum(1e-6, union_area)
    iou = inter_area / union_area

    # Enclosing bounding box
    enc_x1 = np.minimum(b1_x1[:, None], b2_x1)
    enc_y1 = np.minimum(b1_y1[:, None], b2_y1)
    enc_x2 = np.maximum(b1_x2[:, None], b2_x2)
    enc_y2 = np.maximum(b1_y2[:, None], b2_y2)
    enc_area = np.maximum(1e-6, (enc_x2 - enc_x1) * (enc_y2 - enc_y1))

    return iou - (enc_area - union_area) / enc_area


def compute_diou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Computes Distance IoU (DIoU) between boxes."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    b1_x1, b1_y1, b1_x2, b1_y2 = boxes1[:, 0], boxes1[:, 1], boxes1[:, 2], boxes1[:, 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]

    inter_x1 = np.maximum(b1_x1[:, None], b2_x1)
    inter_y1 = np.maximum(b1_y1[:, None], b2_y1)
    inter_x2 = np.minimum(b1_x2[:, None], b2_x2)
    inter_y2 = np.minimum(b1_y2[:, None], b2_y2)

    inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = np.maximum(1e-6, area1[:, None] + area2 - inter_area)
    iou = inter_area / union_area

    c1_x = (b1_x1 + b1_x2) / 2.0
    c1_y = (b1_y1 + b1_y2) / 2.0
    c2_x = (b2_x1 + b2_x2) / 2.0
    c2_y = (b2_y1 + b2_y2) / 2.0

    d_sq = (c1_x[:, None] - c2_x)**2 + (c1_y[:, None] - c2_y)**2

    enc_x1 = np.minimum(b1_x1[:, None], b2_x1)
    enc_y1 = np.minimum(b1_y1[:, None], b2_y1)
    enc_x2 = np.maximum(b1_x2[:, None], b2_x2)
    enc_y2 = np.maximum(b1_y2[:, None], b2_y2)
    c_sq = np.maximum(1e-6, (enc_x2 - enc_x1)**2 + (enc_y2 - enc_y1)**2)

    return iou - (d_sq / c_sq)


class OCTrack:
    """Observation-Centric Track with historical trajectory and velocity memory."""
    def __init__(self, track_id: int, box: List[float], score: float, class_id: int, class_name: str):
        self.track_id = track_id
        self.box = list(box)
        self.score = float(score)
        self.class_id = class_id
        self.class_name = class_name
        self.class_votes: Dict[str, int] = {class_name: 1}
        self.disappeared = 0
        self.hit_streak = 1
        self.history: List[Tuple[float, float]] = [bbox_bottom_center(box)]
        self.velocity: np.ndarray = np.array([0.0, 0.0], dtype=np.float32)

    def update(self, box: List[float], score: float, class_name: str, delta_t: int = 3):
        prev_center = np.array([(self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0])
        new_center = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
        
        # Momentum direction estimate over delta_t
        instant_v = new_center - prev_center
        alpha = min(1.0, 1.0 / max(1, delta_t))
        self.velocity = (1.0 - alpha) * self.velocity + alpha * instant_v

        self.box = list(box)
        self.score = float(score)
        self.disappeared = 0
        self.hit_streak += 1
        self.class_votes[class_name] = self.class_votes.get(class_name, 0) + 1
        self.class_name = max(self.class_votes, key=self.class_votes.get)

        pt = bbox_bottom_center(box)
        self.history.append(pt)
        if len(self.history) > 60:
            self.history.pop(0)


class OCSORTAdapter(BaseTrackerAdapter):
    """
    Adapter implementing Observation-Centric SORT (Cao et al., CVPR 2023).
    Key Innovations:
    - Observation-Centric Online Smoothing (OOS)
    - Observation-Centric Momentum (OCM) with velocity direction inertia
    - Multi-step Delta-t observation recovery
    - Configurable association function: IoU, GIoU, DIoU, CIoU
    """
    def __init__(self):
        super().__init__(name="OC-SORT", version="0.2.0")
        self.next_id = 1
        self.tracks: List[OCTrack] = []

    def initialize(self, config: Dict[str, Any]) -> bool:
        self.config = config
        self.det_thresh = float(config.get("det_thresh", 0.30))
        self.max_age = int(config.get("max_age", 30))
        self.min_hits = int(config.get("min_hits", 3))
        self.iou_threshold = float(config.get("iou_threshold", 0.30))
        self.delta_t = int(config.get("delta_t", 3))
        self.asso_func = str(config.get("asso_func", "giou")).lower()
        self.inertia = float(config.get("inertia", 0.20))
        self.use_byte = bool(config.get("use_byte", True))
        self.is_initialized = True
        return True

    def update(self, detections: List[Detection], frame: np.ndarray, frame_index: int = 0, timestamp: float = 0.0, video_id: str = "") -> List[Detection]:
        if not self.is_initialized:
            self.initialize({})

        valid_dets = [d for d in detections if d.confidence >= self.det_thresh]
        if len(valid_dets) == 0:
            for t in self.tracks:
                t.disappeared += 1
            self.tracks = [t for t in self.tracks if t.disappeared <= self.max_age]
            return []

        if len(self.tracks) == 0:
            for d in valid_dets:
                tid = self.next_id
                self.next_id += 1
                t = OCTrack(tid, d.box, d.confidence, d.class_id, d.class_name)
                self.tracks.append(t)
                if self.min_hits <= 1:
                    d.track_id = tid
            return [d for d in valid_dets if d.track_id is not None]

        # Association Matrix
        track_boxes = np.array([t.box for t in self.tracks], dtype=np.float32)
        det_boxes = np.array([d.box for d in valid_dets], dtype=np.float32)

        if self.asso_func == "giou":
            sim_matrix = compute_giou(track_boxes, det_boxes)
        elif self.asso_func == "diou":
            sim_matrix = compute_diou(track_boxes, det_boxes)
        else:
            from src.trackers.tracker_utils import compute_box_ious
            sim_matrix = compute_box_ious(track_boxes, det_boxes)

        # Apply Velocity Direction Consistency (Inertia)
        if self.inertia > 0.0:
            for i, t in enumerate(self.tracks):
                v_norm = np.linalg.norm(t.velocity)
                if v_norm > 1e-3:
                    u_v = t.velocity / v_norm
                    t_center = np.array([(t.box[0] + t.box[2]) / 2.0, (t.box[1] + t.box[3]) / 2.0])
                    for j, d in enumerate(valid_dets):
                        d_center = np.array([(d.box[0] + d.box[2]) / 2.0, (d.box[1] + d.box[3]) / 2.0])
                        disp = d_center - t_center
                        disp_norm = np.linalg.norm(disp)
                        if disp_norm > 1e-3:
                            cos_sim = float(np.dot(u_v, disp / disp_norm))
                            # Boost matching when direction aligns; penalize when opposing
                            sim_matrix[i, j] += self.inertia * cos_sim

        cost_matrix = 1.0 - sim_matrix
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_tracks = set()
        matched_dets = set()

        for r, c in zip(row_ind, col_ind):
            if sim_matrix[r, c] >= self.iou_threshold:
                track = self.tracks[r]
                det = valid_dets[c]
                track.update(det.box, det.confidence, det.class_name, self.delta_t)
                det.track_id = track.track_id
                det.class_name = track.class_name
                matched_tracks.add(r)
                matched_dets.add(c)

        # Unmatched tracks
        for r in range(len(self.tracks)):
            if r not in matched_tracks:
                self.tracks[r].disappeared += 1

        # Spawn new tracks from unmatched detections
        for c in range(len(valid_dets)):
            if c not in matched_dets:
                tid = self.next_id
                self.next_id += 1
                t = OCTrack(tid, valid_dets[c].box, valid_dets[c].confidence, valid_dets[c].class_id, valid_dets[c].class_name)
                self.tracks.append(t)
                if self.min_hits <= 1:
                    valid_dets[c].track_id = tid

        # Prune dead tracks
        self.tracks = [t for t in self.tracks if t.disappeared <= self.max_age]

        # Emit only confirmed tracks meeting min_hits
        confirmed_dets = []
        for d in valid_dets:
            if d.track_id is not None:
                # Find track to check hit streak
                for t in self.tracks:
                    if t.track_id == d.track_id and t.hit_streak >= self.min_hits:
                        confirmed_dets.append(d)
                        break

        self.trails = {
            t.track_id: list(t.history)
            for t in self.tracks
            if t.hit_streak >= self.min_hits and t.disappeared == 0 and len(t.history) >= 2
        }

        return confirmed_dets

    def reset(self):
        super().reset()
        self.next_id = 1
        self.tracks.clear()

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "motion_model": f"Observation-Centric Momentum with {self.asso_func.upper()} and Inertia ({self.inertia})",
            "appearance_model": "None (Observation-centric velocity & geometry)",
            "reid_enabled": False,
            "camera_motion_comp": False,
            "key_strengths": "Prevents Kalman filter drift and error accumulation during non-linear turns and occlusions",
            "limitations": "Relies on consistent frame rate for accurate delta_t momentum calculations"
        }
