import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from src.utils.geo_utils import bbox_bottom_center

def compute_box_ious(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Computes pairwise IoU between two lists of boxes [x1, y1, x2, y2].
    """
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

    return inter_area / union_area


class STrack:
    """Shared track state representation for Kalman-based association trackers."""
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

    def update(self, box: List[float], score: float, class_name: str):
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

    def mark_missed(self):
        self.disappeared += 1
