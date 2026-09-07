import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from src.core.inference_engine import Detection
from src.utils.geo_utils import bbox_bottom_center
from src.utils.logger import app_logger

class SimpleTracker:
    """
    Centroid & IoU-based persistent tracking engine with strict lifecycle management:
    Candidate Track -> Confirmed Track -> Lost Track -> Deleted Track.
    Enforces:
    - n_init (min_hits=2) before track confirmation (candidate tracks never render or count)
    - max_disappeared=6 frames (fast deletion of lost tracks)
    - max_distance=85.0 px (tight matching radius preventing ID jumping)
    - Measured-only history (zero prediction points in trajectory)
    - Track-level majority voting for 100% class stability
    - Complete memory cleanup upon track deregistration
    """
    def __init__(self, max_disappeared: int = 6, max_distance: float = 85.0, min_hits: int = 2,
                 max_area: float = 250000.0, min_area: float = 0.0, enable_majority_voting: bool = True):
        self.next_object_id = 1
        self.objects: Dict[int, Tuple[float, float, float, float]] = {}  # id -> bbox
        self.disappeared: Dict[int, int] = {}  # id -> frame count
        self.hit_streak: Dict[int, int] = {}  # id -> consecutive frame hit count
        self.history: Dict[int, List[Tuple[float, float]]] = {}  # id -> list of measured bottom-center coords
        self.class_history: Dict[int, str] = {}  # id -> locked dominant class_name
        self.class_votes: Dict[int, Dict[str, int]] = {}  # id -> {class_name: vote_count}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_hits = min_hits
        self.max_area = max_area
        self.min_area = min_area
        self.enable_majority_voting = enable_majority_voting

    def configure(self, max_disappeared: Optional[int] = None, max_distance: Optional[float] = None,
                  min_hits: Optional[int] = None, max_area: Optional[float] = None,
                  min_area: Optional[float] = None, enable_majority_voting: Optional[bool] = None):
        """Dynamically reconfigures tracking and post-processing gating rules."""
        if max_disappeared is not None:
            self.max_disappeared = int(max_disappeared)
        if max_distance is not None:
            self.max_distance = float(max_distance)
        if min_hits is not None:
            self.min_hits = int(min_hits)
        if max_area is not None:
            self.max_area = float(max_area)
        if min_area is not None:
            self.min_area = float(min_area)
        if enable_majority_voting is not None:
            self.enable_majority_voting = bool(enable_majority_voting)

    def update(self, detections: List[Detection]) -> List[Detection]:
        # Step 1: Filter out bounding area based on configured min and max
        valid_detections = []
        for det in detections:
            w = max(0.0, det.box[2] - det.box[0])
            h = max(0.0, det.box[3] - det.box[1])
            area = w * h
            if self.min_area <= area <= self.max_area:
                valid_detections.append(det)
        detections = valid_detections


        if not detections:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)
            return []

        input_centroids = [bbox_bottom_center(det.box) for det in detections]

        if len(self.objects) == 0:
            for i, det in enumerate(detections):
                self._register(det.box, input_centroids[i], det.class_name, det)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = [bbox_bottom_center(self.objects[o_id]) for o_id in object_ids]

            D = np.zeros((len(object_centroids), len(input_centroids)), dtype=np.float32)
            for i, o_pt in enumerate(object_centroids):
                for j, i_pt in enumerate(input_centroids):
                    D[i, j] = np.hypot(o_pt[0] - i_pt[0], o_pt[1] - i_pt[1])

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                if D[row, col] > self.max_distance:
                    continue

                obj_id = object_ids[row]
                det = detections[col]
                self.objects[obj_id] = det.box
                self.disappeared[obj_id] = 0
                self.hit_streak[obj_id] = self.hit_streak.get(obj_id, 0) + 1
                
                # Track-level Majority Voting for Class Locking
                votes = self.class_votes.get(obj_id, {})
                votes[det.class_name] = votes.get(det.class_name, 0) + 1
                self.class_votes[obj_id] = votes
                dominant_class = max(votes, key=votes.get)
                self.class_history[obj_id] = dominant_class
                det.class_name = dominant_class

                # Confirm Track ID ONLY if hit_streak >= min_hits
                if self.hit_streak[obj_id] >= self.min_hits:
                    det.track_id = obj_id

                # Append ONLY measured detection centroid
                pt = input_centroids[col]
                if obj_id not in self.history:
                    self.history[obj_id] = []
                self.history[obj_id].append(pt)
                if len(self.history[obj_id]) > 50:
                    self.history[obj_id].pop(0)

                used_rows.add(row)
                used_cols.add(col)

            # Update unmatched existing tracks
            unused_rows = set(range(0, D.shape[0])) - used_rows
            for row in unused_rows:
                obj_id = object_ids[row]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)

            # Register new unassigned detections as candidate tracks
            unused_cols = set(range(0, D.shape[1])) - used_cols
            for col in unused_cols:
                det = detections[col]
                self._register(det.box, input_centroids[col], det.class_name, det)

        # Emit confirmed detections ONLY (candidate tracks det.track_id is None)
        confirmed_detections = []
        for det in detections:
            if det.track_id is not None:
                confirmed_detections.append(det)
        return confirmed_detections

    def _register(self, bbox: List[float], centroid: Tuple[float, float], class_name: str, det: Detection):
        obj_id = self.next_object_id
        self.objects[obj_id] = bbox
        self.disappeared[obj_id] = 0
        self.hit_streak[obj_id] = 1
        self.history[obj_id] = [centroid]  # Fresh new list instance
        self.class_votes[obj_id] = {class_name: 1}
        self.class_history[obj_id] = class_name
        
        if self.min_hits <= 1:
            det.track_id = obj_id
        else:
            det.track_id = None  # Candidate track has no track_id

        self.next_object_id += 1

    def _deregister(self, obj_id: int):
        self.objects.pop(obj_id, None)
        self.disappeared.pop(obj_id, None)
        self.hit_streak.pop(obj_id, None)
        self.history.pop(obj_id, None)
        self.class_history.pop(obj_id, None)
        self.class_votes.pop(obj_id, None)

    def reset(self):
        self.next_object_id = 1
        self.objects.clear()
        self.disappeared.clear()
        self.hit_streak.clear()
        self.history.clear()
        self.class_history.clear()
        self.class_votes.clear()


class TrackerEngine:
    """
    Unified Tracker Engine managing SimpleTracker lifecycle.
    Guarantees persistent object IDs and history trails across frames while strictly
    isolating candidate tracks and deleting lost track memory.
    """
    def __init__(self, max_disappeared: int = 6, max_distance: float = 85.0, min_hits: int = 2):
        self.tracker = SimpleTracker(max_disappeared=max_disappeared, max_distance=max_distance, min_hits=min_hits)
        self.debug_mode = False

    def update(self, detections: List[Detection]) -> List[Detection]:
        return self.tracker.update(detections)

    def get_trails(self, min_len: int = 2) -> Dict[int, List[Tuple[float, float]]]:
        """
        Returns measured trajectory lines for confirmed active tracks whose
        trajectory length is >= min_len (at least 2 measured detections for counting).
        Visual drawing delays yellow lines until 4 points accumulate in draw_detections.
        """
        valid_trails = {}
        for obj_id, pts in self.tracker.history.items():
            hit_count = self.tracker.hit_streak.get(obj_id, 0)
            disappeared_count = self.tracker.disappeared.get(obj_id, 0)
            if hit_count >= self.tracker.min_hits and disappeared_count == 0 and len(pts) >= min_len:
                valid_trails[obj_id] = pts
        return valid_trails


    def configure(self, max_disappeared: Optional[int] = None, max_distance: Optional[float] = None,
                  min_hits: Optional[int] = None, max_area: Optional[float] = None,
                  min_area: Optional[float] = None, enable_majority_voting: Optional[bool] = None):
        self.tracker.configure(
            max_disappeared=max_disappeared,
            max_distance=max_distance,
            min_hits=min_hits,
            max_area=max_area,
            min_area=min_area,
            enable_majority_voting=enable_majority_voting
        )

    def reset(self):
        self.tracker.reset()




