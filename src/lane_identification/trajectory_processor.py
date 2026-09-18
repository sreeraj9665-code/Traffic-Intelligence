import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from src.utils.logger import app_logger


# Passenger car classes retained for lane mapping calculations
CAR_CLASSES_CLEAN = {
    "hatchback", "sedan", "suv", "muv", "car", "van", "passengercar", "automobile"
}


@dataclass
class RawTrackTrajectory:
    """Represents a raw trajectory reconstructed for a specific track ID."""
    track_id: int
    class_name: str
    points: List[Tuple[float, float]]  # [(x, y), ...] bounding-box center points
    bboxes: List[List[float]]          # [[x1, y1, x2, y2], ...] full bounding boxes per frame
    frame_indices: List[int]           # Frame numbers corresponding to each point
    confidences: List[float]           # Detection confidence at each point
    timestamps: List[float] = field(default_factory=list)


@dataclass
class QualifiedTrack:
    """
    Represents a qualifying track whose bounding-box spatial occupancy
    will be used for lane identification.
    """
    track_id: int
    class_name: str
    bboxes: List[List[float]]       # [[x1, y1, x2, y2], ...] all bounding boxes across all frames
    center_points: List[Tuple[float, float]]  # Center points for each bbox
    frame_indices: List[int]
    confidences: List[float]
    total_distance: float           # Cumulative arc-length of center-point trail
    net_distance: float             # Straight-line start-to-end distance
    duration_frames: int
    average_confidence: float


class TrajectoryProcessor:
    """
    Processes raw track histories into qualified tracks for lane discovery.
    Retains only passenger car vehicle types (Hatchback, Sedan, SUV, MUV, Car, Van).
    Applies track quality filtering (min points, min duration, min distance, min confidence, max gap).
    Outputs QualifiedTrack objects that retain full bounding-box information
    for downstream spatial occupancy accumulation.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.min_track_duration_frames = int(cfg.get("min_track_duration_frames", 15))
        self.min_trajectory_points = int(cfg.get("min_trajectory_points", 10))
        self.min_trajectory_distance_px = float(cfg.get("min_trajectory_distance_px", 50.0))
        self.min_avg_confidence = float(cfg.get("min_avg_confidence", 0.35))
        self.max_gapped_frames = int(cfg.get("max_gapped_frames", 10))
        self.cars_only = bool(cfg.get("cars_only", True))

        # Diagnostic counters for reporting
        self.stats = {
            "total_tracks": 0,
            "qualified_tracks": 0,
            "rejected_non_car_classes": 0,
            "rejected_short_duration": 0,
            "rejected_few_points": 0,
            "rejected_short_distance": 0,
            "rejected_low_confidence": 0,
            "rejected_excessive_gap": 0,
        }

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0

    def extract_from_detection_logs(self, detection_logs: List[Dict[str, Any]]) -> Dict[int, RawTrackTrajectory]:
        """
        Groups raw detections by track_id and extracts center points AND full bounding boxes.
        Input log format: [{"frame_index": int, "track_id": int, "class_name": str,
                           "confidence": float, "box": [x1, y1, x2, y2]}, ...]
        """
        tracks: Dict[int, Dict[str, Any]] = {}

        for d in detection_logs:
            tid = d.get("track_id")
            if tid is None:
                continue

            box = d.get("box", [])
            if len(box) < 4:
                continue

            # Bounding-box center coordinate Pt = ((x1 + x2)/2, (y1 + y2)/2)
            bc_x = float(box[0] + box[2]) / 2.0
            bc_y = float(box[1] + box[3]) / 2.0

            if tid not in tracks:
                tracks[tid] = {
                    "class_name": d.get("class_name", "Car"),
                    "points": [],
                    "bboxes": [],
                    "frame_indices": [],
                    "confidences": [],
                    "timestamps": [],
                    "class_votes": {}
                }

            c_name = d.get("class_name", "Car")
            tracks[tid]["class_votes"][c_name] = tracks[tid]["class_votes"].get(c_name, 0) + 1
            tracks[tid]["points"].append((bc_x, bc_y))
            tracks[tid]["bboxes"].append([float(box[0]), float(box[1]), float(box[2]), float(box[3])])
            tracks[tid]["frame_indices"].append(int(d.get("frame_index", 0)))
            tracks[tid]["confidences"].append(float(d.get("confidence", 0.0)))
            if "timestamp" in d:
                tracks[tid]["timestamps"].append(float(d["timestamp"]))

        raw_tracks: Dict[int, RawTrackTrajectory] = {}
        for tid, data in tracks.items():
            # Consensus class by majority vote
            best_class = max(data["class_votes"], key=data["class_votes"].get)
            raw_tracks[tid] = RawTrackTrajectory(
                track_id=tid,
                class_name=best_class,
                points=data["points"],
                bboxes=data["bboxes"],
                frame_indices=data["frame_indices"],
                confidences=data["confidences"],
                timestamps=data["timestamps"]
            )

        return raw_tracks

    def process(self, raw_tracks: Dict[int, RawTrackTrajectory]) -> Tuple[List[QualifiedTrack], Dict[str, Any]]:
        """
        Filters raw tracks using qualification criteria and returns QualifiedTrack objects
        that retain full bounding-box data for spatial occupancy accumulation.
        Returns:
            (qualified_tracks, diagnostics_dict)
        """
        self.reset_stats()
        self.stats["total_tracks"] = len(raw_tracks)

        # Use ALL vehicle classes for lane discovery
        selected_pool: List[RawTrackTrajectory] = list(raw_tracks.values())

        qualified: List[QualifiedTrack] = []

        for t in selected_pool:
            # Retain only passenger car vehicle types for lane mapping
            if self.cars_only:
                cls_clean = t.class_name.lower().strip().replace(" ", "").replace("-", "").replace("_", "")
                if cls_clean not in CAR_CLASSES_CLEAN:
                    self.stats["rejected_non_car_classes"] += 1
                    continue

            num_pts = len(t.points)
            if num_pts < self.min_trajectory_points:
                self.stats["rejected_few_points"] += 1
                continue

            duration = t.frame_indices[-1] - t.frame_indices[0] + 1
            if duration < self.min_track_duration_frames:
                self.stats["rejected_short_duration"] += 1
                continue

            avg_conf = float(np.mean(t.confidences)) if t.confidences else 0.0
            if avg_conf < self.min_avg_confidence:
                self.stats["rejected_low_confidence"] += 1
                continue

            # Check maximum gap between consecutive frame detections
            gaps = [t.frame_indices[i] - t.frame_indices[i - 1] for i in range(1, num_pts)]
            if gaps and max(gaps) > self.max_gapped_frames:
                self.stats["rejected_excessive_gap"] += 1
                continue

            # Compute cumulative arc distance and net displacement from center points
            pts_arr = np.array(t.points, dtype=np.float32)
            diffs = np.diff(pts_arr, axis=0)
            step_dists = np.hypot(diffs[:, 0], diffs[:, 1])
            total_dist = float(np.sum(step_dists))
            net_dist = float(np.hypot(pts_arr[-1, 0] - pts_arr[0, 0], pts_arr[-1, 1] - pts_arr[0, 1]))

            if total_dist < self.min_trajectory_distance_px or net_dist < (self.min_trajectory_distance_px * 0.7):
                self.stats["rejected_short_distance"] += 1
                continue

            qualified.append(QualifiedTrack(
                track_id=t.track_id,
                class_name=t.class_name,
                bboxes=t.bboxes,
                center_points=t.points,
                frame_indices=t.frame_indices,
                confidences=t.confidences,
                total_distance=total_dist,
                net_distance=net_dist,
                duration_frames=duration,
                average_confidence=avg_conf
            ))

        self.stats["qualified_tracks"] = len(qualified)
        return qualified, dict(self.stats)

    def process_all_classes(self, raw_tracks: Dict[int, RawTrackTrajectory]) -> List[QualifiedTrack]:
        """
        Qualifies all raw tracks across ALL vehicle classes without applying the cars_only filter.
        Used to generate categorized heatmaps (e.g. only bikes, only heavy vehicles, only LCVs, etc.).
        """
        qualified: List[QualifiedTrack] = []
        for t in raw_tracks.values():
            num_pts = len(t.points)
            if num_pts < self.min_trajectory_points:
                continue

            duration = t.frame_indices[-1] - t.frame_indices[0] + 1
            if duration < self.min_track_duration_frames:
                continue

            avg_conf = float(np.mean(t.confidences)) if t.confidences else 0.0
            if avg_conf < self.min_avg_confidence:
                continue

            gaps = [t.frame_indices[i] - t.frame_indices[i - 1] for i in range(1, num_pts)]
            if gaps and max(gaps) > self.max_gapped_frames:
                continue

            pts_arr = np.array(t.points, dtype=np.float32)
            diffs = np.diff(pts_arr, axis=0)
            step_dists = np.hypot(diffs[:, 0], diffs[:, 1])
            total_dist = float(np.sum(step_dists))
            net_dist = float(np.hypot(pts_arr[-1, 0] - pts_arr[0, 0], pts_arr[-1, 1] - pts_arr[0, 1]))

            if total_dist < self.min_trajectory_distance_px or net_dist < (self.min_trajectory_distance_px * 0.7):
                continue

            qualified.append(QualifiedTrack(
                track_id=t.track_id,
                class_name=t.class_name,
                bboxes=t.bboxes,
                center_points=t.points,
                frame_indices=t.frame_indices,
                confidences=t.confidences,
                total_distance=total_dist,
                net_distance=net_dist,
                duration_frames=duration,
                average_confidence=avg_conf
            ))
        return qualified
