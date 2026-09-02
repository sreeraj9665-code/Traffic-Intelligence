import time
from typing import List, Dict, Tuple, Any, Optional
from collections import Counter
from src.core.inference_engine import Detection

class AnalyticsEngine:
    """
    Aggregates traffic detection metrics over time, generating statistics
    for real-time dashboard visualization, charts, search, and reports.
    """
    def __init__(self):
        self.total_frames_processed = 0
        self.start_time = time.time()
        self.detection_history: List[Dict[str, Any]] = []  # Log of frame detections
        self.class_counts: Dict[str, int] = {}
        self.unique_track_ids: set = set()
        self.track_class_votes: Dict[int, Counter] = {}
        self.confidence_sum = 0.0
        self.total_detections_count = 0
        self.fps_history: List[float] = []
        self.timeline_data: List[Dict[str, Any]] = []  # timestamp -> frame metrics

    def add_frame_results(self, frame_index: int, timestamp: float, detections: List[Detection], inference_time_ms: float):
        self.total_frames_processed += 1
        current_time = time.time()
        fps = 1000.0 / max(1.0, inference_time_ms)
        self.fps_history.append(fps)
        if len(self.fps_history) > 100:
            self.fps_history.pop(0)

        frame_class_counter = Counter()

        for det in detections:
            c_name = det.class_name
            self.class_counts[c_name] = self.class_counts.get(c_name, 0) + 1
            self.confidence_sum += det.confidence
            self.total_detections_count += 1
            frame_class_counter[c_name] += 1

            if det.track_id is not None:
                self.unique_track_ids.add(det.track_id)
                if det.track_id not in self.track_class_votes:
                    self.track_class_votes[det.track_id] = Counter()
                self.track_class_votes[det.track_id][c_name] += 1

            # Record detection in search history log
            self.detection_history.append({
                "frame_index": frame_index,
                "timestamp": timestamp,
                "track_id": det.track_id,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "box": det.box,
                "area": (det.box[2] - det.box[0]) * (det.box[3] - det.box[1])
            })

        # Record timeline data snapshot
        self.timeline_data.append({
            "frame_index": frame_index,
            "timestamp": timestamp,
            "count": len(detections),
            "fps": fps,
            "inference_time_ms": inference_time_ms,
            "per_class": dict(frame_class_counter)
        })

    def get_summary_metrics(self) -> Dict[str, Any]:
        avg_conf = (self.confidence_sum / self.total_detections_count * 100.0) if self.total_detections_count > 0 else 0.0
        avg_fps = (sum(self.fps_history) / len(self.fps_history)) if self.fps_history else 0.0
        elapsed_sec = time.time() - self.start_time

        # Calculate peak traffic period frame index
        peak_frame = 0
        max_count = 0
        for entry in self.timeline_data:
            if entry["count"] > max_count:
                max_count = entry["count"]
                peak_frame = entry["frame_index"]

        # Calculate unique vehicles per class by dominant vote
        unique_class_counts: Dict[str, int] = {}
        for track_id, votes in self.track_class_votes.items():
            dominant_class = votes.most_common(1)[0][0]
            unique_class_counts[dominant_class] = unique_class_counts.get(dominant_class, 0) + 1

        return {
            "total_frames": self.total_frames_processed,
            "elapsed_seconds": round(elapsed_sec, 2),
            "total_detections": self.total_detections_count,
            "total_unique_vehicles": len(self.unique_track_ids),
            "average_confidence": round(avg_conf, 1),
            "average_fps": round(avg_fps, 1),
            "class_counts": self.class_counts,
            "unique_vehicles_by_class": unique_class_counts,
            "peak_traffic_frame": peak_frame,
            "peak_traffic_count": max_count
        }

    def reset(self):
        self.total_frames_processed = 0
        self.start_time = time.time()
        self.detection_history.clear()
        self.class_counts.clear()
        self.unique_track_ids.clear()
        self.track_class_votes.clear()
        self.confidence_sum = 0.0
        self.fps_history.clear()
        self.timeline_data.clear()

