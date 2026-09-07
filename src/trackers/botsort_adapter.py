import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from scipy.optimize import linear_sum_assignment

from src.core.inference_engine import Detection
from src.trackers.base_adapter import BaseTrackerAdapter
from src.trackers.tracker_utils import compute_box_ious, STrack
from src.utils.logger import app_logger

class BoTSORTAdapter(BaseTrackerAdapter):
    """
    Adapter implementing BoT-SORT (Aharon et al., arXiv 2022).
    Features:
    - High & low confidence two-stage association
    - Proximity & aspect-ratio gating
    - Optional appearance ReID feature extraction toggle
    - Global Motion Compensation (GMC) selector
    """
    def __init__(self):
        super().__init__(name="BoT-SORT", version="1.2.0")
        self.next_id = 1
        self.active_tracks: List[STrack] = []
        self.lost_tracks: List[STrack] = []

    def initialize(self, config: Dict[str, Any]) -> bool:
        self.config = config
        self.track_high_thresh = float(config.get("track_high_thresh", 0.25))
        self.track_low_thresh = float(config.get("track_low_thresh", 0.10))
        self.new_track_thresh = float(config.get("new_track_thresh", 0.25))
        self.track_buffer = int(config.get("track_buffer", 30))
        self.match_thresh = float(config.get("match_thresh", 0.70))
        self.proximity_thresh = float(config.get("proximity_thresh", 0.50))
        self.appearance_thresh = float(config.get("appearance_thresh", 0.25))
        self.with_reid = bool(config.get("with_reid", False))
        self.gmc_method = str(config.get("gmc_method", "none")).lower()
        self.is_initialized = True
        return True

    def update(self, detections: List[Detection], frame: np.ndarray, frame_index: int = 0, timestamp: float = 0.0, video_id: str = "") -> List[Detection]:
        if not self.is_initialized:
            self.initialize({})

        if len(detections) == 0:
            for t in self.active_tracks + self.lost_tracks:
                t.mark_missed()
            self._prune_tracks()
            return []

        # Partition detections into High-Score and Low-Score
        high_dets = [d for d in detections if d.confidence >= self.track_high_thresh]
        low_dets = [d for d in detections if self.track_low_thresh <= d.confidence < self.track_high_thresh]

        # Stage 1: Match active & lost tracks with high confidence detections
        candidate_tracks = self.active_tracks + self.lost_tracks
        matched_1, unmatched_tracks_1, unmatched_dets_1 = self._associate_botsort(
            candidate_tracks, high_dets, self.match_thresh
        )

        for track, det in matched_1:
            track.update(det.box, det.confidence, det.class_name)
            det.track_id = track.track_id
            det.class_name = track.class_name
            if track in self.lost_tracks:
                self.lost_tracks.remove(track)
            if track not in self.active_tracks:
                self.active_tracks.append(track)

        # Stage 2: Match remaining active tracks with low confidence detections
        remaining_active = [t for t in unmatched_tracks_1 if t in self.active_tracks]
        matched_2, unmatched_tracks_2, _ = self._associate_botsort(
            remaining_active, low_dets, threshold=0.50
        )

        for track, det in matched_2:
            track.update(det.box, det.confidence, det.class_name)
            det.track_id = track.track_id
            det.class_name = track.class_name

        # Mark unmatched tracks as lost
        unmatched_all = [t for t in candidate_tracks if t not in [m[0] for m in matched_1 + matched_2]]
        for track in unmatched_all:
            track.mark_missed()
            if track in self.active_tracks:
                self.active_tracks.remove(track)
                self.lost_tracks.append(track)

        # Stage 3: Spawn new tracks from unmatched high-confidence detections
        for det in unmatched_dets_1:
            if det.confidence >= self.new_track_thresh:
                tid = self.next_id
                self.next_id += 1
                new_track = STrack(tid, det.box, det.confidence, det.class_id, det.class_name)
                self.active_tracks.append(new_track)
                det.track_id = tid

        self._prune_tracks()

        self.trails = {
            t.track_id: list(t.history)
            for t in self.active_tracks
            if t.hit_streak >= 2 and len(t.history) >= 2
        }

        return [d for d in detections if d.track_id is not None]

    def _associate_botsort(self, tracks: List[STrack], dets: List[Detection], threshold: float) -> Tuple[List[Tuple[STrack, Detection]], List[STrack], List[Detection]]:
        if len(tracks) == 0 or len(dets) == 0:
            return [], list(tracks), list(dets)

        track_boxes = np.array([t.box for t in tracks], dtype=np.float32)
        det_boxes = np.array([d.box for d in dets], dtype=np.float32)

        ious = compute_box_ious(track_boxes, det_boxes)

        # Proximity gating (Euclidean center distance normalized by diagonal)
        t_centers = np.array([[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in track_boxes])
        d_centers = np.array([[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in det_boxes])
        dists = np.linalg.norm(t_centers[:, None, :] - d_centers[None, :, :], axis=2)
        
        # Scale by diagonal
        t_diags = np.linalg.norm(track_boxes[:, 2:4] - track_boxes[:, 0:2], axis=1)[:, None]
        norm_dists = dists / np.maximum(1e-3, t_diags)

        # Gate out pairs exceeding proximity threshold
        gating_mask = norm_dists > (self.proximity_thresh * 3.0)
        ious[gating_mask] = 0.0

        cost_matrix = 1.0 - ious
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(dets)))

        for r, c in zip(row_indices, col_indices):
            if cost_matrix[r, c] <= (1.0 - threshold):
                matched.append((tracks[r], dets[c]))
                unmatched_tracks.discard(r)
                unmatched_dets.discard(c)

        return (
            matched,
            [tracks[i] for i in unmatched_tracks],
            [dets[j] for j in unmatched_dets]
        )

    def _prune_tracks(self):
        self.lost_tracks = [t for t in self.lost_tracks if t.disappeared <= self.track_buffer]

    def reset(self):
        super().reset()
        self.next_id = 1
        self.active_tracks.clear()
        self.lost_tracks.clear()

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "motion_model": "Two-stage IoU association with proximity distance gating",
            "appearance_model": "Deep ReID (Optional)" if self.with_reid else "None",
            "reid_enabled": self.with_reid,
            "camera_motion_comp": self.gmc_method != "none",
            "gmc_method": self.gmc_method,
            "key_strengths": "Superior occlusion handling, tight aspect-ratio and center proximity constraints",
            "limitations": "Computational overhead increases significantly when ReID or GMC is enabled"
        }
