import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from src.lane_identification.corridor_detector import DetectedCorridor
from src.lane_identification.lane_geometry import LaneGeometry
from src.utils.logger import app_logger


@dataclass
class ValidatedLane:
    """Represents an officially validated and accepted traffic lane."""
    lane_id: int
    geometry: LaneGeometry
    confidence: float
    trajectory_count: int
    supporting_track_ids: List[int]
    status: str  # "ACCEPTED" or "REJECTED"
    validation_notes: List[str]
    mean_occupancy: float
    is_curved: bool


class LaneValidator:
    """
    Second-Stage Lane Validity Engine.
    Validates detected corridors against:
    - Support count threshold
    - Geometric plausibility (minimum area, minimum length)
    - Cross-lane separation / deduplication
    - Computes a multi-factor confidence score using occupancy-based metrics.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.min_lane_support = int(cfg.get("min_lane_support", 3))
        self.lane_confidence_thresh = float(cfg.get("lane_confidence_thresh", 0.50))
        self.lane_separation_thresh = float(cfg.get("lane_separation_thresh", 35.0))

    def validate_and_score(
        self,
        corridors: List[DetectedCorridor],
        geometries: List[LaneGeometry]
    ) -> Tuple[List[ValidatedLane], Dict[str, Any]]:
        """
        Runs validation checks on all detected corridors and their geometries.
        Performs cross-lane separation checks and deduplication.
        Returns:
            (validated_lanes, validation_diagnostics)
        """
        diagnostics = {
            "candidates_evaluated": len(corridors),
            "accepted_lanes": 0,
            "rejected_low_support": 0,
            "rejected_low_confidence": 0,
            "rejected_overlap_merged": 0,
            "rejected_unphysical": 0
        }

        if not corridors or not geometries:
            return [], diagnostics

        scored_candidates: List[ValidatedLane] = []

        for corridor, geom in zip(corridors, geometries):
            notes = []
            n_tracks = corridor.supporting_track_count

            # Check 1: Support count
            if n_tracks < self.min_lane_support:
                notes.append(f"Insufficient track support: {n_tracks} < {self.min_lane_support}")
                diagnostics["rejected_low_support"] += 1
                scored_candidates.append(ValidatedLane(
                    lane_id=corridor.corridor_id,
                    geometry=geom,
                    confidence=0.20,
                    trajectory_count=n_tracks,
                    supporting_track_ids=corridor.supporting_track_ids,
                    status="REJECTED",
                    validation_notes=notes,
                    mean_occupancy=corridor.mean_occupancy,
                    is_curved=corridor.is_curved
                ))
                continue

            # Check 2: Plausible length
            if geom.length_px < 50.0:
                notes.append(f"Centerline too short: {geom.length_px:.1f}px < 50px")
                diagnostics["rejected_unphysical"] += 1
                scored_candidates.append(ValidatedLane(
                    lane_id=corridor.corridor_id,
                    geometry=geom,
                    confidence=0.30,
                    trajectory_count=n_tracks,
                    supporting_track_ids=corridor.supporting_track_ids,
                    status="REJECTED",
                    validation_notes=notes,
                    mean_occupancy=corridor.mean_occupancy,
                    is_curved=corridor.is_curved
                ))
                continue

            # Multi-factor confidence calculation
            # Factor A: Support score (diminishing returns)
            s_support = float(min(1.0, np.log1p(n_tracks) / np.log1p(15.0)))

            # Factor B: Mean occupancy intensity (normalized by max possible)
            # Higher mean occupancy = more Track IDs consistently use this corridor
            max_possible_occ = max(1, corridor.max_occupancy)
            s_occupancy = float(min(1.0, corridor.mean_occupancy / max(1.0, max_possible_occ * 0.5)))

            # Factor C: Corridor area (larger, well-defined corridors score higher)
            s_area = float(min(1.0, np.log1p(corridor.pixel_area) / np.log1p(50000)))

            # Factor D: Geometric quality (length relative to frame dimension)
            frame_diag = np.hypot(
                float(geom.lane_boundary_left[0][0] if geom.lane_boundary_left else 1920),
                float(geom.lane_boundary_left[0][1] if geom.lane_boundary_left else 1080)
            )
            s_length = float(min(1.0, geom.length_px / max(100.0, frame_diag * 0.3)))

            # Combined confidence score [0.0 - 1.0]
            confidence = float(
                0.35 * s_support +
                0.30 * s_occupancy +
                0.20 * s_area +
                0.15 * s_length
            )
            confidence = round(max(0.0, min(1.0, confidence)), 3)

            if confidence < self.lane_confidence_thresh:
                notes.append(f"Confidence score {confidence} below threshold {self.lane_confidence_thresh}")
                diagnostics["rejected_low_confidence"] += 1
                status = "REJECTED"
            else:
                notes.append(f"Validated with confidence {confidence} (Support: {n_tracks})")
                status = "ACCEPTED"

            scored_candidates.append(ValidatedLane(
                lane_id=corridor.corridor_id,
                geometry=geom,
                confidence=confidence,
                trajectory_count=n_tracks,
                supporting_track_ids=corridor.supporting_track_ids,
                status=status,
                validation_notes=notes,
                mean_occupancy=corridor.mean_occupancy,
                is_curved=corridor.is_curved
            ))

        # Cross-lane deduplication
        accepted_candidates = [l for l in scored_candidates if l.status == "ACCEPTED"]
        pruned_accepted: List[ValidatedLane] = []

        accepted_candidates.sort(key=lambda l: l.confidence, reverse=True)

        for candidate in accepted_candidates:
            c_pts = np.array(candidate.geometry.centerline, dtype=np.float32)
            is_redundant = False

            for existing in pruned_accepted:
                e_pts = np.array(existing.geometry.centerline, dtype=np.float32)

                # Align lengths
                min_len = min(len(c_pts), len(e_pts))
                if min_len < 2:
                    continue

                diffs = c_pts[:min_len] - e_pts[:min_len]
                dists = np.hypot(diffs[:, 0], diffs[:, 1])
                mean_sep = float(np.mean(dists))

                if mean_sep < self.lane_separation_thresh:
                    is_redundant = True
                    candidate.status = "REJECTED"
                    candidate.validation_notes.append(
                        f"Redundant: merged into Lane {existing.lane_id} "
                        f"(mean separation {mean_sep:.1f}px < {self.lane_separation_thresh}px)"
                    )
                    diagnostics["rejected_overlap_merged"] += 1
                    break

            if not is_redundant:
                pruned_accepted.append(candidate)

        # Re-index accepted lanes sequentially
        for i, lane in enumerate(pruned_accepted, start=1):
            lane.lane_id = i
            lane.geometry.lane_id = i

        diagnostics["accepted_lanes"] = len(pruned_accepted)
        return pruned_accepted, diagnostics
