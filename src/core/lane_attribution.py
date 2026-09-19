"""
Attribute counted crossings to lanes.

Lane discovery is post-hoc: LaneDetector runs after the video loop, over the
completed detections log, so no lane exists while counting happens. This module
performs the join afterwards and stamps lane_id onto the crossing rows that
report_generator and export_manager consume.

Attribution is by POSITION, not by track. A track may be split into several
trajectory segments with different lane assignments, and its modal lane can name
a lane the vehicle was never in at the moment it crossed. So the lane taken is
that of the segment passing nearest the recorded crossing point, which is the
same rule the band uses for its own lane stamp.

Unattributable crossings keep lane_id = None and are reported as "Unassigned"
rather than being dropped or pooled into a lane - pooling would mix populations
the lane breakdown exists to separate.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import app_logger

NOISE_LANE = "noise"
UNASSIGNED = None


def build_segment_index(lane_detector: Any) -> Dict[int, List[Tuple[Any, np.ndarray]]]:
    """
    track_id -> [(lane_id, dense_points), ...] for every qualified segment.

    Reads the detector's in-memory state rather than re-parsing the exported CSV,
    and returns an empty index if lane discovery produced nothing.
    """
    det = getattr(lane_detector, "clustering_detector", None) or lane_detector
    segments = getattr(det, "last_tracks_data", None) or []
    assignments = getattr(det, "last_track_assignments", None) or []
    if not segments or not assignments:
        return {}

    lane_of: Dict[Tuple[int, Any], Any] = {
        (int(a["track_id"]), a["segment"]): a.get("lane_id") for a in assignments
    }

    index: Dict[int, List[Tuple[Any, np.ndarray]]] = {}
    for seg in segments:
        tid = int(seg.get("track_id", -1))
        lane_id = lane_of.get((tid, seg.get("seg")))
        pts = seg.get("P")
        if lane_id is None or pts is None or len(pts) == 0:
            continue
        index.setdefault(tid, []).append((lane_id, np.asarray(pts, dtype=float)))
    return index


def lane_for_crossing(index: Dict[int, List[Tuple[Any, np.ndarray]]],
                      track_id: Any, point: Optional[Any]) -> Optional[Any]:
    """Lane of the segment passing nearest the crossing point."""
    try:
        segs = index.get(int(track_id))
    except (TypeError, ValueError):
        return UNASSIGNED
    if not segs:
        return UNASSIGNED

    if point is None:
        # No recorded position. One segment is unambiguous; several are not, and
        # guessing between them is exactly the modal-lane error this avoids.
        return segs[0][0] if len(segs) == 1 else UNASSIGNED

    p = np.asarray([float(point[0]), float(point[1])], dtype=float)
    best_lane, best_d = UNASSIGNED, float("inf")
    for lane_id, pts in segs:
        d = float(np.min(np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])))
        if d < best_d:
            best_lane, best_d = lane_id, d
    return best_lane


def attribute_crossings(crossing_events: List[Dict[str, Any]],
                        lane_detector: Any) -> Dict[str, int]:
    """
    Stamp lane_id onto every crossing row, in place. Returns a small coverage
    report so the run summary can state how much of the traffic was attributable
    instead of leaving a silently empty lane table.
    """
    index = build_segment_index(lane_detector)
    stats = {"total": len(crossing_events), "attributed": 0,
             "noise": 0, "unassigned": 0, "tracks_indexed": len(index)}

    for row in crossing_events:
        lane_id = lane_for_crossing(index, row.get("track_id"), row.get("point"))
        row["lane_id"] = lane_id
        if lane_id is UNASSIGNED:
            stats["unassigned"] += 1
        elif lane_id == NOISE_LANE:
            stats["noise"] += 1
        else:
            stats["attributed"] += 1

    app_logger.info(
        "Lane attribution: %d/%d crossings assigned to a lane (%d noise, %d unassigned)"
        % (stats["attributed"], stats["total"], stats["noise"], stats["unassigned"])
    )
    return stats


def attribute_band_evidence(counting_lines: List[Any], lane_detector: Any) -> int:
    """
    Stamp lane_id onto band evidence records, where a band is in use. This is what
    arms the duration check: lane_id is None until this runs, which is why the
    check reports "no_lane" on every track.
    """
    index = build_segment_index(lane_detector)
    if not index:
        return 0
    stamped = 0
    for line in counting_lines:
        band = getattr(line, "band", None)
        if band is None:
            continue
        for ev in band.evidence_records():
            if ev.lane_id is None:
                ev.lane_id = lane_for_crossing(index, ev.track_id, None)
                if ev.lane_id is not None:
                    stamped += 1
    return stamped
