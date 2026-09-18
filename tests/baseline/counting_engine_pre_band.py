"""
FROZEN BASELINE -- DO NOT EDIT.

Verbatim copy of src/core/counting_engine.py as it stood immediately before the
counting band was introduced (commit 01d20e7). tests/test_counting_band.py runs
this side by side with the live engine to prove that, with the band off, the seven
counting summary keys are identical.

The benchmark suite, accuracy metrics and ground-truth comparisons are calibrated
against this behaviour. If a change to the live engine makes this file's output
diverge while the band is off, that change is a regression, not an improvement.
"""
from typing import List, Dict, Tuple, Any, Optional
from src.core.inference_engine import Detection
from src.utils.geo_utils import line_intersection, line_side, bbox_bottom_center, point_in_polygon
from src.utils.logger import app_logger

class CountingLine:
    """
    Directional counting line defined by two endpoints (A -> B).
    Supports directions: 'forward', 'reverse', 'both'.
    """
    def __init__(self, name: str, p1: Tuple[float, float], p2: Tuple[float, float], direction: str = "both"):
        self.name = name
        self.p1 = p1
        self.p2 = p2
        self.direction = direction.lower()  # 'forward', 'reverse', 'both'
        self.forward_count = 0
        self.reverse_count = 0
        self.class_counts: Dict[str, int] = {}
        self.forward_class_counts: Dict[str, int] = {}
        self.reverse_class_counts: Dict[str, int] = {}
        self.track_states: Dict[int, float] = {}
        self.counted_ids: set = set()

    def update(self, detections: List[Detection], trails: Dict[int, List[Tuple[float, float]]]):
        for det in detections:
            track_id = det.track_id
            if track_id is None:
                continue

            pts = trails.get(track_id, [])
            if len(pts) < 2:
                continue

            prev_pt = pts[-2]
            curr_pt = pts[-1]

            line_seg = (self.p1, self.p2)
            traj_seg = (prev_pt, curr_pt)

            intersect_pt = line_intersection(line_seg, traj_seg)
            if intersect_pt is not None:
                if track_id not in self.counted_ids:
                    side_prev = line_side(prev_pt, line_seg)
                    side_curr = line_side(curr_pt, line_seg)
                    cls_name = det.class_name

                    if side_prev < 0 and side_curr >= 0:
                        if self.direction in ["forward", "both"]:
                            self.forward_count += 1
                            self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                            self.forward_class_counts[cls_name] = self.forward_class_counts.get(cls_name, 0) + 1
                            self.counted_ids.add(track_id)
                            app_logger.info(f"Line '{self.name}' FORWARD count: {cls_name} #{track_id}")
                    elif side_prev > 0 and side_curr <= 0:
                        if self.direction in ["reverse", "both"]:
                            self.reverse_count += 1
                            self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                            self.reverse_class_counts[cls_name] = self.reverse_class_counts.get(cls_name, 0) + 1
                            self.counted_ids.add(track_id)
                            app_logger.info(f"Line '{self.name}' REVERSE count: {cls_name} #{track_id}")

    @property
    def total_count(self) -> int:
        return self.forward_count + self.reverse_count

    def reset(self):
        self.forward_count = 0
        self.reverse_count = 0
        self.class_counts.clear()
        self.forward_class_counts.clear()
        self.reverse_class_counts.clear()
        self.track_states.clear()
        self.counted_ids.clear()

class CountingZone:
    """
    Polygon Zone supporting live occupancy count, entry count, exit count, and spatial density.
    """
    def __init__(self, name: str, polygon: List[Tuple[float, float]]):
        self.name = name
        self.polygon = polygon
        self.current_count = 0
        self.entry_count = 0
        self.exit_count = 0
        self.class_counts: Dict[str, int] = {}
        self.inside_ids: set = set()

    def update(self, detections: List[Detection]):
        current_frame_ids = set()
        
        for det in detections:
            track_id = det.track_id
            pt = bbox_bottom_center(det.box)
            is_inside = point_in_polygon(pt, self.polygon)

            if is_inside:
                if track_id is not None:
                    current_frame_ids.add(track_id)
                    if track_id not in self.inside_ids:
                        self.entry_count += 1
                        cls_name = det.class_name
                        self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                else:
                    self.entry_count += 1

        exited = self.inside_ids - current_frame_ids
        self.exit_count += len(exited)
        self.inside_ids = current_frame_ids
        self.current_count = len(self.inside_ids)

    @property
    def density_score(self) -> float:
        return min(1.0, self.current_count / 20.0)

    def reset(self):
        self.current_count = 0
        self.entry_count = 0
        self.exit_count = 0
        self.class_counts.clear()
        self.inside_ids.clear()

class CountingEngine:
    """
    Unified manager for multiple counting lines and polygon zones.
    """
    def __init__(self):
        self.lines: List[CountingLine] = []
        self.zones: List[CountingZone] = []

    def add_line(self, line: CountingLine):
        self.lines.append(line)

    def remove_line(self, line_name: str) -> bool:
        initial_len = len(self.lines)
        self.lines = [l for l in self.lines if l.name != line_name]
        return len(self.lines) < initial_len

    def rename_line(self, old_name: str, new_name: str) -> bool:
        for line in self.lines:
            if line.name == old_name:
                line.name = new_name
                return True
        return False

    def set_line_direction(self, line_name: str, direction: str) -> bool:
        for line in self.lines:
            if line.name == line_name:
                line.direction = direction.lower()
                return True
        return False

    def clear_lines(self):
        self.lines.clear()

    def add_zone(self, zone: CountingZone):
        self.zones.append(zone)

    def update(self, detections: List[Detection], trails: Dict[int, List[Tuple[float, float]]]):
        for line in self.lines:
            line.update(detections, trails)
        for zone in self.zones:
            zone.update(detections)

    def reset(self):
        for line in self.lines:
            line.reset()
        for zone in self.zones:
            zone.reset()

