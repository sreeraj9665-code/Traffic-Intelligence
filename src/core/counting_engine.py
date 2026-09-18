from typing import List, Dict, Tuple, Any, Optional
from src.core.inference_engine import Detection
from src.core.count_decision import COUNT as VERDICT_COUNT
from src.utils.geo_utils import line_intersection, line_side, bbox_bottom_center, point_in_polygon
from src.utils.logger import app_logger

class CountingLine:
    """
    Directional counting line defined by two endpoints (A -> B).
    Supports directions: 'forward', 'reverse', 'both'.
    """
    def __init__(self, name: str, p1: Tuple[float, float], p2: Tuple[float, float], direction: str = "both",
                 band_half_width: Optional[float] = None, fps: float = 30.0):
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

        # Band mode is opt-in and off by default, so existing callers are unaffected.
        # h <= 0 delegates to the line path: a zero-thickness band has coincident
        # faces, so "percentage traversed" is undefined rather than degenerate.
        # Delegating reproduces current behaviour exactly because it IS current
        # behaviour; see tests/test_counting_band.py for the small-h convergence
        # check that compares the two arithmetics rather than bypassing one.
        self.band_half_width = float(band_half_width) if band_half_width else 0.0
        self.band = None
        if self.band_half_width > 0.0:
            from src.core.counting_band import CountingBand
            self.band = CountingBand(p1, p2, self.band_half_width,
                                     direction=self.direction, name=name, fps=fps)

        # Reconciliation bookkeeping: a provisional count whose final verdict is not
        # COUNT is withdrawn, and the net movement is reported rather than left
        # mysterious when the displayed count changes after a run ends.
        self.reconciliation_delta = 0
        self.uncertain_count = 0
        self.rejected_count = 0

    def update(self, detections: List[Detection], trails: Dict[int, List[Tuple[float, float]]],
               frame_index: Optional[int] = None, timestamp: Optional[float] = None):
        if self.band is not None:
            self._update_band(detections, trails, frame_index, timestamp)
            return
        self._update_line(detections, trails)

    def _apply_count(self, direction: int, cls_name: str, delta: int):
        """
        Move the accumulators by delta (+1 on count, -1 on withdrawal).

        A class counter must never go negative. If it would, the reconciliation
        bookkeeping is wrong and that is a bug worth surfacing, not flooring.
        """
        if delta == 0:
            return
        if direction >= 0:
            per_dir = self.forward_class_counts
        else:
            per_dir = self.reverse_class_counts

        new_total = self.class_counts.get(cls_name, 0) + delta
        new_dir = per_dir.get(cls_name, 0) + delta
        new_fwd = self.forward_count + (delta if direction >= 0 else 0)
        new_rev = self.reverse_count + (delta if direction < 0 else 0)
        if min(new_total, new_dir, new_fwd, new_rev) < 0:
            raise ValueError(
                f"Counting line '{self.name}': withdrawing {cls_name} would drive a "
                f"counter negative (total={new_total}, directional={new_dir}, "
                f"forward={new_fwd}, reverse={new_rev}). Reconciliation bookkeeping is wrong."
            )

        self.class_counts[cls_name] = new_total
        per_dir[cls_name] = new_dir
        self.forward_count = new_fwd
        self.reverse_count = new_rev

    def _direction_enabled(self, direction: int) -> bool:
        if direction >= 0:
            return self.direction in ["forward", "both"]
        return self.direction in ["reverse", "both"]

    def _update_band(self, detections: List[Detection], trails: Dict[int, List[Tuple[float, float]]],
                     frame_index: Optional[int], timestamp: Optional[float]):
        events = self.band.update(detections, trails, frame_index=frame_index, timestamp=timestamp)

        for ev in events["newly_traversed"]:
            if ev.track_id in self.counted_ids:
                continue
            if not self._direction_enabled(ev.locked_direction):
                continue
            self._apply_count(ev.locked_direction, ev.class_name, +1)
            self.counted_ids.add(ev.track_id)
            app_logger.info(
                f"Band '{self.name}' {ev.direction_name.upper()} provisional count: "
                f"{ev.class_name} #{ev.track_id} (progress {ev.max_progress:.2f})"
            )

        for ev in events["finalised"]:
            self._reconcile(ev)

    def _reconcile(self, ev):
        """Apply a finalised verdict to the accumulators the provisional count moved."""
        if ev.verdict == "UNCERTAIN":
            self.uncertain_count += 1
        elif ev.verdict == "REJECT":
            self.rejected_count += 1

        if not ev.provisionally_counted:
            return
        if ev.verdict == VERDICT_COUNT:
            return
        if ev.track_id not in self.counted_ids:
            return
        if not self._direction_enabled(ev.locked_direction):
            return

        self._apply_count(ev.locked_direction, ev.class_name, -1)
        self.counted_ids.discard(ev.track_id)
        self.reconciliation_delta -= 1
        app_logger.info(
            f"Band '{self.name}' withdrew provisional count: {ev.class_name} "
            f"#{ev.track_id} -> {ev.verdict} ({'|'.join(ev.reasons)})"
        )

    def finalise(self):
        """Close every open record at the end of a run and reconcile the counts."""
        if self.band is None:
            return []
        finalised = self.band.flush()
        for ev in finalised:
            self._reconcile(ev)
        return finalised

    def _update_line(self, detections: List[Detection], trails: Dict[int, List[Tuple[float, float]]]):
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
        self.reconciliation_delta = 0
        self.uncertain_count = 0
        self.rejected_count = 0
        if self.band is not None:
            self.band.reset()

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

    def update(self, detections: List[Detection], trails: Dict[int, List[Tuple[float, float]]],
               frame_index: Optional[int] = None, timestamp: Optional[float] = None):
        for line in self.lines:
            line.update(detections, trails, frame_index=frame_index, timestamp=timestamp)
        for zone in self.zones:
            zone.update(detections)

    def finalise(self) -> List[Any]:
        """Close every band-backed line at the end of a run. Inert for line-mode lines."""
        records = []
        for line in self.lines:
            records.extend(line.finalise())
        return records

    def evidence_records(self) -> List[Any]:
        """Every (track, band) evidence record across all band-backed lines."""
        records = []
        for line in self.lines:
            if line.band is not None:
                records.extend(line.band.evidence_records())
        return records

    def reset(self):
        for line in self.lines:
            line.reset()
        for zone in self.zones:
            zone.reset()

