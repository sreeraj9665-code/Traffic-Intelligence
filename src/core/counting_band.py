"""
Counting band: a finite-width region centred on a drawn counting line, in which
traversal is measured as a percentage rather than as a yes/no intersection.

            entry face
    --------------------------------  -h
                 BAND
    ======= drawn line ============    0
                 BAND
    --------------------------------  +h
             exit face

The band produces evidence, not verdicts. Each (track, band) pair accumulates a
TrackBandEvidence record; src.core.count_decision.decide() reads that record. The
sliver samples are a first-class field of the record, not an internal of the
traversal calculation, so downstream vehicle-dimension work consumes a record
rather than reaching back into band internals.

Sign convention is inherited, not restated: geo_utils.signed_perp_offset() is
line_side() divided by the segment length, and its normal is the same vector
draw_detections() already renders as the FORWARD arrow.
"""
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from src.core import count_decision
from src.core.count_decision import REASON_NO_LANE, decide
from src.core.duration_baseline import DurationBaselineRegistry
from src.utils.geo_utils import (
    line_length, line_unit_normal, projection_param, signed_perp_offset,
)

# Half-width of the central slice, as a fraction of progress either side of 0.5.
SLIVER_HALF_WIDTH = 0.05

# Frames of pre-entry travel used to lock a track's direction before it enters.
# Bounded because SimpleTracker.history is itself capped at 50 points.
PRE_ENTRY_FRAMES = 10

# Frames a track may be absent before the band treats it as gone and finalises it.
# Matches SimpleTracker's default max_disappeared; the band observes that lifecycle,
# it does not control it.
TRACK_TIMEOUT_FRAMES = 6

DIRECTION_FORWARD = 1
DIRECTION_REVERSE = -1
DIRECTION_UNKNOWN = 0

FACE_ENTRY = "entry"
FACE_EXIT = "exit"
# The track left the band's extent sideways rather than through either face.
FACE_EXTENT = "extent"


class SliverSample:
    """One bounding box observed inside the band's narrow central slice."""

    __slots__ = ("frame_index", "box", "progress", "timestamp")

    def __init__(self, frame_index: int, box: List[float], progress: float, timestamp: float):
        self.frame_index = int(frame_index)
        self.box = [float(v) for v in box]
        self.progress = float(progress)
        self.timestamp = float(timestamp)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "box": list(self.box),
            "progress": round(self.progress, 4),
            "timestamp": round(self.timestamp, 3),
        }


class TrackBandEvidence:
    """
    Everything observed about one track's interaction with one band.

    Phase 1's decide() reads four fields: max_progress, duration_check_active,
    duration_z and direction_cleanliness. Every other field is recorded for
    diagnostics and for the signals a later phase will fold in. Adding a signal
    means adding a field here and a term in count_decision -- not restructuring
    this class or the counting engine.
    """

    def __init__(self, track_id: int, band_name: str, class_name: str, entry_frame: int):
        self.track_id = int(track_id)
        self.band_name = band_name
        self.class_name = class_name
        self.lane_id: Optional[Any] = None

        # Direction, locked before entry and never recomputed inside the band.
        self.locked_direction: int = DIRECTION_UNKNOWN
        self.direction_cleanliness: Optional[float] = None
        self.entered_mid_band: bool = False
        self.pre_entry_frames: int = 0

        # Traversal.
        self.entry_frame: int = int(entry_frame)
        self.exit_frame: Optional[int] = None
        self.max_progress: float = 0.0
        self.final_progress: float = 0.0
        self.exit_face: Optional[str] = None
        self.frames_in_band: int = 0
        self.currently_inside: bool = True

        # Sliver -- consumed by vehicle-dimension classification downstream.
        self.sliver_samples: List[SliverSample] = []

        # Track lifetime, measured by the band's own registry. The tracker records
        # no first-seen frame and is not modified to add one.
        self.first_seen_frame: Optional[int] = None
        self.last_seen_frame: Optional[int] = None
        self.duration_frames: Optional[int] = None
        self.duration_seconds: Optional[float] = None

        # Duration baseline, populated at finalisation.
        self.duration_window_n: int = 0
        self.duration_median: Optional[float] = None
        self.duration_mad: Optional[float] = None
        self.duration_z: Optional[float] = None
        self.duration_check_active: bool = False
        self.duration_inactive_reason: Optional[str] = REASON_NO_LANE

        # Verdict.
        self.verdict: Optional[str] = None
        self.score: float = 0.0
        self.reasons: List[str] = []
        self.provisionally_counted: bool = False
        self.finalised: bool = False

    @property
    def sliver_sample_count(self) -> int:
        return len(self.sliver_samples)

    @property
    def direction_name(self) -> str:
        if self.locked_direction > 0:
            return "forward"
        if self.locked_direction < 0:
            return "reverse"
        return "unknown"

    def to_dict(self) -> Dict[str, Any]:
        """One flat row per (track, band) -- the diagnostics export record."""
        return {
            "track_id": self.track_id,
            "band_name": self.band_name,
            "class_name": self.class_name,
            "lane_id": self.lane_id,
            "locked_direction": self.locked_direction,
            "direction_name": self.direction_name,
            "direction_cleanliness": (None if self.direction_cleanliness is None
                                      else round(self.direction_cleanliness, 4)),
            "entered_mid_band": self.entered_mid_band,
            "pre_entry_frames": self.pre_entry_frames,
            "entry_frame": self.entry_frame,
            "exit_frame": self.exit_frame,
            "max_progress": round(self.max_progress, 4),
            "final_progress": round(self.final_progress, 4),
            "exit_face": self.exit_face,
            "frames_in_band": self.frames_in_band,
            "sliver_sample_count": self.sliver_sample_count,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "duration_frames": self.duration_frames,
            "duration_seconds": (None if self.duration_seconds is None
                                 else round(self.duration_seconds, 3)),
            "duration_window_n": self.duration_window_n,
            "duration_median": (None if self.duration_median is None
                                else round(self.duration_median, 2)),
            "duration_mad": (None if self.duration_mad is None
                             else round(self.duration_mad, 3)),
            "duration_z": None if self.duration_z is None else round(self.duration_z, 3),
            "duration_check_active": self.duration_check_active,
            "duration_inactive_reason": self.duration_inactive_reason,
            "score": round(self.score, 4),
            "verdict": self.verdict,
            "reasons": "|".join(self.reasons),
        }


class CountingBand:
    """
    Geometry and evidence accumulation for one band.

    Owns no counts. CountingLine applies counts from the events this returns, so the
    accumulator fields that accuracy_engine and ground_truth_manager duck-type stay
    exactly where they are.
    """

    def __init__(self, p1: Tuple[float, float], p2: Tuple[float, float],
                 half_width: float, direction: str = "both",
                 name: str = "", fps: float = 30.0,
                 sliver_half_width: float = SLIVER_HALF_WIDTH,
                 pre_entry_frames: int = PRE_ENTRY_FRAMES,
                 track_timeout_frames: int = TRACK_TIMEOUT_FRAMES,
                 baseline_registry: Optional[DurationBaselineRegistry] = None):
        self.p1 = p1
        self.p2 = p2
        self.name = name
        self.direction = direction.lower()
        self.half_width = float(half_width)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.sliver_half_width = float(sliver_half_width)
        self.pre_entry_frames = int(pre_entry_frames)
        self.track_timeout_frames = int(track_timeout_frames)

        self._line = (p1, p2)
        self._normal = line_unit_normal(self._line)
        self._length = line_length(self._line)

        self.baselines = baseline_registry or DurationBaselineRegistry()

        # (track_id) -> evidence. One record per track per band, kept across a
        # re-entry so that a track leaving and returning does not count twice.
        self.evidence: Dict[int, TrackBandEvidence] = {}
        # Pre-entry ring buffers, for tracks that have not yet entered the band.
        self._pre_entry: Dict[int, Deque[Tuple[float, float]]] = {}
        # Band-owned track lifetime registry.
        self._first_seen: Dict[int, int] = {}
        self._last_seen: Dict[int, int] = {}
        # Records still open, so per-frame finalisation stays O(live tracks).
        self._open_ids: set = set()

        self._internal_frame: int = 0

    # -- geometry ---------------------------------------------------------------
    def signed_offset(self, point: Tuple[float, float]) -> float:
        """Signed perpendicular offset d of a point from the band's centre line."""
        return signed_perp_offset(point, self._line)

    def within_extent(self, point: Tuple[float, float]) -> bool:
        """The band is bounded by the drawn line's own extent."""
        t = projection_param(point, self._line)
        return 0.0 <= t <= 1.0

    def is_inside(self, point: Tuple[float, float]) -> bool:
        return abs(self.signed_offset(point)) <= self.half_width and self.within_extent(point)

    def progress_for(self, d: float, direction: int) -> float:
        """
        0 at the entry face, 1 at the exit face, in the locked direction.
        Clamped to [0, 1].
        """
        h = self.half_width
        if h <= 0.0:
            return 0.0
        if direction >= 0:
            prog = (d + h) / (2.0 * h)
        else:
            prog = (h - d) / (2.0 * h)
        return min(1.0, max(0.0, prog))

    # -- per-frame --------------------------------------------------------------
    def update(self, detections: List[Any], trails: Dict[int, List[Tuple[float, float]]],
               frame_index: Optional[int] = None,
               timestamp: Optional[float] = None) -> Dict[str, List[TrackBandEvidence]]:
        """
        Observe one frame. Returns the events CountingLine acts on:
            {"newly_traversed": [...], "finalised": [...]}

        newly_traversed fires once per track, on the frame max_progress first reaches
        TRAVERSAL_THRESHOLD, so the live counter moves during the run.
        finalised fires when a track has been absent longer than the tracker keeps it.
        """
        self._internal_frame += 1
        f = self._internal_frame if frame_index is None else int(frame_index)
        ts = (f / self.fps) if timestamp is None else float(timestamp)

        newly_traversed: List[TrackBandEvidence] = []

        for det in detections:
            track_id = getattr(det, "track_id", None)
            if track_id is None:
                continue

            pts = trails.get(track_id)
            if not pts:
                continue
            curr_pt = pts[-1]

            if track_id not in self._first_seen:
                self._first_seen[track_id] = f
            self._last_seen[track_id] = f

            d = self.signed_offset(curr_pt)
            inside = abs(d) <= self.half_width and self.within_extent(curr_pt)

            ev = self.evidence.get(track_id)

            if not inside:
                if ev is None:
                    # Still approaching: keep the pre-entry window for the direction lock.
                    buf = self._pre_entry.get(track_id)
                    if buf is None:
                        buf = deque(maxlen=self.pre_entry_frames)
                        self._pre_entry[track_id] = buf
                    buf.append((float(curr_pt[0]), float(curr_pt[1])))
                elif ev.currently_inside:
                    # Just left the band: record which way out.
                    ev.currently_inside = False
                    ev.exit_frame = f
                    ev.exit_face = self._classify_exit(curr_pt, d, ev.locked_direction)
                continue

            if ev is None:
                ev = self._open_evidence(track_id, det, f, pts)
                self.evidence[track_id] = ev
                self._open_ids.add(track_id)
                self._pre_entry.pop(track_id, None)
            else:
                ev.currently_inside = True
                cls_name = getattr(det, "class_name", None)
                if cls_name:
                    ev.class_name = cls_name

            ev.frames_in_band += 1
            prog = self.progress_for(d, ev.locked_direction)
            ev.final_progress = prog
            if prog > ev.max_progress:
                ev.max_progress = prog

            if abs(prog - 0.5) <= self.sliver_half_width:
                box = getattr(det, "box", None)
                if box is not None:
                    ev.sliver_samples.append(SliverSample(f, box, prog, ts))

            if (not ev.provisionally_counted
                    and ev.max_progress >= count_decision.TRAVERSAL_THRESHOLD
                    and ev.locked_direction != DIRECTION_UNKNOWN):
                ev.provisionally_counted = True
                newly_traversed.append(ev)

        finalised = self._collect_finalised(f)
        return {"newly_traversed": newly_traversed, "finalised": finalised}

    def _classify_exit(self, point: Tuple[float, float], d: float, direction: int) -> str:
        """Which face a track left through, in its own locked direction."""
        if not self.within_extent(point):
            return FACE_EXTENT
        if direction >= 0:
            return FACE_EXIT if d > self.half_width else FACE_ENTRY
        return FACE_EXIT if d < -self.half_width else FACE_ENTRY

    def _open_evidence(self, track_id: int, det: Any, frame_index: int,
                       pts: List[Tuple[float, float]]) -> TrackBandEvidence:
        """
        Create the record and lock direction from pre-entry travel.

        A track already inside the band on its first observed frame has no pre-entry
        window. That is recorded, not silently normalised.
        """
        ev = TrackBandEvidence(track_id, self.name,
                               getattr(det, "class_name", "") or "", frame_index)

        buf = list(self._pre_entry.get(track_id, ()))
        ev.pre_entry_frames = len(buf)

        if len(buf) < 2:
            # No usable pre-entry window. Fall back to whatever the trail offers,
            # and mark the record.
            ev.entered_mid_band = True
            buf = [(float(p[0]), float(p[1])) for p in pts[-self.pre_entry_frames:]]

        direction, cleanliness = self._lock_direction(buf)
        ev.locked_direction = direction
        ev.direction_cleanliness = cleanliness
        return ev

    def _lock_direction(self, buf: List[Tuple[float, float]]) -> Tuple[int, Optional[float]]:
        """
        Net displacement over the pre-entry window, projected onto the band normal.
        Cleanliness is |net| / total path length: 1.0 for straight travel, lower for
        a wandering or jittering approach.
        """
        if len(buf) < 2:
            return DIRECTION_UNKNOWN, None

        nx, ny = self._normal
        net_x = buf[-1][0] - buf[0][0]
        net_y = buf[-1][1] - buf[0][1]
        net_proj = net_x * nx + net_y * ny

        net_len = (net_x * net_x + net_y * net_y) ** 0.5
        total_len = 0.0
        for i in range(1, len(buf)):
            dx = buf[i][0] - buf[i - 1][0]
            dy = buf[i][1] - buf[i - 1][1]
            total_len += (dx * dx + dy * dy) ** 0.5

        cleanliness = (net_len / total_len) if total_len > 1e-9 else None

        if abs(net_proj) < 1e-9:
            return DIRECTION_UNKNOWN, cleanliness
        return (DIRECTION_FORWARD if net_proj > 0 else DIRECTION_REVERSE), cleanliness

    # -- finalisation -----------------------------------------------------------
    def _collect_finalised(self, current_frame: int) -> List[TrackBandEvidence]:
        """Finalise any track absent longer than the tracker would keep it alive."""
        out: List[TrackBandEvidence] = []
        for track_id in list(self._open_ids):
            last = self._last_seen.get(track_id)
            if last is None or (current_frame - last) <= self.track_timeout_frames:
                continue
            ev = self.evidence[track_id]
            self._finalise(ev)
            self._open_ids.discard(track_id)
            out.append(ev)
        # Tracks that never entered the band leave nothing behind but buffers.
        for track_id in list(self._pre_entry.keys()):
            last = self._last_seen.get(track_id)
            if last is not None and (current_frame - last) > self.track_timeout_frames:
                self._pre_entry.pop(track_id, None)
        return out

    def _finalise(self, ev: TrackBandEvidence) -> None:
        """
        Close a record: duration, duration baseline, verdict.

        The lane is whatever has been assigned to the record by then. With no lane
        there is no bucket, so the duration check reports itself inactive rather
        than falling back to a pooled baseline that mixes populations.
        """
        first = self._first_seen.get(ev.track_id)
        last = self._last_seen.get(ev.track_id)
        ev.first_seen_frame = first
        ev.last_seen_frame = last
        if first is not None and last is not None:
            ev.duration_frames = int(last - first + 1)
            ev.duration_seconds = ev.duration_frames / self.fps

        if ev.duration_frames is not None:
            stats = self.baselines.judge_and_record(
                ev.lane_id, ev.locked_direction, ev.duration_frames
            )
            ev.duration_window_n = stats.window_n
            ev.duration_median = stats.median
            ev.duration_mad = stats.mad
            ev.duration_z = stats.z
            ev.duration_check_active = stats.check_active
            ev.duration_inactive_reason = stats.inactive_reason

        result = decide(ev)
        ev.verdict = result.verdict
        ev.score = result.score
        ev.reasons = result.reasons
        ev.finalised = True

    def flush(self) -> List[TrackBandEvidence]:
        """Finalise every record still open. Called at the end of a run."""
        out = []
        for track_id in list(self._open_ids):
            ev = self.evidence[track_id]
            self._finalise(ev)
            self._open_ids.discard(track_id)
            out.append(ev)
        return out

    # -- summary ----------------------------------------------------------------
    def evidence_records(self) -> List[TrackBandEvidence]:
        return list(self.evidence.values())

    def reset(self) -> None:
        self.evidence.clear()
        self._open_ids.clear()
        self._pre_entry.clear()
        self._first_seen.clear()
        self._last_seen.clear()
        self._internal_frame = 0
        self.baselines.reset()
