"""
Local two-wheeler scale reference.

Vehicle length is recovered without any camera calibration, by measuring every
vehicle against the two-wheelers that passed through the same small patch of
image. A two-wheeler is ~2.0 m long, so

    measured_length_m = PROBE_LENGTH_M * box_width / local_median_2W_box_width

The quantity is therefore a *ratio* to a local ruler, not an absolute
measurement. That is deliberate: absolute lengths would need a metric ground
plane, and the ratio is what the subclassification thresholds actually need.

Why local, and how local
------------------------
Phase 0 measured a 6.6x spread in pixels-per-metre across a single frame, and
found two-wheeler box width running 97 -> 167 -> 220 -> 223 -> 155 -> 160 px
along one fixed image row. A reference pooled over a lane, a row, or a frame is
meaningless. References must be near the vehicle in both x and y, and nearer is
strictly better - so the estimator weights by distance, caps the search radius
hard, and reports how far away its references actually were, so a weak estimate
can be told from a strong one instead of silently passing as a number.

Why two-wheelers only
---------------------
Phase 0 evaluated three-wheelers as a second probe and rejected them: twice as
wide, and at these viewing angles that width leaks into the box, implying a
pixels-per-metre 15-25% higher than two-wheelers do and varying 0.95x to 1.45x
across the frame. Mixing probe classes makes every estimate drift with whichever
class happened to be nearby. Do not add a second probe class, and do not average
across classes.

Why box width
-------------
Phase 0 established that on these sites vehicles are seen side-on to side-front
(measured verticality 0.02-0.47 across thirteen sites, none head-on), so the
horizontal extent of the box is the length-bearing dimension. The same quantity
is used for the probe and for the target, so the systematic part of the bias
divides out; what remains is the class-dependent part, which is why the results
are "measured metres" and not metres.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# The probe class and its nominal length. Two-wheelers only - see module docstring.
PROBE_CLASS = "Two-wheeler"
PROBE_LENGTH_M = 2.0

# Neighbourhood. Phase 0: "be strict about the neighbourhood rather than
# generous" - every Truck/LCV track visited cells holding a median of 52-614
# two-wheeler tracks, so strictness costs almost nothing here.
K_NEIGHBOURS = 24
MAX_RADIUS_FRAC = 0.08          # of the frame diagonal; ~176 px at 1080p
MIN_DISTINCT_TRACKS = 5         # distinct probe tracks, not observations

# Distance weighting. w = 1 / (1 + d / SOFT_RADIUS_FRAC*diag): a reference twice
# as far away counts materially less, without a discontinuity at the cap.
SOFT_RADIUS_FRAC = 0.02

# Boxes touching the frame edge are clipped and under-measure their true extent.
EDGE_MARGIN_PX = 2.0


def _boxes(rows: Sequence[Dict[str, Any]]) -> np.ndarray:
    """(N, 4) float array of boxes from detection-log rows."""
    out = np.empty((len(rows), 4), dtype=np.float64)
    for i, r in enumerate(rows):
        b = r["box"]
        if isinstance(b, str):
            b = [float(v) for v in b.strip("[] ").split(",")]
        out[i] = b
    return out


def _unclipped(boxes: np.ndarray, frame_size: Tuple[int, int]) -> np.ndarray:
    """Mask of boxes that do not touch the frame border."""
    w, h = float(frame_size[0]), float(frame_size[1])
    m = EDGE_MARGIN_PX
    return ((boxes[:, 0] > m) & (boxes[:, 1] > m)
            & (boxes[:, 2] < w - m) & (boxes[:, 3] < h - m))


class ScaleEstimate:
    """One local scale query: the answer, and how much to trust it."""

    __slots__ = ("px_per_metre", "n_refs", "n_tracks", "ref_distance_px",
                 "spread", "ok", "reason")

    def __init__(self, px_per_metre: float = 0.0, n_refs: int = 0,
                 n_tracks: int = 0, ref_distance_px: float = 0.0,
                 spread: float = 0.0, ok: bool = False, reason: str = ""):
        self.px_per_metre = float(px_per_metre)
        self.n_refs = int(n_refs)
        self.n_tracks = int(n_tracks)
        self.ref_distance_px = float(ref_distance_px)
        self.spread = float(spread)          # IQR/median of the local probe widths
        self.ok = bool(ok)
        self.reason = reason

    def to_dict(self) -> Dict[str, Any]:
        return {"px_per_metre": round(self.px_per_metre, 3),
                "n_refs": self.n_refs, "n_tracks": self.n_tracks,
                "ref_distance_px": round(self.ref_distance_px, 1),
                "spread": round(self.spread, 3), "ok": self.ok,
                "reason": self.reason}


class LocalScaleReference:
    """
    A spatial index of two-wheeler observations, queried for local scale.

    Build once per video from the completed detection log, then query per
    observation. Queries are independent, so a vehicle crossing the frame is
    measured against different references at each point of its path and the
    per-observation estimates are combined afterwards.
    """

    def __init__(self, detection_rows: Sequence[Dict[str, Any]],
                 frame_size: Tuple[int, int],
                 probe_class: str = PROBE_CLASS):
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.probe_class = probe_class
        diag = float(np.hypot(*self.frame_size))
        self.max_radius = MAX_RADIUS_FRAC * diag
        self.soft_radius = SOFT_RADIUS_FRAC * diag

        probe = [r for r in detection_rows
                 if str(r.get("class_name", "")).strip().lower() == probe_class.lower()]
        self.n_probe_rows = len(probe)
        self._tree = None
        self._xy = np.empty((0, 2))
        self._w = np.empty(0)
        self._tid = np.empty(0, dtype=np.int64)
        if not probe:
            return

        b = _boxes(probe)
        keep = _unclipped(b, self.frame_size)
        b = b[keep]
        if not len(b):
            return
        ids = np.array([int(r.get("track_id", -1)) for r, k in zip(probe, keep) if k],
                       dtype=np.int64)

        self._xy = np.stack([(b[:, 0] + b[:, 2]) * 0.5, (b[:, 1] + b[:, 3]) * 0.5], axis=1)
        self._w = b[:, 2] - b[:, 0]
        self._tid = ids
        good = self._w > 1.0
        self._xy, self._w, self._tid = self._xy[good], self._w[good], self._tid[good]
        if len(self._xy):
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self._xy)

    @property
    def usable(self) -> bool:
        return self._tree is not None and len(self._xy) >= MIN_DISTINCT_TRACKS

    @property
    def n_probe_observations(self) -> int:
        return int(len(self._xy))

    @property
    def n_probe_tracks(self) -> int:
        return int(len(np.unique(self._tid))) if len(self._tid) else 0

    def scale_at(self, x: float, y: float) -> ScaleEstimate:
        """Pixels per metre at one image point. See `scale_at_many`."""
        return self.scale_at_many(np.array([[float(x), float(y)]]))[0]

    def scale_at_many(self, xy: np.ndarray) -> List[ScaleEstimate]:
        """
        Pixels per metre at many image points, in one pass.

        Batched because a single video runs to a million detection rows and one
        k-d tree query per row is minutes of Python. cKDTree answers the whole
        batch at once and the filtering below is array work on the (M, K)
        result.

        A point whose neighbourhood is too sparse, too far away, or dominated by
        too few distinct tracks comes back flagged `ok=False` rather than as a
        number. A vehicle with no usable reference must stay unclassified; it
        must not be handed a plausible-looking wrong length.
        """
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        if self._tree is None:
            return [ScaleEstimate(reason="no_probe_data")] * len(xy)

        k = min(K_NEIGHBOURS, len(self._xy))
        d, idx = self._tree.query(xy, k=k)
        d = d.reshape(len(xy), -1)
        idx = idx.reshape(len(xy), -1)

        near = d <= self.max_radius                       # d is sorted ascending
        n_near = near.sum(axis=1)

        # distinct probe tracks per neighbourhood: mask, sort, count transitions
        tid = np.where(near, self._tid[idx], -1)
        tid.sort(axis=1)
        n_tracks = (np.diff(tid, axis=1) != 0).sum(axis=1) + 1
        n_tracks -= (tid[:, 0] == -1)

        widths = self._w[idx]
        # push non-neighbours to the end of a width sort so percentile indices
        # over the first n_near entries are exactly the neighbourhood's
        wsort = np.sort(np.where(near, widths, np.inf), axis=1)

        weights = np.where(near, 1.0 / (1.0 + d / max(self.soft_radius, 1e-6)), 0.0)
        order = np.argsort(widths, axis=1)
        v = np.take_along_axis(widths, order, axis=1)
        w = np.take_along_axis(weights, order, axis=1)
        c = np.cumsum(w, axis=1)
        j = np.clip((c < 0.5 * c[:, -1:]).sum(axis=1), 0, v.shape[1] - 1)
        med = np.take_along_axis(v, j[:, None], axis=1).ravel()

        # d comes back sorted ascending, so the neighbourhood is a prefix and its
        # median is simply the middle element of that prefix.
        ref_d = np.take_along_axis(
            d, np.clip(n_near // 2, 0, d.shape[1] - 1)[:, None], axis=1).ravel()
        i25 = np.clip((0.25 * n_near).astype(int), 0, wsort.shape[1] - 1)
        i75 = np.clip((0.75 * n_near).astype(int), 0, wsort.shape[1] - 1)
        q1 = np.take_along_axis(wsort, i25[:, None], axis=1).ravel()
        q3 = np.take_along_axis(wsort, i75[:, None], axis=1).ravel()

        out: List[ScaleEstimate] = []
        for i in range(len(xy)):
            if n_near[i] == 0:
                out.append(ScaleEstimate(ref_distance_px=float(d[i, 0]),
                                         reason="no_reference_within_radius"))
            elif n_tracks[i] < MIN_DISTINCT_TRACKS:
                out.append(ScaleEstimate(n_refs=int(n_near[i]), n_tracks=int(n_tracks[i]),
                                         ref_distance_px=float(ref_d[i]),
                                         reason="too_few_distinct_tracks"))
            elif med[i] <= 1.0:
                out.append(ScaleEstimate(n_refs=int(n_near[i]), n_tracks=int(n_tracks[i]),
                                         reason="degenerate_probe_width"))
            else:
                sp = (q3[i] - q1[i]) / med[i] if np.isfinite(q3[i]) else 0.0
                out.append(ScaleEstimate(
                    px_per_metre=float(med[i] / PROBE_LENGTH_M),
                    n_refs=int(n_near[i]), n_tracks=int(n_tracks[i]),
                    ref_distance_px=float(ref_d[i]), spread=float(sp),
                    ok=True, reason="ok"))
        return out


class TrackMeasurement:
    """A vehicle's measured length, in measured-metres, with its provenance."""

    __slots__ = ("track_id", "class_name", "length_m", "n_samples",
                 "ref_distance_px", "spread", "ok", "reason")

    def __init__(self, track_id: int, class_name: str, length_m: float = 0.0,
                 n_samples: int = 0, ref_distance_px: float = 0.0,
                 spread: float = 0.0, ok: bool = False, reason: str = ""):
        self.track_id = int(track_id)
        self.class_name = class_name
        self.length_m = float(length_m)
        self.n_samples = int(n_samples)
        self.ref_distance_px = float(ref_distance_px)
        self.spread = float(spread)
        self.ok = bool(ok)
        self.reason = reason

    def to_dict(self) -> Dict[str, Any]:
        return {"track_id": self.track_id, "class_name": self.class_name,
                "length_m": round(self.length_m, 2), "n_samples": self.n_samples,
                "ref_distance_px": round(self.ref_distance_px, 1),
                "spread": round(self.spread, 3), "ok": self.ok,
                "reason": self.reason}


# A track needs this many independently-referenced observations before its
# median is trusted. One good sample is a coincidence; several agreeing is a
# measurement.
MIN_TRACK_SAMPLES = 5


def measure_tracks(detection_rows: Sequence[Dict[str, Any]],
                   reference: LocalScaleReference,
                   classes: Optional[Sequence[str]] = None
                   ) -> Dict[int, TrackMeasurement]:
    """
    Measure every track of the requested classes against the local reference.

    Each observation is scaled by the references nearest to *it*, and the track's
    length is the median over its own observations. Measuring per observation
    rather than once per track is what keeps the reference local: a vehicle
    crossing the frame passes through wildly different scales, and a single
    whole-track estimate would average them into something belonging to no place
    in particular.
    """
    wanted = None if classes is None else {c.lower() for c in classes}
    by_track: Dict[int, List[Dict[str, Any]]] = {}
    for r in detection_rows:
        cn = str(r.get("class_name", "")).strip()
        if wanted is not None and cn.lower() not in wanted:
            continue
        by_track.setdefault(int(r.get("track_id", -1)), []).append(r)

    out: Dict[int, TrackMeasurement] = {}
    for tid, rows in by_track.items():
        cn = str(rows[0].get("class_name", ""))
        if not reference.usable:
            out[tid] = TrackMeasurement(tid, cn, reason="no_probe_data")
            continue

        b = _boxes(rows)
        keep = _unclipped(b, reference.frame_size)
        b = b[keep]
        if not len(b):
            out[tid] = TrackMeasurement(tid, cn, reason="all_boxes_clipped")
            continue

        cx = (b[:, 0] + b[:, 2]) * 0.5
        cy = (b[:, 1] + b[:, 3]) * 0.5
        bw = b[:, 2] - b[:, 0]

        lens, dists, spreads = [], [], []
        for i, est in enumerate(reference.scale_at_many(np.stack([cx, cy], axis=1))):
            if not est.ok:
                continue
            lens.append(bw[i] / est.px_per_metre)
            dists.append(est.ref_distance_px)
            spreads.append(est.spread)

        if len(lens) < MIN_TRACK_SAMPLES:
            out[tid] = TrackMeasurement(tid, cn, n_samples=len(lens),
                                        reason="too_few_referenced_samples")
            continue

        out[tid] = TrackMeasurement(
            tid, cn, length_m=float(np.median(lens)), n_samples=len(lens),
            ref_distance_px=float(np.median(dists)),
            spread=float(np.median(spreads)), ok=True, reason="ok")
    return out
