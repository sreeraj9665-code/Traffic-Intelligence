"""
Split LCV into LCV/UCV and Truck into HCV/MAV by measured vehicle length.

The length comes from `vehicle_scale`, which measures every vehicle against the
two-wheelers that passed through the same patch of image. It is a ratio to a
local ruler, so the numbers here are **measured metres**, not metres.

The thresholds are PHYSICAL metres, our measurement is not
-----------------------------------------------------------
The operator's boundaries are hard physical lengths - 6 m and 12 m - so the
mismatch between them and a measured-metre reading is a quantifiable error, not
a matter of definition.

Phase 0 established that apparent box width behaves like `L*cos(theta) +
W*sin(theta)` for viewing angle theta. Measuring a target against a probe of a
different shape therefore gives

    measured / true  =  (cos + (W/L)     * sin) / (cos + (W/L)_probe * sin)

so a vehicle *wider* relative to its length than a two-wheeler reads long, and a
narrower one reads short. That is visible in the data and in the right
direction: three-wheelers (W/L 0.54) measure 3.0-3.5 against a true 2.6 m, and
buses (W/L 0.23) measure 9.1-10.5 against a true 10-12 m.

The consequence that matters is **directional**. A multi-axle vehicle is the
most elongated thing on the road (W/L about 0.17), so it reads SHORT - roughly
-15% at the viewing angles Phase 0 fitted. A real 12 m MAV measures nearer 10.2,
falls below a 12.0 cut, and is labelled HCV. **The current thresholds therefore
under-detect MAV, and over-detect UCV, by a predictable amount.**

They are left at the physical values anyway, because correcting the bias needs a
per-site estimate of theta and that is a change to make deliberately, not
silently. Two routes exist when it is wanted: calibrate the correction from
three-wheelers, whose 2.6 m is known, or measure true metres directly from a
metric depth model. Until then these are provisional and biased in a known
direction.

What is not yet established
---------------------------
The footage available contains no multi-axle vehicles at all, confirmed by the
footage owner, so `HCV_MAV_THRESHOLD_M` cannot be validated against anything.

Measured-metre scales also differ between sites: truck medians of 7.9 and 4.2
were observed on two videos, because viewing angle differs. One fixed threshold
across sites is a known limitation, recorded here rather than papered over.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

# --- cut points. The operator defines these in PHYSICAL metres: -------------
#
#     UCV  < 6 m       LCV  >= 6 m
#     HCV  < 12 m      MAV  >= 12 m
#
# Note the direction: UCV is the SMALLER vehicle, LCV the larger. That is the
# reverse of the order the categories are usually listed in, and it was
# implemented backwards before the definitions were confirmed.
LCV_UCV_THRESHOLD_M = 6.0
HCV_MAV_THRESHOLD_M = 12.0

# detector class -> (label below threshold, label at/above, threshold)
SUBCLASS_RULES: Dict[str, Tuple[str, str, float]] = {
    "LCV": ("UCV", "LCV", LCV_UCV_THRESHOLD_M),
    "Truck": ("HCV", "MAV", HCV_MAV_THRESHOLD_M),
}

# --- quality gates ----------------------------------------------------------
# "the nearer the references the better the classifications": a measurement
# taken against distant references is not a better guess, it is a different
# measurement. Beyond these, the vehicle stays unsplit.
MAX_REF_DISTANCE_FRAC = 0.04     # of the frame diagonal; ~88 px at 1080p
MAX_LOCAL_SPREAD = 0.60          # IQR/median of the local probe widths

# Observed median reference distances run 3-19 px on real footage, so these
# gates reject pathological neighbourhoods rather than trimming normal ones.


class SubclassResult:
    """One vehicle's subclass, the number behind it, and why it was allowed."""

    __slots__ = ("track_id", "class_name", "label", "length_m",
                 "ref_distance_px", "spread", "ok", "reason")

    def __init__(self, track_id: int, class_name: str, label: Optional[str] = None,
                 length_m: float = 0.0, ref_distance_px: float = 0.0,
                 spread: float = 0.0, ok: bool = False, reason: str = ""):
        self.track_id = int(track_id)
        self.class_name = class_name
        self.label = label
        self.length_m = float(length_m)
        self.ref_distance_px = float(ref_distance_px)
        self.spread = float(spread)
        self.ok = bool(ok)
        self.reason = reason

    def to_dict(self) -> Dict[str, Any]:
        return {"track_id": self.track_id, "class_name": self.class_name,
                "label": self.label, "length_m": round(self.length_m, 2),
                "ref_distance_px": round(self.ref_distance_px, 1),
                "spread": round(self.spread, 3), "ok": self.ok,
                "reason": self.reason}


def subclassifiable_classes() -> List[str]:
    return list(SUBCLASS_RULES)


def classify_measurements(measurements: Dict[int, Any],
                          frame_size: Tuple[int, int]
                          ) -> Dict[int, SubclassResult]:
    """
    Turn `vehicle_scale.TrackMeasurement`s into subclass labels.

    A track that fails any gate keeps `label=None` and carries the reason. It is
    counted in the unmeasured row rather than being pushed to whichever side of
    the threshold looks more likely - an unsplit count is a true statement,
    a guessed split is not.
    """
    import math
    max_ref = MAX_REF_DISTANCE_FRAC * math.hypot(float(frame_size[0]), float(frame_size[1]))

    out: Dict[int, SubclassResult] = {}
    for tid, m in measurements.items():
        rule = SUBCLASS_RULES.get(m.class_name)
        if rule is None:
            continue
        low, high, thr = rule
        if not m.ok:
            out[tid] = SubclassResult(tid, m.class_name, reason=m.reason or "not_measured")
            continue
        if m.ref_distance_px > max_ref:
            out[tid] = SubclassResult(tid, m.class_name, length_m=m.length_m,
                                      ref_distance_px=m.ref_distance_px,
                                      spread=m.spread, reason="references_too_far")
            continue
        if m.spread > MAX_LOCAL_SPREAD:
            out[tid] = SubclassResult(tid, m.class_name, length_m=m.length_m,
                                      ref_distance_px=m.ref_distance_px,
                                      spread=m.spread, reason="local_scale_unstable")
            continue
        out[tid] = SubclassResult(
            tid, m.class_name, label=(high if m.length_m >= thr else low),
            length_m=m.length_m, ref_distance_px=m.ref_distance_px,
            spread=m.spread, ok=True, reason="ok")
    return out


def run(detection_rows: Sequence[Dict[str, Any]],
        frame_size: Tuple[int, int]) -> Dict[str, Any]:
    """
    Whole pipeline over a completed detection log.

    Returns a plain dict, ready to sit in the run summary and be consumed by the
    report without importing anything from this module.
    """
    from src.core import vehicle_scale

    ref = vehicle_scale.LocalScaleReference(detection_rows, frame_size)
    stats: Dict[str, Any] = {
        "probe_class": vehicle_scale.PROBE_CLASS,
        "probe_length_m": vehicle_scale.PROBE_LENGTH_M,
        "probe_observations": ref.n_probe_observations,
        "probe_tracks": ref.n_probe_tracks,
        "usable": bool(ref.usable),
        "lcv_ucv_threshold_m": LCV_UCV_THRESHOLD_M,
        "hcv_mav_threshold_m": HCV_MAV_THRESHOLD_M,
    }
    if not ref.usable:
        return {"by_track": {}, "counts": {}, "unmeasured": {},
                "results": [], "stats": dict(stats, reason="no_usable_probe")}

    meas = vehicle_scale.measure_tracks(detection_rows, ref,
                                        classes=subclassifiable_classes())
    results = classify_measurements(meas, frame_size)

    by_track: Dict[int, str] = {}
    counts: Dict[str, Dict[str, int]] = {}
    unmeasured: Dict[str, int] = {}
    for tid, r in results.items():
        if r.label:
            by_track[tid] = r.label
            counts.setdefault(r.class_name, {})
            counts[r.class_name][r.label] = counts[r.class_name].get(r.label, 0) + 1
        else:
            unmeasured[r.class_name] = unmeasured.get(r.class_name, 0) + 1

    ok = [r for r in results.values() if r.ok]
    stats["tracks_considered"] = len(results)
    stats["tracks_measured"] = len(ok)
    stats["coverage_pct"] = (round(100.0 * len(ok) / len(results), 1)
                             if results else 0.0)
    if ok:
        d = sorted(r.ref_distance_px for r in ok)
        stats["median_ref_distance_px"] = round(d[len(d) // 2], 1)
    reasons: Dict[str, int] = {}
    for r in results.values():
        if not r.ok:
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
    stats["skip_reasons"] = reasons

    return {"by_track": by_track, "counts": counts, "unmeasured": unmeasured,
            "results": [r.to_dict() for r in results.values()], "stats": stats}
