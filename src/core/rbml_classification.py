"""
RBML fuel-profile classification.

The RBML scheme splits traffic by the fuel a vehicle is expected to take:

    MS  (Motor Spirit / petrol)  2W, 4W-Cars, 3W*
    HSD (High Speed Diesel)      SUV*, LCV, UCV, HCV, MAV, BUS, Agri, 3W*

Two of those cannot be resolved from a camera, because the split is by fuel and
not by shape:

  * a three-wheeler is a three-wheeler whether it runs on petrol or diesel
  * a "large 4W" is an SUV in HSD and a car in MS - the same vehicle either way

Those two are reported as single CLUBBED rows carrying the combined count, with
a footnote. Resolving them needs registration data (Vahan Sewa), not better
vision, so the split is deferred rather than guessed. Everything else maps
cleanly from the 14 detector classes.

HCV/MAV and LCV/UCV are split by measured vehicle length, supplied by
`src.core.subclassification`. That measurement compares each vehicle against the
two-wheelers that passed through the same patch of image, so it is a ratio to a
local ruler rather than an absolute length, and it succeeds for 67-82% of tracks
on real footage. Vehicles with no usable local reference are NOT pushed to one
side of the threshold; they land in a separate "(unmeasured)" row, so the report
never implies a precision it does not have.
"""
from typing import Any, Dict, List, Optional, Tuple

# Fuel groups
MS = "MS"
HSD = "HSD"
CLUBBED = "MS/HSD"          # cannot be split without registration data
EXCLUDED = None

# Category ids
C_2W = "2W"
C_4W = "4W / Cars"
C_LARGE_4W = "Larger 4Ws"
C_3W = "3W"
C_BUS = "BUS"
C_LCV = "LCV"
C_UCV = "UCV"
C_HCV = "HCV"
C_MAV = "MAV"
C_AGRI = "Agri"

# Residue rows: detector class known, length not measurable. Kept distinct from
# a zero count, because "we did not measure this one" and "there were none" are
# different statements and only one of them is a finding.
C_LCV_UNMEASURED = "LCV / UCV (unmeasured)"
C_TRUCK_UNMEASURED = "HCV / MAV (unmeasured)"

# Detector class -> (below-threshold label, at-or-above label, residue row).
# The thresholds themselves live in subclassification.py; this map only records
# where each outcome is reported. UCV is the SMALLER vehicle (< 6 m) and LCV the
# larger (>= 6 m), which is the reverse of the order they are usually listed in.
SUBCLASS_ROWS: Dict[str, Tuple[str, str, str]] = {
    "LCV": (C_UCV, C_LCV, C_LCV_UNMEASURED),
    "Truck": (C_HCV, C_MAV, C_TRUCK_UNMEASURED),
}

# One row per reported category, in report order.
CATEGORIES: List[Tuple[str, str]] = [
    (MS, C_2W),
    (MS, C_4W),
    (CLUBBED, C_3W),
    (CLUBBED, C_LARGE_4W),
    (HSD, C_BUS),
    (HSD, C_UCV),
    (HSD, C_LCV),
    (HSD, C_LCV_UNMEASURED),
    (HSD, C_HCV),
    (HSD, C_MAV),
    (HSD, C_TRUCK_UNMEASURED),
    (HSD, C_AGRI),
]

# Categories whose split is deferred, and why. Rendered with a footnote marker.
PENDING: Dict[str, str] = {
    C_3W: "MS/HSD split pending Vahan Sewa registration data",
    C_LARGE_4W: "MS/HSD split pending Vahan Sewa registration data",
    C_LCV_UNMEASURED: "no usable local scale reference; left unsplit rather than guessed",
    C_TRUCK_UNMEASURED: "no usable local scale reference; left unsplit rather than guessed",
}

# Where a detector class lands when nothing is known about its length. Used by
# map_class, which has no access to per-track measurements.
_UNMEASURED_DEFAULT: Dict[str, str] = {
    "LCV": C_LCV_UNMEASURED,
    "Truck": C_TRUCK_UNMEASURED,
}

# 14 detector classes -> (fuel group, category). None = excluded from RBML.
CLASS_MAPPING: Dict[str, Optional[Tuple[str, str]]] = {
    "Two-wheeler":     (MS, C_2W),
    "Hatchback":       (MS, C_4W),
    "Sedan":           (MS, C_4W),
    "SUV":             (CLUBBED, C_LARGE_4W),
    "MUV":             (CLUBBED, C_LARGE_4W),
    "Van":             (CLUBBED, C_LARGE_4W),
    "Three-wheeler":   (CLUBBED, C_3W),
    "Bus":             (HSD, C_BUS),
    "Mini-bus":        (HSD, C_BUS),
    "tempo-traveller": (HSD, C_BUS),
    "LCV":             (HSD, C_LCV_UNMEASURED),
    "Truck":           (HSD, C_TRUCK_UNMEASURED),
    "Others":          (HSD, C_AGRI),
    "bicycle":         EXCLUDED,
}


def map_class(class_name: str) -> Optional[Tuple[str, str]]:
    """(fuel_group, category) for a detector class, or None if excluded."""
    if not class_name:
        return None
    if class_name in CLASS_MAPPING:
        return CLASS_MAPPING[class_name]
    low = class_name.strip().lower()
    for k, v in CLASS_MAPPING.items():
        if k.lower() == low:
            return v
    # An unrecognised label is commercial-unknown, which is where Others goes.
    return (HSD, C_AGRI)


def category_for(class_name: str, subclass_label: Optional[str] = None) -> Optional[str]:
    """
    The RBML row one vehicle belongs in, given its measured subclass if any.

    Used for per-event tables (lane x category), where each crossing carries a
    track id whose subclass may or may not have been measurable.
    """
    m = map_class(class_name)
    if m is None:
        return None
    if subclass_label and class_name in SUBCLASS_ROWS:
        low, high, _ = SUBCLASS_ROWS[class_name]
        if subclass_label in (low, high):
            return subclass_label
    return m[1]


def aggregate(class_counts: Dict[str, int],
              subclasses: Optional[Dict[str, Dict[str, int]]] = None) -> Dict[str, int]:
    """
    Roll 14-class counts up into the RBML categories.

    `subclasses` is `{detector_class: {label: count}}`, e.g.
    `{"LCV": {"LCV": 12, "UCV": 3}}`. Whatever is left over after the named
    subclass counts is put in that class's "(unmeasured)" row. The residue is
    computed here rather than passed in, so it cannot drift out of step with the
    class total - the rows always sum back to the detector count.

    Called without `subclasses`, every LCV and Truck lands in its unmeasured
    row, which is the honest result when no measurement was attempted.
    """
    out = {cat: 0 for _, cat in CATEGORIES}
    subclasses = subclasses or {}
    for cls, n in (class_counts or {}).items():
        m = map_class(cls)
        if m is None:
            continue
        n = int(n)
        rows = SUBCLASS_ROWS.get(_canonical(cls))
        if rows is None:
            out[m[1]] += n
            continue
        low, high, residue = rows
        split = subclasses.get(_canonical(cls), {})
        n_low = int(split.get(low, 0))
        n_high = int(split.get(high, 0))
        if n_low + n_high > n:        # more measured than counted: trust the count
            n_low = min(n_low, n)
            n_high = min(n_high, n - n_low)
        out[low] += n_low
        out[high] += n_high
        out[residue] += n - n_low - n_high
    return out


def _canonical(class_name: str) -> str:
    """The CLASS_MAPPING spelling of a detector label, for case-tolerant lookup."""
    if class_name in CLASS_MAPPING:
        return class_name
    low = (class_name or "").strip().lower()
    for k in CLASS_MAPPING:
        if k.lower() == low:
            return k
    return class_name


def group_totals(class_counts: Dict[str, int]) -> Dict[str, int]:
    """
    MS / HSD / clubbed / total. The clubbed count is reported on its own rather
    than being pushed into either fuel group, because assigning it would be a
    guess and the whole point of the row is that it is not yet known.
    """
    totals = {MS: 0, HSD: 0, CLUBBED: 0, "Total": 0}
    for cls, n in (class_counts or {}).items():
        m = map_class(cls)
        if m is None:
            continue
        totals[m[0]] += int(n)
        totals["Total"] += int(n)
    return totals


def excluded_total(class_counts: Dict[str, int]) -> int:
    """Count excluded from RBML entirely (bicycle), reported for transparency."""
    return sum(int(n) for cls, n in (class_counts or {}).items()
               if map_class(cls) is None)


def footnotes(stats: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Deduplicated footnote text, in category order.

    Passing the subclassification `stats` block adds the provenance the split
    needs to be read correctly: what the thresholds are, that they are in
    measured metres, and how many vehicles were actually measured.
    """
    seen, out = set(), []
    for _, cat in CATEGORIES:
        note = PENDING.get(cat)
        if note and note not in seen:
            seen.add(note)
            out.append(note)
    out.append("bicycle is excluded from RBML totals.")

    if stats:
        out.append(
            "LCV/UCV and HCV/MAV are split at %.1f and %.1f MEASURED metres. "
            "Length is a ratio to the %s (%.1f m) passing the same patch of "
            "image, not an absolute measurement, and is compressed by viewing "
            "angle - more so for longer vehicles. Thresholds are provisional."
            % (stats.get("lcv_ucv_threshold_m", 0.0),
               stats.get("hcv_mav_threshold_m", 0.0),
               stats.get("probe_class", "probe"),
               stats.get("probe_length_m", 0.0)))
        if stats.get("tracks_considered"):
            out.append(
                "Measured %d of %d LCV/Truck tracks (%.0f%%) against %d probe "
                "tracks; the rest are reported unsplit."
                % (stats.get("tracks_measured", 0), stats["tracks_considered"],
                   stats.get("coverage_pct", 0.0), stats.get("probe_tracks", 0)))
        out.append(
            "No multi-axle vehicles exist in the calibration footage, so the "
            "HCV/MAV threshold is unvalidated.")
    return out
