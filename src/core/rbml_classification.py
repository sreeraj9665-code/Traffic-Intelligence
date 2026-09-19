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

HCV/MAV and LCV/UCV are real RBML categories that need a measured vehicle
length. That measurement is parked: it requires a side-on camera, and on
head-on footage box width carries vehicle WIDTH, not length. Until it lands,
Truck reports as a combined HCV/MAV row and LCV as a combined LCV/UCV row, both
flagged pending, so the rows exist and simply fill in later.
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
C_LCV = "LCV / UCV"
C_TRUCK = "HCV / MAV"
C_AGRI = "Agri"

# One row per reported category, in report order.
CATEGORIES: List[Tuple[str, str]] = [
    (MS, C_2W),
    (MS, C_4W),
    (CLUBBED, C_3W),
    (CLUBBED, C_LARGE_4W),
    (HSD, C_BUS),
    (HSD, C_LCV),
    (HSD, C_TRUCK),
    (HSD, C_AGRI),
]

# Categories whose split is deferred, and why. Rendered with a footnote marker.
PENDING: Dict[str, str] = {
    C_3W: "MS/HSD split pending Vahan Sewa registration data",
    C_LARGE_4W: "MS/HSD split pending Vahan Sewa registration data",
    C_LCV: "LCV/UCV split pending vehicle-length measurement",
    C_TRUCK: "HCV/MAV split pending vehicle-length measurement",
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
    "LCV":             (HSD, C_LCV),
    "Truck":           (HSD, C_TRUCK),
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


def aggregate(class_counts: Dict[str, int]) -> Dict[str, int]:
    """Roll 14-class counts up into the RBML categories."""
    out = {cat: 0 for _, cat in CATEGORIES}
    for cls, n in (class_counts or {}).items():
        m = map_class(cls)
        if m is None:
            continue
        out[m[1]] += int(n)
    return out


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


def footnotes() -> List[str]:
    """Deduplicated footnote text, in category order."""
    seen, out = set(), []
    for _, cat in CATEGORIES:
        note = PENDING.get(cat)
        if note and note not in seen:
            seen.add(note)
            out.append(note)
    out.append("bicycle is excluded from RBML totals.")
    return out
