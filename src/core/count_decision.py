"""
Count verdict for a single (track, band) traversal.

The decision is the deliverable. The counting band and the track-duration check are
evidence sources; neither decides anything on its own. Everything that turns evidence
into a verdict lives in this module, so that adding a signal later means adding a term
here and a field on TrackBandEvidence -- never restructuring the counting engine.

Phase 1 reads four fields of the evidence record:
    max_progress, duration_check_active, duration_z, direction_cleanliness
The last of these contributes to the score only, never to the verdict.

A later phase folds in detection confidence, track continuity, direction consistency,
lane consistency and ReID evidence. Those become additional SCORE_WEIGHTS entries and
additional _score_* terms; the verdict ladder below grows by rows, not by rewrites.
"""
from typing import Any, Dict, List, Tuple

# --- Verdicts -------------------------------------------------------------------
# Three-way from day one. UNCERTAIN is surfaced everywhere, never silently dropped
# and never folded into either COUNT or REJECT.
COUNT = "COUNT"
REJECT = "REJECT"
UNCERTAIN = "UNCERTAIN"

VERDICTS: Tuple[str, str, str] = (COUNT, UNCERTAIN, REJECT)

# --- Reasons --------------------------------------------------------------------
REASON_NOT_TRAVERSED = "not_traversed"
REASON_SHORT_TRACK = "short_track"
REASON_TRAVERSED = "traversed"
# Why a duration check did not run. Distinct codes: "could not check" is not the same
# finding as "not enough history yet", and tuning depends on telling them apart.
REASON_NO_LANE = "no_lane"
REASON_WINDOW_TOO_SMALL = "window_too_small"
REASON_ENTERED_MID_BAND = "entered_mid_band"

# --- Thresholds -----------------------------------------------------------------
# Fraction of the band a track must traverse to be counted.
TRAVERSAL_THRESHOLD = 0.90

# Robust z below which a track is treated as abnormally short for its (lane, direction).
# One-sided by design: an unusually LONG track is not evidence against a count.
DURATION_Z = 3.5

# --- Score weights --------------------------------------------------------------
# Crude with two-and-a-bit signals, and that is expected. What matters is that the
# structure exists and the weights are named constants in one place.
SCORE_WEIGHTS: Dict[str, float] = {
    "traversal": 0.60,
    "duration": 0.25,
    "direction": 0.15,
}

# Score a signal contributes when it is unavailable rather than bad. Neutral, not zero:
# a missing lane assignment is an absence of evidence, not evidence against the track.
NEUTRAL_SCORE = 0.5

# z at or beyond which the duration term saturates at 0.0, for scoring purposes only.
# Scoring is continuous where the verdict is a step, so that a track just inside the
# threshold is visibly different from one far inside it.
_DURATION_SCORE_FLOOR_Z = 6.0


class DecisionResult:
    """Verdict, score and reasons for one (track, band) traversal."""

    __slots__ = ("verdict", "score", "reasons")

    def __init__(self, verdict: str, score: float, reasons: List[str]):
        self.verdict = verdict
        self.score = score
        self.reasons = reasons

    @property
    def is_counted(self) -> bool:
        return self.verdict == COUNT

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "score": round(self.score, 4),
            "reasons": list(self.reasons),
        }

    def __repr__(self) -> str:
        return f"DecisionResult({self.verdict}, score={self.score:.3f}, reasons={self.reasons})"


def _score_traversal(max_progress: float) -> float:
    """1.0 at a full traversal, 0.0 at none. Already normalised to [0, 1]."""
    return min(1.0, max(0.0, float(max_progress)))


def _score_duration(check_active: bool, z: Any) -> float:
    """
    One-sided. Only short-side deviation reduces the score; a long track scores 1.0.
    Returns NEUTRAL_SCORE when no baseline existed, so that an inactive check neither
    rewards nor penalises the track.
    """
    if not check_active or z is None:
        return NEUTRAL_SCORE
    z = float(z)
    if z >= 0.0:
        return 1.0
    severity = min(1.0, abs(z) / _DURATION_SCORE_FLOOR_Z)
    return 1.0 - severity


def _score_direction(cleanliness: Any) -> float:
    """
    How cleanly the pre-entry travel direction was established: the ratio of net to
    total displacement over the pre-entry window. NEUTRAL_SCORE when unavailable
    (a track first observed already inside the band has no pre-entry window).
    """
    if cleanliness is None:
        return NEUTRAL_SCORE
    return min(1.0, max(0.0, float(cleanliness)))


def compute_score(evidence: Any) -> float:
    """
    Weighted combination of the available signals, in [0, 1].

    Adding a signal later: add its weight to SCORE_WEIGHTS and one term here. The
    weights are normalised by their own sum, so a new term does not silently rescale
    the existing ones.
    """
    terms = {
        "traversal": _score_traversal(getattr(evidence, "max_progress", 0.0)),
        "duration": _score_duration(
            getattr(evidence, "duration_check_active", False),
            getattr(evidence, "duration_z", None),
        ),
        "direction": _score_direction(getattr(evidence, "direction_cleanliness", None)),
    }
    total_weight = sum(SCORE_WEIGHTS.get(k, 0.0) for k in terms)
    if total_weight <= 0.0:
        return 0.0
    return sum(SCORE_WEIGHTS.get(k, 0.0) * v for k, v in terms.items()) / total_weight


def decide(evidence: Any) -> DecisionResult:
    """
    Read the evidence record, return (verdict, score, reasons).

    Phase 1 ladder:
        max_progress < TRAVERSAL_THRESHOLD    -> REJECT    "not_traversed"
        duration check active and z <= -Z     -> UNCERTAIN "short_track"
        otherwise                             -> COUNT

    The reasons list also carries why a duration check did not run, so that a COUNT
    reached without a duration check is distinguishable from one that passed it.
    """
    reasons: List[str] = []
    score = compute_score(evidence)

    max_progress = float(getattr(evidence, "max_progress", 0.0))
    if max_progress < TRAVERSAL_THRESHOLD:
        reasons.append(REASON_NOT_TRAVERSED)
        if getattr(evidence, "entered_mid_band", False):
            # Context, not a second cause: a track first seen inside the band cannot
            # reach a full traversal, and that is worth telling apart from a track
            # that entered cleanly and turned back.
            reasons.append(REASON_ENTERED_MID_BAND)
        return DecisionResult(REJECT, score, reasons)

    reasons.append(REASON_TRAVERSED)

    check_active = bool(getattr(evidence, "duration_check_active", False))
    if check_active:
        z = getattr(evidence, "duration_z", None)
        if z is not None and float(z) <= -DURATION_Z:
            reasons.append(REASON_SHORT_TRACK)
            return DecisionResult(UNCERTAIN, score, reasons)
    else:
        inactive_reason = getattr(evidence, "duration_inactive_reason", None)
        if inactive_reason:
            reasons.append(inactive_reason)

    return DecisionResult(COUNT, score, reasons)
