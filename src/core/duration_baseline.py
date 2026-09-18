"""
Per-(lane, direction) rolling baselines of track duration.

Duration distributions are only comparable within the same lane and the same
direction: a vehicle in the far lane covers fewer pixels and is tracked over a
different span than one in the near lane. A global distribution mixes populations
that are not comparable, so this registry never pools across buckets.

The check is one-sided and deliberately blunt:
  - only extreme SHORT-side deviation is a signal; an unusually long track is not
    evidence against a count;
  - nothing is flagged merely for being below average;
  - a bucket must hold at least MIN_WINDOW traversals before it judges anything.

Where the lane is unknown the bucket cannot be constructed honestly, so the check
reports itself inactive rather than falling back to a pooled baseline.
"""
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from src.core.count_decision import REASON_NO_LANE, REASON_WINDOW_TOO_SMALL

# Rolling window: the last N traversals of that (lane, direction).
DURATION_WINDOW = 30

# A bucket below this many traversals has no usable baseline. Record the duration,
# record that no baseline existed, flag nothing.
DURATION_MIN_WINDOW = 15

# Scale factor making the MAD a consistent estimator of sigma for normal data.
MAD_SCALE = 1.4826


def _median(values: List[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


class DurationStats:
    """Outcome of judging one duration against its bucket."""

    __slots__ = ("window_n", "median", "mad", "z", "check_active", "inactive_reason")

    def __init__(self, window_n: int, median: Optional[float], mad: Optional[float],
                 z: Optional[float], check_active: bool, inactive_reason: Optional[str]):
        self.window_n = window_n
        self.median = median
        self.mad = mad
        self.z = z
        self.check_active = check_active
        self.inactive_reason = inactive_reason


class DurationBaselineRegistry:
    """
    Maintains one rolling window per (lane_id, direction) bucket.

    Usage is strictly judge-then-record, in traversal-completion order: a track is
    judged against the traversals that completed BEFORE it, then its own duration
    joins the window. That keeps the window causal whether it is driven live or
    replayed after a run.
    """

    def __init__(self, window: int = DURATION_WINDOW, min_window: int = DURATION_MIN_WINDOW):
        self.window = int(window)
        self.min_window = int(min_window)
        self._buckets: Dict[Tuple[Any, int], Deque[float]] = {}

    @staticmethod
    def bucket_key(lane_id: Any, direction: int) -> Tuple[Any, int]:
        return (lane_id, int(direction))

    def judge(self, lane_id: Any, direction: int, duration_frames: float) -> DurationStats:
        """
        Judge a duration against its bucket without recording it.

        No lane means no bucket, and no bucket means no check -- reported as
        REASON_NO_LANE, kept distinct from REASON_WINDOW_TOO_SMALL so that
        "could not check" and "not enough history yet" stay tellable apart.
        """
        if lane_id is None:
            return DurationStats(0, None, None, None, False, REASON_NO_LANE)

        key = self.bucket_key(lane_id, direction)
        window = self._buckets.get(key)
        n = len(window) if window else 0

        if n < self.min_window:
            return DurationStats(n, None, None, None, False, REASON_WINDOW_TOO_SMALL)

        values = list(window)
        med = _median(values)
        mad = MAD_SCALE * _median([abs(v - med) for v in values])

        if mad <= 0.0:
            # A degenerate window (every traversal identical) cannot produce a
            # meaningful z. Report the statistics, but do not judge on them.
            return DurationStats(n, med, mad, None, False, REASON_WINDOW_TOO_SMALL)

        z = (float(duration_frames) - med) / mad
        return DurationStats(n, med, mad, z, True, None)

    def record(self, lane_id: Any, direction: int, duration_frames: float) -> None:
        """
        Add a completed traversal's duration to its bucket.

        Durations with no lane are not recorded: a bucket that cannot be used to
        judge must not be silently accumulating either.
        """
        if lane_id is None:
            return
        key = self.bucket_key(lane_id, direction)
        if key not in self._buckets:
            self._buckets[key] = deque(maxlen=self.window)
        self._buckets[key].append(float(duration_frames))

    def judge_and_record(self, lane_id: Any, direction: int, duration_frames: float) -> DurationStats:
        """Judge against prior traversals, then record. Order matters; see class docs."""
        stats = self.judge(lane_id, direction, duration_frames)
        self.record(lane_id, direction, duration_frames)
        return stats

    def bucket_sizes(self) -> Dict[str, int]:
        """
        Population of every bucket, for the run summary: how many (lane, direction)
        buckets ever armed the duration check, and how many never reached min_window.
        """
        return {f"lane={k[0]}|dir={'+1' if k[1] > 0 else '-1'}": len(v)
                for k, v in sorted(self._buckets.items(), key=lambda kv: str(kv[0]))}

    def armed_bucket_count(self) -> int:
        return sum(1 for v in self._buckets.values() if len(v) >= self.min_window)

    def reset(self) -> None:
        self._buckets.clear()
