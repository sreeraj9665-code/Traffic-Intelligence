import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from src.lane_identification.corridor_detector import DetectedCorridor


@dataclass
class LaneGeometry:
    """Represents the complete geometric model of an identified lane."""
    lane_id: int
    centerline: List[Tuple[float, float]]
    lane_boundary_left: List[Tuple[float, float]]
    lane_boundary_right: List[Tuple[float, float]]
    average_width: float
    min_width: float
    max_width: float
    curvature_metric: float
    entry_frame_position: str
    exit_frame_position: str
    length_px: float
    is_curved: bool

    @property
    def average_width_px(self) -> float:
        return self.average_width

    @property
    def entry_border(self) -> str:
        return self.entry_frame_position

    @property
    def exit_border(self) -> str:
        return self.exit_frame_position


class LaneGeometryEngine:
    """
    Converts detected corridor data into a standard LaneGeometry object.
    Applies centerline smoothing, width computation, border classification,
    and curvature metrics.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.centerline_smoothing = int(cfg.get("centerline_smoothing", 5))
        self.default_frame_width = int(cfg.get("frame_width", 1920))
        self.default_frame_height = int(cfg.get("frame_height", 1080))
        self.min_lane_width_px = float(cfg.get("min_lane_width_px", 25.0))

    def generate_lane_geometry(
        self,
        corridor: DetectedCorridor,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None
    ) -> LaneGeometry:
        """
        Builds a LaneGeometry from a DetectedCorridor.
        """
        fw = frame_width or self.default_frame_width
        fh = frame_height or self.default_frame_height

        centerline = corridor.centerline
        left_boundary = corridor.left_boundary
        right_boundary = corridor.right_boundary

        # Smooth centerline
        if len(centerline) >= 4:
            centerline = self._smooth_polyline(
                np.array(centerline, dtype=np.float32),
                self.centerline_smoothing
            )
            centerline = [(float(p[0]), float(p[1])) for p in centerline]

        # Compute lane width at each point
        widths = []
        for i in range(min(len(left_boundary), len(right_boundary))):
            lx, ly = left_boundary[i]
            rx, ry = right_boundary[i]
            w = np.hypot(lx - rx, ly - ry)
            widths.append(max(float(w), self.min_lane_width_px))

        avg_w = float(np.mean(widths)) if widths else self.min_lane_width_px
        min_w = float(np.min(widths)) if widths else self.min_lane_width_px
        max_w = float(np.max(widths)) if widths else self.min_lane_width_px

        # Compute length
        c_arr = np.array(centerline, dtype=np.float32)
        diffs = np.diff(c_arr, axis=0)
        length_px = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if len(c_arr) > 1 else 0.0

        # Border classification
        entry_pos = self._classify_border(c_arr[0], fw, fh) if len(c_arr) > 0 else "Interior"
        exit_pos = self._classify_border(c_arr[-1], fw, fh) if len(c_arr) > 0 else "Interior"

        return LaneGeometry(
            lane_id=corridor.corridor_id,
            centerline=centerline,
            lane_boundary_left=left_boundary,
            lane_boundary_right=right_boundary,
            average_width=round(avg_w, 1),
            min_width=round(min_w, 1),
            max_width=round(max_w, 1),
            curvature_metric=round(corridor.curvature_metric, 4),
            entry_frame_position=entry_pos,
            exit_frame_position=exit_pos,
            length_px=round(length_px, 1),
            is_curved=corridor.is_curved
        )

    def _smooth_polyline(self, pts: np.ndarray, window_size: int) -> np.ndarray:
        """
        Applies moving-average smoothing while strictly preserving endpoints.
        """
        m = len(pts)
        if m < 4 or window_size <= 1:
            return pts.copy()

        k = min(window_size if window_size % 2 == 1 else window_size + 1, m - 1)
        half_k = k // 2

        smoothed = pts.copy()
        for i in range(1, m - 1):
            start_idx = max(0, i - half_k)
            end_idx = min(m, i + half_k + 1)
            smoothed[i] = np.mean(pts[start_idx:end_idx], axis=0)

        # Always preserve exact entry and exit coordinates
        smoothed[0] = pts[0]
        smoothed[-1] = pts[-1]
        return smoothed

    def _classify_border(self, pt: np.ndarray, width: int, height: int, margin_pct: float = 0.15) -> str:
        """
        Classifies which frame border a point is nearest to.
        """
        x, y = float(pt[0]), float(pt[1])
        d_top = y
        d_bottom = height - y
        d_left = x
        d_right = width - x

        min_d = min(d_top, d_bottom, d_left, d_right)

        if min_d == d_top and d_top <= height * margin_pct:
            return "Top"
        elif min_d == d_bottom and d_bottom <= height * margin_pct:
            return "Bottom"
        elif min_d == d_left and d_left <= width * margin_pct:
            return "Left"
        elif min_d == d_right and d_right <= width * margin_pct:
            return "Right"
        return "Interior"
