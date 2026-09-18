import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from src.lane_identification.occupancy_accumulator import OccupancyResult
from src.utils.logger import app_logger


@dataclass
class DetectedCorridor:
    """Represents a single high-occupancy lane corridor extracted from the occupancy map."""
    corridor_id: int
    centerline: List[Tuple[float, float]]              # Ordered (x, y) points along the lane center
    left_boundary: List[Tuple[float, float]]            # Left edge points
    right_boundary: List[Tuple[float, float]]           # Right edge points
    pixel_area: int                                     # Total number of pixels in this corridor
    mean_occupancy: float                               # Average Track ID count within the corridor
    max_occupancy: int                                  # Peak Track ID count within the corridor
    is_curved: bool                                     # Whether the corridor follows a curved path
    curvature_metric: float                             # Curvature measurement (0 = straight)
    supporting_track_count: int                         # Number of unique Track IDs contributing
    supporting_track_ids: List[int] = field(default_factory=list)
    corridor_mask: Optional[np.ndarray] = None          # Binary mask of this corridor's pixels


class CorridorDetector:
    """
    Detects lane corridors from the occupancy heatmap by finding
    high-occupancy spatial regions separated by low-occupancy valleys.

    Algorithm:
    1. Threshold the occupancy map to isolate high-occupancy regions.
    2. Apply morphological operations to clean up noise.
    3. Find connected components — each is a candidate corridor.
    4. For each corridor, extract the skeleton/medial axis as the centerline.
    5. Extract left/right boundaries from the corridor contour.
    6. Determine curvature from the centerline shape.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.min_corridor_area_px = int(cfg.get("min_corridor_area_px", 5000))
        self.corridor_merge_distance_px = int(cfg.get("corridor_merge_distance_px", 20))
        self.occupancy_threshold_percentile = float(cfg.get("occupancy_threshold_percentile", 30.0))
        self.morph_kernel_size = int(cfg.get("morph_kernel_size", 7))
        self.centerline_smoothing = int(cfg.get("centerline_smoothing", 11))
        self.centerline_num_points = int(cfg.get("centerline_num_points", 31))
        self.curvature_straight_threshold = float(cfg.get("curvature_straight_threshold", 0.05))

    def detect_corridors(
        self,
        occupancy_result: OccupancyResult,
        qualified_tracks: Optional[list] = None
    ) -> Tuple[List[DetectedCorridor], Dict[str, Any]]:
        """
        Detects lane corridors from the occupancy map.

        Returns:
            (list of DetectedCorridor, diagnostics dict)
        """
        occ_map = occupancy_result.occupancy_map
        fw, fh = occupancy_result.frame_size
        map_h, map_w = occ_map.shape

        diagnostics = {
            "threshold_used": 0,
            "raw_components_found": 0,
            "corridors_after_area_filter": 0,
            "corridors_after_merge": 0,
            "final_corridors": 0
        }

        if occupancy_result.max_occupancy == 0:
            return [], diagnostics

        # 1. Compute adaptive threshold
        # Use percentile of non-zero pixel values
        nonzero_vals = occ_map[occ_map > 0]
        if len(nonzero_vals) == 0:
            return [], diagnostics

        threshold = max(2, int(np.percentile(nonzero_vals, self.occupancy_threshold_percentile)))
        diagnostics["threshold_used"] = threshold

        # 2. Binary mask: pixels with occupancy >= threshold
        binary_mask = (occ_map >= threshold).astype(np.uint8) * 255

        # 3. Morphological cleanup — close small gaps, remove noise
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.morph_kernel_size, self.morph_kernel_size)
        )
        # Close to merge nearby regions
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        # Open to remove small noise blobs
        small_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, small_kernel, iterations=1)

        # 4. Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_mask, connectivity=8
        )
        diagnostics["raw_components_found"] = num_labels - 1  # exclude background

        # 5. Filter by minimum area
        candidate_corridors: List[DetectedCorridor] = []
        corridor_id = 1

        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area < self.min_corridor_area_px:
                continue

            # Extract this component's mask
            component_mask = (labels == label_idx).astype(np.uint8)

            # Compute mean and max occupancy within this corridor
            corridor_occ_values = occ_map[component_mask > 0]
            mean_occ = float(np.mean(corridor_occ_values))
            max_occ = int(np.max(corridor_occ_values))

            # Extract centerline via skeleton + ordered traversal
            centerline = self._extract_centerline(component_mask, occ_map, map_w, map_h)

            if len(centerline) < 3:
                continue

            # Extract left and right boundaries from contour
            left_boundary, right_boundary = self._extract_boundaries(
                component_mask, centerline, map_w, map_h
            )

            # Determine curvature
            curvature = self._compute_curvature(centerline)
            is_curved = curvature > self.curvature_straight_threshold

            # Count supporting Track IDs and calculate aggregate flow direction
            supporting_ids = []
            flow_dx, flow_dy = 0.0, 0.0
            if qualified_tracks:
                for track in qualified_tracks:
                    # Check if any of this track's center points fall within the corridor
                    in_corridor = False
                    for cx, cy in track.center_points:
                        px = min(map_w - 1, max(0, int(cx)))
                        py = min(map_h - 1, max(0, int(cy)))
                        if component_mask[py, px] > 0:
                            supporting_ids.append(track.track_id)
                            in_corridor = True
                            break
                    if in_corridor and len(track.center_points) >= 2:
                        p0 = track.center_points[0]
                        p1 = track.center_points[-1]
                        flow_dx += (p1[0] - p0[0])
                        flow_dy += (p1[1] - p0[1])

            # Orient centerline and boundaries from entry to exit based on traffic flow
            if len(centerline) >= 2 and (abs(flow_dx) > 1e-3 or abs(flow_dy) > 1e-3):
                cl_dx = centerline[-1][0] - centerline[0][0]
                cl_dy = centerline[-1][1] - centerline[0][1]
                if (cl_dx * flow_dx + cl_dy * flow_dy) < 0:
                    centerline = centerline[::-1]
                    left_boundary, right_boundary = right_boundary[::-1], left_boundary[::-1]

            candidate_corridors.append(DetectedCorridor(
                corridor_id=corridor_id,
                centerline=centerline,
                left_boundary=left_boundary,
                right_boundary=right_boundary,
                pixel_area=area,
                mean_occupancy=mean_occ,
                max_occupancy=max_occ,
                is_curved=is_curved,
                curvature_metric=curvature,
                supporting_track_count=len(supporting_ids),
                supporting_track_ids=supporting_ids,
                corridor_mask=component_mask
            ))
            corridor_id += 1

        diagnostics["corridors_after_area_filter"] = len(candidate_corridors)

        # 6. Merge corridors that are too close (centerline proximity)
        merged = self._merge_close_corridors(candidate_corridors, occ_map, qualified_tracks)
        diagnostics["corridors_after_merge"] = len(merged)
        diagnostics["final_corridors"] = len(merged)

        # Re-index
        for i, corr in enumerate(merged, 1):
            corr.corridor_id = i

        app_logger.info(
            f"Corridor detection complete: {len(merged)} corridors from "
            f"{diagnostics['raw_components_found']} raw components "
            f"(threshold={threshold})"
        )

        return merged, diagnostics

    def _extract_centerline(
        self,
        component_mask: np.ndarray,
        occ_map: np.ndarray,
        map_w: int,
        map_h: int
    ) -> List[Tuple[float, float]]:
        """
        Extracts an ordered centerline from a corridor component.

        Strategy: Scan through the corridor by finding the centroid of each horizontal
        row-slice (or vertical column-slice, depending on dominant orientation).
        Then smooth and resample uniformly.
        """
        # Determine dominant orientation: is the corridor more vertical or horizontal?
        ys, xs = np.where(component_mask > 0)
        if len(xs) == 0:
            return []

        y_span = float(np.max(ys) - np.min(ys))
        x_span = float(np.max(xs) - np.min(xs))

        if y_span >= x_span:
            # Predominantly vertical: scan rows top to bottom
            centerline = self._scan_rows(component_mask, occ_map, map_h)
        else:
            # Predominantly horizontal: scan columns left to right
            centerline = self._scan_columns(component_mask, occ_map, map_w)

        if len(centerline) < 3:
            return centerline

        # Smooth the centerline
        centerline = self._smooth_centerline(centerline)

        # Resample to uniform number of points
        centerline = self._resample_centerline(centerline, self.centerline_num_points)

        return centerline

    def _scan_rows(
        self,
        component_mask: np.ndarray,
        occ_map: np.ndarray,
        map_h: int
    ) -> List[Tuple[float, float]]:
        """Scans each row to find the occupancy-weighted centroid X position."""
        raw_pts = []
        for row in range(map_h):
            row_mask = component_mask[row, :]
            cols = np.where(row_mask > 0)[0]
            if len(cols) < 2:
                continue

            # Weighted centroid by occupancy value
            weights = occ_map[row, cols].astype(np.float32) + 1.0
            cx = float(np.average(cols, weights=weights))
            raw_pts.append((cx, float(row)))

        return raw_pts

    def _scan_columns(
        self,
        component_mask: np.ndarray,
        occ_map: np.ndarray,
        map_w: int
    ) -> List[Tuple[float, float]]:
        """Scans each column to find the occupancy-weighted centroid Y position."""
        raw_pts = []
        for col in range(map_w):
            col_mask = component_mask[:, col]
            rows = np.where(col_mask > 0)[0]
            if len(rows) < 2:
                continue

            weights = occ_map[rows, col].astype(np.float32) + 1.0
            cy = float(np.average(rows, weights=weights))
            raw_pts.append((float(col), cy))

        return raw_pts

    def _smooth_centerline(self, pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Moving-average smoothing of centerline while preserving endpoints."""
        n = len(pts)
        if n < 5:
            return pts

        arr = np.array(pts, dtype=np.float32)
        k = min(self.centerline_smoothing, n - 1)
        if k % 2 == 0:
            k += 1
        half_k = k // 2

        smoothed = arr.copy()
        for i in range(1, n - 1):
            start = max(0, i - half_k)
            end = min(n, i + half_k + 1)
            smoothed[i] = np.mean(arr[start:end], axis=0)

        # Preserve endpoints
        smoothed[0] = arr[0]
        smoothed[-1] = arr[-1]

        return [(float(p[0]), float(p[1])) for p in smoothed]

    def _resample_centerline(
        self,
        pts: List[Tuple[float, float]],
        num_points: int
    ) -> List[Tuple[float, float]]:
        """Uniformly resample centerline to num_points along its arc length."""
        arr = np.array(pts, dtype=np.float32)
        if len(arr) < 2:
            return pts

        diffs = np.diff(arr, axis=0)
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_dist = np.insert(np.cumsum(dists), 0, 0.0)
        total_len = cum_dist[-1]

        if total_len < 1e-4:
            return pts[:1] * num_points

        target_dists = np.linspace(0.0, total_len, num_points)
        resampled_x = np.interp(target_dists, cum_dist, arr[:, 0])
        resampled_y = np.interp(target_dists, cum_dist, arr[:, 1])

        return [(float(x), float(y)) for x, y in zip(resampled_x, resampled_y)]

    def _extract_boundaries(
        self,
        component_mask: np.ndarray,
        centerline: List[Tuple[float, float]],
        map_w: int,
        map_h: int
    ) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """
        Extracts left and right boundaries from the corridor contour,
        projected perpendicular to the centerline at each centerline point.
        """
        c_arr = np.array(centerline, dtype=np.float32)
        n = len(c_arr)

        if n < 2:
            return list(centerline), list(centerline)

        # Compute tangent and normal at each centerline point
        tangents = np.zeros_like(c_arr)
        tangents[0] = c_arr[1] - c_arr[0]
        tangents[-1] = c_arr[-1] - c_arr[-2]
        for i in range(1, n - 1):
            tangents[i] = (c_arr[i + 1] - c_arr[i - 1]) / 2.0

        t_norms = np.hypot(tangents[:, 0], tangents[:, 1])[:, None] + 1e-6
        unit_tangents = tangents / t_norms
        # Normal: perpendicular to tangent (left-facing)
        normals = np.column_stack((-unit_tangents[:, 1], unit_tangents[:, 0]))

        left_pts = []
        right_pts = []

        for i in range(n):
            cx, cy = c_arr[i]
            nx, ny = normals[i]

            # Walk along the normal direction (left) until leaving the corridor
            left_dist = self._walk_to_edge(component_mask, cx, cy, nx, ny, map_w, map_h)
            right_dist = self._walk_to_edge(component_mask, cx, cy, -nx, -ny, map_w, map_h)

            left_pts.append((float(cx + left_dist * nx), float(cy + left_dist * ny)))
            right_pts.append((float(cx - right_dist * nx), float(cy - right_dist * ny)))

        return left_pts, right_pts

    def _walk_to_edge(
        self,
        mask: np.ndarray,
        cx: float, cy: float,
        nx: float, ny: float,
        map_w: int, map_h: int
    ) -> float:
        """Walks from (cx, cy) along direction (nx, ny) until leaving the mask or hitting frame edge."""
        max_walk = max(map_w, map_h)
        for step in range(1, max_walk):
            px = int(round(cx + step * nx))
            py = int(round(cy + step * ny))
            if px < 0 or px >= map_w or py < 0 or py >= map_h:
                return float(step - 1)
            if mask[py, px] == 0:
                return float(step - 1)
        return float(max_walk - 1)

    def _compute_curvature(self, centerline: List[Tuple[float, float]]) -> float:
        """
        Computes curvature as mean angular change between successive tangent vectors,
        normalized by path length. Returns 0.0 for perfectly straight lanes.
        """
        pts = np.array(centerline, dtype=np.float32)
        if len(pts) < 4:
            return 0.0

        tangents = np.diff(pts, axis=0)
        norms = np.hypot(tangents[:, 0], tangents[:, 1])
        valid = norms > 1e-3
        if np.sum(valid) < 2:
            return 0.0

        unit_t = tangents[valid] / norms[valid, None]
        dots = np.sum(unit_t[:-1] * unit_t[1:], axis=1)
        dots = np.clip(dots, -1.0, 1.0)
        angles = np.arccos(dots)

        total_length = np.sum(norms[valid])
        if total_length < 1e-3:
            return 0.0

        return float(np.sum(angles) / (total_length / 100.0))

    def _merge_close_corridors(
        self,
        corridors: List[DetectedCorridor],
        occ_map: np.ndarray,
        qualified_tracks: Optional[list] = None
    ) -> List[DetectedCorridor]:
        """
        Merges corridors whose centerlines are closer than corridor_merge_distance_px.
        Uses the corridor with the higher mean occupancy as the dominant one.
        """
        if len(corridors) <= 1:
            return corridors

        # Sort by mean occupancy descending (strongest first)
        corridors.sort(key=lambda c: c.mean_occupancy, reverse=True)

        merged: List[DetectedCorridor] = []
        consumed = set()

        for i, c1 in enumerate(corridors):
            if i in consumed:
                continue

            for j in range(i + 1, len(corridors)):
                if j in consumed:
                    continue
                c2 = corridors[j]

                # Compute mean distance between centerlines
                a1 = np.array(c1.centerline, dtype=np.float32)
                a2 = np.array(c2.centerline, dtype=np.float32)

                # Align lengths for comparison
                min_len = min(len(a1), len(a2))
                dists = np.hypot(
                    a1[:min_len, 0] - a2[:min_len, 0],
                    a1[:min_len, 1] - a2[:min_len, 1]
                )
                mean_dist = float(np.mean(dists))

                if mean_dist < self.corridor_merge_distance_px:
                    # Merge: c2 is consumed into c1
                    consumed.add(j)
                    # Merge supporting track IDs
                    merged_ids = list(set(c1.supporting_track_ids + c2.supporting_track_ids))
                    c1.supporting_track_ids = merged_ids
                    c1.supporting_track_count = len(merged_ids)
                    # Merge masks
                    if c1.corridor_mask is not None and c2.corridor_mask is not None:
                        c1.corridor_mask = np.maximum(c1.corridor_mask, c2.corridor_mask)
                    c1.pixel_area += c2.pixel_area

            merged.append(c1)

        return merged
