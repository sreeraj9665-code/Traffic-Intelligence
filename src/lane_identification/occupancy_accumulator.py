import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from src.lane_identification.trajectory_processor import QualifiedTrack
from src.utils.logger import app_logger


@dataclass
class OccupancyResult:
    """Result of the spatial occupancy accumulation step."""
    occupancy_map: np.ndarray        # Shape (H, W), dtype uint16 — unique Track ID count per pixel
    track_count: int                 # Number of qualifying tracks accumulated
    frame_size: Tuple[int, int]      # (width, height)
    max_occupancy: int               # Maximum unique Track IDs at any single pixel
    total_occupied_pixels: int       # Count of pixels with occupancy >= 1
    track_ids_used: List[int]        # List of all Track IDs that contributed
    vx_sum: np.ndarray = field(default_factory=lambda: np.array([]))  # Shape (H, W), float32 — cumulative unit dx per pixel
    vy_sum: np.ndarray = field(default_factory=lambda: np.array([]))  # Shape (H, W), float32 — cumulative unit dy per pixel


class OccupancyAccumulator:
    """
    Accumulates the spatial occupancy of qualifying vehicle bounding boxes.

    For each qualifying Track ID, records every pixel covered by its bounding box
    across all frames. Then builds an occupancy heatmap where each pixel's value is
    the count of unique Track IDs whose bounding box covered that pixel.

    Also builds a per-pixel velocity field (vx_sum, vy_sum) for directional
    streamline overlay generation.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.downscale_factor = int(cfg.get("occupancy_downscale_factor", 1))  # 1 = full res
        self.diagonal_band_width_ratio = float(cfg.get("diagonal_band_width_ratio", 0.10))
        self.diagonal_trim_start_ratio = float(cfg.get("diagonal_trim_start_ratio", 0.30))
        self.diagonal_trim_end_ratio = float(cfg.get("diagonal_trim_end_ratio", 0.30))

        # Streamline overlay configuration
        self.streamline_grid_cell_size = int(cfg.get("streamline_grid_cell_size", 32))
        self.streamline_min_confidence = float(cfg.get("streamline_min_confidence", 0.25))
        self.streamline_seed_spacing = int(cfg.get("streamline_seed_spacing", 3))
        self.streamline_step_size = float(cfg.get("streamline_step_size", 0.5))
        self.streamline_max_steps = int(cfg.get("streamline_max_steps", 120))
        streamline_color = cfg.get("streamline_color_bgr", [255, 140, 0])
        if isinstance(streamline_color, list):
            self.streamline_color_bgr = tuple(streamline_color)
        else:
            self.streamline_color_bgr = (255, 140, 0)
        self.streamline_thickness = int(cfg.get("streamline_thickness", 2))
        self.streamline_arrow_tip_length = float(cfg.get("streamline_arrow_tip_length", 0.15))

    def _get_trimmed_diagonal_polygon(
        self,
        bbox: List[float],
        motion_vec: Tuple[float, float],
        ds: int,
        map_w: int,
        map_h: int
    ) -> np.ndarray:
        """
        Constructs the trimmed diagonal core polygon inside a bounding box
        aligned with the track's motion vector.
        Chops off 30% from the bottom/entry and 30% from the top/exit (retaining 40% length),
        spanning 10% of the bounding box width along the travel diagonal.
        """
        x1, y1, x2, y2 = bbox
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        dx, dy = motion_vec

        diag_thresh = 0.20
        # If moving diagonally (significant relative displacement in both x and y)
        if abs(dx) / bw > diag_thresh and abs(dy) / bh > diag_thresh:
            if dx * dy > 0:
                # Top-Left to Bottom-Right diagonal
                p_start = np.array([x1, y1], dtype=np.float32)
                p_end = np.array([x2, y2], dtype=np.float32)
            else:
                # Bottom-Left to Top-Right diagonal
                p_start = np.array([x1, y2], dtype=np.float32)
                p_end = np.array([x2, y1], dtype=np.float32)
        elif abs(dy) >= abs(dx):
            # Predominantly vertical
            cx = (x1 + x2) / 2.0
            p_start = np.array([cx, y1], dtype=np.float32)
            p_end = np.array([cx, y2], dtype=np.float32)
        else:
            # Predominantly horizontal
            cy = (y1 + y2) / 2.0
            p_start = np.array([x1, cy], dtype=np.float32)
            p_end = np.array([x2, cy], dtype=np.float32)

        line_vec = p_end - p_start
        line_len = float(np.hypot(line_vec[0], line_vec[1]))
        if line_len < 1e-4:
            ix1 = max(0, min(map_w - 1, int(x1) // ds))
            iy1 = max(0, min(map_h - 1, int(y1) // ds))
            ix2 = max(0, min(map_w - 1, int(x2) // ds))
            iy2 = max(0, min(map_h - 1, int(y2) // ds))
            return np.array([[ix1, iy1], [ix2, iy1], [ix2, iy2], [ix1, iy2]], dtype=np.int32)

        # Normal vector perpendicular to line
        normal = np.array([-line_vec[1], line_vec[0]], dtype=np.float32) / line_len

        # Width of the diagonal band (10% of bounding box width)
        band_w = self.diagonal_band_width_ratio * bw
        half_w = max(0.5, band_w / 2.0)

        # Retain central 40% length (trim 30% from start and 30% from end)
        t_start = self.diagonal_trim_start_ratio
        t_end = 1.0 - self.diagonal_trim_end_ratio
        if t_end <= t_start:
            t_start, t_end = 0.30, 0.70

        p_a = p_start + t_start * line_vec
        p_b = p_start + t_end * line_vec

        c1 = p_a + half_w * normal
        c2 = p_a - half_w * normal
        c3 = p_b - half_w * normal
        c4 = p_b + half_w * normal

        raw_pts = np.array([c1, c2, c3, c4], dtype=np.float32)
        scaled_pts = raw_pts / float(ds)
        scaled_pts[:, 0] = np.clip(scaled_pts[:, 0], 0, map_w - 1)
        scaled_pts[:, 1] = np.clip(scaled_pts[:, 1], 0, map_h - 1)

        return scaled_pts.astype(np.int32)

    def accumulate(
        self,
        qualified_tracks: List[QualifiedTrack],
        frame_size: Tuple[int, int]
    ) -> OccupancyResult:
        """
        Builds the occupancy map and velocity field from qualified tracks'
        trimmed diagonal core polygons.

        Args:
            qualified_tracks: List of QualifiedTrack objects with bbox data.
            frame_size: (width, height) of the video frames.

        Returns:
            OccupancyResult containing the occupancy map, velocity field, and diagnostics.
        """
        fw, fh = frame_size
        ds = self.downscale_factor
        map_w = fw // ds
        map_h = fh // ds

        # Occupancy map: count of unique Track IDs per pixel
        occupancy_map = np.zeros((map_h, map_w), dtype=np.uint16)

        # Velocity field: cumulative unit-direction vectors per pixel
        vx_sum = np.zeros((map_h, map_w), dtype=np.float32)
        vy_sum = np.zeros((map_h, map_w), dtype=np.float32)

        track_ids_used = []

        for track in qualified_tracks:
            track_ids_used.append(track.track_id)

            # Create a per-track binary mask — marks all pixels this Track ID ever touched
            track_mask = np.zeros((map_h, map_w), dtype=np.uint8)

            n_boxes = len(track.bboxes)
            pts = track.center_points

            # Overall trajectory net motion fallback
            net_dx = float(pts[-1][0] - pts[0][0]) if pts else 0.0
            net_dy = float(pts[-1][1] - pts[0][1]) if pts else 1.0

            # Per-frame velocity masks: accumulate direction for each frame's polygon
            frame_motion_vecs = []

            polys = []
            for i, bbox in enumerate(track.bboxes):
                # Calculate instantaneous motion vector
                if i < n_boxes - 1 and pts and len(pts) > i + 1:
                    m_dx = float(pts[i + 1][0] - pts[i][0])
                    m_dy = float(pts[i + 1][1] - pts[i][1])
                elif i > 0 and pts and len(pts) > i:
                    m_dx = float(pts[i][0] - pts[i - 1][0])
                    m_dy = float(pts[i][1] - pts[i - 1][1])
                else:
                    m_dx, m_dy = net_dx, net_dy

                if abs(m_dx) < 1e-3 and abs(m_dy) < 1e-3:
                    m_dx, m_dy = net_dx, net_dy

                poly = self._get_trimmed_diagonal_polygon(bbox, (m_dx, m_dy), ds, map_w, map_h)
                polys.append(poly)
                cv2.fillConvexPoly(track_mask, poly, 1)

                # Compute unit direction vector for this frame
                mag = np.hypot(m_dx, m_dy)
                if mag > 0.5:  # Skip near-stationary frames to avoid noise
                    unit_dx = m_dx / mag
                    unit_dy = m_dy / mag
                else:
                    unit_dx, unit_dy = 0.0, 0.0
                frame_motion_vecs.append((poly, unit_dx, unit_dy))

            # Connect consecutive trimmed core polygons along the trajectory
            for i in range(n_boxes - 1):
                comb = np.vstack((polys[i], polys[i + 1]))
                hull = cv2.convexHull(comb)
                cv2.fillConvexPoly(track_mask, hull, 1)

            # Add this track's binary mask to the occupancy map
            occupancy_map += track_mask.astype(np.uint16)

            # Accumulate unit direction vectors into the velocity field
            # Use the track's net motion direction for all pixels touched by this track
            net_mag = np.hypot(net_dx, net_dy)
            if net_mag > 0.5:
                track_unit_dx = net_dx / net_mag
                track_unit_dy = net_dy / net_mag
            else:
                track_unit_dx, track_unit_dy = 0.0, 0.0

            # Deposit net direction into every pixel this track covered
            track_pixels = track_mask > 0
            vx_sum[track_pixels] += track_unit_dx
            vy_sum[track_pixels] += track_unit_dy

        max_occ = int(np.max(occupancy_map)) if occupancy_map.size > 0 else 0
        total_occupied = int(np.count_nonzero(occupancy_map))

        app_logger.info(
            f"Occupancy accumulation complete: {len(qualified_tracks)} tracks, "
            f"max occupancy={max_occ}, occupied pixels={total_occupied}/{map_h * map_w}"
        )

        return OccupancyResult(
            occupancy_map=occupancy_map,
            track_count=len(qualified_tracks),
            frame_size=frame_size,
            max_occupancy=max_occ,
            total_occupied_pixels=total_occupied,
            track_ids_used=track_ids_used,
            vx_sum=vx_sum,
            vy_sum=vy_sum
        )

    @staticmethod
    def generate_heatmap_image(
        occupancy_map: np.ndarray,
        colormap: int = None,
        vx_sum: Optional[np.ndarray] = None,
        vy_sum: Optional[np.ndarray] = None,
        streamline_config: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        """
        Generates a colored heatmap image from the occupancy map.
        Green = high occupancy (many Track IDs), Red = low occupancy (few Track IDs).

        If vx_sum/vy_sum velocity fields are provided, overlays blue directional
        streamlines showing predominant traffic flow direction.

        Args:
            occupancy_map: 2D array of unique Track ID counts per pixel.
            colormap: OpenCV colormap constant. Default uses a custom green-to-red mapping.
            vx_sum: Optional velocity field X component (float32, same shape as occupancy_map).
            vy_sum: Optional velocity field Y component (float32, same shape as occupancy_map).
            streamline_config: Optional dict of streamline rendering parameters.

        Returns:
            BGR image of shape (H, W, 3).
        """
        import cv2

        if occupancy_map.size == 0 or np.max(occupancy_map) == 0:
            h, w = occupancy_map.shape if occupancy_map.ndim == 2 else (1080, 1920)
            return np.zeros((h, w, 3), dtype=np.uint8)

        # Normalize to 0-255
        max_val = float(np.max(occupancy_map))
        normalized = (occupancy_map.astype(np.float32) / max_val * 255.0).astype(np.uint8)

        # Use COLORMAP_JET but remap so that:
        # High occupancy (255) → Green, Low occupancy (1-50) → Red
        # We'll use a custom LUT: Red(0) → Yellow(85) → Green(170) → Cyan(255)
        # Actually, OpenCV's COLORMAP_JET goes Blue→Cyan→Green→Yellow→Red
        # We want the inverse: Red (low) → Green (high)
        # So we flip the normalized values: high occupancy → high value → gets red in JET
        # Then we flip the result. Simpler: use (255 - normalized) with JET to invert.

        # Alternatively use a simpler approach: build a custom colormap
        # Red (low) → Yellow (mid) → Green (high)
        heatmap = np.zeros((*occupancy_map.shape, 3), dtype=np.uint8)

        # Create smooth Red→Yellow→Green gradient
        # For pixels with occupancy > 0
        mask = normalized > 0
        vals = normalized[mask].astype(np.float32)

        # R channel: 255 at low, 0 at high
        r = np.clip(255.0 - vals * 2.0, 0, 255).astype(np.uint8)
        # G channel: 0 at low, 255 at high
        g = np.clip(vals * 2.0, 0, 255).astype(np.uint8)
        # B channel: minimal
        b = np.zeros_like(r)

        # BGR format
        heatmap[mask, 0] = b
        heatmap[mask, 1] = g
        heatmap[mask, 2] = r

        # Overlay directional streamlines if velocity field is provided
        if vx_sum is not None and vy_sum is not None and vx_sum.size > 0 and vy_sum.size > 0:
            heatmap = OccupancyAccumulator._overlay_streamlines(
                heatmap, occupancy_map, vx_sum, vy_sum, streamline_config
            )

        return heatmap

    @staticmethod
    def _overlay_streamlines(
        heatmap: np.ndarray,
        occupancy_map: np.ndarray,
        vx_sum: np.ndarray,
        vy_sum: np.ndarray,
        config: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        """
        Overlays directional streamlines on top of a density heatmap.

        Algorithm:
        1. Compute per-pixel mean direction and directional confidence.
        2. Downsample to a coarse direction grid.
        3. Seed particles at regular intervals on occupied, confident cells.
        4. Trace streamlines via Euler forward integration.
        5. Render blue gradient streamlines (light blue = low confidence, deep blue = high confidence)
           with arrowheads onto the heatmap.

        Args:
            heatmap: BGR heatmap image to draw onto (modified in place and returned).
            occupancy_map: uint16 occupancy count per pixel.
            vx_sum: float32 cumulative unit-dx per pixel.
            vy_sum: float32 cumulative unit-dy per pixel.
            config: Optional streamline rendering parameters.

        Returns:
            Modified heatmap with streamlines overlaid.
        """
        cfg = config or {}
        cell_size = int(cfg.get("streamline_grid_cell_size", 32))
        min_confidence = float(cfg.get("streamline_min_confidence", 0.25))
        seed_spacing = int(cfg.get("streamline_seed_spacing", 3))
        step_size = float(cfg.get("streamline_step_size", 0.5))
        max_steps = int(cfg.get("streamline_max_steps", 120))
        thickness = int(cfg.get("streamline_thickness", 2))
        arrow_interval = float(cfg.get("streamline_arrow_interval", 75.0))
        arrow_size = float(cfg.get("streamline_arrow_size", max(11.0, float(thickness) * 4.5)))
        map_h, map_w = occupancy_map.shape

        # --- Phase 1: Compute per-pixel mean direction and confidence ---
        occ_f = occupancy_map.astype(np.float32)
        occ_safe = np.where(occ_f > 0, occ_f, 1.0)

        # Mean direction at each pixel
        mean_vx = vx_sum / occ_safe
        mean_vy = vy_sum / occ_safe

        # Zero out where occupancy is zero
        no_occ = occ_f == 0
        mean_vx[no_occ] = 0.0
        mean_vy[no_occ] = 0.0

        # Directional confidence = magnitude of mean unit vector [0, 1]
        confidence = np.sqrt(mean_vx ** 2 + mean_vy ** 2)

        # --- Phase 2: Downsample to coarse grid ---
        grid_h = max(1, map_h // cell_size)
        grid_w = max(1, map_w // cell_size)

        grid_vx = np.zeros((grid_h, grid_w), dtype=np.float32)
        grid_vy = np.zeros((grid_h, grid_w), dtype=np.float32)
        grid_conf = np.zeros((grid_h, grid_w), dtype=np.float32)
        grid_occ = np.zeros((grid_h, grid_w), dtype=np.float32)

        for gy in range(grid_h):
            for gx in range(grid_w):
                y0 = gy * cell_size
                y1 = min((gy + 1) * cell_size, map_h)
                x0 = gx * cell_size
                x1 = min((gx + 1) * cell_size, map_w)

                cell_occ = occ_f[y0:y1, x0:x1]
                total_occ = float(np.sum(cell_occ))

                if total_occ < 1.0:
                    continue

                grid_occ[gy, gx] = total_occ
                cell_vx_sum = float(np.sum(vx_sum[y0:y1, x0:x1]))
                cell_vy_sum = float(np.sum(vy_sum[y0:y1, x0:x1]))

                # Mean direction for the cell
                mvx = cell_vx_sum / total_occ
                mvy = cell_vy_sum / total_occ

                mag = np.hypot(mvx, mvy)
                grid_vx[gy, gx] = mvx
                grid_vy[gy, gx] = mvy
                grid_conf[gy, gx] = min(1.0, mag)

        # --- Phase 3: Seed and trace streamlines ---
        streamlines = []  # List of (path_pixel_coords, avg_confidence)

        # Build seed mask: occupied cells with sufficient confidence
        seed_mask = (grid_conf >= min_confidence) & (grid_occ > 0)

        for gy in range(0, grid_h, seed_spacing):
            for gx in range(0, grid_w, seed_spacing):
                if not seed_mask[gy, gx]:
                    continue

                # Euler forward integration
                path_grid = [(float(gx), float(gy))]
                px, py = float(gx), float(gy)
                conf_accum = []

                for _ in range(max_steps):
                    # Bilinear interpolation of velocity field
                    vx_interp, vy_interp, c_interp = OccupancyAccumulator._bilinear_sample(
                        grid_vx, grid_vy, grid_conf, px, py
                    )

                    mag = np.hypot(vx_interp, vy_interp)
                    if mag < 1e-4 or c_interp < min_confidence * 0.5:
                        break

                    # Normalize and step
                    dx_step = step_size * vx_interp / mag
                    dy_step = step_size * vy_interp / mag

                    px += dx_step
                    py += dy_step
                    conf_accum.append(c_interp)

                    # Bounds check
                    if px < 0 or px >= grid_w - 0.5 or py < 0 or py >= grid_h - 0.5:
                        # Clip final point to bounds for the arrow
                        px = max(0.0, min(float(grid_w - 1), px))
                        py = max(0.0, min(float(grid_h - 1), py))
                        path_grid.append((px, py))
                        break

                    path_grid.append((px, py))

                # Only keep streamlines with at least 3 points
                if len(path_grid) >= 3 and conf_accum:
                    avg_conf = float(np.mean(conf_accum))
                    streamlines.append((path_grid, avg_conf))

        # --- Phase 4: Render streamlines onto heatmap ---
        if not streamlines:
            return heatmap

        img_out = heatmap.copy()

        for path_grid, avg_conf in streamlines:
            # Convert grid coords to pixel coords
            path_px = [(int(gx * cell_size + cell_size / 2),
                        int(gy * cell_size + cell_size / 2))
                       for gx, gy in path_grid]

            # Clamp to image bounds
            path_px = [(max(0, min(map_w - 1, x)), max(0, min(map_h - 1, y)))
                       for x, y in path_px]

            if len(path_px) < 2:
                continue

            # Compute blue color gradient based on confidence:
            # Low confidence → light blue (200, 180, 120) BGR
            # High confidence → pure deep blue (255, 50, 0) BGR
            # Confidence is in [0, 1], but streamlines only exist where conf >= min_confidence
            # Map the actual range [min_confidence, 1.0] → [0, 1] for gradient
            conf_range = max(0.01, 1.0 - min_confidence)
            t = max(0.0, min(1.0, (avg_conf - min_confidence) / conf_range))

            # Interpolate BGR: light blue → deep blue
            # Light blue: B=200, G=180, R=120
            # Deep blue:  B=255, G=50,  R=0
            b_val = int(200 + t * 55)     # 200 → 255
            g_val = int(180 - t * 130)    # 180 → 50
            r_val = int(120 - t * 120)    # 120 → 0
            line_color = (b_val, g_val, r_val)

            # Compute opacity (alpha blending): 0.4 at min confidence → 1.0 at full confidence
            alpha = 0.4 + 0.6 * t

            # Draw the streamline polyline
            pts_arr = np.array(path_px, dtype=np.int32).reshape(-1, 1, 2)

            overlay = img_out.copy()
            cv2.polylines(overlay, [pts_arr], isClosed=False,
                          color=line_color, thickness=thickness, lineType=cv2.LINE_AA)

            # Compute cumulative segment lengths along streamline
            seg_lengths = []
            cum_dists = [0.0]
            for i in range(len(path_px) - 1):
                d = float(np.hypot(path_px[i + 1][0] - path_px[i][0],
                                   path_px[i + 1][1] - path_px[i][1]))
                seg_lengths.append(d)
                cum_dists.append(cum_dists[-1] + d)

            total_len = cum_dists[-1]

            # Place arrowheads at equal intervals along the streamline
            if total_len >= 12.0:
                target_dists = []
                if total_len <= arrow_interval:
                    # Single arrow placed towards the end of a short streamline
                    target_dists.append(total_len * 0.75)
                else:
                    # Multiple arrows spaced at equal intervals
                    d_pos = arrow_interval
                    while d_pos <= total_len - 15.0:
                        target_dists.append(d_pos)
                        d_pos += arrow_interval
                    # Always include one near the terminal end
                    target_dists.append(total_len - 4.0)

                for td in target_dists:
                    # Find segment containing td
                    s_idx = 0
                    for k in range(len(seg_lengths)):
                        if cum_dists[k] <= td <= cum_dists[k + 1]:
                            s_idx = k
                            break
                    else:
                        s_idx = len(seg_lengths) - 1

                    p1 = path_px[s_idx]
                    p2 = path_px[s_idx + 1]
                    slen = seg_lengths[s_idx]
                    if slen < 1e-3:
                        continue

                    frac = (td - cum_dists[s_idx]) / slen
                    frac = max(0.0, min(1.0, frac))

                    arr_x = p1[0] + frac * (p2[0] - p1[0])
                    arr_y = p1[1] + frac * (p2[1] - p1[1])
                    tan_x = (p2[0] - p1[0]) / slen
                    tan_y = (p2[1] - p1[1]) / slen

                    OccupancyAccumulator._draw_arrowhead(
                        overlay, arr_x, arr_y, tan_x, tan_y, line_color, size=arrow_size
                    )

            # Alpha-blend the streamline overlay
            cv2.addWeighted(overlay, alpha, img_out, 1.0 - alpha, 0, img_out)

        return img_out

    @staticmethod
    def _draw_arrowhead(
        img: np.ndarray,
        center_x: float,
        center_y: float,
        tangent_x: float,
        tangent_y: float,
        color: Tuple[int, int, int],
        size: float = 12.0
    ) -> None:
        """
        Draws a sharp, anti-aliased filled chevron arrowhead oriented along (tangent_x, tangent_y).
        """
        mag = np.hypot(tangent_x, tangent_y)
        if mag < 1e-4:
            return

        ux = tangent_x / mag
        uy = tangent_y / mag
        nx = -uy
        ny = ux

        # Tip
        tip_x = center_x + ux * (size * 0.6)
        tip_y = center_y + uy * (size * 0.6)

        # Left wing
        left_x = center_x - ux * (size * 0.4) + nx * (size * 0.45)
        left_y = center_y - uy * (size * 0.4) + ny * (size * 0.45)

        # Right wing
        right_x = center_x - ux * (size * 0.4) - nx * (size * 0.45)
        right_y = center_y - uy * (size * 0.4) - ny * (size * 0.45)

        # Rear notch (indented towards tip for sleek chevron)
        notch_x = center_x - ux * (size * 0.15)
        notch_y = center_y - uy * (size * 0.15)

        poly = np.array([
            [int(round(tip_x)), int(round(tip_y))],
            [int(round(left_x)), int(round(left_y))],
            [int(round(notch_x)), int(round(notch_y))],
            [int(round(right_x)), int(round(right_y))]
        ], dtype=np.int32)

        cv2.fillPoly(img, [poly], color=color, lineType=cv2.LINE_AA)

    @staticmethod
    def _bilinear_sample(
        grid_vx: np.ndarray,
        grid_vy: np.ndarray,
        grid_conf: np.ndarray,
        px: float,
        py: float
    ) -> Tuple[float, float, float]:
        """
        Bilinear interpolation of the coarse velocity field at sub-cell position (px, py).
        Returns interpolated (vx, vy, confidence).
        """
        gh, gw = grid_vx.shape

        # Clamp to valid range
        px = max(0.0, min(float(gw - 1), px))
        py = max(0.0, min(float(gh - 1), py))

        ix = int(px)
        iy = int(py)
        fx = px - ix
        fy = py - iy

        # Clamp neighbor indices
        ix1 = min(ix + 1, gw - 1)
        iy1 = min(iy + 1, gh - 1)

        # Bilinear weights
        w00 = (1 - fx) * (1 - fy)
        w10 = fx * (1 - fy)
        w01 = (1 - fx) * fy
        w11 = fx * fy

        vx_val = w00 * grid_vx[iy, ix] + w10 * grid_vx[iy, ix1] + \
                 w01 * grid_vx[iy1, ix] + w11 * grid_vx[iy1, ix1]
        vy_val = w00 * grid_vy[iy, ix] + w10 * grid_vy[iy, ix1] + \
                 w01 * grid_vy[iy1, ix] + w11 * grid_vy[iy1, ix1]
        c_val = w00 * grid_conf[iy, ix] + w10 * grid_conf[iy, ix1] + \
                w01 * grid_conf[iy1, ix] + w11 * grid_conf[iy1, ix1]

        return float(vx_val), float(vy_val), float(c_val)
