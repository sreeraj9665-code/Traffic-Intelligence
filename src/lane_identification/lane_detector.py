import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union
import pandas as pd

from src.lane_identification.trajectory_processor import (
    TrajectoryProcessor, RawTrackTrajectory, QualifiedTrack
)
from src.lane_identification.occupancy_accumulator import (
    OccupancyAccumulator, OccupancyResult
)
from src.lane_identification.corridor_detector import (
    CorridorDetector, DetectedCorridor
)
from src.lane_identification.lane_geometry import (
    LaneGeometryEngine, LaneGeometry
)
from src.lane_identification.lane_validator import (
    LaneValidator, ValidatedLane
)
from src.lane_identification.clustering_detector import (
    LaneClusteringDetector
)
from src.utils.logger import app_logger


# Distinct, vibrant palette for lanes (BGR)
LANE_PALETTE_BGR = [
    (255, 229, 0),    # Cyan (#00e5ff)
    (0, 212, 255),    # Gold (#ffd400)
    (216, 79, 255),   # Magenta (#ff4fd8)
    (255, 255, 255),  # White (#ffffff)
    (255, 136, 179),  # Purple (#b388ff)
    (3, 255, 118),    # Neon Lime (#76ff03)
    (0, 145, 255),    # Orange (#ff9100)
    (118, 230, 0),    # Green (#00e676)
    (82, 82, 255),    # Coral (#ff5252)
]


# Vehicle class categories for diagnostic heatmap exports
HEATMAP_CATEGORIES = {
    "all_vehicles": None,
    "only_cars": {"hatchback", "sedan", "suv", "muv", "car", "van", "passengercar", "automobile"},
    "only_bikes": {"two-wheeler", "2w", "twowheeler", "two_wheeler", "motorcycle", "motorbike", "scooter", "bike", "bicycle", "cycle"},
    "only_three_wheelers": {"three-wheeler", "3w", "threewheeler", "auto", "autorickshaw", "rickshaw"},
    "only_heavy_vehicles": {"truck", "bus", "mini-bus", "minibus"},
    "all_lcvs": {"lcv", "tempo-traveller", "tempo", "tempotraveller"},
    "all_trucks": {"truck"},
    "all_buses": {"bus", "mini-bus", "minibus"}
}


class LaneDetector:
    """
    Unified router and coordinator for Automatic Lane Identification.

    Supported Algorithms:
    1. 'clustering' (Default / Superior):
       - Stage A: Trajectory movement agglomerative clustering with heading penalties.
       - Stage B: Lateral position normalization with ground-depth horizon cue.
       - Tied-variance Gaussian Mixture Model (BIC) on 4W+ anchors.
       - Pass 2: Dense 2W/3W kerbside stream separation.
       - Nearest lane vehicle assignment and smoothed centerline / envelope extraction.

    2. 'spatial_occupancy' (Classic):
       - Continuous bounding-box spatial occupancy accumulation with 10% diagonal band.
       - Connected component valley separation and multi-factor scoring.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.lane_method = str(self.config.get("lane_method", self.config.get("method", "clustering"))).lower().strip()

        # Classic spatial occupancy modules
        self.processor = TrajectoryProcessor(self.config)
        self.accumulator = OccupancyAccumulator(self.config)
        self.corridor_detector = CorridorDetector(self.config)
        self.geometry_engine = LaneGeometryEngine(self.config)
        self.validator = LaneValidator(self.config)

        # Advanced GMM clustering module
        self.clustering_detector = LaneClusteringDetector(self.config)

        self.last_qualified_tracks: List[QualifiedTrack] = []
        self.last_occupancy_result: Optional[OccupancyResult] = None
        self.last_corridors: List[DetectedCorridor] = []
        self.last_validated_lanes: List[ValidatedLane] = []
        self.last_heatmap_image: Optional[np.ndarray] = None
        self.last_categorized_heatmaps: Dict[str, np.ndarray] = {}
        self.last_diagnostics: Dict[str, Any] = {}
        self.last_video_id: str = "video"

    def detect_lanes(
        self,
        detection_logs: Union[List[Dict[str, Any]], pd.DataFrame, str, Path],
        video_id: str = "video",
        frame_size: Tuple[int, int] = (1920, 1080)
    ) -> List[ValidatedLane]:
        """
        Executes the configured lane discovery pipeline.
        """
        self.last_video_id = video_id
        fw, fh = frame_size

        if self.lane_method in ("clustering", "gmm", "advanced"):
            # Execute Advanced Movement & Lateral GMM Clustering
            validated_lanes = self.clustering_detector.detect_lanes(
                detection_logs,
                video_id=video_id,
                frame_size=frame_size
            )
            self.last_validated_lanes = validated_lanes
            self.last_diagnostics = self.clustering_detector.last_diagnostics

            # Also generate occupancy heatmaps for diagnostic export
            try:
                raw_logs = detection_logs if isinstance(detection_logs, list) else []
                if not raw_logs and hasattr(self.clustering_detector, 'last_tracks_data'):
                    raw_tracks = self.processor.extract_from_detection_logs(detection_logs if isinstance(detection_logs, list) else [])
                else:
                    raw_tracks = self.processor.extract_from_detection_logs(raw_logs)

                if raw_tracks:
                    all_qualified_tracks = self.processor.process_all_classes(raw_tracks)
                    occupancy_result = self.accumulator.accumulate(all_qualified_tracks, frame_size)
                    self.last_occupancy_result = occupancy_result
                    self.last_heatmap_image = OccupancyAccumulator.generate_heatmap_image(
                        occupancy_result.occupancy_map,
                        vx_sum=occupancy_result.vx_sum,
                        vy_sum=occupancy_result.vy_sum,
                        streamline_config=self.config
                    )
                    self.last_categorized_heatmaps = {}
                    for cat_name, valid_classes in HEATMAP_CATEGORIES.items():
                        if valid_classes is None:
                            cat_tracks = all_qualified_tracks
                        else:
                            cat_tracks = [
                                t for t in all_qualified_tracks
                                if t.class_name.lower().strip().replace(" ", "").replace("-", "").replace("_", "") in valid_classes
                            ]
                        cat_occ = self.accumulator.accumulate(cat_tracks, frame_size)
                        self.last_categorized_heatmaps[cat_name] = OccupancyAccumulator.generate_heatmap_image(
                            cat_occ.occupancy_map,
                            vx_sum=cat_occ.vx_sum,
                            vy_sum=cat_occ.vy_sum,
                            streamline_config=self.config
                        )
            except Exception as heat_ex:
                app_logger.debug(f"Heatmap generation auxiliary step info: {heat_ex}")

            return validated_lanes

        else:
            # Execute Classic Spatial Occupancy Pipeline
            raw_logs = detection_logs if isinstance(detection_logs, list) else []
            raw_tracks = self.processor.extract_from_detection_logs(raw_logs)
            all_qualified_tracks = self.processor.process_all_classes(raw_tracks)
            qualified_tracks, proc_stats = self.processor.process(raw_tracks)
            self.last_qualified_tracks = qualified_tracks

            occupancy_result = self.accumulator.accumulate(qualified_tracks, frame_size)
            self.last_occupancy_result = occupancy_result

            self.last_heatmap_image = OccupancyAccumulator.generate_heatmap_image(
                occupancy_result.occupancy_map,
                vx_sum=occupancy_result.vx_sum,
                vy_sum=occupancy_result.vy_sum,
                streamline_config=self.config
            )

            self.last_categorized_heatmaps = {}
            for cat_name, valid_classes in HEATMAP_CATEGORIES.items():
                if valid_classes is None:
                    cat_tracks = all_qualified_tracks
                else:
                    cat_tracks = [
                        t for t in all_qualified_tracks
                        if t.class_name.lower().strip().replace(" ", "").replace("-", "").replace("_", "") in valid_classes
                    ]
                cat_occ = self.accumulator.accumulate(cat_tracks, frame_size)
                self.last_categorized_heatmaps[cat_name] = OccupancyAccumulator.generate_heatmap_image(
                    cat_occ.occupancy_map,
                    vx_sum=cat_occ.vx_sum,
                    vy_sum=cat_occ.vy_sum,
                    streamline_config=self.config
                )

            corridors, corridor_stats = self.corridor_detector.detect_corridors(
                occupancy_result, qualified_tracks
            )
            self.last_corridors = corridors

            geometries = [
                self.geometry_engine.generate_lane_geometry(c, frame_width=fw, frame_height=fh)
                for c in corridors
            ]

            validated_lanes, val_stats = self.validator.validate_and_score(corridors, geometries)
            self.last_validated_lanes = validated_lanes

            self.last_diagnostics = {
                "method": "spatial_occupancy",
                "video_id": video_id,
                "frame_dimensions": [fw, fh],
                "track_qualification": proc_stats,
                "occupancy": {
                    "total_tracks_accumulated": occupancy_result.track_count,
                    "max_occupancy_value": occupancy_result.max_occupancy,
                    "total_occupied_pixels": occupancy_result.total_occupied_pixels,
                    "occupancy_map_shape": list(occupancy_result.occupancy_map.shape)
                },
                "corridor_detection": corridor_stats,
                "validation": val_stats,
                "discovered_lanes_count": len(validated_lanes),
                "lanes": [
                    {
                        "lane_id": l.lane_id,
                        "trajectory_count": l.trajectory_count,
                        "confidence": l.confidence,
                        "length_px": l.geometry.length_px,
                        "average_width_px": l.geometry.average_width_px,
                        "curvature_metric": l.geometry.curvature_metric,
                        "is_curved": l.is_curved,
                        "entry_border": l.geometry.entry_border,
                        "exit_border": l.geometry.exit_border,
                        "mean_occupancy": l.mean_occupancy,
                        "supporting_track_ids": l.supporting_track_ids[:20],
                        "notes": l.validation_notes
                    }
                    for l in validated_lanes
                ]
            }

            app_logger.info(
                f"Lane Identification complete for '{video_id}': "
                f"Found {len(validated_lanes)} official lanes from {len(qualified_tracks)} qualified tracks."
            )
            return validated_lanes

    def to_lanes_json_dict(self, video_id: str = "video") -> Dict[str, Any]:
        """Converts validated lanes into the standard machine-readable lanes.json schema."""
        return {
            "video_id": video_id,
            "lane_count": len(self.last_validated_lanes),
            "lanes": [
                {
                    "lane_id": f"L{l.lane_id}",
                    "numeric_id": l.lane_id,
                    "direction": getattr(l, "direction_name", "N/A"),
                    "centerline_points": l.geometry.centerline,
                    "lane_boundary_left": l.geometry.lane_boundary_left,
                    "lane_boundary_right": l.geometry.lane_boundary_right,
                    "trajectory_count": l.trajectory_count,
                    "anchor_vehicles": getattr(l, "n_anchor_vehicles", 0),
                    "supporting_track_ids": l.supporting_track_ids,
                    "curvature_metric": l.geometry.curvature_metric,
                    "is_curved": l.is_curved,
                    "confidence": l.confidence,
                    "average_width": l.geometry.average_width_px,
                    "mean_occupancy": l.mean_occupancy,
                    "entry_border": l.geometry.entry_border,
                    "exit_border": l.geometry.exit_border
                }
                for l in self.last_validated_lanes
            ]
        }

    def export_lanes_json(self, output_path: str, video_id: str = "video") -> None:
        """Saves lanes.json to disk."""
        if self.lane_method in ("clustering", "gmm", "advanced") and hasattr(self.clustering_detector, 'export_lanes_json'):
            self.clustering_detector.export_lanes_json(output_path, video_id=video_id)
        else:
            out_data = self.to_lanes_json_dict(video_id)
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(out_data, f, indent=4)
            app_logger.info(f"Exported lanes.json to {output_path}")

    def export_track_assignments_csv(self, output_path: str) -> None:
        """Exports track-to-lane assignments (track_lane_assignment.csv)."""
        if hasattr(self.clustering_detector, 'export_track_assignments_csv'):
            self.clustering_detector.export_track_assignments_csv(output_path)

    def export_overlay_image(self, output_path: str, heatmap_path: Optional[str] = None) -> None:
        """Exports high-resolution dual-panel visualization (lanes_overlay.png)."""
        if hasattr(self.clustering_detector, 'export_overlay_image'):
            self.clustering_detector.export_overlay_image(output_path, heatmap_path=heatmap_path)

    def export_diagnostics_json(self, output_path: str) -> None:
        """Saves diagnostics report JSON to disk."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.last_diagnostics, f, indent=4)
        app_logger.info(f"Exported lane diagnostics to {output_path}")

    def export_heatmap_image(self, output_path: str) -> None:
        """Saves the occupancy heatmap as a PNG image for visual inspection."""
        if self.last_heatmap_image is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(output_path, self.last_heatmap_image)
            app_logger.info(f"Exported occupancy heatmap to {output_path}")

    def export_heatmaps_folder(self, output_dir: str) -> None:
        """Exports all categorized heatmaps to a folder."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for cat_name, img in self.last_categorized_heatmaps.items():
            if img is not None:
                img_file = out_path / f"heatmap_{cat_name}.png"
                cv2.imwrite(str(img_file), img)
        app_logger.info(f"Exported {len(self.last_categorized_heatmaps)} categorized heatmaps to {output_dir}")

    def format_diagnostic_report_text(self) -> str:
        """Returns a human-readable text diagnostic report."""
        d = self.last_diagnostics
        if not d:
            return "No lane diagnostics available."

        tp = d.get("track_qualification", {})
        occ = d.get("occupancy", {})
        cd = d.get("corridor_detection", {})
        vl = d.get("validation", {})

        lines = [
            "=" * 60,
            " AUTOMATIC LANE IDENTIFICATION DIAGNOSTIC REPORT",
            f" (Method: {d.get('method', 'N/A')})",
            "=" * 60,
            f"Video ID: {d.get('video_id', 'N/A')}",
            f"Frame Dimensions: {d.get('frame_dimensions', 'N/A')}",
            "-" * 60,
            "TRACK QUALIFICATION:",
            f"  Total Track IDs Analyzed: {tp.get('total_tracks', 0)}",
            f"  Qualified Tracks: {tp.get('qualified_tracks', 0)}",
            f"    - Rejected (non-car classes): {tp.get('rejected_non_car_classes', 0)}",
            f"    - Rejected (few points): {tp.get('rejected_few_points', 0)}",
            f"    - Rejected (short duration): {tp.get('rejected_short_duration', 0)}",
            f"    - Rejected (short distance): {tp.get('rejected_short_distance', 0)}",
            f"    - Rejected (low confidence): {tp.get('rejected_low_confidence', 0)}",
            f"    - Rejected (excessive frame gaps): {tp.get('rejected_excessive_gap', 0)}",
            "-" * 60,
            "SPATIAL OCCUPANCY:",
            f"  Tracks Accumulated: {occ.get('total_tracks_accumulated', 0)}",
            f"  Max Occupancy (peak unique Track IDs at a pixel): {occ.get('max_occupancy_value', 0)}",
            f"  Total Occupied Pixels: {occ.get('total_occupied_pixels', 0)}",
            "-" * 60,
            "CORRIDOR DETECTION:",
            f"  Occupancy Threshold Used: {cd.get('threshold_used', 0)}",
            f"  Raw Connected Components: {cd.get('raw_components_found', 0)}",
            f"  After Area Filter: {cd.get('corridors_after_area_filter', 0)}",
            f"  After Merge: {cd.get('corridors_after_merge', 0)}",
            "-" * 60,
            "VALIDATION:",
            f"  Candidates Evaluated: {vl.get('candidates_evaluated', 0)}",
            f"  Rejected (low support): {vl.get('rejected_low_support', 0)}",
            f"  Rejected (low confidence): {vl.get('rejected_low_confidence', 0)}",
            f"  Rejected (overlap merged): {vl.get('rejected_overlap_merged', 0)}",
            f"  Rejected (unphysical): {vl.get('rejected_unphysical', 0)}",
            f"  Final Accepted Lanes: {d.get('discovered_lanes_count', len(self.last_validated_lanes))}",
            "=" * 60,
        ]

        for lane in d.get("lanes", []):
            lines.extend([
                f"Lane {lane.get('lane_id')}:",
                f"  Supporting Tracks: {lane.get('trajectory_count', 0)}",
                f"  Confidence: {lane.get('confidence', 0.0):.2f}",
                f"  Length: {lane.get('length_px', 0.0):.1f} px | Avg Width: {lane.get('average_width_px', 0.0):.1f} px",
                "-" * 40
            ])

        return "\n".join(lines)

    @staticmethod
    def draw_lanes(
        image: np.ndarray,
        lanes: List[ValidatedLane],
        show_boundaries: bool = True,
        show_badges: bool = True,
        **kwargs
    ) -> np.ndarray:
        """
        Renders discovered lanes (centerlines, translucent envelopes, direction arrows, and badges) onto an image.
        """
        if not lanes or image is None or image.size == 0:
            return image

        img_out = image.copy()
        h, w = img_out.shape[:2]

        for idx, lane in enumerate(lanes):
            color = LANE_PALETTE_BGR[(lane.lane_id - 1) % len(LANE_PALETTE_BGR)]
            geom = lane.geometry

            # 1. Lane Boundary Envelope (Translucent corridor)
            if show_boundaries and geom.lane_boundary_left and geom.lane_boundary_right:
                left_pts = np.array(geom.lane_boundary_left, dtype=np.int32)
                right_pts = np.array(geom.lane_boundary_right, dtype=np.int32)

                if len(left_pts) >= 2 and len(right_pts) >= 2:
                    polygon_pts = np.vstack((left_pts, right_pts[::-1]))
                    overlay = img_out.copy()
                    cv2.fillPoly(overlay, [polygon_pts], color)
                    cv2.addWeighted(overlay, 0.16, img_out, 0.84, 0, img_out)

                    # Subtle boundary outline
                    cv2.polylines(img_out, [left_pts], isClosed=False, color=color, thickness=1, lineType=cv2.LINE_AA)
                    cv2.polylines(img_out, [right_pts], isClosed=False, color=color, thickness=1, lineType=cv2.LINE_AA)

            # 2. Lane Centerline (Black background stroke for high contrast + vibrant inner line)
            c_pts = np.array(geom.centerline, dtype=np.int32)
            if len(c_pts) >= 2:
                cv2.polylines(img_out, [c_pts], isClosed=False, color=(0, 0, 0), thickness=6, lineType=cv2.LINE_AA)
                cv2.polylines(img_out, [c_pts], isClosed=False, color=color, thickness=3, lineType=cv2.LINE_AA)

                # 3. Directional Arrowheads along centerline
                arrow_indices = []
                if len(c_pts) >= 6:
                    arrow_indices = [int(len(c_pts) * 0.40), int(len(c_pts) * 0.75)]
                elif len(c_pts) >= 3:
                    arrow_indices = [int(len(c_pts) * 0.60)]

                for a_idx in arrow_indices:
                    p1 = c_pts[max(0, a_idx - 1)]
                    p2 = c_pts[min(len(c_pts) - 1, a_idx + 1)]
                    if np.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 2:
                        cv2.arrowedLine(img_out, tuple(p1), tuple(p2), (0, 0, 0), 5, cv2.LINE_AA, tipLength=0.45)
                        cv2.arrowedLine(img_out, tuple(p1), tuple(p2), color, 3, cv2.LINE_AA, tipLength=0.45)

                # 4. Modern Info Badge
                if show_badges:
                    badge_idx = int(len(c_pts) * 0.50)
                    bx, by = int(c_pts[badge_idx][0]), int(c_pts[badge_idx][1])

                    dir_str = getattr(lane, 'direction_name', 'N/A')
                    if dir_str == 'N/A':
                        dir_str = "Curved" if getattr(lane, 'is_curved', False) else "Straight"

                    badge_txt = f" L{lane.lane_id} [{dir_str}] (N={lane.trajectory_count}) "
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.45
                    font_thick = 1
                    (tw, th), baseline = cv2.getTextSize(badge_txt, font, font_scale, font_thick)

                    bx = max(10, min(w - tw - 12, bx - tw // 2))
                    by = max(th + 10, min(h - 10, by))

                    # Badge background & border
                    cv2.rectangle(img_out, (bx - 2, by - th - 4), (bx + tw + 2, by + 4), (15, 23, 42), -1)
                    cv2.rectangle(img_out, (bx - 2, by - th - 4), (bx + tw + 2, by + 4), color, 1)
                    cv2.putText(img_out, badge_txt, (bx, by), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

        return img_out
