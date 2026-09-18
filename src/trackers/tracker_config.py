import json
import os
from typing import Dict, Any, List, Optional
from pathlib import Path
from src.utils.logger import app_logger

"""
Tracker Parameter Specification and Schema Definitions.
Strictly adheres to Sections 7, 8, 9, 10, 11, 12:
- Every parameter has Name, Current value, Default value, Valid range,
  Short explanation, Recommended range, and Tooltip.
- Never invents fake parameters.
- Exposes actual supported algorithmic levers.
"""

TRACKER_CONFIG_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "Custom Tracker": {
        "display_name": "Custom Tracker",
        "description": "Hand-crafted greedy centroid & IoU matching engine with track confirmation streak and majority voting.",
        "version": "1.0.0",
        "parameters": {
            "max_distance": {
                "name": "max_distance",
                "label": "Max Centroid Distance (px)",
                "type": "float",
                "default": 85.0,
                "range": [20.0, 300.0],
                "recommended": "60.0 - 120.0",
                "explanation": "Tight Euclidean matching radius in pixels preventing ID jumping between adjacent vehicles.",
                "tooltip": "Maximum pixel distance between existing track bottom-center and new detection centroid."
            },
            "min_hits": {
                "name": "min_hits",
                "label": "Min Hits Confirmation Streak",
                "type": "int",
                "default": 2,
                "range": [1, 10],
                "recommended": "2 - 3",
                "explanation": "Consecutive detection hits required before promoting a candidate track to confirmed state.",
                "tooltip": "Candidate tracks never render or count until reaching this hit streak."
            },
            "max_disappeared": {
                "name": "max_disappeared",
                "label": "Max Disappeared Frames",
                "type": "int",
                "default": 6,
                "range": [1, 60],
                "recommended": "4 - 15",
                "explanation": "Frames a lost track can remain in memory without detection before full deregistration.",
                "tooltip": "Shorter values purge lost vehicles faster; longer values survive brief occlusions."
            }
        }
    },
    "BoT-SORT": {
        "display_name": "BoT-SORT",
        "description": "Robust multi-object tracker incorporating Kalman filter refinement, optional Camera Motion Compensation (GMC), and ReID appearance features.",
        "version": "1.2.0",
        "parameters": {
            "track_high_thresh": {
                "name": "track_high_thresh",
                "label": "Track High Threshold",
                "type": "float",
                "default": 0.25,
                "range": [0.10, 0.90],
                "recommended": "0.20 - 0.50",
                "explanation": "Primary high-confidence detection association threshold.",
                "tooltip": "High confidence cutoff for stage 1 association."
            },
            "track_low_thresh": {
                "name": "track_low_thresh",
                "label": "Track Low Threshold",
                "type": "float",
                "default": 0.10,
                "range": [0.01, 0.50],
                "recommended": "0.05 - 0.20",
                "explanation": "Secondary low-confidence detection association threshold.",
                "tooltip": "Allows recovery of partially occluded vehicles."
            },
            "new_track_thresh": {
                "name": "new_track_thresh",
                "label": "New Track Threshold",
                "type": "float",
                "default": 0.25,
                "range": [0.10, 0.80],
                "recommended": "0.20 - 0.40",
                "explanation": "Minimum confidence required to spawn a new confirmed track.",
                "tooltip": "Suppresses false positives from creating short-lived tracks."
            },
            "track_buffer": {
                "name": "track_buffer",
                "label": "Track Buffer (Frames)",
                "type": "int",
                "default": 30,
                "range": [5, 150],
                "recommended": "20 - 60",
                "explanation": "Maximum frame life of lost tracks in the Kalman filter state.",
                "tooltip": "Number of frames a track state is propagated without active measurements."
            },
            "match_thresh": {
                "name": "match_thresh",
                "label": "Match IoU Threshold",
                "type": "float",
                "default": 0.70,
                "range": [0.30, 0.95],
                "recommended": "0.60 - 0.80",
                "explanation": "Association rejection threshold for stage 1 matching.",
                "tooltip": "Higher values enforce tighter spatial bounding box overlap."
            },
            "proximity_thresh": {
                "name": "proximity_thresh",
                "label": "Proximity Threshold",
                "type": "float",
                "default": 0.50,
                "range": [0.10, 0.90],
                "recommended": "0.40 - 0.60",
                "explanation": "Euclidean proximity gating threshold between track and detection.",
                "tooltip": "Gating filter rejecting matches physically too far apart."
            },
            "appearance_thresh": {
                "name": "appearance_thresh",
                "label": "Appearance ReID Threshold",
                "type": "float",
                "default": 0.25,
                "range": [0.05, 0.80],
                "recommended": "0.15 - 0.35",
                "explanation": "Cosine distance rejection threshold for deep appearance embeddings.",
                "tooltip": "Only used when with_reid is enabled."
            },
            "with_reid": {
                "name": "with_reid",
                "label": "Enable Deep ReID Appearance",
                "type": "bool",
                "default": False,
                "range": [False, True],
                "recommended": "False (for stationary survey cameras)",
                "explanation": "Enables deep appearance feature extraction. Adds computational overhead.",
                "tooltip": "WARNING: Noticeably increases VRAM and GPU inference latency."
            },
            "gmc_method": {
                "name": "gmc_method",
                "label": "GMC (Camera Motion Comp)",
                "type": "choice",
                "default": "none",
                "options": ["none", "orb", "sift", "ecc"],
                "recommended": "none (stationary traffic cam)",
                "explanation": "Global Motion Compensation method for moving cameras. Set to none for fixed roadside cameras.",
                "tooltip": "Fixed traffic cameras should keep GMC disabled to save CPU/GPU cycles."
            }
        }
    },
    "OC-SORT": {
        "display_name": "OC-SORT",
        "description": "Observation-Centric SORT addressing Kalman filter drift during long occlusion using momentum and observation recovery.",
        "version": "0.2.0",
        "parameters": {
            "det_thresh": {
                "name": "det_thresh",
                "label": "Detection Threshold",
                "type": "float",
                "default": 0.30,
                "range": [0.10, 0.80],
                "recommended": "0.25 - 0.45",
                "explanation": "Confidence cutoff for incoming detections considered for tracking.",
                "tooltip": "Filters out background noise detections."
            },
            "max_age": {
                "name": "max_age",
                "label": "Max Age (Frames)",
                "type": "int",
                "default": 30,
                "range": [5, 120],
                "recommended": "20 - 45",
                "explanation": "Maximum number of missed frames before deleting a lost track.",
                "tooltip": "Controls track survival through prolonged visual blockages."
            },
            "min_hits": {
                "name": "min_hits",
                "label": "Min Hits for Confirmation",
                "type": "int",
                "default": 3,
                "range": [1, 10],
                "recommended": "2 - 4",
                "explanation": "Minimum consecutive detections required before a track is reported as active.",
                "tooltip": "Prevents momentary detector false alarms from entering statistics."
            },
            "iou_threshold": {
                "name": "iou_threshold",
                "label": "IoU Threshold",
                "type": "float",
                "default": 0.30,
                "range": [0.10, 0.80],
                "recommended": "0.25 - 0.45",
                "explanation": "Minimum spatial overlap required for Kalman association.",
                "tooltip": "Overlap boundary between predicted state and measured detection."
            },
            "delta_t": {
                "name": "delta_t",
                "label": "Delta T (Observation Recovery)",
                "type": "int",
                "default": 3,
                "range": [1, 10],
                "recommended": "2 - 5",
                "explanation": "Time step interval over which historical velocity direction is estimated.",
                "tooltip": "Key OC-SORT parameter for correcting Kalman drift using historical positions."
            },
            "asso_func": {
                "name": "asso_func",
                "label": "Association Function",
                "type": "choice",
                "default": "giou",
                "options": ["iou", "giou", "diou", "ciou"],
                "recommended": "giou",
                "explanation": "Geometric bounding box cost function used in Hungarian association.",
                "tooltip": "GIoU and DIoU handle non-overlapping adjacent vehicles significantly better than standard IoU."
            },
            "inertia": {
                "name": "inertia",
                "label": "Velocity Direction Inertia",
                "type": "float",
                "default": 0.20,
                "range": [0.0, 1.0],
                "recommended": "0.10 - 0.35",
                "explanation": "Weight of velocity direction consistency in the association cost matrix.",
                "tooltip": "Penalizes associations that would require sudden sharp, physically impossible turns."
            },
            "use_byte": {
                "name": "use_byte",
                "label": "Byte-style Second Association",
                "type": "bool",
                "default": True,
                "range": [False, True],
                "recommended": "True",
                "explanation": "Enables two-stage Byte association on top of observation-centric Kalman updates.",
                "tooltip": "Combines low-confidence detection recovery with OC-SORT momentum tracking."
            }
        }
    },
    "TrackTrack": {
        "display_name": "TrackTrack",
        "description": "High-frame-rate multi-object tracker optimizing velocity-guided matching and visual characterization.",
        "version": "1.0.0",
        "parameters": {
            "det_thresh": {
                "name": "det_thresh",
                "label": "Detection Threshold",
                "type": "float",
                "default": 0.30,
                "range": [0.10, 0.80],
                "recommended": "0.25 - 0.40",
                "explanation": "Detection confidence filter cutoff.",
                "tooltip": "Base detection confidence gate."
            },
            "match_thresh": {
                "name": "match_thresh",
                "label": "Matching Threshold",
                "type": "float",
                "default": 0.60,
                "range": [0.20, 0.90],
                "recommended": "0.50 - 0.70",
                "explanation": "Trajectory-to-detection similarity cutoff.",
                "tooltip": "Cutoff threshold for association matrix."
            },
            "track_buffer": {
                "name": "track_buffer",
                "label": "Track Buffer (Frames)",
                "type": "int",
                "default": 30,
                "range": [5, 120],
                "recommended": "25 - 50",
                "explanation": "Lifespan of lost tracks in frames.",
                "tooltip": "Frames retained in memory before terminal deregistration."
            },
            "reid_enabled": {
                "name": "reid_enabled",
                "label": "Enable ReID Model",
                "type": "bool",
                "default": False,
                "range": [False, True],
                "recommended": "False",
                "explanation": "Toggles ReID appearance model integration.",
                "tooltip": "Increases accuracy under crossing traffic at the expense of processing speed."
            },
            "device": {
                "name": "device",
                "label": "Inference Device",
                "type": "choice",
                "default": "cuda",
                "options": ["cuda", "cpu"],
                "recommended": "cuda",
                "explanation": "Hardware device used for velocity estimation and association.",
                "tooltip": "CUDA acceleration strongly recommended for real-time performance."
            }
        }
    },
    "BoostTrack++": {
        "display_name": "BoostTrack++",
        "description": "BoostTrack++ multi-object tracker combining appearance boosting, shape similarity, and adaptive track confidence.",
        "version": "1.1.0",
        "parameters": {
            "track_thresh": {
                "name": "track_thresh",
                "label": "Track Confirmation Threshold",
                "type": "float",
                "default": 0.45,
                "range": [0.15, 0.85],
                "recommended": "0.35 - 0.55",
                "explanation": "Confidence score required for high-priority track association.",
                "tooltip": "Primary detection threshold for BoostTrack association stage."
            },
            "match_thresh": {
                "name": "match_thresh",
                "label": "Match Overlap Threshold",
                "type": "float",
                "default": 0.70,
                "range": [0.30, 0.95],
                "recommended": "0.65 - 0.80",
                "explanation": "Similarity score rejection threshold.",
                "tooltip": "Minimum combined similarity score for positive association."
            },
            "track_buffer": {
                "name": "track_buffer",
                "label": "Track Buffer (Frames)",
                "type": "int",
                "default": 30,
                "range": [5, 120],
                "recommended": "20 - 60",
                "explanation": "Maximum frame life of inactive tracklets.",
                "tooltip": "Frame count before deregistering unmatched tracklets."
            },
            "shape_similarity": {
                "name": "shape_similarity",
                "label": "Shape Similarity Weight",
                "type": "float",
                "default": 0.30,
                "range": [0.0, 1.0],
                "recommended": "0.20 - 0.45",
                "explanation": "Weight assigned to vehicle aspect-ratio and scale consistency.",
                "tooltip": "Enforces that vehicles cannot drastically morph aspect ratio between consecutive frames."
            },
            "with_reid": {
                "name": "with_reid",
                "label": "Enable Appearance ReID",
                "type": "bool",
                "default": False,
                "range": [False, True],
                "recommended": "False (for traffic survey)",
                "explanation": "Enables deep appearance feature extraction and cosine matching.",
                "tooltip": "Noticeable latency overhead when activated."
            },
            "use_cmc": {
                "name": "use_cmc",
                "label": "Camera Motion Compensation (CMC)",
                "type": "bool",
                "default": False,
                "range": [False, True],
                "recommended": "False (for stationary survey cameras)",
                "explanation": "Toggles camera movement compensation. Disable for stationary traffic survey cameras.",
                "tooltip": "Unnecessary for fixed mount highway and intersection survey poles."
            }
        }
    }
}


def get_default_tracker_config(tracker_name: str) -> Dict[str, Any]:
    """
    Returns default configuration dictionary for a given tracker.
    """
    schema = TRACKER_CONFIG_SCHEMAS.get(tracker_name)
    if not schema:
        return {}
    return {k: v["default"] for k, v in schema["parameters"].items()}


LANE_IDENTIFICATION_DEFAULT_CONFIG: Dict[str, Any] = {
    "min_track_duration_frames": 15,
    "min_trajectory_points": 10,
    "min_trajectory_distance_px": 50.0,
    "min_avg_confidence": 0.35,
    "max_gapped_frames": 10,
    "occupancy_downscale_factor": 1,
    "min_corridor_area_px": 5000,
    "corridor_merge_distance_px": 20,
    "occupancy_threshold_percentile": 30.0,
    "morph_kernel_size": 7,
    "centerline_smoothing": 5,
    "centerline_num_points": 31,
    "curvature_straight_threshold": 0.05,
    "min_lane_width_px": 25.0,
    "min_lane_support": 3,
    "lane_confidence_thresh": 0.50,
    "lane_separation_thresh": 35.0,
    "cars_only": True,
    "diagonal_band_width_ratio": 0.10,
    "diagonal_trim_start_ratio": 0.30,
    "diagonal_trim_end_ratio": 0.30,
    # Directional streamline overlay configuration
    "streamline_grid_cell_size": 32,       # Pixels per coarse grid cell for velocity downsampling
    "streamline_min_confidence": 0.25,     # Min directional confidence to seed/draw streamlines
    "streamline_seed_spacing": 3,          # Grid cells between seed points
    "streamline_step_size": 0.5,           # Sub-cell Euler integration step size
    "streamline_max_steps": 120,           # Max integration steps per streamline
    "streamline_color_bgr": [255, 140, 0], # Base blue color (BGR) — actual color uses gradient
    "streamline_thickness": 2,             # Streamline line thickness in pixels
    "streamline_arrow_tip_length": 0.15,   # Arrowhead size as fraction of last segment
}


def get_all_default_tracker_configs() -> Dict[str, Dict[str, Any]]:
    """
    Returns default configurations for all 6 trackers.
    """
    return {t_name: get_default_tracker_config(t_name) for t_name in TRACKER_CONFIG_SCHEMAS}


def save_tracker_config_snapshot(
    tracker_name: str,
    config: Dict[str, Any],
    output_path: str,
    model_parameters: Optional[Dict[str, Any]] = None,
    lane_identification_config: Optional[Dict[str, Any]] = None
):
    """
    Saves a frozen configuration snapshot JSON for a specific run (Section 35).
    Includes tracker parameters, optional model parameters, and lane identification parameters.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    snapshot = {
        "tracker_name": tracker_name,
        "version": TRACKER_CONFIG_SCHEMAS.get(tracker_name, {}).get("version", "1.0.0"),
        "parameters": config
    }
    if model_parameters:
        snapshot["model_parameters"] = model_parameters
    snapshot["lane_identification"] = lane_identification_config or LANE_IDENTIFICATION_DEFAULT_CONFIG
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=4)
    app_logger.info(f"Saved configuration snapshot for {tracker_name} to {output_path}")

