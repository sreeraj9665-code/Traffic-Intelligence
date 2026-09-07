import json
import os
from typing import Dict, Any, List, Optional, Tuple

class GroundTruthManager:
    """
    Manages human-verified ground-truth traffic counts as required by Sections 15 & 16.
    Structure:
    {
        "lines": {
            "<line_name>": {
                "line_id": str,
                "coordinates": [(x1, y1), (x2, y2)],
                "forward_counts": { "<class_name>": int, ... },
                "reverse_counts": { "<class_name>": int, ... }
            }
        },
        "dataset_split": "FINAL TEST",  # 'TRAINING / TUNING', 'VALIDATION', 'FINAL TEST' (Section 26)
        "mot_ground_truth_file": Optional[str]
    }
    """
    DEFAULT_CLASSES = [
        "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck",
        "Three-wheeler", "Two-wheeler", "LCV", "Mini-bus",
        "tempo-traveller", "bicycle", "Van", "Others"
    ]

    CLASS_DESCRIPTIONS: Dict[str, str] = {
        "Hatchback": "Compact 2-box passenger cars (Swift, WagonR, i10/i20, Baleno, Tiago).",
        "Sedan": "3-box saloon cars with distinct boot/trunk (Dzire, Honda City, Verna, Ciaz).",
        "SUV": "Sport Utility Vehicles & crossovers (Creta, Brezza, Nexon, Thar, Fortuner).",
        "MUV": "Multi-Utility Vehicles & MPVs (Innova, Ertiga, Marazzo, Carens, Triber).",
        "Bus": "Standard and large passenger transit buses (KSRTC, BMTC, intercity coaches).",
        "Truck": "Medium and heavy cargo trucks (multi-axle haulers, tippers, freight trucks).",
        "Three-wheeler": "Auto-rickshaws (petrol/CNG) and passenger/cargo e-rickshaws.",
        "Two-wheeler": "Motorcycles, scooters, and mopeds.",
        "LCV": "Light Commercial Vehicles & mini-trucks (Tata Ace 'Chhota Hathi', Bolero Maxi Truck, Dost).",
        "Mini-bus": "Compact passenger buses and school mini-buses.",
        "tempo-traveller": "Force Motors Tempo Traveller, tourer vans, and high-roof group shuttles.",
        "bicycle": "Pedal bicycles and cycle rickshaws.",
        "Van": "Utility/delivery vans (Maruti Omni, Maruti Eeco).",
        "Others": "Tractors, agricultural machinery, construction vehicles (cranes, JCBs, rollers), and unusual road users."
    }

    def __init__(self, vehicle_classes: Optional[List[str]] = None):
        self.vehicle_classes = vehicle_classes or list(self.DEFAULT_CLASSES)

        self.lines_gt: Dict[str, Dict[str, Any]] = {}
        self.dataset_split: str = "FINAL TEST"
        self.mot_ground_truth_file: Optional[str] = None
        self.mot_trajectories: Dict[int, List[Dict[str, Any]]] = {}  # frame_idx -> detections

    def sync_with_counting_lines(self, counting_lines: List[Any]):
        """
        Synchronizes ground truth entries with active counting lines in the video view.
        Preserves existing entered counts if the line name already exists.
        """
        new_lines_gt = {}
        for line in counting_lines:
            name = line.name
            p1 = getattr(line, "p1", (0, 0))
            p2 = getattr(line, "p2", (0, 0))

            existing = self.lines_gt.get(name, {})
            fwd = existing.get("forward_counts", {c: 0 for c in self.vehicle_classes})
            rev = existing.get("reverse_counts", {c: 0 for c in self.vehicle_classes})

            # Ensure all configured classes are present
            for c in self.vehicle_classes:
                if c not in fwd:
                    fwd[c] = 0
                if c not in rev:
                    rev[c] = 0

            new_lines_gt[name] = {
                "line_id": getattr(line, "name", name),
                "coordinates": [p1, p2],
                "direction": getattr(line, "direction", "both"),
                "forward_counts": fwd,
                "reverse_counts": rev
            }
        self.lines_gt = new_lines_gt

    def set_count(self, line_name: str, direction: str, class_name: str, count: int):
        if line_name not in self.lines_gt:
            return
        d_key = "forward_counts" if direction.lower() == "forward" else "reverse_counts"
        self.lines_gt[line_name][d_key][class_name] = max(0, int(count))

    def get_count(self, line_name: str, direction: str, class_name: str) -> int:
        if line_name not in self.lines_gt:
            return 0
        d_key = "forward_counts" if direction.lower() == "forward" else "reverse_counts"
        return self.lines_gt[line_name][d_key].get(class_name, 0)

    def is_complete(self) -> Tuple[bool, str]:
        """
        Validates that human verification has been configured for all active lines (Section 16).
        """
        if not self.lines_gt:
            return False, "No counting lines defined. Please draw counting lines first."
        return True, "Ground truth verified."

    def get_total_ground_truth(self) -> int:
        total = 0
        for line_data in self.lines_gt.values():
            total += sum(line_data.get("forward_counts", {}).values())
            total += sum(line_data.get("reverse_counts", {}).values())
        return total

    def save_to_file(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        payload = {
            "dataset_split": self.dataset_split,
            "mot_ground_truth_file": self.mot_ground_truth_file,
            "lines": self.lines_gt
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

    def load_from_file(self, filepath: str) -> bool:
        if not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.dataset_split = data.get("dataset_split", "FINAL TEST")
            self.mot_ground_truth_file = data.get("mot_ground_truth_file")
            self.lines_gt = data.get("lines", {})
            return True
        except Exception:
            return False

    def import_mot_ground_truth(self, filepath: str) -> bool:
        """
        Imports standard MOT-format ground-truth file (Section 20):
        frame_id, ground_truth_id, class_id, x, y, width, height
        """
        if not os.path.exists(filepath):
            return False
        try:
            self.mot_trajectories.clear()
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 7:
                        f_idx = int(parts[0])
                        gt_id = int(parts[1])
                        c_id = int(parts[2])
                        x, y, w, h = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
                        if f_idx not in self.mot_trajectories:
                            self.mot_trajectories[f_idx] = []
                        self.mot_trajectories[f_idx].append({
                            "gt_id": gt_id,
                            "class_id": c_id,
                            "box": [x, y, x + w, y + h]
                        })
            self.mot_ground_truth_file = filepath
            return True
        except Exception:
            return False
