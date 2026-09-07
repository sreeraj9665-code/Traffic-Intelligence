import os
import random
from pathlib import Path
from typing import List, Dict, Tuple
from src.utils.logger import app_logger

class ClassesManager:
    """
    Manages loading of traffic object classes from uvh_classes.txt
    and assigns distinct visual color palettes to each class.
    """
    DEFAULT_CLASSES = [
        "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck",
        "Three-wheeler", "Two-wheeler", "LCV", "Mini-bus",
        "tempo-traveller", "bicycle", "Van", "Others"
    ]

    
    # Pre-curated high contrast vibrant colors (RGB)
    COLOR_PALETTE = [
        (255, 59, 48),    # Hatchback (Red)
        (52, 199, 89),    # Sedan (Green)
        (0, 122, 255),    # SUV (Blue)
        (255, 149, 0),    # MUV (Orange)
        (175, 82, 222),   # Bus (Purple)
        (255, 204, 0),    # Truck (Yellow)
        (88, 86, 214),    # Three-wheeler (Indigo)
        (90, 200, 250),   # Two-wheeler (Cyan)
        (255, 45, 85),    # LCV (Pink)
        (162, 132, 94),   # Mini-bus (Brown)
        (0, 201, 167),    # Tempo-traveller (Teal)
        (142, 142, 147),  # Bicycle (Gray)
        (255, 112, 67),   # Van (Deep Orange)
        (63, 81, 181)     # Others (Dark Blue)
    ]

    def __init__(self, classes_file_path: str = None):
        self.classes: List[str] = []
        self.enabled_classes: Dict[str, bool] = {}
        self.class_colors: Dict[str, Tuple[int, int, int]] = {}
        self.load_classes(classes_file_path)

    def load_classes(self, file_path: str = None):
        """
        Loads classes from uvh_classes.txt if available, otherwise falls back to defaults.
        """
        loaded_classes = []
        if file_path and os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    loaded_classes = [line.strip() for line in f if line.strip()]
                app_logger.info(f"Loaded {len(loaded_classes)} classes from {file_path}")
            except Exception as e:
                app_logger.error(f"Failed to read classes file {file_path}: {e}")
                
        if not loaded_classes:
            loaded_classes = list(self.DEFAULT_CLASSES)
            app_logger.info("Using default UVH-26 14 traffic classes")

        self.classes = loaded_classes
        self.enabled_classes = {cls: True for cls in self.classes}
        
        # Assign colors
        self.class_colors = {}
        for idx, cls in enumerate(self.classes):
            if idx < len(self.COLOR_PALETTE):
                self.class_colors[cls] = self.COLOR_PALETTE[idx]
            else:
                # Random distinct color for future dynamic classes
                random.seed(hash(cls))
                self.class_colors[cls] = (
                    random.randint(50, 255),
                    random.randint(50, 255),
                    random.randint(50, 255)
                )

    def is_class_enabled(self, class_name: str) -> bool:
        return self.enabled_classes.get(class_name, True)

    def set_class_enabled(self, class_name: str, enabled: bool):
        if class_name in self.enabled_classes:
            self.enabled_classes[class_name] = enabled

    def get_color(self, class_name: str) -> Tuple[int, int, int]:
        return self.class_colors.get(class_name, (0, 255, 0))

    def set_color(self, class_name: str, rgb: Tuple[int, int, int]):
        self.class_colors[class_name] = rgb
