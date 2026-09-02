import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from src.utils.logger import app_logger

class ImageManager:
    """
    Handles image loading, supported image format verification,
    and batch image queue management.
    """
    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

    def __init__(self):
        self.current_image_path: Optional[str] = None
        self.current_image: Optional[np.ndarray] = None
        self.image_queue: List[str] = []

    def is_supported_image(self, file_path: str) -> bool:
        ext = Path(file_path).suffix.lower()
        return ext in self.SUPPORTED_EXTENSIONS

    def load_image(self, file_path: str) -> Optional[np.ndarray]:
        if not os.path.exists(file_path):
            app_logger.error(f"Image path does not exist: {file_path}")
            return None

        try:
            img = cv2.imread(file_path)
            if img is not None:
                self.current_image_path = file_path
                self.current_image = img
                app_logger.info(f"Loaded image: {file_path} ({img.shape[1]}x{img.shape[0]})")
                return img
            else:
                app_logger.error(f"OpenCV failed to decode image: {file_path}")
                return None
        except Exception as e:
            app_logger.error(f"Error loading image {file_path}: {e}")
            return None

    def scan_directory(self, dir_path: str) -> List[str]:
        if not os.path.isdir(dir_path):
            return []
            
        found = []
        for root, _, files in os.walk(dir_path):
            for file in files:
                if self.is_supported_image(file):
                    found.append(os.path.join(root, file))
        found.sort()
        self.image_queue = found
        app_logger.info(f"Discovered {len(found)} supported images in {dir_path}")
        return found
