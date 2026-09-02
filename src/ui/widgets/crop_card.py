from PySide6.QtWidgets import QFrame, QVBoxLayout, QLabel, QHBoxLayout
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt
import numpy as np

from typing import Any
from src.utils.image_utils import cv_to_qpixmap


class CropCard(QFrame):
    """
    Inspector widget showing cropped vehicle thumbnail image along with
    class name, confidence percentage, bounding box coordinates, and area.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CropCard")
        self.setStyleSheet("""
            #CropCard {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 12px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Title / Class Header
        self.lbl_class = QLabel("Select Detection")
        self.lbl_class.setStyleSheet("color: #38BDF8; font-size: 16px; font-weight: bold;")
        layout.addWidget(self.lbl_class)

        # Image Crop Preview
        self.lbl_crop_img = QLabel()
        self.lbl_crop_img.setFixedSize(220, 160)
        self.lbl_crop_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_crop_img.setStyleSheet("background-color: #0F172A; border: 1px solid #334155; border-radius: 6px;")
        layout.addWidget(self.lbl_crop_img)

        # Info Metadata Labels
        self.lbl_conf = QLabel("Confidence: --%")
        self.lbl_track = QLabel("Track ID: --")
        self.lbl_box = QLabel("BBox: [0, 0, 0, 0]")
        self.lbl_area = QLabel("Area: 0 px²")

        meta_style = "color: #CBD5E1; font-size: 11px; font-family: Segoe UI, sans-serif;"
        self.lbl_conf.setStyleSheet(meta_style)
        self.lbl_track.setStyleSheet(meta_style)
        self.lbl_box.setStyleSheet(meta_style)
        self.lbl_area.setStyleSheet(meta_style)

        layout.addWidget(self.lbl_conf)
        layout.addWidget(self.lbl_track)
        layout.addWidget(self.lbl_box)
        layout.addWidget(self.lbl_area)

    def set_detection_crop(self, crop_img: np.ndarray, det: Any):
        if crop_img is not None and crop_img.size > 0:
            pix = cv_to_qpixmap(crop_img)
            self.lbl_crop_img.setPixmap(pix.scaled(self.lbl_crop_img.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        else:
            self.lbl_crop_img.clear()

        if hasattr(det, "class_name"):
            cls_name = det.class_name
            conf = (det.confidence if hasattr(det, "confidence") else 0.0) * 100.0
            track_id = getattr(det, "track_id", None)
            box = getattr(det, "box", [0, 0, 0, 0])
        elif isinstance(det, dict):
            cls_name = det.get("class_name", "Unknown")
            conf = det.get("confidence", 0.0) * 100.0
            track_id = det.get("track_id")
            box = det.get("box", [0, 0, 0, 0])
        else:
            cls_name = "Unknown"
            conf = 0.0
            track_id = None
            box = [0, 0, 0, 0]

        box_str = f"[{int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])}]"
        area = (box[2] - box[0]) * (box[3] - box[1])

        self.lbl_class.setText(f"{cls_name}")
        self.lbl_conf.setText(f"Confidence: {conf:.1f}%")
        self.lbl_track.setText(f"Track ID: #{track_id if track_id is not None else 'N/A'}")
        self.lbl_box.setText(f"BBox (xyxy): {box_str}")
        self.lbl_area.setText(f"Area: {int(area):,} px²")

