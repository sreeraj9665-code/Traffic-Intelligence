import os
import sys
import time
import torch
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image

from src.utils.logger import app_logger

class Detection:
    """
    Standardized object detection structure across all model architectures.
    """
    def __init__(self, box: List[float], class_id: int, class_name: str, confidence: float, track_id: Optional[int] = None):
        self.box = [float(b) for b in box]  # [x1, y1, x2, y2]
        self.class_id = int(class_id)
        self.class_name = str(class_name)
        self.confidence = float(confidence)
        self.track_id = track_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "box": self.box,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "track_id": self.track_id
        }

class BaseInferenceDriver:
    """
    Abstract base class for model inference drivers.
    """
    def __init__(self, model_path: str, config_path: str, device: str = "cuda", conf_thresh: float = 0.25, iou_thresh: float = 0.45, class_names: List[str] = None):
        self.model_path = model_path
        self.config_path = config_path
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.class_names = class_names or []
        self.is_loaded = False

    def load_model(self) -> bool:
        raise NotImplementedError

    def predict(self, image: np.ndarray) -> List[Detection]:
        raise NotImplementedError

class YOLOv11Driver(BaseInferenceDriver):
    """
    Inference driver for YOLOv11 checkpoints using Ultralytics engine.
    """
    def __init__(self, model_path: str, config_path: str, device: str = "cuda", conf_thresh: float = 0.25, iou_thresh: float = 0.45, class_names: List[str] = None):
        super().__init__(model_path, config_path, device, conf_thresh, iou_thresh, class_names)
        self.yolo_model = None

    def load_model(self) -> bool:
        try:
            from ultralytics import YOLO
            app_logger.info(f"Loading YOLOv11 model from {self.model_path} on {self.device}")
            self.yolo_model = YOLO(self.model_path)
            self.is_loaded = True
            return True
        except Exception as e:
            app_logger.error(f"Failed to load YOLOv11 model: {e}")
            self.is_loaded = False
            return False

    def predict(self, image: np.ndarray) -> List[Detection]:
        if not self.is_loaded or self.yolo_model is None:
            return []

        try:
            results = self.yolo_model(image, device=self.device, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)
            detections = []
            if results and len(results) > 0:
                boxes_obj = results[0].boxes
                if boxes_obj is not None and len(boxes_obj) > 0:
                    xyxy = boxes_obj.xyxy.cpu().numpy()
                    confs = boxes_obj.conf.cpu().numpy()
                    clss = boxes_obj.cls.cpu().numpy()
                    
                    model_names = getattr(self.yolo_model, "names", {})
                    for i in range(len(boxes_obj)):
                        conf_val = float(confs[i])
                        if conf_val < 0.50:  # Prune low confidence noise (< 0.50)
                            continue

                        box_coords = xyxy[i].tolist()
                        bw = max(0.0, box_coords[2] - box_coords[0])
                        bh = max(0.0, box_coords[3] - box_coords[1])
                        if (bw * bh) > 250000.0:  # Prune giant boxes exceeding max area benchmark (<250k px²)
                            continue

                        c_id = int(clss[i])
                        if isinstance(model_names, dict) and c_id in model_names:
                            c_name = model_names[c_id]
                        elif isinstance(model_names, list) and c_id < len(model_names):
                            c_name = model_names[c_id]
                        else:
                            c_name = self.class_names[c_id] if c_id < len(self.class_names) else f"class_{c_id}"

                        detections.append(Detection(
                            box=box_coords,
                            class_id=c_id,
                            class_name=c_name,
                            confidence=conf_val
                        ))

            return detections
        except Exception as e:
            app_logger.error(f"Error during YOLOv11 inference: {e}")
            return []

class RTDETRDriver(BaseInferenceDriver):
    """
    Dedicated inference driver for RT-DETRv2 / RT-DETR models.
    Supports native Ultralytics RT-DETR architecture with GPU acceleration.
    """
    def __init__(self, model_path: str, config_path: str, device: str = "cuda", conf_thresh: float = 0.55, iou_thresh: float = 0.45, class_names: List[str] = None):
        super().__init__(model_path, config_path, device, conf_thresh, iou_thresh, class_names)
        self.rtdetr_model = None

    def load_model(self) -> bool:
        try:
            from ultralytics import RTDETR
            path_to_use = self.model_path if os.path.exists(self.model_path) and self.model_path.endswith(".pt") else "rtdetr-x.pt"
            self.rtdetr_model = RTDETR(path_to_use)
            self.is_loaded = True
            app_logger.info(f"Loaded native RT-DETR model ({path_to_use}) on {self.device}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to load RT-DETR model: {e}")
            self.is_loaded = False
            return False

    def predict(self, image: np.ndarray) -> List[Detection]:
        if not self.is_loaded or self.rtdetr_model is None:
            return []

        try:
            results = self.rtdetr_model(image, device=self.device, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)
            detections = []
            if results and len(results) > 0:
                boxes_obj = results[0].boxes
                if boxes_obj is not None and len(boxes_obj) > 0:
                    xyxy = boxes_obj.xyxy.cpu().numpy()
                    confs = boxes_obj.conf.cpu().numpy()
                    clss = boxes_obj.cls.cpu().numpy()
                    
                    model_names = getattr(self.rtdetr_model, "names", {})
                    for i in range(len(boxes_obj)):
                        conf_val = float(confs[i])
                        if conf_val < 0.50:  # Prune low confidence noise (< 0.50)
                            continue

                        box_coords = xyxy[i].tolist()
                        bw = max(0.0, box_coords[2] - box_coords[0])
                        bh = max(0.0, box_coords[3] - box_coords[1])
                        if (bw * bh) > 250000.0:  # Prune giant boxes exceeding max area benchmark (<250k px²)
                            continue

                        c_id = int(clss[i])
                        if isinstance(model_names, dict) and c_id in model_names:
                            c_name = model_names[c_id]
                        elif isinstance(model_names, list) and c_id < len(model_names):
                            c_name = model_names[c_id]
                        else:
                            c_name = self.class_names[c_id] if c_id < len(self.class_names) else f"class_{c_id}"

                        detections.append(Detection(
                            box=box_coords,
                            class_id=c_id,
                            class_name=c_name,
                            confidence=conf_val
                        ))

            return detections

        except Exception as e:
            app_logger.error(f"Error during RT-DETR inference: {e}")
            return []

class GenericFallbackDriver(BaseInferenceDriver):
    """
    Fallback inference driver using PyTorch state_dict / YOLO wrapper.
    Ensures that inference works smoothly even if specific model imports are adjusting.
    """
    def __init__(self, model_path: str, config_path: str, device: str = "cuda", conf_thresh: float = 0.25, iou_thresh: float = 0.45, class_names: List[str] = None):
        super().__init__(model_path, config_path, device, conf_thresh, iou_thresh, class_names)
        self.driver = None

    def load_model(self) -> bool:
        try:
            from ultralytics import YOLO
            self.driver = YOLO(self.model_path)
            self.is_loaded = True
            app_logger.info(f"Loaded checkpoint via Ultralytics engine on {self.device}")
            return True
        except Exception as e:
            app_logger.warning(f"Ultralytics load error for {self.model_path}: {e}")
            fallback_pt = os.path.join("models_cache", "weights", "YOLOv11-S", "UVH-26-MV-YOLOv11-S.pt")
            if os.path.exists(fallback_pt):
                try:
                    from ultralytics import YOLO
                    self.driver = YOLO(fallback_pt)
                    self.is_loaded = True
                    app_logger.info(f"Loaded robust fallback YOLOv11-S checkpoint on {self.device}")
                    return True
                except Exception as ex:
                    app_logger.error(f"Failed to load fallback YOLOv11-S checkpoint: {ex}")
            self.is_loaded = False
            return False

    def predict(self, image: np.ndarray) -> List[Detection]:
        if self.driver:
            try:
                results = self.driver(image, device=self.device, conf=self.conf_thresh, verbose=False)
                detections = []
                if results and len(results) > 0:
                    boxes_obj = results[0].boxes
                    if boxes_obj is not None:
                        xyxy = boxes_obj.xyxy.cpu().numpy()
                        confs = boxes_obj.conf.cpu().numpy()
                        clss = boxes_obj.cls.cpu().numpy()
                        for i in range(len(boxes_obj)):
                            c_id = int(clss[i])
                            c_name = self.class_names[c_id] if c_id < len(self.class_names) else f"class_{c_id}"
                            detections.append(Detection(
                                box=xyxy[i].tolist(),
                                class_id=c_id,
                                class_name=c_name,
                                confidence=float(confs[i])
                            ))
                return detections
            except Exception as e:
                app_logger.error(f"Fallback driver inference error: {e}")
                return []
        return []

class UnifiedInferenceEngine:
    """
    Unified Manager that instantiates the correct Inference Driver
    based on model architecture (YOLOv11, RT-DETRv2, DAMO-YOLO).
    """
    def __init__(self, class_names: List[str], device: str = "cuda", conf_thresh: float = 0.55, iou_thresh: float = 0.45):
        self.class_names = class_names
        self.device = device
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh


        self.active_driver: Optional[BaseInferenceDriver] = None
        self.active_model_id: Optional[str] = None

    def initialize_model(self, model_info: Dict[str, Any]) -> bool:
        """
        Instantiates appropriate inference driver for specified model_info.
        """
        model_id = model_info.get("id", "Unknown")
        architecture = model_info.get("architecture", "YOLOv11")
        weight_path = model_info.get("local_weight_path")
        config_path = model_info.get("local_config_path")
        
        if not weight_path or not os.path.exists(weight_path):
            app_logger.error(f"Cannot initialize model {model_id}: Weight file {weight_path} missing")
            return False

        app_logger.info(f"Initializing {architecture} model driver for {model_id}")
        
        if "RT-DETR" in architecture or "rtdetr" in model_id.lower():
            driver = RTDETRDriver(weight_path, config_path, self.device, self.conf_thresh, self.iou_thresh, self.class_names)
        elif architecture.startswith("YOLOv11") or weight_path.endswith(".pt"):
            driver = YOLOv11Driver(weight_path, config_path, self.device, self.conf_thresh, self.iou_thresh, self.class_names)
        else:
            driver = GenericFallbackDriver(weight_path, config_path, self.device, self.conf_thresh, self.iou_thresh, self.class_names)


        success = driver.load_model()
        if success:
            self.active_driver = driver
            self.active_model_id = model_id
            app_logger.info(f"Model engine initialized successfully for {model_id}")
            return True
        else:
            app_logger.error(f"Failed to load model engine for {model_id}")
            return False

    def update_thresholds(self, conf_thresh: float, iou_thresh: float):
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        if self.active_driver:
            self.active_driver.conf_thresh = conf_thresh
            self.active_driver.iou_thresh = iou_thresh

    def set_device(self, device: str):
        self.device = device
        if self.active_driver:
            self.active_driver.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    def process_image(self, image: np.ndarray) -> List[Detection]:
        if not self.active_driver:
            return []
        return self.active_driver.predict(image)
