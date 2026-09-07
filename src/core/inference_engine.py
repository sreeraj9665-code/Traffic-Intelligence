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

    @property
    def width(self) -> float:
        return max(0.0, self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return max(0.0, self.box[3] - self.box[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> Dict[str, Any]:
        return {
            "box": self.box,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "track_id": self.track_id,
            "area": self.area
        }

def suppress_nested_detections(
    detections: List[Detection],
    area_ratio: float = 4.0,
    dim_ratio: float = 3.0,
    conf_gap: float = 0.05
) -> List[Detection]:
    """
    Applies nested bounding-box suppression for same-class detection pairs.
    
    Condition for evaluation:
    - Both detections belong to the exact same class.
    - One bounding box is 100% inside the other bounding box.
    
    Sequential decision flow:
    1. Step 1 (Area Ratio Check):
       If larger_area >= area_ratio * smaller_area -> Discard larger box.
    2. Step 2 (Dimension Ratio Check):
       If width_ratio > dim_ratio OR height_ratio > dim_ratio -> Discard larger box.
    3. Step 3 (Confidence Difference Check):
       If |conf_larger - conf_smaller| > conf_gap -> Discard detection with lower confidence.
       If within conf_gap -> Keep BOTH detections.
    """
    if not detections or len(detections) < 2:
        return detections

    # Normalize conf_gap: if passed as percentage (e.g. 5.0), normalize to decimal (0.05)
    eff_conf_gap = (conf_gap / 100.0) if conf_gap > 1.0 else float(conf_gap)

    from collections import defaultdict
    class_groups = defaultdict(list)
    for idx, det in enumerate(detections):
        class_groups[det.class_id].append((idx, det))

    discarded_indices = set()

    for c_id, group in class_groups.items():
        if len(group) < 2:
            continue

        # Sort detections by area ascending so smaller boxes are evaluated first
        sorted_group = sorted(group, key=lambda item: item[1].area)

        n = len(sorted_group)
        for i in range(n):
            idx_i, det_i = sorted_group[i]
            if idx_i in discarded_indices:
                continue

            for j in range(i + 1, n):
                idx_j, det_j = sorted_group[j]
                if idx_j in discarded_indices:
                    continue

                b_i = det_i.box
                b_j = det_j.box
                eps = 1e-4

                # Check 100% containment: is det_i 100% inside det_j?
                is_contained = (
                    b_i[0] >= b_j[0] - eps and
                    b_i[1] >= b_j[1] - eps and
                    b_i[2] <= b_j[2] + eps and
                    b_i[3] <= b_j[3] + eps
                )

                if not is_contained:
                    continue

                # det_i is the smaller box, det_j is the larger box
                area_i = max(1e-6, det_i.area)
                area_j = det_j.area

                # Step 1: Area Ratio Check
                if area_j >= (area_ratio * area_i):
                    discarded_indices.add(idx_j)
                    continue

                # Step 2: Dimension Ratio Check (OR condition)
                w_i = max(1e-6, det_i.width)
                h_i = max(1e-6, det_i.height)
                w_j = det_j.width
                h_j = det_j.height

                w_ratio = w_j / w_i
                h_ratio = h_j / h_i

                if w_ratio > dim_ratio or h_ratio > dim_ratio:
                    discarded_indices.add(idx_j)
                    continue

                # Step 3: Confidence Difference Check
                conf_diff = abs(det_i.confidence - det_j.confidence)
                if conf_diff > eff_conf_gap:
                    if det_i.confidence < det_j.confidence:
                        discarded_indices.add(idx_i)
                        break  # det_i discarded, move to next i
                    elif det_j.confidence < det_i.confidence:
                        discarded_indices.add(idx_j)
                        continue
                # If confidence difference <= conf_gap: keep BOTH!

    return [det for idx, det in enumerate(detections) if idx not in discarded_indices]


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
        self.min_conf_floor = 0.50
        self.max_box_area = 250000.0
        self.min_box_area = 0.0
        self.max_box_area_pct = 12.0
        self.min_box_area_pct = 0.0
        self.nested_box_area_ratio = 4.0
        self.nested_box_dimension_ratio = 3.0
        self.nested_box_confidence_gap = 0.05
        self.class_names = class_names or []
        self.is_loaded = False

    def load_model(self) -> bool:
        raise NotImplementedError

    def predict(self, image: np.ndarray) -> List[Detection]:
        raise NotImplementedError

    def suppress_nested_detections(self, detections: List[Detection], area_ratio: Optional[float] = None, dim_ratio: Optional[float] = None, conf_gap: Optional[float] = None) -> List[Detection]:
        ar = self.nested_box_area_ratio if area_ratio is None else area_ratio
        dr = self.nested_box_dimension_ratio if dim_ratio is None else dim_ratio
        cg = self.nested_box_confidence_gap if conf_gap is None else conf_gap
        return suppress_nested_detections(detections, area_ratio=ar, dim_ratio=dr, conf_gap=cg)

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
                    
                    img_h, img_w = image.shape[:2]
                    frame_area = float(img_h * img_w) if (img_h > 0 and img_w > 0) else 1.0

                    model_names = getattr(self.yolo_model, "names", {})
                    for i in range(len(boxes_obj)):
                        conf_val = float(confs[i])
                        if conf_val < self.min_conf_floor:
                            continue

                        box_coords = xyxy[i].tolist()
                        bw = max(0.0, box_coords[2] - box_coords[0])
                        bh = max(0.0, box_coords[3] - box_coords[1])
                        area = bw * bh
                        area_pct = (area / frame_area) * 100.0

                        # Percentage-based area gating
                        if self.max_box_area_pct is not None and area_pct > self.max_box_area_pct:
                            continue
                        if self.min_box_area_pct is not None and area_pct < self.min_box_area_pct:
                            continue
                        # Pixel-based fallback area gating
                        if self.max_box_area is not None and area > self.max_box_area:
                            continue
                        if self.min_box_area is not None and area < self.min_box_area:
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

            return self.suppress_nested_detections(detections)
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
                    
                    img_h, img_w = image.shape[:2]
                    frame_area = float(img_h * img_w) if (img_h > 0 and img_w > 0) else 1.0

                    model_names = getattr(self.rtdetr_model, "names", {})
                    for i in range(len(boxes_obj)):
                        conf_val = float(confs[i])
                        if conf_val < self.min_conf_floor:
                            continue

                        box_coords = xyxy[i].tolist()
                        bw = max(0.0, box_coords[2] - box_coords[0])
                        bh = max(0.0, box_coords[3] - box_coords[1])
                        area = bw * bh
                        area_pct = (area / frame_area) * 100.0

                        # Percentage-based area gating
                        if self.max_box_area_pct is not None and area_pct > self.max_box_area_pct:
                            continue
                        if self.min_box_area_pct is not None and area_pct < self.min_box_area_pct:
                            continue
                        # Pixel-based fallback area gating
                        if self.max_box_area is not None and area > self.max_box_area:
                            continue
                        if self.min_box_area is not None and area < self.min_box_area:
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

            return self.suppress_nested_detections(detections)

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
                return self.suppress_nested_detections(detections)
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
        self.min_conf_floor = 0.50
        self.max_box_area = 250000.0
        self.min_box_area = 0.0
        self.max_box_area_pct = 12.0
        self.min_box_area_pct = 0.0
        self.nested_box_area_ratio = 4.0
        self.nested_box_dimension_ratio = 3.0
        self.nested_box_confidence_gap = 0.05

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

        driver.min_conf_floor = self.min_conf_floor
        driver.max_box_area = self.max_box_area
        driver.min_box_area = self.min_box_area
        driver.max_box_area_pct = self.max_box_area_pct
        driver.min_box_area_pct = self.min_box_area_pct
        driver.nested_box_area_ratio = self.nested_box_area_ratio
        driver.nested_box_dimension_ratio = self.nested_box_dimension_ratio
        driver.nested_box_confidence_gap = self.nested_box_confidence_gap

        success = driver.load_model()
        if success:
            self.active_driver = driver
            self.active_model_id = model_id
            app_logger.info(f"Model engine initialized successfully for {model_id}")
            return True
        else:
            app_logger.error(f"Failed to load model engine for {model_id}")
            return False

    def update_post_processing_params(self, conf_thresh: Optional[float] = None, iou_thresh: Optional[float] = None,
                                      min_conf_floor: Optional[float] = None, max_box_area: Optional[float] = None,
                                      min_box_area: Optional[float] = None,
                                      max_box_area_pct: Optional[float] = None,
                                      min_box_area_pct: Optional[float] = None,
                                      nested_box_area_ratio: Optional[float] = None,
                                      nested_box_dimension_ratio: Optional[float] = None,
                                      nested_box_confidence_gap: Optional[float] = None):
        """
        Dynamically updates model classification & box filtering post-processing parameters
        without needing to reload the model weights.
        """
        if conf_thresh is not None:
            self.conf_thresh = float(conf_thresh)
        if iou_thresh is not None:
            self.iou_thresh = float(iou_thresh)
        if min_conf_floor is not None:
            self.min_conf_floor = float(min_conf_floor)
        if max_box_area is not None:
            self.max_box_area = float(max_box_area)
        if min_box_area is not None:
            self.min_box_area = float(min_box_area)
        if max_box_area_pct is not None:
            self.max_box_area_pct = float(max_box_area_pct)
        if min_box_area_pct is not None:
            self.min_box_area_pct = float(min_box_area_pct)
        if nested_box_area_ratio is not None:
            self.nested_box_area_ratio = float(nested_box_area_ratio)
        if nested_box_dimension_ratio is not None:
            self.nested_box_dimension_ratio = float(nested_box_dimension_ratio)
        if nested_box_confidence_gap is not None:
            self.nested_box_confidence_gap = float(nested_box_confidence_gap)

        if self.active_driver:
            self.active_driver.conf_thresh = self.conf_thresh
            self.active_driver.iou_thresh = self.iou_thresh
            self.active_driver.min_conf_floor = self.min_conf_floor
            self.active_driver.max_box_area = self.max_box_area
            self.active_driver.min_box_area = self.min_box_area
            self.active_driver.max_box_area_pct = self.max_box_area_pct
            self.active_driver.min_box_area_pct = self.min_box_area_pct
            self.active_driver.nested_box_area_ratio = self.nested_box_area_ratio
            self.active_driver.nested_box_dimension_ratio = self.nested_box_dimension_ratio
            self.active_driver.nested_box_confidence_gap = self.nested_box_confidence_gap

    def update_thresholds(self, conf_thresh: float, iou_thresh: float):
        self.update_post_processing_params(conf_thresh=conf_thresh, iou_thresh=iou_thresh)

    def suppress_nested_detections(self, detections: List[Detection]) -> List[Detection]:
        return suppress_nested_detections(
            detections,
            area_ratio=self.nested_box_area_ratio,
            dim_ratio=self.nested_box_dimension_ratio,
            conf_gap=self.nested_box_confidence_gap
        )

    def set_device(self, device: str):
        self.device = device
        if self.active_driver:
            self.active_driver.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    def process_image(self, image: np.ndarray) -> List[Detection]:
        if not self.active_driver:
            return []
        return self.active_driver.predict(image)
