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

class CUDAOutOfMemoryError(Exception):
    """
    Raised when GPU VRAM is exceeded during model inference.
    Provides clear context on imgsz and batch_size with remediation advice.
    """
    pass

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

                area_i = det_i.area
                area_j = det_j.area

                # Since sorted_group is sorted ascending by area: area_i <= area_j
                # Check 100% containment of box_i inside box_j
                contained = (
                    b_i[0] >= b_j[0] and
                    b_i[1] >= b_j[1] and
                    b_i[2] <= b_j[2] and
                    b_i[3] <= b_j[3]
                )

                if not contained:
                    # Also check reverse in case areas are equal but coordinates differ
                    contained_reverse = (
                        b_j[0] >= b_i[0] and
                        b_j[1] >= b_i[1] and
                        b_j[2] <= b_i[2] and
                        b_j[3] <= b_i[3]
                    )
                    if contained_reverse:
                        smaller_idx, smaller_det = idx_j, det_j
                        larger_idx, larger_det = idx_i, det_i
                    else:
                        continue
                else:
                    smaller_idx, smaller_det = idx_i, det_i
                    larger_idx, larger_det = idx_j, det_j

                smaller_area = smaller_det.area
                larger_area = larger_det.area

                # Step 1: Area Ratio Check
                if larger_area >= (area_ratio * smaller_area):
                    discarded_indices.add(larger_idx)
                    continue

                # Step 2: Dimension Ratio Check
                smaller_w = max(1e-6, smaller_det.width)
                smaller_h = max(1e-6, smaller_det.height)
                larger_w = larger_det.width
                larger_h = larger_det.height

                width_ratio = larger_w / smaller_w
                height_ratio = larger_h / smaller_h

                if width_ratio > dim_ratio or height_ratio > dim_ratio:
                    discarded_indices.add(larger_idx)
                    continue

                # Step 3: Confidence Difference Check
                conf_diff = abs(larger_det.confidence - smaller_det.confidence)
                if conf_diff > eff_conf_gap:
                    if larger_det.confidence < smaller_det.confidence:
                        discarded_indices.add(larger_idx)
                    else:
                        discarded_indices.add(smaller_idx)
                else:
                    # Within confidence gap: Keep both
                    pass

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
        self.imgsz = 1280
        self.batch_size = 1
        self.rect = True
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
        results = self.predict_batch([image])
        return results[0] if results else []

    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        raise NotImplementedError

    def suppress_nested_detections(self, detections: List[Detection], area_ratio: Optional[float] = None, dim_ratio: Optional[float] = None, conf_gap: Optional[float] = None) -> List[Detection]:
        ar = self.nested_box_area_ratio if area_ratio is None else area_ratio
        dr = self.nested_box_dimension_ratio if dim_ratio is None else dim_ratio
        cg = self.nested_box_confidence_gap if conf_gap is None else conf_gap
        return suppress_nested_detections(detections, area_ratio=ar, dim_ratio=dr, conf_gap=cg)


class YOLOv11Driver(BaseInferenceDriver):
    """
    Inference driver for YOLOv11 checkpoints using Ultralytics engine.
    Supports native rectangular inference (rect=True) and batched inputs.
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

    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        if not self.is_loaded or self.yolo_model is None or not images:
            return [[] for _ in images]

        try:
            results = self.yolo_model(
                images,
                device=self.device,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                imgsz=self.imgsz,
                rect=self.rect,
                verbose=False
            )
            batch_detections = []
            model_names = getattr(self.yolo_model, "names", {})

            for idx, res in enumerate(results):
                detections = []
                image = images[idx]
                img_h, img_w = image.shape[:2]
                frame_area = float(img_h * img_w) if (img_h > 0 and img_w > 0) else 1.0

                boxes_obj = res.boxes
                if boxes_obj is not None and len(boxes_obj) > 0:
                    xyxy = boxes_obj.xyxy.cpu().numpy()
                    confs = boxes_obj.conf.cpu().numpy()
                    clss = boxes_obj.cls.cpu().numpy()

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

                # Apply nested box suppression per frame independently
                batch_detections.append(self.suppress_nested_detections(detections))

            return batch_detections

        except (torch.cuda.OutOfMemoryError if hasattr(torch.cuda, "OutOfMemoryError") else Exception) as oom_ex:
            err_str = str(oom_ex).lower()
            if "out of memory" in err_str or "cuda" in err_str and "memory" in err_str or isinstance(oom_ex, getattr(torch.cuda, "OutOfMemoryError", ())):
                torch.cuda.empty_cache()
                raise CUDAOutOfMemoryError(
                    f"CUDA Out of Memory: The selected YOLO configuration could not fit in available GPU memory.\n\n"
                    f"Current settings:\n"
                    f"• Input Size (imgsz): {self.imgsz}\n"
                    f"• Batch Size: {len(images)}\n\n"
                    f"Try reducing Batch Size or Input Image Size."
                ) from oom_ex
            app_logger.error(f"Error during YOLOv11 batch inference: {oom_ex}")
            return [[] for _ in images]
        except Exception as e:
            err_str = str(e).lower()
            if "out of memory" in err_str:
                torch.cuda.empty_cache()
                raise CUDAOutOfMemoryError(
                    f"CUDA Out of Memory: The selected YOLO configuration could not fit in available GPU memory.\n\n"
                    f"Current settings:\n"
                    f"• Input Size (imgsz): {self.imgsz}\n"
                    f"• Batch Size: {len(images)}\n\n"
                    f"Try reducing Batch Size or Input Image Size."
                ) from e
            app_logger.error(f"Error during YOLOv11 batch inference: {e}")
            return [[] for _ in images]


class RTDETRv2Driver(BaseInferenceDriver):
    """
    Native RT-DETRv2 driver for the UVH-26 checkpoints.

    These weights are a lyuwenyu/RT-DETR training checkpoint - a bare state dict
    plus optimiser state - not an Ultralytics checkpoint. Ultralytics refuses
    them outright ("references types outside the supported Ultralytics
    checkpoint format"), so the architecture is built explicitly from the
    vendored modules in src/core/rtdetrv2 and the weights loaded strictly.

    Two details this checkpoint does NOT share with the YOLO ones:

      * It runs at 640x640. RT-DETR generates its position embeddings for
        eval_spatial_size; feeding 1280 degrades the output badly.
      * Its head has 15 outputs for 14 classes - COCO-style 1-based ids with
        index 0 unused. Label i therefore maps to class_names[i - 1]. This was
        confirmed against the YOLOv11-X detections on the same footage, where
        the two orderings differ on every single index.
    """

    def __init__(self, model_path: str, config_path: str, device: str = "cuda",
                 conf_thresh: float = 0.55, iou_thresh: float = 0.45,
                 class_names: List[str] = None):
        super().__init__(model_path, config_path, device, conf_thresh, iou_thresh, class_names)
        self.model = None
        self.postprocessor = None
        self.label_offset = 1
        self.eval_size = (640, 640)

    def load_model(self) -> bool:
        try:
            import torch
            from src.core.rtdetrv2 import load_checkpoint, build_postprocessor, EVAL_SPATIAL_SIZE

            if not os.path.exists(self.model_path):
                app_logger.error(f"RT-DETRv2 weights not found: {self.model_path}")
                return False

            self.model = load_checkpoint(self.model_path, map_location="cpu").to(self.device).eval()
            n_out = int(self.model.decoder.dec_score_head[0].weight.shape[0])
            self.postprocessor = build_postprocessor(num_classes=n_out)
            self.eval_size = tuple(EVAL_SPATIAL_SIZE)

            # 15 head outputs for 14 named classes means index 0 is unused.
            self.label_offset = 1 if n_out == len(self.class_names) + 1 else 0
            if n_out not in (len(self.class_names), len(self.class_names) + 1):
                app_logger.error(
                    f"RT-DETRv2 head has {n_out} outputs but {len(self.class_names)} class "
                    f"names are configured; refusing to guess the mapping")
                return False

            self.is_loaded = True
            app_logger.info(
                f"Loaded RT-DETRv2 from {self.model_path} on {self.device} "
                f"({n_out} head outputs, label offset {self.label_offset}, "
                f"eval size {self.eval_size})")
            return True
        except Exception as e:
            app_logger.error(f"Failed to load RT-DETRv2 model: {e}")
            self.is_loaded = False
            return False

    def _class_name(self, label: int) -> str:
        idx = label - self.label_offset
        if 0 <= idx < len(self.class_names):
            return self.class_names[idx]
        return f"class_{label}"

    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        if not self.is_loaded or self.model is None or not images:
            return [[] for _ in images]
        try:
            import torch
            W, H = self.eval_size[1], self.eval_size[0]
            batch, sizes = [], []
            for im in images:
                h0, w0 = im.shape[:2]
                rgb = cv2.cvtColor(cv2.resize(im, (W, H)), cv2.COLOR_BGR2RGB)
                batch.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0))
                sizes.append([float(w0), float(h0)])

            x = torch.stack(batch).to(self.device)
            st = torch.tensor(sizes, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                results = self.postprocessor(self.model(x), st)

            out = []
            for idx, res in enumerate(results):
                dets = []
                img_h, img_w = images[idx].shape[:2]
                frame_area = float(img_h * img_w) if (img_h > 0 and img_w > 0) else 1.0
                labels = res["labels"].detach().cpu().numpy()
                boxes = res["boxes"].detach().cpu().numpy()
                scores = res["scores"].detach().cpu().numpy()

                for i in range(len(labels)):
                    conf_val = float(scores[i])
                    if conf_val < max(self.conf_thresh, self.min_conf_floor):
                        continue
                    bx = [float(v) for v in boxes[i].tolist()]
                    bw = max(0.0, bx[2] - bx[0])
                    bh = max(0.0, bx[3] - bx[1])
                    area = bw * bh
                    area_pct = (area / frame_area) * 100.0

                    if self.max_box_area_pct is not None and area_pct > self.max_box_area_pct:
                        continue
                    if self.min_box_area_pct is not None and area_pct < self.min_box_area_pct:
                        continue
                    if self.max_box_area is not None and area > self.max_box_area:
                        continue
                    if self.min_box_area is not None and area < self.min_box_area:
                        continue

                    c_id = int(labels[i])
                    dets.append(Detection(
                        box=bx,
                        class_id=max(0, c_id - self.label_offset),
                        class_name=self._class_name(c_id),
                        confidence=conf_val,
                    ))
                out.append(dets)
            return out
        except Exception as e:
            app_logger.error(f"RT-DETRv2 inference error: {e}")
            return [[] for _ in images]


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
            # Substituting stock COCO weights for a missing fine-tuned checkpoint
            # is never the right answer: it produces a model that runs happily and
            # reports COCO classes, which silently invalidates every downstream
            # stage. Refuse instead.
            if not (os.path.exists(self.model_path) and self.model_path.endswith((".pt", ".pth"))):
                app_logger.error(
                    f"RT-DETR weights missing or unusable: {self.model_path}. "
                    f"Refusing to fall back to COCO-pretrained rtdetr-x.pt.")
                self.is_loaded = False
                return False
            path_to_use = self.model_path
            self.rtdetr_model = RTDETR(path_to_use)
            self.is_loaded = True
            app_logger.info(f"Loaded native RT-DETR model ({path_to_use}) on {self.device}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to load RT-DETR model: {e}")
            self.is_loaded = False
            return False

    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        if not self.is_loaded or self.rtdetr_model is None or not images:
            return [[] for _ in images]

        try:
            results = self.rtdetr_model(
                images,
                device=self.device,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                imgsz=self.imgsz,
                verbose=False
            )
            batch_detections = []
            model_names = getattr(self.rtdetr_model, "names", {})

            for idx, res in enumerate(results):
                detections = []
                image = images[idx]
                img_h, img_w = image.shape[:2]
                frame_area = float(img_h * img_w) if (img_h > 0 and img_w > 0) else 1.0

                boxes_obj = res.boxes
                if boxes_obj is not None and len(boxes_obj) > 0:
                    xyxy = boxes_obj.xyxy.cpu().numpy()
                    confs = boxes_obj.conf.cpu().numpy()
                    clss = boxes_obj.cls.cpu().numpy()

                    for i in range(len(boxes_obj)):
                        conf_val = float(confs[i])
                        if conf_val < self.min_conf_floor:
                            continue

                        box_coords = xyxy[i].tolist()
                        bw = max(0.0, box_coords[2] - box_coords[0])
                        bh = max(0.0, box_coords[3] - box_coords[1])
                        area = bw * bh
                        area_pct = (area / frame_area) * 100.0

                        if self.max_box_area_pct is not None and area_pct > self.max_box_area_pct:
                            continue
                        if self.min_box_area_pct is not None and area_pct < self.min_box_area_pct:
                            continue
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

                batch_detections.append(self.suppress_nested_detections(detections))

            return batch_detections

        except (torch.cuda.OutOfMemoryError if hasattr(torch.cuda, "OutOfMemoryError") else Exception) as oom_ex:
            err_str = str(oom_ex).lower()
            if "out of memory" in err_str or "cuda" in err_str and "memory" in err_str or isinstance(oom_ex, getattr(torch.cuda, "OutOfMemoryError", ())):
                torch.cuda.empty_cache()
                raise CUDAOutOfMemoryError(
                    f"CUDA Out of Memory: The selected RT-DETR configuration could not fit in available GPU memory.\n\n"
                    f"Current settings:\n"
                    f"• Input Size (imgsz): {self.imgsz}\n"
                    f"• Batch Size: {len(images)}\n\n"
                    f"Try reducing Batch Size or Input Image Size."
                ) from oom_ex
            app_logger.error(f"Error during RT-DETR batch inference: {oom_ex}")
            return [[] for _ in images]
        except Exception as e:
            err_str = str(e).lower()
            if "out of memory" in err_str:
                torch.cuda.empty_cache()
                raise CUDAOutOfMemoryError(
                    f"CUDA Out of Memory: The selected RT-DETR configuration could not fit in available GPU memory.\n\n"
                    f"Current settings:\n"
                    f"• Input Size (imgsz): {self.imgsz}\n"
                    f"• Batch Size: {len(images)}\n\n"
                    f"Try reducing Batch Size or Input Image Size."
                ) from e
            app_logger.error(f"Error during RT-DETR batch inference: {e}")
            return [[] for _ in images]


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

    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        if self.driver and images:
            try:
                results = self.driver(
                    images,
                    device=self.device,
                    conf=self.conf_thresh,
                    imgsz=self.imgsz,
                    rect=self.rect,
                    verbose=False
                )
                batch_detections = []
                for idx, res in enumerate(results):
                    detections = []
                    boxes_obj = res.boxes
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
                    batch_detections.append(self.suppress_nested_detections(detections))
                return batch_detections
            except Exception as e:
                app_logger.error(f"Fallback driver inference error: {e}")
                return [[] for _ in images]
        return [[] for _ in images]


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
        self.imgsz = 1280
        self.batch_size = 1
        self.rect = True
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
        
        if "RT-DETRv2" in architecture or "rtdetrv2" in model_id.lower():
            # UVH-26 RT-DETRv2 weights are native lyuwenyu checkpoints, which
            # Ultralytics cannot read. RTDETRDriver would silently fall back to
            # COCO weights; this one loads them properly or fails loudly.
            driver = RTDETRv2Driver(weight_path, config_path, self.device, self.conf_thresh, self.iou_thresh, self.class_names)
        elif "RT-DETR" in architecture or "rtdetr" in model_id.lower():
            driver = RTDETRDriver(weight_path, config_path, self.device, self.conf_thresh, self.iou_thresh, self.class_names)
        elif architecture.startswith("YOLOv11") or weight_path.endswith(".pt"):
            driver = YOLOv11Driver(weight_path, config_path, self.device, self.conf_thresh, self.iou_thresh, self.class_names)
        else:
            driver = GenericFallbackDriver(weight_path, config_path, self.device, self.conf_thresh, self.iou_thresh, self.class_names)

        driver.imgsz = self.imgsz
        driver.batch_size = self.batch_size
        driver.rect = self.rect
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
                                      nested_box_confidence_gap: Optional[float] = None,
                                      imgsz: Optional[int] = None,
                                      batch_size: Optional[int] = None,
                                      rect: Optional[bool] = None):
        """
        Dynamically updates model classification, resolution, batch size, and box filtering parameters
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
        if imgsz is not None:
            self.imgsz = int(imgsz)
        if batch_size is not None:
            self.batch_size = max(1, int(batch_size))
        if rect is not None:
            self.rect = bool(rect)

        if self.active_driver:
            self.active_driver.conf_thresh = self.conf_thresh
            self.active_driver.iou_thresh = self.iou_thresh
            self.active_driver.imgsz = self.imgsz
            self.active_driver.batch_size = self.batch_size
            self.active_driver.rect = self.rect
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

    def process_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        if not self.active_driver or not images:
            return [[] for _ in images]
        return self.active_driver.predict_batch(images)
