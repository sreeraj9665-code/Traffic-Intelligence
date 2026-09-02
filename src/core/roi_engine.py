from typing import List, Dict, Tuple, Any, Optional
from src.core.inference_engine import Detection
from src.utils.geo_utils import point_in_polygon, point_in_rectangle, point_in_circle, bbox_bottom_center

class ROIShape:
    """
    Represents an ROI region drawn on the image canvas.
    Supports Rectangle, Polygon, Circle, Line.
    """
    def __init__(self, shape_type: str, points: List[Tuple[float, float]], radius: float = 0.0, name: str = "ROI"):
        self.shape_type = shape_type.lower()  # 'rectangle', 'polygon', 'circle', 'line'
        self.points = points  # Coordinates in image space
        self.radius = radius
        self.name = name
        self.enabled = True

    def contains_point(self, point: Tuple[float, float]) -> bool:
        if not self.enabled:
            return True
            
        if self.shape_type == "rectangle" and len(self.points) >= 2:
            (x1, y1), (x2, y2) = self.points[0], self.points[1]
            return point_in_rectangle(point, (x1, y1, x2, y2))
        elif self.shape_type == "polygon" and len(self.points) >= 3:
            return point_in_polygon(point, self.points)
        elif self.shape_type == "circle" and len(self.points) >= 1:
            return point_in_circle(point, self.points[0], self.radius)
        elif self.shape_type == "line":
            return True  # Line is for crossing, not containment
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shape_type": self.shape_type,
            "points": self.points,
            "radius": self.radius,
            "name": self.name,
            "enabled": self.enabled
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ROIShape':
        shape = cls(
            shape_type=data.get("shape_type", "polygon"),
            points=data.get("points", []),
            radius=data.get("radius", 0.0),
            name=data.get("name", "ROI")
        )
        shape.enabled = data.get("enabled", True)
        return shape

class ROIEngine:
    """
    Manages active ROIs and filters object detections to those inside enabled ROIs.
    """
    def __init__(self):
        self.rois: List[ROIShape] = []
        self.roi_filter_enabled = False

    def add_roi(self, roi: ROIShape):
        self.rois.append(roi)

    def clear_rois(self):
        self.rois.clear()

    def filter_detections(self, detections: List[Detection]) -> List[Detection]:
        if not self.roi_filter_enabled or not self.rois:
            return detections

        enabled_rois = [r for r in self.rois if r.enabled and r.shape_type != "line"]
        if not enabled_rois:
            return detections

        filtered = []
        for det in detections:
            pt = bbox_bottom_center(det.box)
            # Check if point is inside ANY active containment ROI
            is_inside = any(roi.contains_point(pt) for roi in enabled_rois)
            if is_inside:
                filtered.append(det)

        return filtered
