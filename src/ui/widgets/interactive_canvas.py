from PySide6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsPolygonItem, QGraphicsRectItem, QGraphicsLineItem, QGraphicsItem
from PySide6.QtGui import QPixmap, QPen, QColor, QBrush, QPolygonF, QFont, QPainter, QTransform, QWheelEvent, QMouseEvent
from PySide6.QtCore import Qt, QPointF, Signal, QRectF
import numpy as np
from typing import List, Tuple, Dict, Any, Optional

from src.utils.image_utils import cv_to_qpixmap
from src.core.roi_engine import ROIShape

class InteractiveCanvas(QGraphicsView):
    """
    High-performance PySide6 canvas supporting Zoom, Pan,
    interactive ROI drawing (Rectangle, Polygon, Circle, Line),
    bounding box rendering, and click-to-inspect detections.
    """
    detection_clicked = Signal(dict)
    roi_created = Signal(ROIShape)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)

        # Performance flags
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        self.pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.current_detections: List[Dict[str, Any]] = []
        self.class_colors: Dict[str, Tuple[int, int, int]] = {}

        # Display Toggles
        self.show_boxes = True
        self.show_labels = True
        self.show_confidence = True

        # ROI Drawing State
        self.draw_mode = "select"  # 'select', 'rectangle', 'polygon', 'circle', 'line'
        self.temp_points: List[QPointF] = []
        self.active_temp_items: List[QGraphicsItem] = []
        self.is_panning = False
        self.pan_start = QPointF()

    def clear(self):
        """Clears the canvas scene and pixmap item."""
        self.scene.clear()
        self.pixmap_item = None
        self.current_detections.clear()
        self.temp_points.clear()
        self.active_temp_items.clear()

    def set_image(self, cv_img: np.ndarray):
        """Sets canvas base image from OpenCV BGR numpy array."""
        if cv_img is None:
            self.clear()
            return


        pixmap = cv_to_qpixmap(cv_img)
        if self.pixmap_item is None:
            self.scene.clear()
            self.pixmap_item = QGraphicsPixmapItem(pixmap)
            self.scene.addItem(self.pixmap_item)
            self.scene.setSceneRect(QRectF(pixmap.rect()))
            self.fitInView(self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        else:
            self.pixmap_item.setPixmap(pixmap)

        self.redraw_annotations()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.pixmap_item:
            self.fitInView(self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)


    def set_detections(self, detections: List[Dict[str, Any]], class_colors: Dict[str, Tuple[int, int, int]]):
        self.current_detections = detections
        self.class_colors = class_colors
        self.redraw_annotations()

    def redraw_annotations(self):
        """Clears old annotation items and redraws bounding boxes and labels."""
        if self.pixmap_item is None:
            return

        # Remove old annotation items except pixmap item
        for item in self.scene.items():
            if item != self.pixmap_item and item not in self.active_temp_items:
                self.scene.removeItem(item)

        if not self.show_boxes or not self.current_detections:
            return

        for det in self.current_detections:
            if hasattr(det, "box"):
                box = det.box
                class_name = getattr(det, "class_name", "Object")
                conf = getattr(det, "confidence", 0.0)
                track_id = getattr(det, "track_id", None)
            elif isinstance(det, dict):
                box = det.get("box")
                class_name = det.get("class_name", "Object")
                conf = det.get("confidence", 0.0)
                track_id = det.get("track_id")
            else:
                continue

            if not box:
                continue
            x1, y1, x2, y2 = box


            rgb = self.class_colors.get(class_name, (0, 255, 0))
            color = QColor(rgb[0], rgb[1], rgb[2])

            # Draw Rect
            rect_item = self.scene.addRect(QRectF(x1, y1, x2 - x1, y2 - y1), QPen(color, 2))
            rect_item.setData(0, det)  # Attach detection data

            # Draw Label
            if self.show_labels:
                lbl = class_name
                if track_id is not None:
                    lbl = f"#{track_id} {lbl}"
                if self.show_confidence:
                    lbl += f" {conf:.2f}"

                text_item = self.scene.addText(lbl, QFont("Segoe UI", 9, QFont.Weight.Bold))
                text_item.setDefaultTextColor(QColor(255, 255, 255))
                text_item.setPos(x1, max(0, y1 - 20))

    def wheelEvent(self, event: QWheelEvent):
        """Zoom in / zoom out with mouse wheel."""
        zoom_factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(zoom_factor, zoom_factor)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.is_panning = True
            self.pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        scene_pos = self.mapToScene(event.position().toPoint())

        if self.draw_mode != "select":
            self.temp_points.append(scene_pos)

            if self.draw_mode == "rectangle" and len(self.temp_points) == 2:
                p1, p2 = self.temp_points[0], self.temp_points[1]
                x1, y1 = min(p1.x(), p2.x()), min(p1.y(), p2.y())
                x2, y2 = max(p1.x(), p2.x()), max(p1.y(), p2.y())
                roi = ROIShape("rectangle", [(x1, y1), (x2, y2)], name="Rectangle ROI")
                self.roi_created.emit(roi)
                self.clear_temp_drawing()

            elif self.draw_mode == "line" and len(self.temp_points) == 2:
                p1, p2 = self.temp_points[0], self.temp_points[1]
                roi = ROIShape("line", [(p1.x(), p1.y()), (p2.x(), p2.y())], name="Counting Line")
                self.roi_created.emit(roi)
                self.clear_temp_drawing()

            elif self.draw_mode == "circle" and len(self.temp_points) == 2:
                p1, p2 = self.temp_points[0], self.temp_points[1]
                radius = np.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                roi = ROIShape("circle", [(p1.x(), p1.y())], radius=radius, name="Circle ROI")
                self.roi_created.emit(roi)
                self.clear_temp_drawing()

            elif self.draw_mode == "polygon":
                # Double click or click close to start to finish polygon
                if len(self.temp_points) >= 3:
                    start_pt = self.temp_points[0]
                    if np.hypot(scene_pos.x() - start_pt.x(), scene_pos.y() - start_pt.y()) < 15:
                        pts = [(p.x(), p.y()) for p in self.temp_points[:-1]]
                        roi = ROIShape("polygon", pts, name="Polygon ROI")
                        self.roi_created.emit(roi)
                        self.clear_temp_drawing()
                        return
        else:
            # Click inspection
            item = self.scene.itemAt(scene_pos, QTransform())
            if item and item.data(0):
                self.detection_clicked.emit(item.data(0))

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self.is_panning:
            delta = event.position() - self.pan_start
            self.pan_start = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.is_panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        super().mouseReleaseEvent(event)

    def clear_temp_drawing(self):
        self.temp_points.clear()
        for item in self.active_temp_items:
            self.scene.removeItem(item)
        self.active_temp_items.clear()
        self.draw_mode = "select"

    def set_draw_mode(self, mode: str):
        """Sets active drawing mode ('select', 'rectangle', 'polygon', 'circle', 'line')."""
        self.draw_mode = mode
        self.temp_points.clear()
        for item in self.active_temp_items:
            self.scene.removeItem(item)
        self.active_temp_items.clear()
