import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from PySide6.QtGui import QImage, QPixmap

def cv_to_qimage(cv_img: np.ndarray) -> QImage:
    """
    Converts OpenCV BGR image or RGB image to PySide6 QImage.
    """
    if cv_img is None or cv_img.size == 0:
        return QImage()
        
    if len(cv_img.shape) == 2:
        # Grayscale
        h, w = cv_img.shape
        bytes_per_line = w
        q_img = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format.Format_Grayscale8)
        return q_img.copy()
    elif len(cv_img.shape) == 3:
        h, w, c = cv_img.shape
        if c == 3:
            # Assume RGB (if BGR, convert before calling or switch RGB/BGR)
            bytes_per_line = 3 * w
            q_img = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            return q_img.copy()
        elif c == 4:
            bytes_per_line = 4 * w
            q_img = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format.Format_RGBA8888)
            return q_img.copy()
            
    return QImage()

def cv_to_qpixmap(cv_img: np.ndarray) -> QPixmap:
    """
    Converts OpenCV BGR image to PySide6 QPixmap.
    """
    if cv_img is None:
        return QPixmap()
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    qimg = cv_to_qimage(rgb)
    return QPixmap.fromImage(qimg)

def get_det_attr(det: Any, attr: str, default: Any = None) -> Any:
    """
    Safely retrieves attribute/key from either a Detection object or a dict.
    """
    if hasattr(det, attr):
        val = getattr(det, attr)
        return val if val is not None else default
    elif isinstance(det, dict):
        return det.get(attr, default)
    return default

def draw_detections(
    image: np.ndarray,
    detections: List[Any],
    class_colors: Dict[str, Tuple[int, int, int]],
    show_labels: bool = True,
    show_confidence: bool = True,
    trails: Optional[Dict[int, List[Tuple[float, float]]]] = None,
    counting_lines: Optional[List[Any]] = None,
    rois: Optional[List[Any]] = None,
    debug_mode: bool = False,
    lanes: Optional[List[Any]] = None
) -> np.ndarray:
    """
    Draws bounding boxes, labels, confidence scores, counting lines, ROIs, vehicle trails, and lanes onto an image copy.
    Strictly enforces:
    - Yellow trajectory trails rendered ONLY for confirmed tracks with len(pts) >= 4 measured points
    - Visual Debug Mode: Candidate Tracks (Grey box, no ID), Confirmed Tracks (Green/Category box, ID + trail)
    - Lanes drawn underneath detections so vehicle bounding boxes and counting lines remain clear
    """
    img_draw = image.copy()

    # Draw Lanes if present
    if lanes:
        from src.lane_identification.lane_detector import LaneDetector
        img_draw = LaneDetector.draw_lanes(img_draw, lanes, show_boundaries=True, show_badges=True)

    # Draw ROIs if present
    if rois:
        for roi in rois:
            pts = getattr(roi, "points", [])
            shape_type = getattr(roi, "shape_type", "")
            if shape_type == "rectangle" and len(pts) >= 2:
                p1 = (int(pts[0][0]), int(pts[0][1]))
                p2 = (int(pts[1][0]), int(pts[1][1]))
                cv2.rectangle(img_draw, p1, p2, (255, 165, 0), 2)
            elif shape_type == "polygon" and len(pts) >= 3:
                pts_arr = np.array([(int(x), int(y)) for x, y in pts], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(img_draw, [pts_arr], isClosed=True, color=(255, 165, 0), thickness=2)

    # Draw Counting Lines if present
    if counting_lines:
        for line in counting_lines:
            p1 = (int(line.p1[0]), int(line.p1[1]))
            p2 = (int(line.p2[0]), int(line.p2[1]))
            direction = getattr(line, "direction", "both").lower()

            # Counting Band, drawn under the line so the line stays readable.
            # h is the half-width in absolute pixels; the band spans p +/- h along
            # the unit normal of A->B, which is the same vector the FWD arrow uses.
            half_width = float(getattr(line, "band_half_width", 0.0) or 0.0)
            if half_width > 0.0:
                bdx = float(p2[0] - p1[0])
                bdy = float(p2[1] - p1[1])
                blen = np.hypot(bdx, bdy)
                if blen > 1e-3:
                    nx, ny = -bdy / blen, bdx / blen
                    off_x, off_y = nx * half_width, ny * half_width
                    # Corner order walks the exit face then back along the entry
                    # face, so the quad is non-self-intersecting.
                    quad = np.array([
                        [p1[0] + off_x, p1[1] + off_y],
                        [p2[0] + off_x, p2[1] + off_y],
                        [p2[0] - off_x, p2[1] - off_y],
                        [p1[0] - off_x, p1[1] - off_y],
                    ], dtype=np.int32).reshape((-1, 1, 2))

                    overlay = img_draw.copy()
                    cv2.fillPoly(overlay, [quad], (255, 0, 255))
                    cv2.addWeighted(overlay, 0.18, img_draw, 0.82, 0, img_draw)

                    # Faces: the forward-side face is where a forward traversal
                    # exits, so it carries the FWD colour and the entry face the
                    # reverse colour. Both are thin, to stay distinct from the line.
                    face_fwd_a = (int(p1[0] + off_x), int(p1[1] + off_y))
                    face_fwd_b = (int(p2[0] + off_x), int(p2[1] + off_y))
                    face_rev_a = (int(p1[0] - off_x), int(p1[1] - off_y))
                    face_rev_b = (int(p2[0] - off_x), int(p2[1] - off_y))
                    cv2.line(img_draw, face_fwd_a, face_fwd_b, (0, 230, 70), 1, cv2.LINE_AA)
                    cv2.line(img_draw, face_rev_a, face_rev_b, (0, 140, 255), 1, cv2.LINE_AA)

                    # h readout at the A end, offset clear of the "A" endpoint label.
                    cv2.putText(img_draw, f"h={int(half_width)}px",
                                (int(p1[0] - 14), int(p1[1] - 22)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1, cv2.LINE_AA)

            # Base Counting Line
            cv2.line(img_draw, p1, p2, (255, 0, 255), 3, cv2.LINE_AA)
            cv2.circle(img_draw, p1, 6, (0, 255, 255), -1)
            cv2.circle(img_draw, p2, 6, (0, 255, 255), -1)

            font = cv2.FONT_HERSHEY_SIMPLEX
            # Endpoint markers (A = start, B = end)
            cv2.putText(img_draw, "A", (p1[0] - 14, p1[1] - 6), font, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img_draw, "B", (p2[0] + 6, p2[1] - 6), font, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

            # Directional unit vectors
            dx = float(p2[0] - p1[0])
            dy = float(p2[1] - p1[1])
            length = np.hypot(dx, dy)

            if length > 1e-3:
                # Normal pointing left of A->B (Forward: right-to-left crossing)
                n_fwd = (-dy / length, dx / length)
                # Normal pointing right of A->B (Reverse: left-to-right crossing)
                n_rev = (dy / length, -dx / length)

                arrow_len = 34.0

                # Draw Forward Arrow (Emerald Green: BGR 70, 230, 0)
                if direction in ["forward", "both"]:
                    ratio = 0.35 if direction == "both" else 0.50
                    fwd_base_x = int(p1[0] + ratio * dx)
                    fwd_base_y = int(p1[1] + ratio * dy)
                    fwd_tip_x = int(fwd_base_x + arrow_len * n_fwd[0])
                    fwd_tip_y = int(fwd_base_y + arrow_len * n_fwd[1])
                    cv2.arrowedLine(img_draw, (fwd_base_x, fwd_base_y), (fwd_tip_x, fwd_tip_y), (0, 230, 70), 2, cv2.LINE_AA, tipLength=0.35)
                    
                    # FWD badge text
                    fwd_txt_x = fwd_tip_x + int(n_fwd[0] * 8) - 12
                    fwd_txt_y = fwd_tip_y + int(n_fwd[1] * 8) + 4
                    cv2.putText(img_draw, "FWD", (fwd_txt_x, fwd_txt_y), font, 0.42, (0, 230, 70), 1, cv2.LINE_AA)

                # Draw Reverse Arrow (Vibrant Orange: BGR 0, 140, 255)
                if direction in ["reverse", "both"]:
                    ratio = 0.65 if direction == "both" else 0.50
                    rev_base_x = int(p1[0] + ratio * dx)
                    rev_base_y = int(p1[1] + ratio * dy)
                    rev_tip_x = int(rev_base_x + arrow_len * n_rev[0])
                    rev_tip_y = int(rev_base_y + arrow_len * n_rev[1])
                    cv2.arrowedLine(img_draw, (rev_base_x, rev_base_y), (rev_tip_x, rev_tip_y), (0, 140, 255), 2, cv2.LINE_AA, tipLength=0.35)
                    
                    # REV badge text
                    rev_txt_x = rev_tip_x + int(n_rev[0] * 8) - 12
                    rev_txt_y = rev_tip_y + int(n_rev[1] * 8) + 4
                    cv2.putText(img_draw, "REV", (rev_txt_x, rev_txt_y), font, 0.42, (0, 140, 255), 1, cv2.LINE_AA)

            # Central Line Info Banner
            lbl = f" {line.name}: {line.total_count} (Fwd:{line.forward_count} Rev:{line.reverse_count}) "
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            (tw, th), _ = cv2.getTextSize(lbl, font, 0.5, 1)
            cv2.rectangle(img_draw, (mid_x, max(0, mid_y - th - 6)), (mid_x + tw + 6, max(0, mid_y + 4)), (15, 23, 42), -1)
            cv2.rectangle(img_draw, (mid_x, max(0, mid_y - th - 6)), (mid_x + tw + 6, max(0, mid_y + 4)), (255, 0, 255), 1)
            cv2.putText(img_draw, lbl, (mid_x + 3, max(0, mid_y - 2)), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Draw motion/trajectory trails ONLY for confirmed tracks with len(pts) >= 4 measured points
    if trails:
        for track_id, pts in trails.items():
            if len(pts) >= 4:
                sub_pts = pts[-15:]
                for i in range(len(sub_pts) - 1):
                    p1 = (int(sub_pts[i][0]), int(sub_pts[i][1]))
                    p2 = (int(sub_pts[i+1][0]), int(sub_pts[i+1][1]))
                    dist = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    if dist < 85.0:  # Only draw realistic smooth movements (< 85px)
                        cv2.line(img_draw, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)

    for det in detections:
        box = get_det_attr(det, "box")  # [x1, y1, x2, y2]
        if not box:
            continue
            
        x1, y1, x2, y2 = [int(v) for v in box]
        class_name = get_det_attr(det, "class_name", "Object")
        conf = get_det_attr(det, "confidence", 0.0)
        track_id = get_det_attr(det, "track_id")
        
        # Color resolution
        if debug_mode and track_id is None:
            bgr_color = (128, 128, 128)  # Grey box for candidate tracks in debug mode
        else:
            rgb_color = class_colors.get(class_name, (0, 255, 0))
            bgr_color = (rgb_color[2], rgb_color[1], rgb_color[0])
        
        # Draw bounding box
        thickness = 1 if (debug_mode and track_id is None) else 2
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), bgr_color, thickness)
        
        # Construct text label
        label_parts = []
        if track_id is not None:
            label_parts.append(f"#{track_id}")
        elif debug_mode:
            label_parts.append("[Candidate]")

        if show_labels:
            label_parts.append(class_name)
        if show_confidence:
            label_parts.append(f"{conf:.2f}")
            
        if label_parts:
            label_str = " ".join(label_parts)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(label_str, font, font_scale, thickness)
            
            # Label background box
            label_bg_y1 = max(0, y1 - text_h - 6)
            cv2.rectangle(img_draw, (x1, label_bg_y1), (x1 + text_w + 6, y1), bgr_color, -1)
            
            # Label text
            text_color = (255, 255, 255)
            cv2.putText(img_draw, label_str, (x1 + 3, y1 - 4), font, font_scale, text_color, thickness, cv2.LINE_AA)

    return img_draw



def crop_detection(image: np.ndarray, box: Tuple[float, float, float, float], pad: int = 4) -> np.ndarray:
    """
    Crops object area from image given bounding box [x1, y1, x2, y2].
    """
    if image is None:
        return np.zeros((100, 100, 3), dtype=np.uint8)
        
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    
    if x2 <= x1 or y2 <= y1:
        return np.zeros((100, 100, 3), dtype=np.uint8)
        
    return image[y1:y2, x1:x2].copy()

def generate_heatmap(image: np.ndarray, detections_history: List[List[Any]], alpha: float = 0.5) -> np.ndarray:
    """
    Generates a traffic density heatmap overlaid on the base image.
    """
    if image is None:
        return np.zeros((480, 640, 3), dtype=np.uint8)
        
    h, w = image.shape[:2]
    density_map = np.zeros((h, w), dtype=np.float32)
    
    for frame_dets in detections_history:
        for det in frame_dets:
            box = get_det_attr(det, "box")
            if box:
                x1, y1, x2, y2 = [int(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    density_map[y1:y2, x1:x2] += 1.0
                    
    if np.max(density_map) > 0:
        density_map = (density_map / np.max(density_map) * 255).astype(np.uint8)
    else:
        density_map = density_map.astype(np.uint8)
        
    colored_heatmap = cv2.applyColorMap(density_map, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 1.0 - alpha, colored_heatmap, alpha, 0)
    return overlay

