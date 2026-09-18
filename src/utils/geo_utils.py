import math
from typing import List, Tuple, Dict, Any, Optional

def point_in_polygon(point: Tuple[float, float], polygon: List[Tuple[float, float]]) -> bool:
    """
    Ray-casting algorithm to test if a point (x, y) is inside a polygon.
    """
    x, y = point
    n = len(polygon)
    if n < 3:
        return False
        
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def point_in_rectangle(point: Tuple[float, float], rect: Tuple[float, float, float, float]) -> bool:
    """
    Check if point (x, y) is inside rectangle (x1, y1, x2, y2).
    """
    x, y = point
    x1, y1, x2, y2 = rect
    return min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)

def point_in_circle(point: Tuple[float, float], center: Tuple[float, float], radius: float) -> bool:
    """
    Check if point is inside a circle with center (cx, cy) and radius r.
    """
    x, y = point
    cx, cy = center
    dist = math.hypot(x - cx, y - cy)
    return dist <= radius

def line_intersection(line1: Tuple[Tuple[float, float], Tuple[float, float]],
                      line2: Tuple[Tuple[float, float], Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """
    Find intersection point of line segment line1 ((x1, y1), (x2, y2)) and line segment line2 ((x3, y3), (x4, y4)).
    Returns None if parallel or no intersection within segments.
    """
    (x1, y1), (x2, y2) = line1
    (x3, y3), (x4, y4) = line2

    denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
    if denom == 0:
        return None  # Parallel lines

    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom
    ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / denom

    if 0.0 <= ua <= 1.0 and 0.0 <= ub <= 1.0:
        ix = x1 + ua * (x2 - x1)
        iy = y1 + ua * (y2 - y1)
        return (ix, iy)
    return None

def line_side(point: Tuple[float, float], line: Tuple[Tuple[float, float], Tuple[float, float]]) -> float:
    """
    Determines which side of a directed line (A -> B) a point P lies on.
    Returns:
      > 0: Left of line
      < 0: Right of line
      = 0: On line
    """
    (ax, ay), (bx, by) = line
    px, py = point
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

def bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """
    Calculates center (cx, cy) of bounding box [x1, y1, x2, y2].
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def bbox_bottom_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """
    Calculates bottom-center point (cx, y2) of bounding box [x1, y1, x2, y2],
    which represents the ground contact position of a vehicle.
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)

def line_length(line: Tuple[Tuple[float, float], Tuple[float, float]]) -> float:
    """
    Euclidean length of the directed segment A -> B.
    """
    (ax, ay), (bx, by) = line
    return math.hypot(bx - ax, by - ay)

def line_unit_normal(line: Tuple[Tuple[float, float], Tuple[float, float]]) -> Tuple[float, float]:
    """
    Unit normal n of the directed line A -> B, pointing to the LEFT of A -> B.

    This is the same vector draw_detections() renders as the FORWARD arrow, and it
    is the direction in which line_side() increases. A point P with
    dot(P - A, n) > 0 lies on the forward side of the line.

    Returns (0.0, 0.0) for a degenerate (zero-length) line.
    """
    (ax, ay), (bx, by) = line
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return (0.0, 0.0)
    return (-dy / length, dx / length)

def signed_perp_offset(point: Tuple[float, float],
                       line: Tuple[Tuple[float, float], Tuple[float, float]]) -> float:
    """
    Signed perpendicular distance d from point P to the infinite line through A -> B,
    measured along the unit normal returned by line_unit_normal().

    Identity this relies on:
        line_side(P, line) == dot(P - A, (-dy, dx))
    so dividing line_side() by the segment length yields the true signed distance
    while inheriting the existing sign convention exactly, rather than restating it.

    Returns 0.0 for a degenerate (zero-length) line.
    """
    length = line_length(line)
    if length < 1e-9:
        return 0.0
    return line_side(point, line) / length

def projection_param(point: Tuple[float, float],
                     line: Tuple[Tuple[float, float], Tuple[float, float]]) -> float:
    """
    Parameter t of the projection of P onto A -> B, where t = 0 at A and t = 1 at B.
    Used to bound a band by the drawn line's own extent.

    Returns 0.0 for a degenerate (zero-length) line.
    """
    (ax, ay), (bx, by) = line
    px, py = point
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom < 1e-9:
        return 0.0
    return ((px - ax) * dx + (py - ay) * dy) / denom
