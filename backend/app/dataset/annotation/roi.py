from __future__ import annotations

import math
from typing import Any

from app.dataset.annotation.geometry import enclosing_obb

CAPSULE_PROTOCOLS = {"claw_capsule_v2"}

MM_PER_PX = 0.949
SAFE_MM = 50.0
RSAFE_PX = SAFE_MM / MM_PER_PX
HALF_CLAW_WIDTH_PX = 50.0 / MM_PER_PX
WIDTH_MM_PER_PX = 0.975
KNOWN_FOREIGN_CLASSES = {"rockbolt", "mesh", "stick", "board", "cap", "bottle"}
UNKNOWN_BOUND = 210.0
SQUARE_AR = 1.3
CROP_MARGIN = 0.2
MATERIAL_MIN_LONG_SIDE = 29.0


def claw_capsule(obb: dict[str, Any], class_name: str, image_w: int, image_h: int) -> dict[str, Any]:
    """Compute claw_capsule_v2 Minkowski-sum ROI geometry and 20% context crop box for a foreign OBB."""
    cx = float(obb["cx"])
    cy = float(obb["cy"])
    w = float(obb["width"])
    h = float(obb["height"])
    angle = float(obb["angle"])

    long_is_width = w >= h
    long_side = max(w, h)
    short_side = min(w, h)
    cls = (class_name or "").strip().lower()
    square = (long_side / max(short_side, 1e-9)) < SQUARE_AR

    if cls not in KNOWN_FOREIGN_CLASSES:
        ds = UNKNOWN_BOUND
        dl = UNKNOWN_BOUND
        hu_long = long_side / 2.0 + dl
        hv_short = short_side / 2.0 + ds
        r = min(RSAFE_PX, hu_long, hv_short)
        tier: int | None = None
        span_mm: int | None = None
        mode = "unknown_bound"
    else:
        w_mm = WIDTH_MM_PER_PX * short_side
        if cls == "mesh":
            span_mm = 328
            tier = 2
        elif w_mm < 100.0:
            span_mm = 168
            tier = 1
        elif w_mm < 260.0:
            span_mm = 328
            tier = 2
        else:
            span_mm = 453
            tier = 3
        v_core = max(short_side / 2.0, span_mm / (2.0 * MM_PER_PX))
        rotate = (cls == "cap") or square
        u_core = max(long_side / 2.0, span_mm / (2.0 * MM_PER_PX)) if rotate else max(long_side / 2.0, HALF_CLAW_WIDTH_PX)
        hu_long = u_core + RSAFE_PX
        hv_short = v_core + RSAFE_PX
        dl = hu_long - long_side / 2.0
        ds = hv_short - short_side / 2.0
        r = min(RSAFE_PX, hu_long, hv_short)
        mode = "rotate" if rotate else "slide"

    cap_w = w + 2.0 * (dl if long_is_width else ds)
    cap_h = h + 2.0 * (ds if long_is_width else dl)

    rad = math.radians(angle)
    cos_a = abs(math.cos(rad))
    sin_a = abs(math.sin(rad))
    hu = cap_w / 2.0
    hv = cap_h / 2.0
    hx = cos_a * (hu - r) + sin_a * (hv - r) + r
    hy = sin_a * (hu - r) + cos_a * (hv - r) + r

    bbox = {
        "x": cx - hx,
        "y": cy - hy,
        "width": 2.0 * hx,
        "height": 2.0 * hy,
    }
    crop_scale = 1.0 + 2.0 * CROP_MARGIN
    crop_x0 = max(0.0, cx - crop_scale * hx)
    crop_y0 = max(0.0, cy - crop_scale * hy)
    crop_x1 = min(float(image_w), cx + crop_scale * hx)
    crop_y1 = min(float(image_h), cy + crop_scale * hy)
    crop_box = {
        "x": crop_x0,
        "y": crop_y0,
        "width": max(0.0, crop_x1 - crop_x0),
        "height": max(0.0, crop_y1 - crop_y0),
    }

    return {
        "shape": "capsule",
        "cx": cx,
        "cy": cy,
        "angle": angle,
        "width": cap_w,
        "height": cap_h,
        "ds": ds,
        "dl": dl,
        "r": r,
        "tier": tier,
        "span_mm": span_mm,
        "mode": mode,
        "class_name": cls,
        "bbox": bbox,
        "crop_box": crop_box,
    }


def point_in_capsule(px: float, py: float, roi: dict[str, Any]) -> bool:
    """Return True if (px, py) lies inside or on the boundary of the rounded capsule ROI."""
    dx = px - float(roi["cx"])
    dy = py - float(roi["cy"])
    rad = math.radians(float(roi["angle"]))
    c = math.cos(rad)
    s = math.sin(rad)
    u = abs(dx * c + dy * s)
    v = abs(-dx * s + dy * c)
    hu = float(roi["width"]) / 2.0
    hv = float(roi["height"]) / 2.0
    r = float(roi["r"])
    if u > hu or v > hv:
        return False
    cu = max(u - (hu - r), 0.0)
    cv = max(v - (hv - r), 0.0)
    return (cu * cu + cv * cv) <= (r * r)


def geometry_center(points: list[list[float]] | list[tuple[float, float]]) -> tuple[float, float]:
    """Compute polygon area centroid, falling back to vertex mean for degenerate shapes."""
    if not points:
        return (0.0, 0.0)
    area2 = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    n = len(points)
    for i in range(n):
        x0, y0 = float(points[i][0]), float(points[i][1])
        x1, y1 = float(points[(i + 1) % n][0]), float(points[(i + 1) % n][1])
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx_acc += (x0 + x1) * cross
        cy_acc += (y0 + y1) * cross
    if abs(area2) < 1e-9:
        return (
            sum(float(p[0]) for p in points) / n,
            sum(float(p[1]) for p in points) / n,
        )
    return (cx_acc / (3.0 * area2), cy_acc / (3.0 * area2))


def material_long_side(annotation: Any) -> float | None:
    """Return the pixel long side of an OBB or polygon annotation."""
    obb = getattr(annotation, "obb", None)
    if obb is not None:
        if isinstance(obb, dict):
            return float(max(obb["width"], obb["height"]))
        return float(max(obb.width, obb.height))
    polygon = getattr(annotation, "polygon", None)
    if polygon:
        dims = enclosing_obb([list(p) for p in polygon])
        return float(max(dims["width"], dims["height"]))
    return None
