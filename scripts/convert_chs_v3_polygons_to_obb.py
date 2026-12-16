"""Convert the historical CHS v3 quadrilaterals to editable OBBs."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
from itertools import combinations, product
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean, median
import sys

LABEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABEL_ROOT / "backend"))

from app.core.errors import ValidationError
from app.core.schemas import OBB
from app.core.time import utc_now
from app.dataset.annotation.geometry import (
    MIN_SHAPE_SIZE,
    obb_corners,
    polygon_area,
    validate_obb,
    validate_polygon,
)

DB_PATH = LABEL_ROOT / ".local" / "labels.db"
# Treat the underscores in the namespace as literal characters in LIKE.
DATASET_SCOPE = r"LIKE 'chs\_v3\_%' ESCAPE '\'"


def _hull_half(points):
    hull = []
    for x, y in points:
        while len(hull) >= 2:
            ax, ay = hull[-2]
            bx, by = hull[-1]
            if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > 0:
                break
            hull.pop()
        hull.append((x, y))
    return hull


def _obb(cx, cy, width, height, angle):
    if height > width:
        width, height = height, width
        angle += 90
    angle %= 180
    # Rounding a tiny negative remainder can yield exactly 180.
    return OBB(cx=cx, cy=cy, width=width, height=height, angle=0 if angle == 180 else angle)


def polygon_to_obb(points) -> OBB:
    vertices = sorted({(x, y) for x, y in points})
    hull = _hull_half(vertices)[:-1] + _hull_half(reversed(vertices))[:-1]
    if len(hull) < 3:
        raise ValueError("Expected at least three noncollinear vertices")

    best_area = math.inf
    for (ax, ay), (bx, by) in zip(hull, hull[1:] + hull[:1]):
        theta = math.atan2(by - ay, bx - ax)
        cos, sin = math.cos(theta), math.sin(theta)
        along, across = zip(*[(x * cos + y * sin, -x * sin + y * cos) for x, y in hull])
        left, right = min(along), max(along)
        top, bottom = min(across), max(across)
        width, height = right - left, bottom - top
        if width * height < best_area:
            best_area = width * height
            x, y = (left + right) / 2, (top + bottom) / 2
            best = _obb(x * cos - y * sin, x * sin + y * cos, width, height, math.degrees(theta))
    return best


def _local_points(points, obb: OBB):
    angle = math.radians(obb.angle)
    cos, sin = math.cos(angle), math.sin(angle)
    return [
        ((x - obb.cx) * cos + (y - obb.cy) * sin,
         -(x - obb.cx) * sin + (y - obb.cy) * cos)
        for x, y in points
    ]


def polygon_obb_iou(points, obb: OBB) -> float:
    # Clip the polygon against the four reconstructed box edges in box-local coordinates.
    clipped = _local_points(points, obb)
    area = polygon_area(clipped)
    for axis, sign, limit in (
        (0, 1, obb.width / 2), (0, -1, obb.width / 2),
        (1, 1, obb.height / 2), (1, -1, obb.height / 2),
    ):
        result = []
        for start, end in zip(clipped, clipped[1:] + clipped[:1]):
            a, b = sign * start[axis] - limit, sign * end[axis] - limit
            if (a > 0) != (b > 0):
                t = a / (a - b)
                result.append(tuple(x + t * (y - x) for x, y in zip(start, end)))
            if b <= 0:
                result.append(end)
        clipped = result
    intersection = min(polygon_area(clipped), area, obb.width * obb.height)
    return intersection / (area + obb.width * obb.height - intersection)


def _fit_to_image(obb: OBB, image_width: int, image_height: int) -> OBB:
    # Match the frontend's center clamp and proportional fit for oversized boxes.
    corners = obb_corners(obb)
    half_x = max(abs(x - obb.cx) for x, _ in corners)
    half_y = max(abs(y - obb.cy) for _, y in corners)
    scale = min(1, image_width / (2 * half_x), image_height / (2 * half_y))
    half_x *= scale
    half_y *= scale
    return OBB(
        cx=min(max(obb.cx, half_x), image_width - half_x),
        cy=min(max(obb.cy, half_y), image_height - half_y),
        width=obb.width * scale,
        height=obb.height * scale,
        angle=obb.angle,
    )


def _editable_obb(points, image_width: int, image_height: int) -> tuple[OBB, bool]:
    enclosing = polygon_to_obb(points)
    try:
        validate_obb(enclosing, image_width, image_height)
    except ValidationError as exc:
        if exc.error_code != "obb_out_of_bounds":
            raise
    else:
        return enclosing, False

    # A clipped polygon's minimum rectangle may protrude outside the image.
    # Keep its angle, and compare the clamped rectangle with boxes trimmed
    # along its axes at the projections of the original vertices.
    local_x, local_y = zip(*_local_points(points, enclosing))
    angle = math.radians(enclosing.angle)
    cos, sin = math.cos(angle), math.sin(angle)
    candidates = [_fit_to_image(enclosing, image_width, image_height)]
    for (left, right), (top, bottom) in product(
        combinations(sorted(set(local_x)), 2), combinations(sorted(set(local_y)), 2)
    ):
        width, height = right - left, bottom - top
        if min(width, height) < MIN_SHAPE_SIZE:
            continue
        x, y = (left + right) / 2, (top + bottom) / 2
        trimmed = _obb(
            enclosing.cx + x * cos - y * sin,
            enclosing.cy + x * sin + y * cos,
            width, height, enclosing.angle,
        )
        candidates.append(_fit_to_image(trimmed, image_width, image_height))
    obb = max(
        (box for box in candidates if box.height >= MIN_SHAPE_SIZE),
        key=lambda box: polygon_obb_iou(points, box),
        default=candidates[0],
    )
    validate_obb(obb, image_width, image_height)
    return obb, True


def _backup(db_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = db_path.parent / "backups" / f"before-convert-chs-v3-polygons-to-obb-{stamp}.db"
    path.parent.mkdir(exist_ok=True)
    path.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(path)) as target:
                source.backup(target)
    except Exception:
        path.unlink()
        raise
    return path


def run(db_path: Path, *, apply: bool) -> None:
    db_path = db_path.resolve()
    mode = "rw" if apply else "ro"
    with closing(sqlite3.connect(db_path.as_uri() + f"?mode={mode}", uri=True)) as db, db:
        # Reserve the write lock before reading so the online backup and updates
        # use the same committed state. The backup uses a separate reader.
        db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
        counts = Counter(dict(db.execute(f"SELECT id, 0 FROM datasets WHERE id {DATASET_SCOPE}")))
        rows = db.execute(f"""
            SELECT a.id, a.dataset_id, a.image_id, a.polygon, a.attributes,
                   i.width, i.height, d.task_type
              FROM annotations AS a
              LEFT JOIN image_items AS i ON i.id = a.image_id AND i.dataset_id = a.dataset_id
              LEFT JOIN datasets AS d ON d.id = a.dataset_id
             WHERE a.dataset_id {DATASET_SCOPE} AND a.type = 'polygon'
             ORDER BY a.dataset_id, a.id
        """).fetchall()
        updates, ious, low_iou = [], [], []
        image_ids = set()
        fitted_count = 0
        for ann_id, dataset_id, image_id, polygon, attrs, width, height, task in rows:
            try:
                if task != "obb":
                    raise ValueError(f"Expected an OBB dataset, got {task!r}")
                if width is None or height is None:
                    raise ValueError("Missing image in the dataset")
                points = json.loads(polygon)
                validate_polygon(points, width, height)
                obb, fitted = _editable_obb(points, width, height)
                iou = polygon_obb_iou(points, obb)
                attributes = json.loads(attrs)
                attributes.setdefault("original_points", points)
                attributes["converted_from_polygon"] = True
            except (AttributeError, TypeError, ValueError, ValidationError) as exc:
                raise ValueError(f"{dataset_id}/{ann_id}: {exc}") from exc
            updates.append((json.dumps(obb.model_dump(), allow_nan=False), json.dumps(attributes, allow_nan=False), ann_id))
            counts[dataset_id] += 1
            image_ids.add(image_id)
            ious.append(iou)
            fitted_count += fitted
            if iou < 0.85:
                low_iou.append((dataset_id, ann_id, iou))

        backup = _backup(db_path) if apply else None
        print(f"Backup: {backup if backup else 'none (dry run)'}", flush=True)
        if apply:
            timestamp = utc_now().replace(tzinfo=None).isoformat(" ", timespec="microseconds")
            # SQLAlchemy JSON(none_as_null=False) stores assigned None as JSON null text.
            db.executemany(f"""
                UPDATE annotations
                   SET type = 'obb', obb = ?, attributes = ?, updated_at = ?, polygon = 'null',
                       x = NULL, y = NULL, width = NULL, height = NULL
                 WHERE id = ? AND dataset_id {DATASET_SCOPE} AND type = 'polygon'
            """, [(obb, attrs, timestamp, ann_id) for obb, attrs, ann_id in updates])
            db.executemany(
                "UPDATE image_items SET version = version + 1, updated_at = ? WHERE id = ?",
                [(timestamp, image_id) for image_id in sorted(image_ids)],
            )

    print(f"{'Converted' if apply else 'Would convert'} {len(updates)} annotations on {len(image_ids)} images")
    for dataset_id, count in sorted(counts.items()):
        print(f"  {dataset_id}: {count}")
    if ious:
        print(f"Polygon vs. OBB IoU: min={min(ious):.6f}, median={median(ious):.6f}, mean={mean(ious):.6f}")
    print(f"Boundary-fitted boxes: {fitted_count}; IoU below 0.85: {len(low_iou)}")
    for dataset_id, ann_id, iou in low_iou:
        print(f"  {dataset_id}/{ann_id}: IoU={iou:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--apply", action="store_true")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    try:
        run(args.db, apply=args.apply)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")


if __name__ == "__main__":
    main()
