from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
import zipfile

LABEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABEL_ROOT / "backend"))

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from app.core.database import Database
from app.core.models import Annotation, ImageItem
from app.core.schemas import AnnotationInput, OBB
from app.dataset.annotation.geometry import enclosing_obb, validate_obb
from app.dataset.annotation.roi import MATERIAL_MIN_LONG_SIDE, claw_capsule
from app.dataset.annotation.service import list_annotations, replace_annotations

DEFAULT_DB = LABEL_ROOT / ".local" / "labels.db"
DEFAULT_ZIP = Path(
    Path.home() / "Desktop/new_dataset/4911_T724_independent_test_foreign_material_0p5L_YOLO_OBB_pending_review_20261129.zip"
)
TARGET_DATASET = "t724_test"


def _backup_sqlite(db_path: Path, prefix: str = "before-t724-boundary-backfill") -> Path:
    backup = db_path.parent / f"{prefix}.db"
    if backup.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        backup = db_path.parent / f"{prefix}-{stamp}.db"
    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(backup))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return backup


def _point_to_segment_dist_sq(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return (px - proj_x) ** 2 + (py - proj_y) ** 2


def _segments_intersect(a1, a2, b1, b2) -> bool:
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    def on_seg(o, p, q):
        return (
            min(o[0], p[0]) - 1e-9 <= q[0] <= max(o[0], p[0]) + 1e-9
            and min(o[1], p[1]) - 1e-9 <= q[1] <= max(o[1], p[1]) + 1e-9
        )

    d1, d2 = cross(b1, b2, a1), cross(b1, b2, a2)
    d3, d4 = cross(a1, a2, b1), cross(a1, a2, b2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    if abs(d1) <= 1e-9 and on_seg(b1, b2, a1):
        return True
    if abs(d2) <= 1e-9 and on_seg(b1, b2, a2):
        return True
    if abs(d3) <= 1e-9 and on_seg(a1, a2, b1):
        return True
    if abs(d4) <= 1e-9 and on_seg(a1, a2, b2):
        return True
    return False


def _point_in_convex_poly(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    sign = 0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        c = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if abs(c) <= 1e-9:
            continue
        cur = 1 if c > 0 else -1
        if sign == 0:
            sign = cur
        elif sign != cur:
            return False
    return True


def _quad_intersects_capsule(points: list[list[float]], roi: dict) -> bool:
    """Exact intersection test between a convex quad and a rounded-rectangle capsule ROI."""
    cx = float(roi["cx"])
    cy = float(roi["cy"])
    rad = math.radians(float(roi["angle"]))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    r = float(roi["r"])
    hx = max(0.0, float(roi["width"]) / 2.0 - r)
    hy = max(0.0, float(roi["height"]) / 2.0 - r)

    # Transform quad vertices into capsule local frame
    local_poly: list[tuple[float, float]] = []
    for px, py in points:
        dx = px - cx
        dy = py - cy
        u = dx * cos_a + dy * sin_a
        v = -dx * sin_a + dy * cos_a
        local_poly.append((u, v))

    # Core rectangle [-hx, hx] x [-hy, hy]
    core_rect = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]

    # 1. Any quad vertex within distance r of core rectangle
    r_sq = r * r + 1e-9
    for u, v in local_poly:
        qx = max(0.0, abs(u) - hx)
        qy = max(0.0, abs(v) - hy)
        if qx * qx + qy * qy <= r_sq:
            return True

    # 2. Any core rectangle corner inside quad (or within r of quad edges)
    for rx, ry in core_rect:
        if _point_in_convex_poly(rx, ry, local_poly):
            return True
        for i in range(4):
            x1, y1 = local_poly[i]
            x2, y2 = local_poly[(i + 1) % 4]
            if _point_to_segment_dist_sq(rx, ry, x1, y1, x2, y2) <= r_sq:
                return True

    # 3. Any quad edge intersects core rectangle edge
    for i in range(4):
        a1, a2 = local_poly[i], local_poly[(i + 1) % 4]
        for j in range(4):
            b1, b2 = core_rect[j], core_rect[(j + 1) % 4]
            if _segments_intersect(a1, a2, b1, b2):
                return True

    return False


def _parse_quad_geometry(points: list[list[float]], width: int, height: int) -> dict:
    edges = [(points[(i + 1) % 4][0] - points[i][0], points[(i + 1) % 4][1] - points[i][1]) for i in range(4)]
    lengths = [math.hypot(*edge) for edge in edges]
    tolerance = 0.02
    rectangular = (
        min(lengths) > 0
        and all(
            abs(edges[i][0] + edges[i + 2][0]) <= tolerance and abs(edges[i][1] + edges[i + 2][1]) <= tolerance
            for i in (0, 1)
        )
        and abs(sum(a * b for a, b in zip(edges[0], edges[1]))) / max(lengths[0], lengths[1]) <= tolerance
    )
    if rectangular:
        obb_dict = {
            "cx": sum(p[0] for p in points) / 4.0,
            "cy": sum(p[1] for p in points) / 4.0,
            "width": lengths[0],
            "height": lengths[1],
            "angle": math.degrees(math.atan2(edges[0][1], edges[0][0])),
        }
        try:
            validate_obb(OBB(**obb_dict), width, height)
            return {
                "type": "obb",
                "obb": obb_dict,
                "polygon": None,
                "attributes": {"original_points": points},
                "ref_obb": obb_dict,
            }
        except Exception:
            pass
    return {
        "type": "polygon",
        "obb": None,
        "polygon": points,
        "attributes": {
            "original_type": "obb",
            "original_points": points,
            "clipped_quadrilateral": True,
            "segmentation_ground_truth": False,
        },
        "ref_obb": enclosing_obb(points),
    }


def _existing_to_input(ann) -> AnnotationInput:
    return AnnotationInput(
        id=ann.id,
        class_id=ann.class_id,
        type=ann.type,
        bbox=ann.bbox,
        polygon=ann.polygon,
        obb=ann.obb,
        source=ann.source,
        instance_id=ann.instance_id,
        kind=ann.kind,
        occluded=ann.occluded,
        ignore=ann.ignore,
        visible_fraction=ann.visible_fraction,
        attributes=dict(ann.attributes or {}),
    )


def run(db_path: Path, zip_path: Path, apply: bool) -> dict:
    backup_path = _backup_sqlite(db_path) if apply else None
    material_class_id = f"{TARGET_DATASET}:cls:1"

    db = Database(f"sqlite:///{db_path.as_posix()}")
    with db.session_factory() as session:
        pending_images = list(
            session.scalars(
                select(ImageItem)
                .where(
                    ImageItem.dataset_id == TARGET_DATASET,
                    ImageItem.status == "pending_capsule",
                )
                .order_by(ImageItem.id)
            )
        )
        pending_by_name = {img.file_name: img for img in pending_images}
        pending_ids = set(img.id for img in pending_images)

        foreign_anns = list(
            session.scalars(
                select(Annotation)
                .options(joinedload(Annotation.class_label))
                .where(
                    Annotation.dataset_id == TARGET_DATASET,
                    Annotation.kind == "foreign",
                    Annotation.ignore == False,  # noqa: E712
                )
                .order_by(Annotation.type != "obb", Annotation.id)
            )
        )
        foreign_by_image: dict[str, list[Annotation]] = {}
        for ann in foreign_anns:
            if ann.image_id in pending_ids:
                foreign_by_image.setdefault(ann.image_id, []).append(ann)

        existing_mat_by_image: dict[str, set[str]] = {}
        existing_centers_by_image: dict[str, list[tuple[float, float]]] = {}
        for ann in session.scalars(
            select(Annotation).where(
                Annotation.dataset_id == TARGET_DATASET,
                Annotation.kind == "material",
            )
        ):
            if ann.image_id not in pending_ids:
                continue
            existing_mat_by_image.setdefault(ann.image_id, set()).add(ann.id)
            od = ann.obb if ann.obb else (enclosing_obb(ann.polygon) if ann.polygon else None)
            if od:
                existing_centers_by_image.setdefault(ann.image_id, []).append((od["cx"], od["cy"]))

        stats = {
            "apply": apply,
            "backup_path": str(backup_path) if backup_path else None,
            "pending_capsule_images": len(pending_images),
            "images_updated": 0,
            "zip_material_in_pending": 0,
            "already_present_skipped": 0,
            "added_total": 0,
            "added_obb": 0,
            "added_clipped_polygon": 0,
            "skipped_no_capsule_intersect": 0,
            "skipped_lt_29px": 0,
        }

        with zipfile.ZipFile(zip_path, "r") as zf:
            frames = json.loads(zf.read("review/frames.json").decode("utf-8"))
            for frame in frames:
                fname = frame["name"]
                img = pending_by_name.get(fname)
                if img is None:
                    continue

                rois = []
                for fa in foreign_by_image.get(img.id, []):
                    obb_dict = fa.obb if fa.obb else (enclosing_obb(fa.polygon) if fa.polygon else None)
                    if obb_dict:
                        cls_name = fa.class_label.name if fa.class_label else ""
                        rois.append(claw_capsule(obb_dict, cls_name, img.width, img.height))

                stem = fname.rsplit(".", 1)[0]
                label_text = zf.read(f"labels/test/{stem}.txt").decode("utf-8").strip()
                lines = [ln.strip() for ln in label_text.splitlines() if ln.strip()] if label_text else []

                material_ids = frame.get("material_ids") or []
                mat_idx = 0
                frame_id = frame.get("id") or img.id.split(":", 1)[-1]
                existing_ids = existing_mat_by_image.get(img.id, set())
                existing_centers = existing_centers_by_image.get(img.id, [])

                new_obb_inputs: list[AnnotationInput] = []
                new_clip_inputs: list[AnnotationInput] = []

                for line_no, ln in enumerate(lines, start=1):
                    parts = ln.split()
                    if parts[0] != "1":
                        continue
                    stats["zip_material_in_pending"] += 1
                    legacy_suffix = material_ids[mat_idx] if mat_idx < len(material_ids) else f"mat-{mat_idx + 1}"
                    mat_idx += 1
                    ann_id = f"{TARGET_DATASET}:{frame_id}:{legacy_suffix}"
                    inst_id = f"{frame_id}:{legacy_suffix}"

                    coords = [float(v) for v in parts[1:]]
                    pts = [[coords[i] * img.width, coords[i + 1] * img.height] for i in range(0, 8, 2)]
                    geom = _parse_quad_geometry(pts, img.width, img.height)
                    ref_obb = geom["ref_obb"]

                    # Skip if already imported or manually present at nearly identical center (<3px)
                    if ann_id in existing_ids or any(
                        (ref_obb["cx"] - cx) ** 2 + (ref_obb["cy"] - cy) ** 2 < 9.0
                        for cx, cy in existing_centers
                    ):
                        stats["already_present_skipped"] += 1
                        continue

                    if max(ref_obb["width"], ref_obb["height"]) < MATERIAL_MIN_LONG_SIDE:
                        stats["skipped_lt_29px"] += 1
                        continue

                    if not any(_quad_intersects_capsule(pts, roi) for roi in rois):
                        stats["skipped_no_capsule_intersect"] += 1
                        continue

                    stats["added_total"] += 1
                    attrs = dict(geom["attributes"])
                    attrs.update(
                        {
                            "subtype": "surrounding_material",
                            "original_class_id": 1,
                            "source_line": line_no,
                            "imported_from": zip_path.name,
                            "import_pass": "capsule_boundary_intersect_backfill",
                        }
                    )

                    if geom["type"] == "obb":
                        stats["added_obb"] += 1
                        new_obb_inputs.append(
                            AnnotationInput(
                                id=ann_id,
                                class_id=material_class_id,
                                type="obb",
                                obb=OBB(**geom["obb"]),
                                source="imported",
                                instance_id=inst_id,
                                kind="material",
                                occluded=False,
                                ignore=False,
                                visible_fraction=None,
                                attributes=attrs,
                            )
                        )
                    else:
                        stats["added_clipped_polygon"] += 1
                        new_clip_inputs.append(
                            AnnotationInput(
                                id=ann_id,
                                class_id=material_class_id,
                                type="polygon",
                                polygon=[tuple(p) for p in geom["polygon"]],
                                source="imported",
                                instance_id=inst_id,
                                kind="material",
                                occluded=False,
                                ignore=False,
                                visible_fraction=None,
                                attributes=attrs,
                            )
                        )

                if new_obb_inputs or new_clip_inputs:
                    stats["images_updated"] += 1
                    if apply:
                        existing_anns = list_annotations(session, img.id)
                        for clip in new_clip_inputs:
                            session.add(
                                Annotation(
                                    id=clip.id,
                                    image_id=img.id,
                                    dataset_id=TARGET_DATASET,
                                    class_id=clip.class_id,
                                    type="polygon",
                                    polygon=[list(p) for p in clip.polygon],
                                    source=clip.source,
                                    instance_id=clip.instance_id,
                                    kind=clip.kind,
                                    occluded=clip.occluded,
                                    ignore=clip.ignore,
                                    visible_fraction=clip.visible_fraction,
                                    attributes=dict(clip.attributes),
                                )
                            )
                        if new_clip_inputs:
                            session.flush()
                        combined = [_existing_to_input(a) for a in existing_anns] + new_clip_inputs + new_obb_inputs
                        replace_annotations(
                            session,
                            img.id,
                            combined,
                            expected_version=img.version,
                            review=None,
                        )

        if apply:
            session.commit()

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill capsule-intersecting >=29px 0.5L materials into pending t724_test.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--zip", dest="zip_path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    result = run(args.db, args.zip_path, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
