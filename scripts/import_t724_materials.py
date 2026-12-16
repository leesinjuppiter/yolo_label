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
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.schemas import AnnotationInput, OBB
from app.dataset.annotation.geometry import enclosing_obb, validate_obb
from app.dataset.annotation.roi import MATERIAL_MIN_LONG_SIDE, claw_capsule, point_in_capsule
from app.dataset.annotation.service import list_annotations, replace_annotations

DEFAULT_DB = LABEL_ROOT / ".local" / "labels.db"
DEFAULT_ZIP = Path(
    Path.home() / "Desktop/new_dataset/4911_T724_independent_test_foreign_material_0p5L_YOLO_OBB_pending_review_20261129.zip"
)
TARGET_DATASET = "t724_test"
REFERENCE_DATASET = "b1189_local"
NEW_DESCRIPTION = "全帧异物已复核；已导入胶囊 ROI 内 >=29px 周边物料框（待人工复核）；固定测试用途。"


def _backup_sqlite(db_path: Path, prefix: str = "before-t724-material-import") -> Path:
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


def _parse_quad_geometry(points: list[list[float]], width: int, height: int) -> dict:
    """Match prepare_datasets.py: preserve clipped quadrilaterals as polygons instead of fitting OOB OBBs."""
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


def _sync_classes_with_b1189(session) -> tuple[str, list[dict]]:
    ref_classes = list(
        session.scalars(
            select(ClassLabel)
            .where(ClassLabel.dataset_id == REFERENCE_DATASET)
            .order_by(ClassLabel.class_index)
        )
    )
    ref_by_name = {c.name: c for c in ref_classes}
    target_classes = list(
        session.scalars(
            select(ClassLabel)
            .where(ClassLabel.dataset_id == TARGET_DATASET)
            .order_by(ClassLabel.class_index)
        )
    )
    target_by_name = {c.name: c for c in target_classes}

    for cls in target_classes:
        cls.class_index += 100
    session.flush()

    for name, ref in ref_by_name.items():
        if name in target_by_name:
            cls = target_by_name[name]
            cls.class_index = ref.class_index
            cls.color = ref.color
            cls.default_kind = ref.default_kind
        else:
            new_cls = ClassLabel(
                id=f"{TARGET_DATASET}:cls:{ref.class_index}",
                dataset_id=TARGET_DATASET,
                class_index=ref.class_index,
                name=ref.name,
                color=ref.color,
                default_kind=ref.default_kind,
            )
            session.add(new_cls)
            target_by_name[name] = new_cls

    session.flush()
    dataset = session.get(Dataset, TARGET_DATASET)
    if dataset is not None:
        dataset.class_count = len(ref_classes)
        dataset.description = NEW_DESCRIPTION

    updated = [
        {"id": c.id, "class_index": c.class_index, "name": c.name, "color": c.color}
        for c in session.scalars(
            select(ClassLabel)
            .where(ClassLabel.dataset_id == TARGET_DATASET)
            .order_by(ClassLabel.class_index)
        )
    ]
    return target_by_name["surrounding_material"].id, updated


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

    db = Database(f"sqlite:///{db_path.as_posix()}")
    with db.session_factory() as session:
        images = list(
            session.scalars(
                select(ImageItem)
                .where(ImageItem.dataset_id == TARGET_DATASET)
                .order_by(ImageItem.id)
            )
        )
        images_by_name = {img.file_name: img for img in images}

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
            foreign_by_image.setdefault(ann.image_id, []).append(ann)

        existing_mat_count = session.scalars(
            select(Annotation).where(
                Annotation.dataset_id == TARGET_DATASET,
                Annotation.kind == "material",
            )
        ).all()
        if existing_mat_count:
            raise RuntimeError(
                f"{TARGET_DATASET} already contains {len(existing_mat_count)} material annotations; aborting."
            )

        material_class_id = f"{TARGET_DATASET}:cls:1"
        updated_classes = []
        if apply:
            material_class_id, updated_classes = _sync_classes_with_b1189(session)

        stats = {
            "apply": apply,
            "backup_path": str(backup_path) if backup_path else None,
            "zip_path": str(zip_path),
            "db_path": str(db_path),
            "total_zip_frames": 0,
            "matched_images": 0,
            "images_updated": 0,
            "zip_material_total": 0,
            "material_imported": 0,
            "material_imported_obb": 0,
            "material_imported_clipped_polygon": 0,
            "material_skipped_out_capsule": 0,
            "material_skipped_lt_29px": 0,
            "updated_classes": updated_classes,
        }

        with zipfile.ZipFile(zip_path, "r") as zf:
            frames = json.loads(zf.read("review/frames.json").decode("utf-8"))
            stats["total_zip_frames"] = len(frames)

            for frame in frames:
                fname = frame["name"]
                img = images_by_name.get(fname)
                if img is None:
                    raise RuntimeError(f"Image {fname} in zip not found in {TARGET_DATASET}")
                stats["matched_images"] += 1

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
                new_obb_inputs: list[AnnotationInput] = []
                new_clip_inputs: list[AnnotationInput] = []

                for line_no, ln in enumerate(lines, start=1):
                    parts = ln.split()
                    if parts[0] != "1":
                        continue
                    stats["zip_material_total"] += 1
                    coords = [float(v) for v in parts[1:]]
                    pts = [[coords[i] * img.width, coords[i + 1] * img.height] for i in range(0, 8, 2)]
                    geom = _parse_quad_geometry(pts, img.width, img.height)
                    ref_obb = geom["ref_obb"]
                    long_side = max(ref_obb["width"], ref_obb["height"])
                    inside = any(point_in_capsule(ref_obb["cx"], ref_obb["cy"], roi) for roi in rois)

                    legacy_suffix = material_ids[mat_idx] if mat_idx < len(material_ids) else f"mat-{mat_idx + 1}"
                    mat_idx += 1

                    if not inside:
                        stats["material_skipped_out_capsule"] += 1
                        continue
                    if long_side < MATERIAL_MIN_LONG_SIDE:
                        stats["material_skipped_lt_29px"] += 1
                        continue

                    stats["material_imported"] += 1
                    frame_id = frame.get("id") or img.id.split(":", 1)[-1]
                    ann_id = f"{TARGET_DATASET}:{frame_id}:{legacy_suffix}"
                    inst_id = f"{frame_id}:{legacy_suffix}"
                    attrs = dict(geom["attributes"])
                    attrs.update(
                        {
                            "subtype": "surrounding_material",
                            "original_class_id": 1,
                            "source_line": line_no,
                            "imported_from": zip_path.name,
                        }
                    )

                    if geom["type"] == "obb":
                        stats["material_imported_obb"] += 1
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
                        stats["material_imported_clipped_polygon"] += 1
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
                        # Pre-seed clipped quadrilateral polygons so replace_annotations treats them as valid legacy clips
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
    parser = argparse.ArgumentParser(description="Import capsule-filtered material OBBs into t724_test.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--zip", dest="zip_path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--apply", action="store_true", help="Apply changes to the database (default is dry-run).")
    args = parser.parse_args()
    result = run(args.db, args.zip_path, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
