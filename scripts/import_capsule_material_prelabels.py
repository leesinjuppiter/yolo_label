"""Import editable coal prelabels with a full online SQLite backup."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import json
import math
from pathlib import Path
import sqlite3
import sys
import uuid

LABEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABEL_ROOT / "backend"))
sys.path.insert(0, str(LABEL_ROOT / "scripts"))

from sqlalchemy import create_engine, delete, select, text
from sqlalchemy.orm import Session

from app.core.errors import ValidationError
from app.core.models import Annotation, ClassLabel, ImageItem
from app.core.schemas import OBB
from app.dataset.annotation.geometry import MIN_SHAPE_SIZE, polygon_area, validate_obb
from convert_chs_v3_polygons_to_obb import _editable_obb, polygon_to_obb

DB_PATH = LABEL_ROOT / ".local" / "labels.db"


def backup_sqlite(db_path: Path) -> Path:
    stamp = datetime.now()
    prefix = f"before-chs-stream-capsule-prelabel-{stamp:%Y%m%d%H%M%S}"
    backup = db_path.with_name(f"{prefix}.db")
    try:
        backup.touch(exist_ok=False)
    except FileExistsError:
        backup = db_path.with_name(f"{prefix}-{stamp:%f}.db")
        backup.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(backup)) as target:
                source.backup(target)
    except BaseException:
        backup.unlink()
        raise
    return backup


def clip_to_image(points, width: int, height: int):
    """Clip the polygon against each of the four canvas edges."""
    for axis, sign, limit in ((0, -1, 0), (0, 1, width), (1, -1, 0), (1, 1, height)):
        clipped = []
        for start, end in zip(points, points[1:] + points[:1]):
            a = sign * start[axis] - limit
            b = sign * end[axis] - limit
            if (a > 0) != (b > 0):
                t = a / (a - b)
                clipped.append(tuple(x + t * (y - x) for x, y in zip(start, end)))
            if b <= 0:
                clipped.append(end)
        points = clipped
    return points


def editable_material_obb(raw_points, width: int, height: int) -> OBB | None:
    try:
        points = [(float(x), float(y)) for x, y in raw_points]
    except (TypeError, ValueError, OverflowError):
        return None
    if len(points) != 4 or not all(math.isfinite(v) for point in points for v in point):
        return None
    if len(set(points)) != 4 or polygon_area(points) < MIN_SHAPE_SIZE ** 2:
        return None

    try:
        obb = polygon_to_obb(points)
        validate_obb(obb, width, height)
    except ValueError:
        return None
    except ValidationError as exc:
        if exc.error_code != "obb_out_of_bounds":
            return None
    else:
        return obb

    clipped = clip_to_image(points, width, height)
    if len(clipped) < 3 or polygon_area(clipped) < MIN_SHAPE_SIZE ** 2:
        return None
    try:
        # A minimum enclosing rectangle of the clipped polygon can still
        # protrude. Reuse the converter's boundary fit and final validation.
        fitted, _ = _editable_obb(clipped, width, height)
        return fitted
    except (ValueError, ValidationError):
        return None


def import_prelabels(args) -> dict:
    db_path = args.db.resolve()
    payload = json.loads(args.prelabels.read_text(encoding="utf-8"))
    if payload["dataset_id"] != args.dataset_id or payload["status"] != args.allowed_status:
        raise ValueError("Prelabel dataset_id or status does not match the requested import scope")
    model, entries = payload["model"], payload["images"]
    stats = Counter(
        imported_images=0, added_material_boxes=0, removed_auto_material_boxes=0,
        skipped_missing_image=0, skipped_dataset_or_status=0, skipped_metadata_mismatch=0,
        skipped_no_manual_foreign=0, skipped_already_has_auto=0, skipped_invalid_geometry=0,
    )
    mode = "ro" if args.dry_run else "rw"
    address = db_path.as_uri() + f"?mode={mode}"
    engine = create_engine("sqlite://", creator=lambda: sqlite3.connect(address, uri=True))
    try:
        with Session(engine) as session, session.begin():
            session.execute(text("PRAGMA foreign_keys=ON"))
            # Hold SQLite's writer reservation through backup and import to
            # protect the committed snapshot and the eligibility checks.
            session.execute(text("BEGIN" if args.dry_run else "BEGIN IMMEDIATE"))
            if not args.dry_run:
                print(f"[Backup] {backup_sqlite(db_path)}", flush=True)

            class_id = session.scalar(select(ClassLabel.id).where(
                ClassLabel.dataset_id == args.dataset_id, ClassLabel.name == "surrounding_material",
            ))
            if class_id is None:
                raise ValueError(f"{args.dataset_id}: missing surrounding_material class")

            for image_id, entry in entries.items():
                img = session.get(ImageItem, image_id)
                if img is None:
                    stats["skipped_missing_image"] += 1
                    continue
                if img.dataset_id != args.dataset_id or img.status != args.allowed_status:
                    stats["skipped_dataset_or_status"] += 1
                    continue
                if (
                    entry["dataset_id"] != img.dataset_id or entry["status"] != img.status
                    or (entry["width"], entry["height"]) != (img.width, img.height)
                    or entry["sha256"] != img.source_checksum
                ):
                    stats["skipped_metadata_mismatch"] += 1
                    continue

                scope = (Annotation.image_id == img.id, Annotation.dataset_id == img.dataset_id)
                manual_foreign = select(Annotation.id).where(
                    *scope, Annotation.source == "manual", Annotation.kind == "foreign",
                ).limit(1)
                if session.scalar(manual_foreign) is None:
                    stats["skipped_no_manual_foreign"] += 1
                    continue
                auto_material = (*scope, Annotation.source == "auto", Annotation.kind == "material")
                old_ids = session.scalars(select(Annotation.id).where(*auto_material)).all()
                if old_ids and not args.replace_auto:
                    stats["skipped_already_has_auto"] += 1
                    continue

                additions = []
                for idx, det in enumerate(entry["surrounding_materials"], start=1):
                    points = det.get("poly_px")
                    obb = editable_material_obb(points, img.width, img.height)
                    if obb is None:
                        stats["skipped_invalid_geometry"] += 1
                        continue
                    conf = float(det["conf"])
                    if det["cls"] != "surrounding_material" or det["stage"] not in ("S0", "G1") or not 0 <= conf <= 1:
                        raise ValueError(f"{img.id}: invalid material detection metadata at index {idx}")
                    additions.append(Annotation(
                        id=f"ann_{uuid.uuid4().hex}", image_id=img.id, dataset_id=img.dataset_id,
                        class_id=class_id, type="obb", obb=obb.model_dump(), polygon=None,
                        source="auto", kind="material", instance_id=f"prelabel_m_{idx}",
                        occluded=False, ignore=False, attributes={
                            "prelabel_conf": conf, "prelabel_model": model,
                            "prelabel_stage": det["stage"], "original_points": points,
                        },
                    ))
                if not args.dry_run:
                    if old_ids:
                        session.execute(delete(Annotation).where(*auto_material))
                    session.add_all(additions)
                stats["removed_auto_material_boxes"] += len(old_ids)
                stats["added_material_boxes"] += len(additions)
                stats["imported_images"] += bool(old_ids or additions)
    finally:
        engine.dispose()
    return dict(stats)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--prelabels", type=Path, required=True)
    parser.add_argument("--dataset-id", default="chs_v3_stream_0420")
    parser.add_argument("--allowed-status", default="pending_capsule")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replace-auto", action="store_true")
    args = parser.parse_args(argv)
    stats = import_prelabels(args)
    tag = "[DRY RUN]" if args.dry_run else "[IMPORT OK]"
    print(f"{tag} {stats}", flush=True)
    return stats


if __name__ == "__main__":
    main()
