"""Insert GT-guided coal OBBs for pending capsule review. Use --dry-run to preview."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean, median
import sys
from uuid import uuid4

LABEL_ROOT = Path(__file__).resolve().parents[1]
LOCAL = LABEL_ROOT / ".local"
MODEL_ROOT = LABEL_ROOT.parent / "new_model"
DEFAULT_DB = LOCAL / "labels.db"
DEFAULT_WEIGHTS = (MODEL_ROOT / "runs" / "wave2_3seeds_20261202" / "wave2_seeds12_20261202"
                   / "seed_1" / "E2" / "seed_1" / "stage3_calib" / "weights" / "best.pt")
MATERIAL = "surrounding_material"
PRELABEL_SOURCE = "gt_guided_e4_antitrunc120"
sys.path[:0] = [str(LABEL_ROOT / "backend"), str(MODEL_ROOT / "src")]

import cv2
import numpy as np
from pydantic import ValidationError as SchemaError
from sqlalchemy import select

from app.core.config import Settings
from app.core.database import Database
from app.core.errors import ValidationError
from app.core.models import Annotation, ClassLabel, ImageItem
from app.core.schemas import OBB
from app.core.storage import Storage
from app.dataset.annotation.geometry import enclosing_obb, obb_corners, validate_obb
from app.dataset.annotation.roi import MATERIAL_MIN_LONG_SIDE, claw_capsule, point_in_capsule
from chs_new_model.core.geometry import compute_poly_iou, rbox_batch_nms
from chs_new_model.inference.sentinel_gaze import SentinelGazePredictor


def eligible_images(dataset_id):
    annotations = select(Annotation.id).where(
        Annotation.image_id == ImageItem.id, Annotation.dataset_id == ImageItem.dataset_id
    )
    return select(ImageItem).where(
        ImageItem.dataset_id == dataset_id,
        ImageItem.status == "pending_capsule",
        annotations.where(Annotation.kind == "foreign").exists(),
        ~annotations.where(Annotation.kind == "material").exists(),
    )


def manual_foreigns(session, img):
    return session.execute(
        select(Annotation.id, ClassLabel.name, Annotation.obb, Annotation.polygon)
        .join(ClassLabel, Annotation.class_id == ClassLabel.id)
        .where(Annotation.image_id == img.id, Annotation.dataset_id == img.dataset_id,
               Annotation.kind == "foreign", Annotation.source == "manual")
        .order_by(Annotation.id)
    ).all()


def image_state(img):
    return img.version, img.storage_name, img.width, img.height, img.review


def online_backup(db_path):
    directory = LOCAL / "backups"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    path = directory / f"before-stream-pending-capsule-mat-{stamp}.db"
    # Exclusive creation prevents silently overwriting an earlier backup.
    path.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(path)) as dst:
                src.backup(dst)
    except BaseException:
        path.unlink()
        raise
    return path


def crop_view(image, box):
    """Match SentinelGaze's square crop, padding the original frame before slicing."""
    height, width = image.shape[:2]
    crop_w, crop_h = math.ceil(box["width"]), math.ceil(box["height"])
    side = max(crop_w, crop_h, 128)
    x0 = round(math.floor(box["x"]) + (crop_w - side) / 2)
    y0 = round(math.floor(box["y"]) + (crop_h - side) / 2)
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x0 + side - width), max(0, y0 + side - height)
    if left or top or right or bottom:
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    return image[y0 + top:y0 + top + side, x0 + left:x0 + left + side], (x0, y0)


def read_inputs(storage, app_storage, img, foreigns):
    if img.review.get("roi_reviewed") is not False:
        raise ValueError("roi_reviewed is not false")
    if not foreigns:
        raise ValueError("no manual foreign anchors")

    capsules, foreign_polys = [], []
    for annotation_id, class_name, box, polygon in foreigns:
        if box is None:
            points = np.asarray(polygon, dtype=np.float32)
            if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2 or not np.isfinite(points).all():
                raise ValueError(f"invalid foreign polygon {annotation_id}")
            box = enclosing_obb(points)
        obb = OBB(**box)
        if not all(math.isfinite(v) for v in obb.model_dump().values()) or min(obb.width, obb.height) <= 0:
            raise ValueError(f"invalid foreign OBB {annotation_id}")
        if not (0 <= obb.cx <= img.width and 0 <= obb.cy <= img.height):
            raise ValueError(f"foreign OBB center outside image: {annotation_id}")
        capsules.append(claw_capsule(obb.model_dump(), class_name, img.width, img.height))
        foreign_polys.append(obb_corners(obb))

    path = storage.image_path(img.dataset_id, img.storage_name)
    if img.storage_name.startswith("@asset/") and not path.is_file():
        # Current label installs may keep shared assets outside the .local DB directory.
        path = app_storage.image_path(img.dataset_id, img.storage_name)
        content = path.read_bytes()
        if sha256(content).hexdigest() != path.stem:
            raise ValueError(f"asset hash differs from the DB storage name: {path}")
    else:
        content = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2] != (img.height, img.width):
        raise ValueError(f"unreadable image or dimensions differ from DB: {path}")
    return image, capsules, foreign_polys


def view_materials(predictor, image, conf, offset, bounds, capsules, foreign_polys, min_side):
    view = predictor._forward_single_view(image, 1024, conf)
    for poly, score, class_id in zip(view["polys"], view["scores"], view["cls_ids"]):
        if class_id != predictor.material_idx or not math.isfinite(score) or score < predictor.g1_conf:
            continue
        poly = poly + offset
        if not np.isfinite(poly).all():
            continue
        obb = OBB(**enclosing_obb(poly))
        long_side = max(obb.width, obb.height)
        if long_side < min_side or not any(point_in_capsule(obb.cx, obb.cy, cap) for cap in capsules):
            continue
        try:
            validate_obb(obb, *bounds)
        except ValidationError:
            continue
        # Check the actual OBB that will be persisted.
        poly = np.asarray(obb_corners(obb))
        if any(compute_poly_iou(poly, foreign) >= 0.50 for foreign in foreign_polys):
            continue
        yield poly, float(score), obb, long_side


def predict_materials(predictor, image, capsules, foreign_polys):
    bounds = (image.shape[1], image.shape[0])
    full = list(view_materials(predictor, image, predictor.s0_conf, (0, 0),
                               bounds, capsules, foreign_polys, 120.0))
    candidates = full.copy()
    crop_count = 0
    for capsule in capsules:
        crop, offset = crop_view(image, capsule["crop_box"])
        for candidate in view_materials(predictor, crop, predictor.g1_conf, offset, bounds,
                                        capsules, foreign_polys, MATERIAL_MIN_LONG_SIDE):
            poly, _, _, long_side = candidate
            if any(long_side <= large_side and compute_poly_iou(poly, large_poly) >= 0.25
                   for large_poly, _, _, large_side in full):
                continue
            candidates.append(candidate)
            crop_count += 1
    if not candidates:
        return [], len(full), crop_count
    polys, scores, boxes, _ = zip(*candidates)
    keep = rbox_batch_nms(np.asarray(polys), np.asarray(scores),
                          np.full(len(polys), predictor.material_idx), iou_thres=predictor.iou_thres)
    return [(boxes[i], scores[i]) for i in keep], len(full), crop_count


def insert_materials(db, args, class_id, results):
    added, backup = 0, None
    with db.session_factory.begin() as session:
        # Lock only the final recheck, backup and insert phase. The backup reader
        # sees the committed database while this connection holds the write lock.
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        current_class = session.scalar(select(ClassLabel.id).where(
            ClassLabel.dataset_id == args.dataset_id, ClassLabel.name == MATERIAL))
        if current_class != class_id:
            raise RuntimeError("Material class changed during inference")
        for img, foreigns, boxes, report in results:
            if not boxes:
                continue
            current = session.scalar(eligible_images(args.dataset_id).where(ImageItem.id == img.id))
            if current is None or image_state(current) != image_state(img) or manual_foreigns(session, current) != foreigns:
                report["skipped"] = "image or annotations changed during inference"
                print(f"[Skipped] {img.id}: {report['skipped']}", flush=True)
                continue
            if backup is None:
                backup = online_backup(args.db_path)
                print(f"[Backup] {backup}", flush=True)
            for idx, (obb, confidence) in enumerate(boxes, start=1):
                session.add(Annotation(
                    id=f"ann_{uuid4().hex}", image_id=img.id, dataset_id=img.dataset_id,
                    class_id=class_id, type="obb", obb=obb.model_dump(), polygon=None,
                    source="auto", kind="material", occluded=False, ignore=False,
                    instance_id=f"prelabel_m_{idx}", attributes={
                        "prelabel_conf": confidence,
                        "prelabel_model": str(args.weights),
                        "prelabel_source": PRELABEL_SOURCE,
                    },
                ))
            added += len(boxes)
    return added, backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default="chs_v3_stream_0420")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Trusted local .pt checkpoint")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--conf", type=float, default=0.15,
                        help="Minimum material confidence (default 0.15; full-frame floor 0.17)")
    parser.add_argument("--iou", type=float, default=0.30, help="Rotated NMS IoU (default 0.30)")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda:0 (default cpu)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Open SQLite read-only without creating a backup")
    parser.add_argument("--summary-out", type=Path, help="Write the JSON summary to a new file")
    args = parser.parse_args()
    if not (0 < args.conf <= 1 and 0 < args.iou <= 1):
        parser.error("--conf and --iou must be in (0, 1]")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.db_path = args.db_path.resolve()
    args.weights = args.weights.resolve()
    for path in (args.db_path, args.weights):
        if not path.is_file():
            parser.error(f"file missing: {path}")
    if args.summary_out:
        args.summary_out = args.summary_out.resolve()
        reserved = {Path(str(db_file) + suffix) for db_file in (args.db_path, DEFAULT_DB.resolve())
                    for suffix in ("", "-wal", "-shm", "-journal")}
        if args.summary_out in reserved or args.summary_out.exists() or not args.summary_out.parent.is_dir():
            parser.error("--summary-out must be a new file in an existing directory, outside SQLite file paths")

    # Use URI modes so neither a dry run nor a mistyped path can create a database.
    db_uri = "sqlite:///" + args.db_path.as_uri()
    reader = Database(db_uri + "?mode=ro&uri=true")
    query = eligible_images(args.dataset_id).order_by(ImageItem.id)
    try:
        with reader.session_factory() as session:
            session.connection().exec_driver_sql("BEGIN")
            class_id = session.scalar(select(ClassLabel.id).where(
                ClassLabel.dataset_id == args.dataset_id, ClassLabel.name == MATERIAL))
            if class_id is None:
                raise ValueError(f"Missing {MATERIAL} class for {args.dataset_id}")
            eligible_count = len(session.scalars(query.with_only_columns(ImageItem.id)).all())
            work = [(img, manual_foreigns(session, img)) for img in session.scalars(query.limit(args.limit))]
    finally:
        reader.dispose()

    print(f"[{'Dry run' if args.dry_run else 'Apply'}] {args.dataset_id}: "
          f"{eligible_count} eligible, {len(work)} selected", flush=True)
    storage = Storage(LOCAL, LOCAL)
    settings = Settings.from_env()
    app_storage = Storage(settings.data_dir, settings.import_root)
    results, reports = [], []
    if work:
        predictor = SentinelGazePredictor.from_checkpoint(
            args.weights, device=args.device, s0_imgsz=1024, s0_conf=max(0.17, args.conf),
            g1_conf=args.conf, g1_fixed_imgsz=1024, g1_material_only=True, iou_thres=args.iou,
        )
        # The checkpoint uses "material"; the label app calls it "surrounding_material".
        material_ids = [i for i, name in enumerate(predictor.class_names) if name in ("material", MATERIAL)]
        if len(material_ids) != 1:
            raise ValueError(f"Expected exactly one material class in checkpoint: {predictor.class_names}")
        predictor.material_idx = material_ids[0]
        print(f"[Model] Loaded {args.weights} on {predictor.device} "
              f"(material={predictor.class_names[predictor.material_idx]}, crop_conf={args.conf:g}, "
              f"full_conf={predictor.s0_conf:g}, "
              f"iou={args.iou:g})", flush=True)

    for i, (img, foreigns) in enumerate(work, start=1):
        prefix = f"[{i}/{len(work)}] {img.id}"
        report = {"image_id": img.id}
        reports.append(report)
        try:
            image, capsules, foreign_polys = read_inputs(storage, app_storage, img, foreigns)
        except (OSError, ValidationError, SchemaError, ValueError, cv2.error) as exc:
            report["skipped"] = str(exc)
            print(f"{prefix}: skipped ({exc})", flush=True)
            continue
        boxes, full_count, crop_count = predict_materials(predictor, image, capsules, foreign_polys)
        report.update(material_boxes=len(boxes), full_frame_candidates=full_count, crop_candidates=crop_count)
        results.append((img, foreigns, boxes, report))
        print(f"{prefix}: {len(capsules)} anchor(s), {len(boxes)} material boxes "
              f"(before merge: {full_count} full-frame + {crop_count} crop)", flush=True)

    added, backup = 0, None
    if not args.dry_run and any(boxes for _, _, boxes, _ in results):
        writer = Database(db_uri + "?mode=rw&uri=true")
        try:
            added, backup = insert_materials(writer, args, class_id, results)
        finally:
            writer.dispose()

    counts = [report["material_boxes"] for report in reports if "skipped" not in report]
    skipped = {r["image_id"]: r["skipped"] for r in reports if "skipped" in r}
    distribution = dict(min=min(counts), median=median(counts), mean=mean(counts), max=max(counts)) if counts else None
    summary = {
        "dataset_id": args.dataset_id, "dry_run": args.dry_run, "eligible_images": eligible_count,
        "selected_images": len(work), "images_processed": len(results),
        "material_boxes_added": added, "material_boxes_would_add": sum(counts) if args.dry_run else 0,
        "boxes_per_image": distribution, "skipped_images": skipped, "images": reports,
        "backup": str(backup) if backup else None, "weights": str(args.weights),
        "device": args.device, "conf": args.conf, "iou": args.iou,
    }
    print(f"[Summary] processed={len(results)} added={added} "
          f"would_add={summary['material_boxes_would_add']} boxes_per_image={distribution} "
          f"skipped={len(skipped)}", flush=True)
    if args.summary_out:
        with args.summary_out.open("x", encoding="utf-8") as out:
            json.dump(summary, out, ensure_ascii=False, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
