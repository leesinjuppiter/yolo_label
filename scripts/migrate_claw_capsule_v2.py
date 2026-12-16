from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

LABEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABEL_ROOT / "backend"))

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from app.core.database import Database
from app.core.models import Annotation, Dataset, ImageItem
from app.core.schemas import AnnotationInput
from app.dataset.annotation.geometry import enclosing_obb
from app.dataset.annotation.roi import claw_capsule
from app.dataset.annotation.service import list_annotations, replace_annotations

REPORT_PATH = Path(Path.home() / "Desktop/DeepSeek/dataset/reports/claw_capsule_v2_migration.json")
TARGET_DATASETS = ("b1189_local", "t724_test")


def _backup_sqlite(db_path: Path, prefix: str = "before-claw-capsule-v2") -> Path:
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


def _evaluate_b1189(session):
    images = list(
        session.scalars(
            select(ImageItem)
            .where(ImageItem.dataset_id == "b1189_local")
            .order_by(ImageItem.id)
        )
    )
    foreign_anns = list(
        session.scalars(
            select(Annotation)
            .options(joinedload(Annotation.class_label))
            .where(
                Annotation.dataset_id == "b1189_local",
                Annotation.kind == "foreign",
                Annotation.ignore == False,  # noqa: E712
            )
            .order_by(Annotation.type != "obb", Annotation.id)
        )
    )
    by_image: dict[str, list[Annotation]] = {}
    for ann in foreign_anns:
        by_image.setdefault(ann.image_id, []).append(ann)

    eligible: list[ImageItem] = []
    ineligible_reasons: Counter[str] = Counter()
    eligible_by_mesh: Counter[str] = Counter()

    for img in images:
        rev = img.review or {}
        if not rev.get("foreign_reviewed"):
            ineligible_reasons["not_foreign_reviewed"] += 1
            continue
        if rev.get("negative"):
            ineligible_reasons["negative"] += 1
            continue
        if not rev.get("legacy_material_reviewed"):
            ineligible_reasons["not_legacy_reviewed"] += 1
            continue
        if rev.get("roi_reviewed"):
            ineligible_reasons["already_roi_reviewed"] += 1
            continue

        anns = by_image.get(img.id, [])
        if not anns:
            ineligible_reasons["no_foreign_annotation"] += 1
            continue

        # Deduplicate by instance_id preferring OBB (matches image_rois)
        unique_anns: dict[str, Annotation] = {}
        for ann in anns:
            key = ann.instance_id or ann.id
            unique_anns.setdefault(key, ann)

        all_covered = True
        has_mesh = False
        for ann in unique_anns.values():
            cls_name = ann.class_label.name if ann.class_label else ""
            if cls_name.strip().lower() == "mesh":
                has_mesh = True
            if ann.obb:
                obb = ann.obb
            elif ann.polygon:
                obb = enclosing_obb(ann.polygon)
            else:
                all_covered = False
                break
            cap = claw_capsule(obb, cls_name, img.width, img.height)
            if not cap["legacy_0p5L_covers"]:
                all_covered = False
                break

        if not all_covered:
            ineligible_reasons["capsule_exceeds_0p5L"] += 1
            continue

        eligible.append(img)
        eligible_by_mesh["with_mesh" if has_mesh else "non_mesh"] += 1

    return eligible, dict(ineligible_reasons), dict(eligible_by_mesh), len(images)


def _recalibrate_b1189(session):
    images = list(
        session.scalars(
            select(ImageItem)
            .where(ImageItem.dataset_id == "b1189_local")
            .order_by(ImageItem.id)
        )
    )
    foreign_anns = list(
        session.scalars(
            select(Annotation)
            .options(joinedload(Annotation.class_label))
            .where(
                Annotation.dataset_id == "b1189_local",
                Annotation.kind == "foreign",
                Annotation.ignore == False,  # noqa: E712
            )
            .order_by(Annotation.type != "obb", Annotation.id)
        )
    )
    by_image: dict[str, list[Annotation]] = {}
    for ann in foreign_anns:
        by_image.setdefault(ann.image_id, []).append(ann)

    to_add: list[ImageItem] = []
    to_revert: list[ImageItem] = []
    ineligible_reasons: Counter[str] = Counter()
    eligible_by_mesh: Counter[str] = Counter()
    total_reused = 0

    for img in images:
        rev = img.review or {}
        if not rev.get("foreign_reviewed"):
            ineligible_reasons["not_foreign_reviewed"] += 1
            continue
        if rev.get("negative"):
            ineligible_reasons["negative"] += 1
            continue
        if not rev.get("legacy_material_reviewed"):
            ineligible_reasons["not_legacy_reviewed"] += 1
            continue

        anns = by_image.get(img.id, [])
        if not anns:
            ineligible_reasons["no_foreign_annotation"] += 1
            continue

        unique_anns: dict[str, Annotation] = {}
        for ann in anns:
            unique_anns.setdefault(ann.instance_id or ann.id, ann)

        all_covered = True
        has_mesh = False
        for ann in unique_anns.values():
            cls_name = ann.class_label.name if ann.class_label else ""
            if cls_name.strip().lower() == "mesh":
                has_mesh = True
            obb = ann.obb if ann.obb else enclosing_obb(ann.polygon) if ann.polygon else None
            if obb is None:
                all_covered = False
                break
            cap = claw_capsule(obb, cls_name, img.width, img.height)
            if not cap["legacy_0p5L_covers"]:
                all_covered = False
                break

        is_reused = bool(rev.get("roi_reviewed") and rev.get("roi_review_basis") == "legacy_0p5L_covers_capsule")
        if all_covered:
            total_reused += 1
            eligible_by_mesh["with_mesh" if has_mesh else "non_mesh"] += 1
            if not rev.get("roi_reviewed"):
                to_add.append(img)
        else:
            ineligible_reasons["capsule_exceeds_0p5L"] += 1
            if is_reused:
                to_revert.append(img)

    return to_add, to_revert, total_reused, dict(ineligible_reasons), dict(eligible_by_mesh), len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate b1189_local and t724_test to claw_capsule_v2.")
    parser.add_argument("--db", default=".local/labels.db", help="Path to SQLite database.")
    parser.add_argument("--apply", action="store_true", help="Apply migration to database.")
    parser.add_argument("--recalibrate", action="store_true", help="Recalibrate b1189_local 0.5L reuse against current formula.")
    args = parser.parse_args()

    db_path = (LABEL_ROOT / args.db).resolve() if not Path(args.db).is_absolute() else Path(args.db)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    database = Database(f"sqlite:///{db_path.as_posix()}")
    with database.session_factory() as session:
        if args.recalibrate:
            to_add, to_revert, total_reused, ineligible_reasons, eligible_by_mesh, total_b1189 = _recalibrate_b1189(session)
            if not args.apply:
                print(json.dumps({
                    "dry_run": True,
                    "recalibrate": True,
                    "db": str(db_path),
                    "b1189_total_images": total_b1189,
                    "expected_reused_total": total_reused,
                    "to_add_count": len(to_add),
                    "to_revert_count": len(to_revert),
                    "eligible_by_mesh": eligible_by_mesh,
                    "ineligible_reasons": ineligible_reasons,
                }, ensure_ascii=False, indent=2))
                return

            backup_path = _backup_sqlite(db_path, prefix="before-minkowski-recal")
            reverted_count = 0
            for img in to_revert:
                items = [AnnotationInput(**a.model_dump()) for a in list_annotations(session, img.id)]
                replace_annotations(session, img.id, items, expected_version=img.version, review={"roi_reviewed": False})
                reverted_count += 1
            added_count = 0
            for img in to_add:
                items = [AnnotationInput(**a.model_dump()) for a in list_annotations(session, img.id)]
                replace_annotations(
                    session,
                    img.id,
                    items,
                    expected_version=img.version,
                    review={"roi_reviewed": True, "roi_review_basis": "legacy_0p5L_covers_capsule"},
                )
                added_count += 1

            report = {
                "applied_at": datetime.now(timezone.utc).isoformat(),
                "recalibrated": True,
                "db": str(db_path),
                "backup": str(backup_path),
                "target_datasets": list(TARGET_DATASETS),
                "new_protocol": "claw_capsule_v2",
                "b1189_total_images": total_b1189,
                "eligible_count": total_reused,
                "applied_count": total_reused,
                "added_count": added_count,
                "reverted_count": reverted_count,
                "eligible_by_mesh": eligible_by_mesh,
                "ineligible_reasons": ineligible_reasons,
            }
            REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return

        eligible, ineligible_reasons, eligible_by_mesh, total_b1189 = _evaluate_b1189(session)

        if not args.apply:
            summary = {
                "dry_run": True,
                "db": str(db_path),
                "b1189_total_images": total_b1189,
                "eligible_count": len(eligible),
                "eligible_by_mesh": eligible_by_mesh,
                "ineligible_reasons": ineligible_reasons,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return

        backup_path = _backup_sqlite(db_path)

        for ds_id in TARGET_DATASETS:
            ds = session.get(Dataset, ds_id)
            if ds is None:
                raise RuntimeError(f"Missing target dataset: {ds_id}")
            if ds.protocol != "claw_capsule_v2":
                reviews = session.scalars(select(ImageItem.review).where(ImageItem.dataset_id == ds_id))
                if any((r or {}).get("roi_reviewed") for r in reviews):
                    raise RuntimeError(f"Dataset {ds_id} already has roi_reviewed images before protocol switch.")
                ds.protocol = "claw_capsule_v2"
        session.commit()

        applied_count = 0
        for img in eligible:
            items = [AnnotationInput(**a.model_dump()) for a in list_annotations(session, img.id)]
            replace_annotations(
                session,
                img.id,
                items,
                expected_version=img.version,
                review={"roi_reviewed": True, "roi_review_basis": "legacy_0p5L_covers_capsule"},
            )
            applied_count += 1

    report = {
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "db": str(db_path),
        "backup": str(backup_path),
        "target_datasets": list(TARGET_DATASETS),
        "new_protocol": "claw_capsule_v2",
        "b1189_total_images": total_b1189,
        "eligible_count": len(eligible),
        "applied_count": applied_count,
        "eligible_by_mesh": eligible_by_mesh,
        "ineligible_reasons": ineligible_reasons,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
