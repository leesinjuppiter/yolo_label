"""Safely import Colab-generated `chs_v3_prelabels.json` into `label/.local/labels.db`.

Safety & Idempotency Guarantees:
  1. Creates a full online SQLite backup of `labels.db` before any write (unless `--dry-run`).
  2. ONLY touches images currently in `status IN ('pending_roi', 'pending_foreign')` that
     have NO existing `source='auto'` annotations (strictly idempotent; never overwrites
     completed `capsule_ready` / `negative` / `unreadable` images or any `source='manual'` boxes).
  3. Preserves `review["blind_mode"]` untouched so blind test sets automatically hide
     `source="auto"` prelabels in the `label` UI (zero confirmation bias).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import uuid

LABEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABEL_ROOT / "backend"))
sys.path.insert(0, str(LABEL_ROOT / "scripts"))

from sqlalchemy import select

from app.core.database import Database
from app.core.models import Annotation, ClassLabel, ImageItem
from import_b3_field_0429 import parse_quad_geometry

DB_PATH = LABEL_ROOT / ".local" / "labels.db"


def backup_sqlite(db_path: Path, prefix: str = "before-chs-v3-prelabel-import") -> Path:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prelabels", type=Path, required=True, help="Path to chs_v3_prelabels.json")
    parser.add_argument("--dry-run", action="store_true", help="Inspect counts without writing to labels.db")
    args = parser.parse_args()

    assert DB_PATH.is_file(), f"Missing DB: {DB_PATH}"
    assert args.prelabels.is_file(), f"Missing prelabels JSON: {args.prelabels}"

    payload = json.loads(args.prelabels.read_text(encoding="utf-8"))
    model_name = payload.get("model", "E2_seed1_E4_AntiTrunc120")
    images_map: dict[str, dict] = payload["images"]

    if not args.dry_run:
        backup = backup_sqlite(DB_PATH)
        print(f"[Backup] {backup}")

    db = Database(f"sqlite:///{DB_PATH.as_posix()}")
    gen = db.sessions()
    session = next(gen)
    stats = Counter()
    try:
        # Cache ClassLabel lookup per dataset_id
        cls_cache: dict[str, dict[str, ClassLabel]] = {}

        def get_classes(ds_id: str) -> dict[str, ClassLabel]:
            if ds_id not in cls_cache:
                rows = list(session.scalars(select(ClassLabel).where(ClassLabel.dataset_id == ds_id)))
                cls_cache[ds_id] = {c.name: c for c in rows}
            return cls_cache[ds_id]

        for img_id, entry in images_map.items():
            img = session.get(ImageItem, img_id)
            if img is None:
                stats["skipped_missing_image"] += 1
                continue
            if img.status not in ("pending_roi", "pending_foreign"):
                stats["skipped_already_completed"] += 1
                continue
            existing_auto = session.scalars(
                select(Annotation.id).where(Annotation.image_id == img_id, Annotation.source == "auto")
            ).first()
            if existing_auto is not None:
                stats["skipped_already_has_auto"] += 1
                continue

            cls_map = get_classes(img.dataset_id)
            f_dets = entry.get("foreign_objects", [])
            m_dets = entry.get("surrounding_materials", [])
            # On pending_roi, existing manual foreign boxes are kept; only add material prelabels
            if img.status == "pending_roi":
                f_dets = []

            if not args.dry_run:
                for idx_f, det in enumerate(f_dets, start=1):
                    cl = cls_map.get(det["cls"], cls_map["foreign"])
                    geom = parse_quad_geometry(det["poly_px"], img.width, img.height)
                    attrs = {**geom["attributes"], "prelabel_conf": float(det["conf"]), "prelabel_model": model_name}
                    session.add(
                        Annotation(
                            id=f"ann_{uuid.uuid4().hex}",
                            image_id=img.id,
                            dataset_id=img.dataset_id,
                            class_id=cl.id,
                            type=geom["type"],
                            obb=geom["obb"],
                            polygon=geom["polygon"],
                            source="auto",
                            instance_id=f"prelabel_f_{idx_f}",
                            kind="foreign",
                            occluded=False,
                            ignore=False,
                            attributes=attrs,
                        )
                    )
                mat_cl = cls_map["surrounding_material"]
                for idx_m, det in enumerate(m_dets, start=1):
                    geom = parse_quad_geometry(det["poly_px"], img.width, img.height)
                    attrs = {**geom["attributes"], "prelabel_conf": float(det["conf"]), "prelabel_model": model_name}
                    session.add(
                        Annotation(
                            id=f"ann_{uuid.uuid4().hex}",
                            image_id=img.id,
                            dataset_id=img.dataset_id,
                            class_id=mat_cl.id,
                            type=geom["type"],
                            obb=geom["obb"],
                            polygon=geom["polygon"],
                            source="auto",
                            instance_id=f"prelabel_m_{idx_m}",
                            kind="material",
                            occluded=False,
                            ignore=False,
                            attributes=attrs,
                        )
                    )

            stats["imported_images"] += 1
            stats["added_foreign_boxes"] += len(f_dets)
            stats["added_material_boxes"] += len(m_dets)

        if not args.dry_run:
            session.commit()
        tag = "[DRY-RUN OK]" if args.dry_run else "[IMPORT OK]"
        print(f"{tag} {dict(stats)}")
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
