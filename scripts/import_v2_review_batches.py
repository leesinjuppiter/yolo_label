"""Import the three Benchmark-v2 pre-review batches into label/.local/labels.db.

Creates three independent `claw_capsule_v2` datasets without touching any
existing sealed dataset (`b1189_local`, `t724_test`, `field_0429_test`, etc.):
  1. `review_train_aux_stick_3`   (3 Train-Aux stick images, carrying only their
     existing `stick` foreign box so the annotator only adds capsule >=29px coal)
  2. `review_val_aux_neg_312`     (312 Val-Aux-Neg images for fast negative review)
  3. `review_oot_0421_shift1_668` (668 Test-OOT-NearDay 04-21 shift1 images for
     blind rapid triage + positive capsule annotation)

Always creates a full SQLite online backup of `labels.db` before writing.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import uuid

LABEL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = LABEL_ROOT.parent
sys.path.insert(0, str(LABEL_ROOT / "backend"))

from sqlalchemy import select

from app.core.database import Database
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem

DB_PATH = LABEL_ROOT / ".local" / "labels.db"
ASSET_IMAGES_DIR = WORKSPACE_ROOT / "dataset" / "images"
BM_DIR = WORKSPACE_ROOT / "new_model" / "runs" / "benchmark_v2" / "chs_belt"
REFERENCE_DATASET = "b1189_local"


def backup_sqlite(db_path: Path, prefix: str = "before-v2-review-batches") -> Path:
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


def create_dataset_with_classes(
    session,
    dataset_id: str,
    name: str,
    description: str,
    image_count: int,
    ref_classes: list[ClassLabel],
) -> dict[str, ClassLabel]:
    if session.get(Dataset, dataset_id) is not None:
        raise RuntimeError(f"Dataset '{dataset_id}' already exists in {DB_PATH}! Aborting.")
    ds = Dataset(
        id=dataset_id,
        name=name,
        description=description,
        protocol="claw_capsule_v2",
        task_type="obb",
        image_count=image_count,
        class_count=len(ref_classes),
    )
    session.add(ds)
    session.flush()
    class_by_name: dict[str, ClassLabel] = {}
    for rc in ref_classes:
        cl = ClassLabel(
            id=f"{dataset_id}:cls:{rc.class_index}",
            dataset_id=dataset_id,
            class_index=rc.class_index,
            name=rc.name,
            color=rc.color,
            default_kind=rc.default_kind,
        )
        session.add(cl)
        class_by_name[rc.name] = cl
    session.flush()
    return class_by_name


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    assert DB_PATH.is_file(), f"Missing DB: {DB_PATH}"
    ASSET_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Read manifests
    train_aux_rows = [
        r for r in load_csv(BM_DIR / "train_aux_2266.csv")
        if r.get("usage_mode") == "promote_to_capsule_ready"
    ]
    val_aux_rows = [
        r for r in load_csv(BM_DIR / "val_612.csv")
        if r.get("val_subset") == "val_aux_neg_312"
    ]
    oot_nearday_rows = [
        r for r in load_csv(BM_DIR / "test_oot_821.csv")
        if r.get("oot_subset") == "oot_0421_shift1_668"
    ]

    assert len(train_aux_rows) == 3, f"Expected 3 stick rows, got {len(train_aux_rows)}"
    assert len(val_aux_rows) == 312, f"Expected 312 val_aux_neg rows, got {len(val_aux_rows)}"
    assert len(oot_nearday_rows) == 668, f"Expected 668 oot_nearday rows, got {len(oot_nearday_rows)}"

    # Verify all image assets exist before writing DB
    for r in train_aux_rows + val_aux_rows:
        sha = r["sha256"]
        asset = ASSET_IMAGES_DIR / f"{sha}.jpg"
        assert asset.is_file(), f"Missing existing asset image: {asset}"
    for r in oot_nearday_rows:
        src = Path(r["corrected_image_path"])
        assert src.is_file(), f"Missing corrected OOT-NearDay image: {src}"

    # 1. Online SQLite backup first
    backup_path = backup_sqlite(DB_PATH)
    print(f"[Backup] Saved SQLite backup to: {backup_path}")

    # Pre-read existing stick foreign annotations from candidate_pool
    raw_conn = sqlite3.connect(str(DB_PATH))
    stick_anns_by_img: dict[str, list[dict]] = {}
    for r in train_aux_rows:
        src_img_id = r["image_id"]
        rows = raw_conn.execute(
            """
            SELECT c.name, a.type, a.obb, a.polygon, a.source, a.instance_id, a.occluded, a.ignore, a.attributes
            FROM annotations a
            JOIN class_labels c ON a.class_id = c.id
            WHERE a.image_id = ? AND a.kind = 'foreign'
            """,
            (src_img_id,),
        ).fetchall()
        stick_anns_by_img[src_img_id] = [
            {
                "class_name": row[0],
                "type": row[1],
                "obb": json.loads(row[2]) if isinstance(row[2], str) else row[2],
                "polygon": json.loads(row[3]) if isinstance(row[3], str) else row[3],
                "source": row[4] or "manual",
                "instance_id": row[5] or "",
                "occluded": bool(row[6]),
                "ignore": bool(row[7]),
                "attributes": json.loads(row[8]) if isinstance(row[8], str) else (row[8] or {}),
            }
            for row in rows
        ]
    raw_conn.close()

    db = Database(f"sqlite:///{DB_PATH.as_posix()}")
    gen = db.sessions()
    session = next(gen)
    try:
        ref_classes = list(
            session.scalars(
                select(ClassLabel)
                .where(ClassLabel.dataset_id == REFERENCE_DATASET)
                .order_by(ClassLabel.class_index)
            )
        )
        assert ref_classes, f"No reference classes found in {REFERENCE_DATASET}"

        # --- Batch 1: 3 Train-Aux stick images ---
        ds1_id = "review_train_aux_stick_3"
        cls1 = create_dataset_with_classes(
            session,
            dataset_id=ds1_id,
            name="待复核-1：Train-Aux 3张木棍升级胶囊精标",
            description=(
                "来自 Train-Aux（20250523 班次）的 3 张木棍阳性图，已保留原有 stick 异物框并剥离旧粗标煤块框。"
                "请核对异物框并在抓爪胶囊内补标 >=29px 周边煤粒（surrounding_material），完成后晋升为胶囊精标样本。"
            ),
            image_count=len(train_aux_rows),
            ref_classes=ref_classes,
        )
        copied_stick_anns = 0
        for idx, r in enumerate(train_aux_rows, start=1):
            sha = r["sha256"]
            img_item = ImageItem(
                id=f"{ds1_id}:{idx:04d}",
                dataset_id=ds1_id,
                file_name=r["file_name"],
                storage_name=f"@asset/{sha}.jpg",
                width=int(r["width"]),
                height=int(r["height"]),
                split="train",
                status="pending_roi",
                version=0,
                source_type="image",
                source_file=r["file_name"],
                source_group_id=r["capture_group"],
                source_checksum=sha,
                review={
                    "foreign_reviewed": True,
                    "negative": False,
                    "roi_reviewed": False,
                    "segmentation_reviewed": False,
                    "note": "[Train-Aux 晋升] 已带入原 stick 框，请核对异物并在抓爪胶囊内精标 >=29px 煤粒",
                    "reviewer": "",
                    "source_split": "train_aux_promote_stick",
                    "source_image_id": r["image_id"],
                    "capture_group": r["capture_group"],
                    "label_state": "pending_roi",
                },
            )
            session.add(img_item)
            session.flush()
            for ann in stick_anns_by_img.get(r["image_id"], []):
                cl = cls1.get(ann["class_name"], cls1["stick"])
                session.add(
                    Annotation(
                        id=f"ann_{uuid.uuid4().hex}",
                        image_id=img_item.id,
                        dataset_id=ds1_id,
                        class_id=cl.id,
                        type=ann["type"],
                        obb=ann["obb"],
                        polygon=ann["polygon"],
                        source=ann["source"],
                        instance_id=ann["instance_id"],
                        kind="foreign",
                        occluded=ann["occluded"],
                        ignore=ann["ignore"],
                        attributes=ann["attributes"],
                    )
                )
                copied_stick_anns += 1

        # --- Batch 2: 312 Val-Aux-Neg images ---
        ds2_id = "review_val_aux_neg_312"
        create_dataset_with_classes(
            session,
            dataset_id=ds2_id,
            name="待复核-2：Val-Aux-Neg 312张验证集负样本快审",
            description=(
                "与 Val-Core 同属 6 个验证班次的 312 张历史负样本候选图（零异物框）。"
                "请快速确认是否为纯阴性；若发现漏标异物则补标异物框与胶囊煤粒。完成后与 Val-Core 合并构成 612 张验证集。"
            ),
            image_count=len(val_aux_rows),
            ref_classes=ref_classes,
        )
        for idx, r in enumerate(val_aux_rows, start=1):
            sha = r["sha256"]
            session.add(
                ImageItem(
                    id=f"{ds2_id}:{idx:04d}",
                    dataset_id=ds2_id,
                    file_name=r["file_name"],
                    storage_name=f"@asset/{sha}.jpg",
                    width=int(r["width"]),
                    height=int(r["height"]),
                    split="val",
                    status="pending_foreign",
                    version=0,
                    source_type="image",
                    source_file=r["file_name"],
                    source_group_id=r["capture_group"],
                    source_checksum=sha,
                    review={
                        "foreign_reviewed": False,
                        "negative": False,
                        "roi_reviewed": False,
                        "segmentation_reviewed": False,
                        "note": "[Val-Aux-Neg 快审] 请快速确认纯阴性；若见异物请补标",
                        "reviewer": "",
                        "source_split": "val_aux_neg_312",
                        "source_image_id": r["image_id"],
                        "capture_group": r["capture_group"],
                        "label_state": "pending_foreign",
                    },
                )
            )

        # --- Batch 3: 668 Test-OOT-NearDay (04-21 shift1) images ---
        ds3_id = "review_oot_0421_shift1_668"
        create_dataset_with_classes(
            session,
            dataset_id=ds3_id,
            name="待复核-3：Test-OOT-NearDay 04-21班次1 668张全盲分诊",
            description=(
                "2026-04-21 shift1（09:27-10:54）按 5 秒去重留取的 668 张已校正图，全盲审（无模型预标，零确认偏倚）。"
                "用于同日未见班次迁移评估及千帧级纯负样本误报压力测试。绝大部分为阴性，遇阳性请标异物框及胶囊 >=29px 煤粒。"
            ),
            image_count=len(oot_nearday_rows),
            ref_classes=ref_classes,
        )
        copied_oot_assets = 0
        for idx, r in enumerate(oot_nearday_rows, start=1):
            sha = r["sha256"]
            src_img = Path(r["corrected_image_path"])
            dst_img = ASSET_IMAGES_DIR / f"{sha}.jpg"
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
                copied_oot_assets += 1
            session.add(
                ImageItem(
                    id=f"{ds3_id}:{idx:04d}",
                    dataset_id=ds3_id,
                    file_name=r["file_name"],
                    storage_name=f"@asset/{sha}.jpg",
                    width=int(r["width"]),
                    height=int(r["height"]),
                    split="test",
                    status="pending_foreign",
                    version=0,
                    source_type="image",
                    source_file=r["file_name"],
                    source_group_id=r["capture_group"],
                    source_checksum=sha,
                    review={
                        "foreign_reviewed": False,
                        "negative": False,
                        "roi_reviewed": False,
                        "segmentation_reviewed": False,
                        "note": "[Test-OOT-NearDay 全盲审] 请快速分诊阴性/阳性；阳性需补标胶囊 >=29px 煤粒",
                        "reviewer": "",
                        "source_split": "oot_0421_shift1_668",
                        "capture_group": r["capture_group"],
                        "review_mode": "blind_audit",
                        "label_state": "pending_foreign",
                    },
                )
            )

        session.commit()
        print(
            "[Import OK]\n"
            f"  1) {ds1_id}: {len(train_aux_rows)} images, carried_stick_anns={copied_stick_anns}\n"
            f"  2) {ds2_id}: {len(val_aux_rows)} images\n"
            f"  3) {ds3_id}: {len(oot_nearday_rows)} images, newly_copied_assets={copied_oot_assets}"
        )
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
