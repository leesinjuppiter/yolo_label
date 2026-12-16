from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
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
from app.core.schemas import OBB
from app.dataset.annotation.geometry import enclosing_obb, validate_obb

DB_PATH = LABEL_ROOT / ".local" / "labels.db"
ASSET_IMAGES_DIR = WORKSPACE_ROOT / "dataset" / "images"
B3_DIR = WORKSPACE_ROOT / "new_model" / "runs" / "field_stage0" / "full" / "b3"
PRELABEL_DIR = WORKSPACE_ROOT / "new_model" / "runs" / "b3_prelabel_package_20261203"
DATASET_ID = "field_0429_test"
REFERENCE_DATASET = "b1189_local"


def backup_sqlite(db_path: Path, prefix: str = "before-b3-field-0429-import") -> Path:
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


def parse_quad_geometry(points: list[list[float]], width: int, height: int) -> dict:
    edges = [(points[(i + 1) % 4][0] - points[i][0], points[(i + 1) % 4][1] - points[i][1]) for i in range(4)]
    lengths = [math.hypot(*edge) for edge in edges]
    tolerance = 0.05
    rectangular = (
        min(lengths) > 0
        and all(
            abs(edges[i][0] + edges[i + 2][0]) <= max(tolerance, 1e-2 * max(lengths))
            and abs(edges[i][1] + edges[i + 2][1]) <= max(tolerance, 1e-2 * max(lengths))
            for i in (0, 1)
        )
        and abs(sum(a * b for a, b in zip(edges[0], edges[1]))) / max(lengths[0] * lengths[1], 1e-6) <= 0.02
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
            return {"type": "obb", "obb": obb_dict, "polygon": None, "attributes": {"original_points": points}}
        except Exception:
            pass
    # Clip points softly inside [0, width] x [0, height] for polygon fallback
    clipped = [[max(0.0, min(float(width), float(x))), max(0.0, min(float(height), float(y)))] for x, y in points]
    return {
        "type": "polygon",
        "obb": None,
        "polygon": clipped,
        "attributes": {
            "original_type": "obb",
            "original_points": points,
            "clipped_quadrilateral": True,
            "segmentation_ground_truth": False,
        },
    }


def main() -> None:
    assert DB_PATH.is_file(), f"Missing DB: {DB_PATH}"
    assert (PRELABEL_DIR / "b3_review_manifest.csv").is_file(), "Missing b3_review_manifest.csv"
    ASSET_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    backup_path = backup_sqlite(DB_PATH)
    print(f"[Backup] Saved SQLite backup to: {backup_path}")

    with (PRELABEL_DIR / "b3_review_manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        review_rows = list(csv.DictReader(f))
    prelabels = json.loads((PRELABEL_DIR / "prelabels_128_full.json").read_text(encoding="utf-8"))

    db = Database(f"sqlite:///{DB_PATH.as_posix()}")
    gen = db.sessions()
    session = next(gen)
    try:
        existing = session.get(Dataset, DATASET_ID)
        if existing is not None:
            raise RuntimeError(f"Dataset '{DATASET_ID}' already exists in {DB_PATH}! Aborting to prevent overwrite.")

        ref_classes = list(
            session.scalars(
                select(ClassLabel)
                .where(ClassLabel.dataset_id == REFERENCE_DATASET)
                .order_by(ClassLabel.class_index)
            )
        )
        assert ref_classes, f"No reference classes found in {REFERENCE_DATASET}"

        dataset = Dataset(
            id=DATASET_ID,
            name="B3 跨时间盲测集（04-29，153 张）",
            description=(
                "04-29 三个独立采集组按 5 秒规则留取 153 张校正图（固定盲测用途）。"
                "其中 25 张盲抽核查图已隐藏全部预标框，128 张已导入冻结 E2_seed1+E4(仅报煤粒) 辅助预标框，待人工复核。"
            ),
            protocol="claw_capsule_v2",
            task_type="obb",
            image_count=len(review_rows),
            class_count=len(ref_classes),
        )
        session.add(dataset)
        session.flush()

        class_by_name: dict[str, ClassLabel] = {}
        for rc in ref_classes:
            cl = ClassLabel(
                id=f"{DATASET_ID}:cls:{rc.class_index}",
                dataset_id=DATASET_ID,
                class_index=rc.class_index,
                name=rc.name,
                color=rc.color,
                default_kind=rc.default_kind,
            )
            session.add(cl)
            class_by_name[rc.name] = cl
        session.flush()

        copied_imgs = 0
        total_f_anns = 0
        total_m_anns = 0
        blind_count = 0
        assist_count = 0

        for idx, row in enumerate(review_rows, start=1):
            fname = row["file_name"]
            sha = row["sha256"]
            w, h = int(row["width"]), int(row["height"])
            group = row["capture_group"]
            mode = row["review_mode"]
            src_img = B3_DIR / row["image_path"]
            assert src_img.is_file(), f"Missing B3 image: {src_img}"

            dst_img = ASSET_IMAGES_DIR / f"{sha}.jpg"
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
                copied_imgs += 1

            is_blind = mode == "blind_audit"
            if is_blind:
                blind_count += 1
                note = "[盲抽核查] 已隐藏全部预标框，请在不看预测情况下独立精标"
            else:
                assist_count += 1
                nf = int(row["n_foreign_pred"] or 0)
                nm = int(row["n_material_in_capsule"] or 0)
                note = (
                    f"[预标辅助] 冻结模型检出疑似异物 {nf} 个、胶囊相交煤粒 {nm} 个，请人工复核"
                    if nf > 0
                    else "[预标辅助] 冻结模型未检出异物，请人工复核确认阴性"
                )

            img_item = ImageItem(
                id=f"{DATASET_ID}:{idx:04d}",
                dataset_id=DATASET_ID,
                file_name=fname,
                storage_name=f"@asset/{sha}.jpg",
                width=w,
                height=h,
                split="test",
                status="pending_foreign",
                version=0,
                source_type="image",
                source_file=fname,
                source_group_id=group,
                source_checksum=sha,
                timestamp=float(row["timestamp_ms"]) / 1000.0,
                review={
                    "foreign_reviewed": False,
                    "negative": False,
                    "roi_reviewed": False,
                    "segmentation_reviewed": False,
                    "note": note,
                    "reviewer": "",
                    "source_split": "test_blind",
                    "capture_group": group,
                    "review_mode": mode,
                    "label_state": "pending_foreign",
                },
            )
            session.add(img_item)
            session.flush()

            if not is_blind and fname in prelabels:
                entry = prelabels[fname]
                for det in entry.get("foreign_objects", []):
                    cname = det["cls"]
                    cl = class_by_name.get(cname, class_by_name["foreign"])
                    geom = parse_quad_geometry(det["poly_px"], w, h)
                    attrs = {**geom["attributes"], "prelabel_conf": det["conf"], "prelabel_model": "E2_seed1_E4_matonly_1024"}
                    session.add(
                        Annotation(
                            id=f"ann_{uuid.uuid4().hex}",
                            image_id=img_item.id,
                            dataset_id=DATASET_ID,
                            class_id=cl.id,
                            type=geom["type"],
                            obb=geom["obb"],
                            polygon=geom["polygon"],
                            source="auto",
                            instance_id=f"prelabel_f_{det['id']}",
                            kind="foreign",
                            occluded=False,
                            ignore=False,
                            attributes=attrs,
                        )
                    )
                    total_f_anns += 1

                mat_cl = class_by_name["surrounding_material"]
                for det in entry.get("surrounding_materials_in_capsule", []):
                    geom = parse_quad_geometry(det["poly_px"], w, h)
                    attrs = {**geom["attributes"], "prelabel_conf": det["conf"], "prelabel_model": "E2_seed1_E4_matonly_1024"}
                    session.add(
                        Annotation(
                            id=f"ann_{uuid.uuid4().hex}",
                            image_id=img_item.id,
                            dataset_id=DATASET_ID,
                            class_id=mat_cl.id,
                            type=geom["type"],
                            obb=geom["obb"],
                            polygon=geom["polygon"],
                            source="auto",
                            instance_id=f"prelabel_m_{det['id']}",
                            kind="material",
                            occluded=False,
                            ignore=False,
                            attributes=attrs,
                        )
                    )
                    total_m_anns += 1

        session.commit()
        print(
            f"[Import OK] dataset={DATASET_ID}, images={len(review_rows)} "
            f"(blind={blind_count}, assist={assist_count}), copied_assets={copied_imgs}, "
            f"prelabel_foreign={total_f_anns}, prelabel_material={total_m_anns}"
        )
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
