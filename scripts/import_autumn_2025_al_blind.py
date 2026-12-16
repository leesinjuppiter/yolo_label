# -*- coding: utf-8 -*-
"""将 2025 秋季万帧流前瞻性主动学习盲审集（593 张）安全导入 label 标注平台。

严格遵循盲审协议：
1. 导入前通过 SQLite 在线备份 API 备份 labels.db；
2. 仅复制 S1 U S4 去重合并后的 593 张校正图到 dataset/images/@asset/<sha256>.jpg；
3. 按 blind_review_manifest.json 匿名混排顺序写入新数据集 autumn_2025_al_blind_593，
   完全不写入采样臂归属（S1_Random / S4_DualAxis），防止任何确认偏倚；
4. 10% 全盲抽检图（hide_prelabels=True）不导入任何预标框，其余 90% 导入冻结 M1 异物辅助预标框。
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

LABEL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = LABEL_ROOT.parent
sys.path.insert(0, str(LABEL_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.core.database import Database  # noqa: E402
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem  # noqa: E402
from app.core.schemas import OBB  # noqa: E402
from app.dataset.annotation.geometry import validate_obb  # noqa: E402

DB_PATH = LABEL_ROOT / ".local" / "labels.db"
ASSET_IMAGES_DIR = WORKSPACE_ROOT / "dataset" / "images"
POOL_ROOT = Path(r"E:\chs_al_pool_2025autumn_rectified")
POOL_MANIFEST_PATH = POOL_ROOT / "manifests" / "pool_manifest.json"
BLIND_MANIFEST_PATH = (
    WORKSPACE_ROOT
    / "new_vision_model"
    / "runs"
    / "outputs_autumn_al_2025"
    / "blind_review_manifest.json"
)

DATASET_ID = "autumn_2025_al_blind_593"
REFERENCE_DATASET = "chs_v3_train"


def backup_sqlite(db_path: Path, prefix: str = "before-autumn-2025-al-blind-import") -> Path:
    existing_backups = sorted(db_path.parent.glob(f"{prefix}-*.db"))
    if existing_backups:
        return existing_backups[-1]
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
    edges = [
        (points[(i + 1) % 4][0] - points[i][0], points[(i + 1) % 4][1] - points[i][1])
        for i in range(4)
    ]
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
    assert BLIND_MANIFEST_PATH.is_file(), f"Missing blind manifest: {BLIND_MANIFEST_PATH}"
    assert POOL_MANIFEST_PATH.is_file(), f"Missing pool manifest: {POOL_MANIFEST_PATH}"
    ASSET_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    backup_path = backup_sqlite(DB_PATH)
    print(f"[Backup] SQLite 安全备份已保存: {backup_path}")

    blind_rows = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    pool_rows = json.loads(POOL_MANIFEST_PATH.read_text(encoding="utf-8"))
    pool_by_id = {r["sample_id"]: r for r in pool_rows}

    db = Database(f"sqlite:///{DB_PATH.as_posix()}")
    gen = db.sessions()
    session = next(gen)
    try:
        if session.get(Dataset, DATASET_ID) is not None:
            raise RuntimeError(f"数据集 '{DATASET_ID}' 已存在于 {DB_PATH}，已中止导入防止覆盖。")

        ref_classes = list(
            session.scalars(
                select(ClassLabel)
                .where(ClassLabel.dataset_id == REFERENCE_DATASET)
                .order_by(ClassLabel.class_index)
            )
        )
        assert ref_classes, f"未在参考数据集 {REFERENCE_DATASET} 找到类别定义"

        blind_qa_total = sum(1 for r in blind_rows if r.get("hide_prelabels"))
        assist_total = len(blind_rows) - blind_qa_total

        dataset = Dataset(
            id=DATASET_ID,
            name=f"2025 秋季万帧流主动学习盲审集（{len(blind_rows)} 张）",
            description=(
                f"来自 2025-09~11 万帧级原始现场流（13,845 张）的前瞻性主动学习双臂盲审批次（共 {len(blind_rows)} 张，匿名混排隐藏采样臂来源）。"
                f"其中 {blind_qa_total} 张（10%）全盲核查图已隐藏全部预标框，{assist_total} 张已导入冻结 M1 (B3_chip_mix_seed0) 异物辅助预标框。"
                "请复核异物框并在抓爪胶囊内补标 >=29px 周边煤粒（surrounding_material）。"
            ),
            protocol="claw_capsule_v2",
            task_type="obb",
            image_count=len(blind_rows),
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
            class_by_name[rc.name.lower()] = cl
        session.flush()

        copied_assets = 0
        total_prelabels = 0
        cls_counter = Counter()
        fallback_cls = class_by_name.get("foreign") or next(iter(class_by_name.values()))

        for idx, brow in enumerate(blind_rows, start=1):
            sid = brow["sample_id"]
            pinfo = pool_by_id[sid]
            src_img = POOL_ROOT / brow["rel_image_path"]
            assert src_img.is_file(), f"缺少校正图: {src_img}"

            sha = pinfo["sha256"]
            w, h = int(pinfo["width"]), int(pinfo["height"])
            group = brow["capture_group"]
            fname = brow["file_name"]
            ts_sec = float(pinfo.get("timestamp_ms") or 0) / 1000.0

            dst_img = ASSET_IMAGES_DIR / f"{sha}.jpg"
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
                copied_assets += 1

            is_blind = bool(brow.get("hide_prelabels"))
            dets = [] if is_blind else list(brow.get("prelabels") or [])
            if is_blind:
                mode = "blind_audit"
                note = "[全盲核查 10%] 已隐藏全部预标框，请在不看预测情况下独立精标异物与胶囊煤粒"
            else:
                mode = "prelabel_assist"
                note = (
                    f"[预标辅助] 冻结 M1 检出疑似异物 {len(dets)} 个，请人工复核并补标抓爪胶囊煤粒"
                    if dets
                    else "[预标辅助] 冻结 M1 未检出异物，请人工复核确认是否为纯阴性"
                )

            img_item = ImageItem(
                id=f"{DATASET_ID}:{idx:04d}",
                dataset_id=DATASET_ID,
                file_name=fname,
                storage_name=f"@asset/{sha}.jpg",
                width=w,
                height=h,
                split="train",
                status="pending_foreign",
                version=0,
                source_type="image",
                source_file=fname,
                source_group_id=group,
                source_checksum=sha,
                timestamp=ts_sec,
                review={
                    "foreign_reviewed": False,
                    "negative": False,
                    "roi_reviewed": False,
                    "segmentation_reviewed": False,
                    "note": note,
                    "reviewer": "",
                    "source_split": "autumn_2025_prospective_al",
                    "capture_group": group,
                    "event_id": pinfo["event_id"],
                    "blind_id": brow["blind_id"],
                    "sample_id": sid,
                    "review_mode": mode,
                    "label_state": "pending_foreign",
                },
            )
            session.add(img_item)
            session.flush()

            for det_idx, det in enumerate(dets, start=1):
                cname = str(det.get("cls") or "").lower()
                cl = class_by_name.get(cname, fallback_cls)
                geom = parse_quad_geometry(det["poly_px"], w, h)
                attrs = {
                    **geom["attributes"],
                    "prelabel_conf": float(det.get("conf", 0.0)),
                    "prelabel_model": "B3_chip_mix_seed0_1024",
                }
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
                        instance_id=f"prelabel_f_{det.get('id', det_idx)}",
                        kind="foreign",
                        occluded=False,
                        ignore=False,
                        attributes=attrs,
                    )
                )
                total_prelabels += 1
                cls_counter[cl.name] += 1

        session.commit()
        print(
            f"[Import OK] dataset={DATASET_ID} | images={len(blind_rows)} "
            f"(blind_audit={blind_qa_total}, prelabel_assist={assist_total}) | "
            f"copied_assets={copied_assets} | prelabel_foreign={total_prelabels} | "
            f"prelabel_classes={dict(cls_counter)}"
        )
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
