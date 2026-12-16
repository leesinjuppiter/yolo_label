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

from sqlalchemy import func, select

from app.core.database import Database
from app.core.models import Annotation, Dataset, ImageItem

REPORT_PATH = Path(Path.home() / "Desktop/DeepSeek/dataset/reports/state_redesign_migration.json")
LEGACY_KEYS = (
    "legacy_material_reviewed",
    "legacy_review_confirmation",
    "roi_review_basis",
    "roi_protocol",
)
B1189_NAME = "1189 训练 + 300 验证 · 抓爪胶囊精标集"
B1189_DESC = "1189 训练 + 300 验证精标集（统一四态：待检异物 / 无异物 / 待补胶囊 / 胶囊完成；抓爪胶囊 ROI + >=29px 周边物料）。"


def _backup_sqlite(db_path: Path, prefix: str = "before-state-redesign") -> Path:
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


def _target_state_and_review(img: ImageItem) -> tuple[str, dict, bool]:
    old_rev = dict(img.review or {})
    was_legacy_0p5l = old_rev.get("roi_review_basis") == "legacy_0p5L_covers_capsule"

    if not old_rev.get("foreign_reviewed"):
        state = "pending_foreign"
        foreign_reviewed, negative, roi_reviewed = False, False, False
    elif old_rev.get("negative"):
        state = "negative"
        foreign_reviewed, negative, roi_reviewed = True, True, False
    elif old_rev.get("roi_reviewed") and not was_legacy_0p5l:
        state = "capsule_ready"
        foreign_reviewed, negative, roi_reviewed = True, False, True
    else:
        state = "pending_capsule"
        foreign_reviewed, negative, roi_reviewed = True, False, False

    new_rev = {k: v for k, v in old_rev.items() if k not in LEGACY_KEYS}
    new_rev["label_state"] = state
    new_rev["foreign_reviewed"] = foreign_reviewed
    new_rev["negative"] = negative
    new_rev["roi_reviewed"] = roi_reviewed
    return state, new_rev, was_legacy_0p5l


def run(db_path: Path, apply: bool) -> dict:
    backup_path: Path | None = _backup_sqlite(db_path, "before-state-redesign") if apply else None
    db = Database(f"sqlite:///{db_path.as_posix()}")
    pending_image_updates = 0
    pending_dataset_updates = 0
    b1189_reset_from_legacy = 0
    legacy_keys_stripped = 0
    dataset_state_counts: dict[str, dict[str, int]] = {}

    try:
        with db.session_factory() as session:
            datasets = list(session.scalars(select(Dataset).order_by(Dataset.id)))
            total_images = int(session.scalar(select(func.count(ImageItem.id))) or 0)
            total_annotations = int(session.scalar(select(func.count(Annotation.id))) or 0)

            for ds in datasets:
                ds_changed = False
                if ds.id == "b1189_local":
                    if ds.name != B1189_NAME:
                        ds_changed = True
                        if apply:
                            ds.name = B1189_NAME
                    if ds.description != B1189_DESC:
                        ds_changed = True
                        if apply:
                            ds.description = B1189_DESC
                if ds.protocol not in {"claw_capsule_v2", "coarse"}:
                    ds_changed = True
                    if apply:
                        ds.protocol = "claw_capsule_v2"
                elif ds.id == "b1189_local" and ds.protocol != "claw_capsule_v2":
                    ds_changed = True
                    if apply:
                        ds.protocol = "claw_capsule_v2"
                if ds_changed:
                    pending_dataset_updates += 1

                counts: Counter[str] = Counter()
                images = list(
                    session.scalars(
                        select(ImageItem)
                        .where(ImageItem.dataset_id == ds.id)
                        .order_by(ImageItem.id)
                    )
                )
                for img in images:
                    old_rev = dict(img.review or {})
                    state, new_rev, was_legacy_0p5l = _target_state_and_review(img)
                    counts[state] += 1
                    if any(k in old_rev for k in LEGACY_KEYS):
                        legacy_keys_stripped += 1
                    if ds.id == "b1189_local" and was_legacy_0p5l:
                        b1189_reset_from_legacy += 1
                    if img.status != state or new_rev != old_rev:
                        pending_image_updates += 1
                        if apply:
                            img.status = state
                            img.review = new_rev

                dataset_state_counts[ds.id] = {
                    "pending_foreign": counts["pending_foreign"],
                    "negative": counts["negative"],
                    "pending_capsule": counts["pending_capsule"],
                    "capsule_ready": counts["capsule_ready"],
                }

            if apply and (pending_image_updates > 0 or pending_dataset_updates > 0):
                session.commit()
            else:
                session.rollback()
    finally:
        db.dispose()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "applied": apply,
        "db_path": str(db_path),
        "backup_path": str(backup_path) if backup_path else None,
        "total_images": total_images,
        "total_annotations": total_annotations,
        "pending_image_updates": pending_image_updates,
        "pending_dataset_updates": pending_dataset_updates,
        "legacy_keys_stripped_images": legacy_keys_stripped,
        "b1189_reset_from_legacy_0p5L_count": b1189_reset_from_legacy,
        "dataset_state_counts": dataset_state_counts,
    }
    if apply:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate dataset review/status fields to the 4-state workflow.")
    parser.add_argument("--db", type=Path, default=LABEL_ROOT / ".local" / "labels.db")
    parser.add_argument("--apply", action="store_true", help="Apply migration to SQLite after creating a backup.")
    args = parser.parse_args()
    result = run(args.db, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
