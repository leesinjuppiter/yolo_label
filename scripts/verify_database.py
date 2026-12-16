from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

LABEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABEL_ROOT / "backend"))

from sqlalchemy import func, select

from app.core.database import Database
from app.core.models import Annotation, Dataset, ImageItem

CATALOG_PATH = Path(Path.home() / "Desktop/DeepSeek/dataset/manifests/catalog.json")
REPORT_PATH = Path(Path.home() / "Desktop/DeepSeek/dataset/reports/state_redesign_migration.json")
VALID_STATES = {"pending_foreign", "negative", "pending_capsule", "capsule_ready"}
VALID_PROTOCOLS = {"claw_capsule_v2", "coarse"}
LEGACY_KEYS = (
    "legacy_material_reviewed",
    "legacy_review_confirmation",
    "roi_review_basis",
    "roi_protocol",
)


def verify(db_path: Path) -> dict:
    db = Database(f"sqlite:///{db_path.as_posix()}")
    errors: list[str] = []
    dataset_summaries: dict[str, dict] = {}

    with db.session_factory() as session:
        datasets = list(session.scalars(select(Dataset).order_by(Dataset.id)))
        total_images = int(session.scalar(select(func.count(ImageItem.id))) or 0)
        total_annotations = int(session.scalar(select(func.count(Annotation.id))) or 0)

        for ds in datasets:
            if ds.protocol not in VALID_PROTOCOLS:
                errors.append(f"dataset {ds.id}: invalid protocol {ds.protocol!r}")
            images = list(
                session.scalars(
                    select(ImageItem).where(ImageItem.dataset_id == ds.id).order_by(ImageItem.id)
                )
            )
            ann_count = int(
                session.scalar(
                    select(func.count(Annotation.id)).where(Annotation.dataset_id == ds.id)
                )
                or 0
            )
            state_counts: Counter[str] = Counter()
            split_counts: Counter[str] = Counter()
            for img in images:
                split_counts[img.split] += 1
                rev = dict(img.review or {})
                if img.status not in VALID_STATES:
                    errors.append(f"image {ds.id}/{img.id}: invalid status {img.status!r}")
                    continue
                if rev.get("label_state") != img.status:
                    errors.append(
                        f"image {ds.id}/{img.id}: review.label_state {rev.get('label_state')!r} != status {img.status!r}"
                    )
                for legacy_key in LEGACY_KEYS:
                    if legacy_key in rev:
                        errors.append(f"image {ds.id}/{img.id}: legacy key {legacy_key!r} still present")
                if img.status == "pending_foreign" and (
                    rev.get("foreign_reviewed") or rev.get("negative") or rev.get("roi_reviewed")
                ):
                    errors.append(f"image {ds.id}/{img.id}: pending_foreign has inconsistent flags {rev}")
                elif img.status == "negative" and (
                    not rev.get("foreign_reviewed") or not rev.get("negative") or rev.get("roi_reviewed")
                ):
                    errors.append(f"image {ds.id}/{img.id}: negative has inconsistent flags {rev}")
                elif img.status == "pending_capsule" and (
                    not rev.get("foreign_reviewed") or rev.get("negative") or rev.get("roi_reviewed")
                ):
                    errors.append(f"image {ds.id}/{img.id}: pending_capsule has inconsistent flags {rev}")
                elif img.status == "capsule_ready" and (
                    not rev.get("foreign_reviewed") or rev.get("negative") or not rev.get("roi_reviewed")
                ):
                    errors.append(f"image {ds.id}/{img.id}: capsule_ready has inconsistent flags {rev}")
                state_counts[img.status] += 1

            dataset_summaries[ds.id] = {
                "name": ds.name,
                "protocol": ds.protocol,
                "image_count": len(images),
                "annotation_count": ann_count,
                "split_counts": dict(split_counts),
                "state_counts": {
                    "pending_foreign": state_counts["pending_foreign"],
                    "negative": state_counts["negative"],
                    "pending_capsule": state_counts["pending_capsule"],
                    "capsule_ready": state_counts["capsule_ready"],
                },
            }

    if CATALOG_PATH.exists():
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        for ds_info in catalog.get("datasets", []):
            ds_id = ds_info.get("id")
            if ds_id not in dataset_summaries:
                errors.append(f"catalog dataset {ds_id!r} missing from database")
                continue
            expected_images = ds_info.get("image_count")
            if expected_images is not None and dataset_summaries[ds_id]["image_count"] != expected_images:
                errors.append(
                    f"dataset {ds_id}: image_count {dataset_summaries[ds_id]['image_count']} != catalog {expected_images}"
                )

    if REPORT_PATH.exists():
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        for ds_id, expected_states in report.get("dataset_state_counts", {}).items():
            actual_states = dataset_summaries.get(ds_id, {}).get("state_counts")
            if actual_states != expected_states:
                errors.append(f"dataset {ds_id}: state_counts {actual_states} != report {expected_states}")

    return {
        "passed": len(errors) == 0,
        "db_path": str(db_path),
        "total_images": total_images,
        "total_annotations": total_annotations,
        "datasets": dataset_summaries,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify SQLite label database state invariants.")
    parser.add_argument("--db", type=Path, default=LABEL_ROOT / ".local" / "labels.db")
    args = parser.parse_args()
    result = verify(args.db)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
