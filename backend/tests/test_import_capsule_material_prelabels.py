from argparse import Namespace
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.import_capsule_material_prelabels import import_prelabels
from app.core.database import Base
from app.core.errors import ValidationError
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.schemas import OBB
from app.dataset.annotation.geometry import obb_corners, validate_obb


DATASET = "chs_v3_stream_0420"
STATUS = "pending_capsule"
REVIEW = {"foreign_reviewed": True, "label_state": STATUS, "details": {"flags": [True, None]}}
BACKUP_PATTERN = "before-chs-stream-capsule-prelabel-*.db"


def annotation(ann_id, source, kind):
    return Annotation(
        id=ann_id, image_id="frame", dataset_id=DATASET, class_id=kind,
        type="obb", source=source, kind=kind,
        obb={"cx": 50, "cy": 50, "width": 30, "height": 10, "angle": 15},
    )


@pytest.fixture
def import_case(tmp_path):
    db = tmp_path / "test.db"
    prelabels = tmp_path / "prelabels.json"
    metadata = {"dataset_id": DATASET, "status": STATUS, "width": 100, "height": 100}
    engine = create_engine(f"sqlite:///{db.as_posix()}")
    Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        session.add_all([
            Dataset(id=DATASET, name=DATASET, task_type="obb"),
            ClassLabel(id="foreign", dataset_id=DATASET, class_index=0, name="rockbolt"),
            ClassLabel(id="material", dataset_id=DATASET, class_index=1, name="surrounding_material"),
            ImageItem(id="frame", file_name="frame.jpg", storage_name="frame.jpg",
                      source_checksum="a" * 64, review=REVIEW, **metadata),
            annotation("manual-foreign", "manual", "foreign"),
        ])
    try:
        yield Namespace(db=db, prelabels=prelabels, dataset_id=DATASET,
                        allowed_status=STATUS, dry_run=False, replace_auto=False), engine
    finally:
        engine.dispose()


def write_prelabels(args, box):
    args.prelabels.write_text(json.dumps({
        "dataset_id": DATASET, "status": STATUS, "model": "E4_AntiTrunc120",
        "images": {"frame": {
            "dataset_id": DATASET, "status": STATUS, "sha256": "a" * 64,
            "width": 100, "height": 100,
            "surrounding_materials": [{
                "cls": "surrounding_material", "conf": 0.9, "stage": "G1", "poly_px": obb_corners(box),
            }],
        }},
    }), encoding="utf-8")


def snapshot(db):
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        image = dict(conn.execute("SELECT * FROM image_items WHERE id='frame'").fetchone())
        annotations = {row["id"]: dict(row) for row in conn.execute("SELECT * FROM annotations")}
    return image, annotations


@pytest.fixture
def ready_case(import_case):
    args, engine = import_case
    write_prelabels(args, OBB(cx=40, cy=30, width=35, height=10, angle=20))
    return args, engine


def test_dry_run_leaves_database_untouched_and_creates_no_backup(ready_case):
    args, _ = ready_case
    args.dry_run = True
    before = args.db.read_bytes()
    stats = import_prelabels(args)
    assert stats["added_material_boxes"] == 1
    assert args.db.read_bytes() == before
    assert list(args.db.parent.glob(BACKUP_PATTERN)) == []


def test_import_backs_up_original_and_preserves_review_and_manual_foreign(ready_case):
    args, _ = ready_case
    before_image, before_annotations = snapshot(args.db)
    stats = import_prelabels(args)
    backups = list(args.db.parent.glob(BACKUP_PATTERN))
    assert len(backups) == 1
    assert snapshot(backups[0]) == (before_image, before_annotations)
    assert stats["imported_images"] == stats["added_material_boxes"] == 1

    image, annotations = snapshot(args.db)
    assert image == before_image
    assert image["status"] == STATUS
    assert json.loads(image["review"]) == REVIEW
    assert annotations.pop("manual-foreign") == before_annotations["manual-foreign"]
    material, = annotations.values()
    assert (material["source"], material["kind"], material["type"]) == ("auto", "material", "obb")
    assert material["class_id"] == "material"


def test_repeat_import_skips_existing_auto_material(ready_case):
    args, _ = ready_case
    import_prelabels(args)
    before = snapshot(args.db)
    stats = import_prelabels(args)
    assert stats["skipped_already_has_auto"] == 1
    assert stats["added_material_boxes"] == stats["removed_auto_material_boxes"] == 0
    assert snapshot(args.db) == before


def test_replace_auto_removes_only_auto_material(ready_case):
    args, engine = ready_case
    with Session(engine) as session, session.begin():
        session.add_all([
            annotation("old-auto-material", "auto", "material"),
            annotation("auto-foreign", "auto", "foreign"),
            annotation("manual-material", "manual", "material"),
        ])
    before_image, before_annotations = snapshot(args.db)
    args.replace_auto = True
    stats = import_prelabels(args)
    assert stats["added_material_boxes"] == stats["removed_auto_material_boxes"] == 1
    image, annotations = snapshot(args.db)
    assert image == before_image
    assert "old-auto-material" not in annotations
    del before_annotations["old-auto-material"]
    for ann_id, row in before_annotations.items():
        assert annotations.pop(ann_id) == row
    material, = annotations.values()
    assert (material["source"], material["kind"], material["type"]) == ("auto", "material", "obb")


def test_out_of_bounds_rotation_is_fitted_as_valid_obb(import_case):
    args, _ = import_case
    original = OBB(cx=10, cy=40, width=38, height=12, angle=25)
    with pytest.raises(ValidationError) as error:
        validate_obb(original, 100, 100)
    assert error.value.error_code == "obb_out_of_bounds"
    write_prelabels(args, original)

    stats = import_prelabels(args)
    assert stats["added_material_boxes"] == 1
    assert stats["skipped_invalid_geometry"] == 0
    _, annotations = snapshot(args.db)
    assert {row["type"] for row in annotations.values()} == {"obb"}
    annotations.pop("manual-foreign")
    material, = annotations.values()
    assert material["polygon"] in (None, "null")
    validate_obb(OBB.model_validate_json(material["obb"]), 100, 100)
