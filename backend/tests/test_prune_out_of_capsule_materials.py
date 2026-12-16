from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.core.database import Base, Database
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.schemas import OBB
from app.dataset.annotation.geometry import obb_corners
from app.dataset.annotation.roi import claw_capsule

from scripts.prune_out_of_capsule_materials import poly_intersects_capsule, run


def test_poly_intersects_capsule_geometry():
    # Horizontal capsule centered at (500, 500)
    foreign_obb = {"cx": 500.0, "cy": 500.0, "width": 100.0, "height": 40.0, "angle": 0.0}
    roi = claw_capsule(foreign_obb, "rockbolt", 1580, 1080)

    # Inside capsule center
    inside = obb_corners(OBB(cx=500.0, cy=500.0, width=40.0, height=30.0, angle=15.0))
    assert poly_intersects_capsule(inside, roi)

    # Grazing the right boundary of capsule (within 1 px)
    right_edge = roi["cx"] + roi["width"] / 2.0
    grazing = obb_corners(OBB(cx=right_edge + 14.0, cy=500.0, width=30.0, height=30.0, angle=0.0))
    assert poly_intersects_capsule(grazing, roi)

    # Completely outside capsule
    outside = obb_corners(OBB(cx=right_edge + 60.0, cy=500.0, width=30.0, height=30.0, angle=0.0))
    assert not poly_intersects_capsule(outside, roi)

    # Rotated capsule at 45 degrees
    rot_roi = claw_capsule(
        {"cx": 600.0, "cy": 600.0, "width": 120.0, "height": 40.0, "angle": 45.0},
        "stick",
        1580,
        1080,
    )
    rot_inside = obb_corners(OBB(cx=640.0, cy=640.0, width=30.0, height=20.0, angle=30.0))
    rot_outside = obb_corners(OBB(cx=100.0, cy=100.0, width=30.0, height=20.0, angle=30.0))
    assert poly_intersects_capsule(rot_inside, rot_roi)
    assert not poly_intersects_capsule(rot_outside, rot_roi)


def test_rounded_corner_graze_with_all_polygon_vertices_outside():
    roi = {"cx": 0, "cy": 0, "angle": 0, "width": 10, "height": 8, "r": 2}
    # The sum of the corner coordinates is 5. The closest edge is at x + y = 7.8.
    grazing = [(7, 0.8), (1, 6.8), (1, 7.8), (7, 1.8)]
    outside = [(x, y + 0.1) for x, y in grazing]
    assert poly_intersects_capsule(grazing, roi)
    assert not poly_intersects_capsule(outside, roi)
    assert poly_intersects_capsule([(5, -1), (6, -1), (6, 1), (5, 1)], roi)


def test_prune_out_of_capsule_materials_db(tmp_path):
    db_path = tmp_path / "labels.db"
    db = Database(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(db.engine)

    foreign_obb = {"cx": 500.0, "cy": 500.0, "width": 100.0, "height": 40.0, "angle": 0.0}
    inside_obb = {"cx": 520.0, "cy": 510.0, "width": 40.0, "height": 30.0, "angle": 0.0}
    wild_obb = {"cx": 1400.0, "cy": 950.0, "width": 40.0, "height": 30.0, "angle": 0.0}
    review = {"foreign_reviewed": True, "roi_reviewed": True, "label_state": "capsule_ready"}
    roi = claw_capsule(foreign_obb, "rockbolt", 1580, 1080)
    right = roi["cx"] + roi["width"] / 2.0
    grazing_polygon = [(right - 1, 490), (right + 20, 490), (right + 20, 510), (right - 1, 510)]

    with db.session_factory() as session:
        for ds in ("chs_v3_train", "chs_v3_val"):
            session.add(Dataset(id=ds, name=ds, task_type="obb"))
            session.add(ClassLabel(id=f"{ds}:foreign", dataset_id=ds, class_index=0, name="rockbolt", color="#ff0000"))
            session.add(ClassLabel(id=f"{ds}:mat", dataset_id=ds, class_index=1, name="surrounding_material", color="#00ff00"))

        # 1. Target image: chs_v3_train capsule_ready -> should delete ONLY wild_mat
        session.add(ImageItem(
            id="train_ready", dataset_id="chs_v3_train", file_name="a.jpg", storage_name="a.jpg",
            width=1580, height=1080, status="capsule_ready", version=3, review=review,
            updated_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
        ))
        # 2. Non-target status: chs_v3_train pending_capsule -> untouched
        session.add(ImageItem(
            id="train_pending", dataset_id="chs_v3_train", file_name="b.jpg", storage_name="b.jpg",
            width=1580, height=1080, status="pending_capsule", version=1, review={},
        ))
        # 3. No foreign on capsule_ready -> skipped safely, material untouched
        session.add(ImageItem(
            id="train_no_foreign", dataset_id="chs_v3_train", file_name="c.jpg", storage_name="c.jpg",
            width=1580, height=1080, status="capsule_ready", version=2, review=review,
        ))
        # 4. Other dataset: chs_v3_val capsule_ready -> untouched
        session.add(ImageItem(
            id="val_ready", dataset_id="chs_v3_val", file_name="d.jpg", storage_name="d.jpg",
            width=1580, height=1080, status="capsule_ready", version=5, review=review,
        ))
        session.flush()

        session.add_all([
            Annotation(id="a_f", dataset_id="chs_v3_train", image_id="train_ready", class_id="chs_v3_train:foreign",
                       type="obb", obb=foreign_obb, kind="foreign", source="manual"),
            Annotation(id="a_in", dataset_id="chs_v3_train", image_id="train_ready", class_id="chs_v3_train:mat",
                       type="obb", obb=inside_obb, kind="material", source="imported"),
            Annotation(id="a_grazing", dataset_id="chs_v3_train", image_id="train_ready", class_id="chs_v3_train:mat",
                       type="polygon", polygon=grazing_polygon, kind="material", source="manual"),
            Annotation(id="a_wild", dataset_id="chs_v3_train", image_id="train_ready", class_id="chs_v3_train:mat",
                       type="obb", obb=wild_obb, kind="material", source="imported"),
            Annotation(id="b_f", dataset_id="chs_v3_train", image_id="train_pending", class_id="chs_v3_train:foreign",
                       type="obb", obb=foreign_obb, kind="foreign", source="manual"),
            Annotation(id="b_wild", dataset_id="chs_v3_train", image_id="train_pending", class_id="chs_v3_train:mat",
                       type="obb", obb=wild_obb, kind="material", source="imported"),
            Annotation(id="c_wild", dataset_id="chs_v3_train", image_id="train_no_foreign", class_id="chs_v3_train:mat",
                       type="obb", obb=wild_obb, kind="material", source="manual"),
            Annotation(id="d_f", dataset_id="chs_v3_val", image_id="val_ready", class_id="chs_v3_val:foreign",
                       type="obb", obb=foreign_obb, kind="foreign", source="manual"),
            Annotation(id="d_wild", dataset_id="chs_v3_val", image_id="val_ready", class_id="chs_v3_val:mat",
                       type="obb", obb=wild_obb, kind="material", source="imported"),
        ])
        session.commit()
    db.dispose()

    def snapshot(path):
        with closing(sqlite3.connect(path)) as con:
            annotations = {row[0] for row in con.execute("SELECT id FROM annotations")}
            images = {
                image_id: (version, updated_at, status, json.loads(raw_review))
                for image_id, version, updated_at, status, raw_review in con.execute(
                    "SELECT id, version, updated_at, status, review FROM image_items"
                )
            }
        return annotations, images

    original_annotations, original_images = snapshot(db_path)
    dry = run(db_path, dataset="chs_v3_train", status="capsule_ready", apply=False)
    assert dry["images_checked"] == 2
    assert dry["materials_checked"] == 3
    assert dry["deletion_count"] == 1
    assert dry["skipped_no_foreign"] == 1
    assert dry["backup_path"] is None
    assert not (tmp_path / "backups").exists()
    assert snapshot(db_path) == (original_annotations, original_images)

    applied = run(db_path, dataset="chs_v3_train", status="capsule_ready", apply=True)
    assert applied["deletion_count"] == 1
    assert applied["affected_images"] == 1
    assert applied["deletions_by_source"] == {"imported": 1}
    backup = applied["backup_path"]
    assert backup.parent == tmp_path / "backups"
    assert re.fullmatch(r"before-prune-wild-materials-chs_v3_train-\d{8}-\d{6}\.db", backup.name)
    assert backup.is_file()
    assert snapshot(backup) == (original_annotations, original_images)

    remaining, images = snapshot(db_path)
    assert remaining == original_annotations - {"a_wild"}
    for image_id in ("train_pending", "train_no_foreign", "val_ready"):
        assert images[image_id] == original_images[image_id]
    version, updated_at, status, current_review = images["train_ready"]
    assert version == original_images["train_ready"][0] + 1
    assert updated_at > original_images["train_ready"][1]
    assert (status, current_review) == ("capsule_ready", review)
