from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.core.database import Base, Database
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.schemas import AnnotationInput, OBB
from app.dataset.annotation.geometry import obb_corners, validate_obb
from app.dataset.annotation.service import list_annotations, replace_annotations

from scripts.convert_chs_v3_polygons_to_obb import polygon_obb_iou, polygon_to_obb, run


def assert_corners_match(box, expected):
    assert box.width >= box.height
    assert 0 <= box.angle < 180
    for x, y in expected:
        assert any(corner == pytest.approx((x, y)) for corner in obb_corners(box))


@pytest.mark.parametrize("angle", [0, -32])
def test_rectangle_round_trips(angle):
    rectangle = OBB(cx=50, cy=40, width=32, height=12, angle=angle)
    original = obb_corners(rectangle)
    converted = polygon_to_obb(original[::-1])
    assert_corners_match(converted, original)
    assert polygon_obb_iou(original, converted) == pytest.approx(1)


def test_clipped_quad_minimum_rectangle_and_iou():
    rectangle_corners = [(0, 0), (30, 0), (30, 20), (0, 20)]
    clipped = [(0, 0), (30, 0), (30, 20), (0, 17)]
    enclosing = polygon_to_obb(clipped)
    assert_corners_match(enclosing, rectangle_corners)
    assert polygon_obb_iou(clipped, enclosing) == pytest.approx(0.925)

    # The OBB shifted by half its width overlaps exactly half its area.
    rectangle = OBB(cx=20, cy=20, width=20, height=10, angle=0)
    shifted = rectangle.model_copy(update={"cx": 30})
    assert polygon_obb_iou(obb_corners(rectangle), shifted) == pytest.approx(1 / 3)


def test_converts_copy_and_supports_backend_edit_and_delete(tmp_path):
    source_path = tmp_path / "source.db"
    source = Database(f"sqlite:///{source_path.as_posix()}")
    Base.metadata.create_all(source.engine)
    points = [[0, 20], [32, 27], [29, 47], [0, 40]]
    attributes = {"original_points": points, "original_type": "obb", "clipped_quadrilateral": True}
    review = {"blind_mode": True, "foreign_reviewed": True, "roi_reviewed": True, "label_state": "capsule_ready"}
    with source.session_factory() as session:
        for dataset_id in ("chs_v3_train", "chsXv3_test", "d4911_raw"):
            image_id, class_id = f"{dataset_id}-image", f"{dataset_id}-class"
            session.add_all([
                Dataset(id=dataset_id, name=dataset_id, task_type="obb"),
                ClassLabel(id=class_id, dataset_id=dataset_id, class_index=0, name="foreign", color="#ff0000"),
                ImageItem(id=image_id, dataset_id=dataset_id, file_name="frame.png", storage_name="frame.png",
                          width=100, height=100, status="capsule_ready", version=7, review=review),
            ])
            session.flush()
            for index in range(2):
                session.add(Annotation(
                    id=f"{dataset_id}-{index}", dataset_id=dataset_id, image_id=image_id, class_id=class_id,
                    instance_id=f"instance-{index}", type="polygon", polygon=points,
                    kind="foreign", source="imported", occluded=True, ignore=True,
                    visible_fraction=0.75, attributes=attributes,
                ))
        session.commit()
    source.dispose()
    copy_path = tmp_path / "copy.db"
    with closing(sqlite3.connect(source_path)) as original, closing(sqlite3.connect(copy_path)) as copy:
        original.backup(copy)
        old_updated_at = copy.execute("SELECT updated_at FROM annotations WHERE id='chs_v3_train-0'").fetchone()[0]
        image_query = "SELECT updated_at, version, status, review FROM image_items WHERE id='chs_v3_train-image'"
        old_image_time, old_version, old_status, old_review = copy.execute(image_query).fetchone()
        legacy_query = "SELECT * FROM annotations WHERE dataset_id='d4911_raw' ORDER BY id"
        run(copy_path, apply=False)
        assert copy.execute("SELECT COUNT(*) FROM annotations WHERE type='polygon'").fetchone() == (6,)
        assert not (tmp_path / "backups").exists()

        run(copy_path, apply=True)
        backups = list((tmp_path / "backups").glob("before-convert-chs-v3-polygons-to-obb-*.db"))
        assert len(backups) == 1
        with closing(sqlite3.connect(backups[0])) as backup:
            assert backup.execute("SELECT COUNT(*) FROM annotations WHERE type='polygon'").fetchone() == (6,)
            assert backup.execute("SELECT DISTINCT version FROM image_items").fetchall() == [(7,)]
            assert backup.execute(legacy_query).fetchall() == copy.execute(legacy_query).fetchall()
        polygon, timestamp, stored_obb = copy.execute(
            "SELECT polygon, updated_at, obb FROM annotations WHERE id='chs_v3_train-0'"
        ).fetchone()
        assert polygon == "null"
        assert timestamp > old_updated_at
        obb_json = json.loads(stored_obb)
        assert set(obb_json) == {"cx", "cy", "width", "height", "angle"}
        stored_box = OBB.model_validate(obb_json)
        validate_obb(stored_box, 100, 100)
        assert polygon_obb_iou(points, stored_box) > 0.85
        assert copy.execute("SELECT x, y, width, height FROM annotations WHERE type='obb'").fetchall() == [(None,) * 4] * 2
        image_time, version, status, image_review = copy.execute(image_query).fetchone()
        assert image_time > old_image_time
        assert (version, status, image_review) == (old_version + 1, old_status, old_review)
        assert copy.execute("SELECT id FROM annotations WHERE type='obb' ORDER BY id").fetchall() == [
            ("chs_v3_train-0",), ("chs_v3_train-1",),
        ]

    converted = Database(f"sqlite:///{copy_path.as_posix()}")
    try:
        with converted.session_factory() as session:
            image_id = "chs_v3_train-image"
            image = session.get(ImageItem, image_id)
            assert (image.version, image.status, image.review) == (8, "capsule_ready", review)
            annotations = list_annotations(session, image_id)
            assert len(annotations) == 2
            annotation = annotations[0]
            assert annotation.type == "obb" and annotation.polygon is None
            assert annotation.attributes == {**attributes, "converted_from_polygon": True}
            assert (annotation.instance_id, annotation.kind, annotation.source) == ("instance-0", "foreign", "imported")
            assert (annotation.occluded, annotation.ignore, annotation.visible_fraction) == (True, True, 0.75)
            draft = AnnotationInput.model_validate(annotation.model_dump())
            draft.obb.cx += 1
            remaining = replace_annotations(session, image_id, [draft], expected_version=8)
            assert [item.id for item in remaining] == [annotation.id]
            assert remaining[0].obb.cx == pytest.approx(draft.obb.cx)
            assert replace_annotations(session, image_id, [], expected_version=9) == []
            assert list_annotations(session, image_id) == []
            assert list(session.scalars(select(Annotation.id).order_by(Annotation.id))) == [
                "chsXv3_test-0", "chsXv3_test-1", "d4911_raw-0", "d4911_raw-1",
            ]
    finally:
        converted.dispose()
