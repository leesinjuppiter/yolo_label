"""Regression checks for independent contour records sharing one physical instance."""
import base64
from io import BytesIO
import json
import zipfile

import cv2
import numpy as np
from PIL import Image
import pytest

from app.api.routers.sam3 import archive_frame
from app.core.database import Base, Database
from app.core.errors import ValidationError
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.storage import Storage
from app.dataset.annotation.geometry import enclosing_obb
from app.dataset.exchange.task_export import _union_area, export_task


def rect(x, y, width, height):
    return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]


@pytest.fixture
def linked(tmp_path):
    db = Database("sqlite:///" + (tmp_path / "test.db").as_posix())
    Base.metadata.create_all(db.engine)
    storage = Storage(tmp_path, tmp_path)
    Image.new("RGB", (400, 200)).save(storage.image_path("ds", "test.png"))
    with db.session_factory() as session:
        session.add(Dataset(id="ds", name="linked", task_type="segment"))
        session.flush()
        for index, name in enumerate(["rockbolt", "coal"]):
            session.add(ClassLabel(id=name, dataset_id="ds", class_index=index, name=name, color="#11ff11"))
        im = ImageItem(id="im", dataset_id="ds", width=400, height=200, split="train",
                       file_name="test.png", storage_name="test.png", status="capsule_ready",
                       review={"label_state":"capsule_ready", "segmentation_reviewed":True,
                               "foreign_reviewed":True, "roi_reviewed":True})
        session.add(im)
        session.flush()
        for i, x in enumerate([10, 310]):
            polygon = rect(x, 80, 60, 20)
            raw = cv2.imencode(".png", np.full((8, 8), i, np.uint8))[1]
            prompt = {"points":[[x+10, 90, 1]], "raw_png":base64.b64encode(raw).decode()}
            session.add(Annotation(id=f"rod{i}", instance_id="one", image_id="im", dataset_id="ds",
                                   class_id="rockbolt", type="polygon", polygon=polygon, obb=enclosing_obb(polygon),
                                   kind="foreign", occluded=True, source="sam", attributes={"sam3":prompt}))
        session.commit()
        yield session, storage, im
    db.dispose()


def test_linked_coco_and_project_do_not_drop_parts(linked, tmp_path):
    session, storage, _ = linked
    destination = tmp_path / "should-not-exist.zip"
    with pytest.raises(ValidationError) as error:
        export_task(session, storage, "ds", scope="segment", format="yolo", output=destination)
    assert error.value.error_code == "multipart_yolo_unsupported"
    assert "COCO" in str(error.value) and not destination.exists()
    with zipfile.ZipFile(export_task(session, storage, "ds", scope="segment", format="coco")) as z:
        assert not any(name.startswith("labels/") for name in z.namelist())
        obj, = json.loads(z.read("annotations.json"))["annotations"]
        assert obj["instance_id"] == "one" and obj["annotation_ids"] == ["rod0", "rod1"]
        assert obj["bbox"] == [10, 80, 360, 20]
        assert obj["area"] == 2400
        assert obj["segmentation"] == [[v for pt in rect(x, 80, 60, 20) for v in pt] for x in (10, 310)]
    with zipfile.ZipFile(export_task(session, storage, "ds", scope="archive")) as z:
        name, = [p for p in z.namelist() if p.startswith("review/") and p.endswith("_test.json")]
        snapshot = json.loads(z.read(name))
        assert [a["id"] for a in snapshot["annotations"]] == ["rod0", "rod1"]
        assert {a["instance_id"] for a in snapshot["annotations"]} == {"one"}


def test_linked_draft_preserves_raw_masks_and_the_visible_gap(linked):
    session, _, image = linked
    data, count = archive_frame(image, session)
    assert count == 1
    with zipfile.ZipFile(BytesIO(data)) as z:
        assert not z.testzip()
        obj, = json.loads(z.read("polygon.json"))["items"]
        box, = json.loads(z.read("obb.json"))["items"]
        assert obj["instance_id"] == box["instance_id"] == "one"
        assert obj["annotation_ids"] == box["annotation_ids"] == ["rod0", "rod1"]
        assert box["obb"]["cx"] == pytest.approx(190)
        assert max(box["obb"]["width"], box["obb"]["height"]) == pytest.approx(360)
        assert box["capsule"]["cx"] == pytest.approx(190)
        mask = cv2.imdecode(np.frombuffer(z.read(obj["mask"]), np.uint8), 0)
        assert mask[90, 20] == mask[90, 320] == 255 and mask[90, 190] == 0
        for i, part in enumerate(obj["parts"]):
            assert part["id"] == f"rod{i}" and part["polygon"] == rect(10 + 300*i, 80, 60, 20)
            assert part["prompt"]["points"] == [[20 + 300*i, 90, 1]]
            raw = cv2.imdecode(np.frombuffer(z.read(part["raw"]), np.uint8), 0)
            assert (raw == i).all()


def test_material_threshold_uses_joint_extent_and_ignores_flagged_parts(linked):
    session, storage, _ = linked
    for i, x in enumerate([170, 200, 350]):
        poly = rect(x, 110, 10, 10)
        session.add(Annotation(id=f"coal{i}", instance_id="piece", image_id="im", dataset_id="ds",
                               class_id="coal", type="polygon", polygon=poly, obb=enclosing_obb(poly),
                               kind="material", source="manual", ignore=(i == 2)))
    session.commit()
    with zipfile.ZipFile(export_task(session, storage, "ds", scope="segment", format="coco")) as z:
        obj, = [a for a in json.loads(z.read("annotations.json"))["annotations"] if a["instance_id"] == "piece"]
        assert obj["annotation_ids"] == ["coal0", "coal1"]
        assert obj["area"] == 200 and obj["bbox"] == [170, 110, 40, 10]


def test_continuous_union_area_counts_overlap_once():
    assert _union_area([rect(0, 0, 10, 10), rect(5, 0, 10, 10), rect(2, 2, 3, 3)]) == 150
    assert _union_area([[[0,0],[10,0],[0,10]], [[0,0],[10,0],[10,10]]]) == pytest.approx(75)
