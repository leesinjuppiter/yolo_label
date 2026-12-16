from __future__ import annotations

import io
import json
import zipfile
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from app.core.config import Settings
from app.core.models import AnnotationRevision
from app.core.time import utc_now
from app.dataset.annotation.roi import claw_capsule, point_in_capsule
from app.main import create_app


@pytest.fixture
def client(tmp_path):
    root = Path(__file__).resolve().parents[2]
    settings = Settings(root, tmp_path / "data", tmp_path, f"sqlite:///{tmp_path / 'test.db'}")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def setup_capsule_image(client: TestClient, protocol: str = "claw_capsule_v2", width: int = 1580, height: int = 1080):
    ds = client.post("/api/datasets", json={"name": f"ds-{protocol}", "task_type": "obb", "protocol": protocol}).json()
    foreign_cls = client.post(f"/api/datasets/{ds['id']}/classes", json={"name": "rockbolt"}).json()
    unknown_cls = client.post(f"/api/datasets/{ds['id']}/classes", json={"name": "foreign"}).json()
    mat_cls = client.post(f"/api/datasets/{ds['id']}/classes", json={"name": "surrounding_material"}).json()
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="PNG")
    img = client.post(
        f"/api/datasets/{ds['id']}/images/upload",
        files=[("files", ("frame.png", buf.getvalue(), "image/png"))],
        data={"split": "train"},
    ).json()["items"][0]
    return ds, {"rockbolt": foreign_cls, "foreign": unknown_cls, "material": mat_cls}, img


def test_claw_capsule_reference_values_and_point_membership():
    c1 = claw_capsule({"cx": 500, "cy": 400, "width": 200, "height": 20.5, "angle": 0}, "rockbolt", 1580, 1080)
    assert c1["tier"] == 1
    assert c1["ds"] == pytest.approx(130.95, abs=0.1)
    assert c1["dl"] == pytest.approx(52.69, abs=0.1)
    assert c1["r"] == pytest.approx(52.69, abs=0.1)
    assert c1["mode"] == "slide"

    c2 = claw_capsule({"cx": 500, "cy": 400, "width": 200, "height": 102, "angle": 0}, "rockbolt", 1580, 1080)
    assert c2["tier"] == 1
    assert c2["ds"] == pytest.approx(90.2, abs=0.1)

    c3 = claw_capsule({"cx": 500, "cy": 400, "width": 200, "height": 103, "angle": 0}, "rockbolt", 1580, 1080)
    assert c3["tier"] == 2
    assert c3["ds"] == pytest.approx(174.0, abs=0.1)

    c4 = claw_capsule({"cx": 500, "cy": 400, "width": 200, "height": 50, "angle": 0}, "mesh", 1580, 1080)
    assert c4["tier"] == 2
    assert c4["span_mm"] == 328
    assert c4["ds"] == pytest.approx(200.5, abs=0.1)
    assert c4["dl"] == pytest.approx(52.69, abs=0.1)

    c5 = claw_capsule({"cx": 500, "cy": 400, "width": 450, "height": 450, "angle": 0}, "board", 1580, 1080)
    assert c5["mode"] == "rotate"
    assert c5["ds"] == pytest.approx(66.36, abs=0.1)
    assert c5["dl"] == pytest.approx(66.36, abs=0.1)

    c_large = claw_capsule({"cx": 500, "cy": 400, "width": 500, "height": 500, "angle": 0}, "board", 1580, 1080)
    assert c_large["ds"] == pytest.approx(52.69, abs=0.1)
    assert c_large["dl"] == pytest.approx(52.69, abs=0.1)

    c_short = claw_capsule({"cx": 500, "cy": 400, "width": 60, "height": 20, "angle": 0}, "rockbolt", 1580, 1080)
    assert c_short["dl"] == pytest.approx(75.37, abs=0.1)

    c6 = claw_capsule({"cx": 500, "cy": 400, "width": 200, "height": 50, "angle": 0}, "foreign", 1580, 1080)
    assert c6["tier"] is None
    assert c6["ds"] == 210.0
    assert c6["dl"] == 210.0
    assert c6["r"] == pytest.approx(52.69, abs=0.1)
    assert c6["mode"] == "unknown_bound"

    assert point_in_capsule(500, 400, c1) is True
    assert point_in_capsule(500 + c1["width"] / 2 + 1.0, 400, c1) is False
    assert point_in_capsule(500 + c1["width"] / 2 - 0.01, 400 + c1["height"] / 2 - 0.01, c1) is False


def test_capsule_review_rois_and_crop_bounds(client):
    ds, classes, img = setup_capsule_image(client, "claw_capsule_v2")
    url = f"/api/datasets/{ds['id']}/images/{img['id']}"
    ann = {
        "kind": "foreign",
        "type": "obb",
        "class_id": classes["rockbolt"]["id"],
        "obb": {"cx": 150, "cy": 100, "width": 200, "height": 20.5, "angle": 10},
    }
    r = client.put(url + "/annotations", json={"expected_version": 0, "annotations": [ann], "review": {"foreign_reviewed": True}})
    assert r.status_code == 200, r.text
    rev = client.get(url + "/review").json()
    assert len(rev["rois"]) == 1
    roi = rev["rois"][0]
    assert roi["shape"] == "capsule"
    assert roi["protocol"] == "claw_capsule_v2"
    crop = roi["crop_box"]
    assert crop["x"] >= 0 and crop["y"] >= 0
    assert crop["x"] + crop["width"] <= 1580
    assert crop["y"] + crop["height"] <= 1080


def test_capsule_export_membership_min_size_and_summary(client, tmp_path):
    ds, classes, img = setup_capsule_image(client, "claw_capsule_v2")
    url = f"/api/datasets/{ds['id']}/images/{img['id']}"
    # rockbolt at (500, 500), width=200, height=20.5, angle=0 -> hu=152.69, hv=141.20, r=52.69
    anns = [
        {"id": "f1", "kind": "foreign", "type": "obb", "class_id": classes["rockbolt"]["id"], "obb": {"cx": 500, "cy": 500, "width": 200, "height": 20.5, "angle": 0}},
        # Center inside capsule (at x=650, y=500, u=150 <= 152.69), even though width=40 extends to 670 (outside capsule)
        {"id": "m_in", "kind": "material", "type": "obb", "class_id": classes["material"]["id"], "obb": {"cx": 650, "cy": 500, "width": 40, "height": 20, "angle": 0}},
        # Center outside capsule (at x=660, y=500, u=160 > 152.69), even though width=40 overlaps capsule
        {"id": "m_out", "kind": "material", "type": "obb", "class_id": classes["material"]["id"], "obb": {"cx": 660, "cy": 500, "width": 40, "height": 20, "angle": 0}},
        # Long side 25px (<29px) inside capsule -> excluded / ignored
        {"id": "m_small", "kind": "material", "type": "obb", "class_id": classes["material"]["id"], "obb": {"cx": 500, "cy": 500, "width": 25, "height": 20, "angle": 0}},
    ]
    r = client.put(
        url + "/annotations",
        json={"expected_version": 0, "annotations": anns, "review": {"foreign_reviewed": True}},
    )
    assert r.status_code == 200, r.text
    r_rev = client.patch(url + "/review", json={"expected_version": 1, "review": {"roi_reviewed": True}})
    assert r_rev.status_code == 200, r_rev.text

    exp = client.get(f"/api/datasets/{ds['id']}/export/yolo", params={"scope": "obb", "class_mode": "detailed"})
    assert exp.status_code == 200, exp.text
    with zipfile.ZipFile(io.BytesIO(exp.content), "r") as zf:
        summary = json.loads(zf.read("review/summary.json"))
        assert summary["protocol"] == "claw_capsule_v2"
        assert summary["roi_rule"]["material_membership"] == "center_inside_capsule"
        assert summary["roi_rule"]["material_min_long_side_px"] == 29
        label_files = [n for n in zf.namelist() if n.startswith("labels/") and n.endswith(".txt")]
        assert len(label_files) == 1
        lines = [line for line in zf.read(label_files[0]).decode("utf-8").splitlines() if line.strip()]
        # Only f1 and m_in should be exported
        assert len(lines) == 2


def test_capsule_material_min_long_side_ignore_and_old_protocol_rejected(client):
    ds_cap, cls_cap, img_cap = setup_capsule_image(client, "claw_capsule_v2")
    bad_ds = client.post("/api/datasets", json={"name": "old-proto", "task_type": "obb", "protocol": "plan_v1_2"})
    assert bad_ds.status_code == 422

    mat_25 = {"kind": "material", "type": "obb", "obb": {"cx": 500, "cy": 500, "width": 25, "height": 20, "angle": 0}}
    mat_30 = {"kind": "material", "type": "obb", "obb": {"cx": 560, "cy": 500, "width": 30, "height": 20, "angle": 0}}
    r_cap = client.put(
        f"/api/datasets/{ds_cap['id']}/images/{img_cap['id']}/annotations",
        json={"expected_version": 0, "annotations": [{**mat_25, "class_id": cls_cap["material"]["id"]}, {**mat_30, "class_id": cls_cap["material"]["id"]}]},
    )
    assert r_cap.status_code == 200, r_cap.text
    saved_by_w = {a["obb"]["width"]: a for a in r_cap.json()}
    saved_25, saved_30 = saved_by_w[25], saved_by_w[30]
    assert saved_25["ignore"] is True
    assert saved_25["attributes"]["ignore_reason"] == "visible_long_side_below_29px"
    assert saved_30["ignore"] is False


def test_protocol_patch_blocked_after_capsule_ready(client):
    ds, classes, img = setup_capsule_image(client, "coarse")
    ok = client.patch(f"/api/datasets/{ds['id']}", json={"protocol": "claw_capsule_v2"})
    assert ok.status_code == 200, ok.text
    assert ok.json()["protocol"] == "claw_capsule_v2"

    url = f"/api/datasets/{ds['id']}/images/{img['id']}"
    ann = {"kind": "foreign", "type": "obb", "class_id": classes["rockbolt"]["id"], "obb": {"cx": 500, "cy": 500, "width": 200, "height": 20.5, "angle": 0}}
    r = client.put(
        url + "/annotations",
        json={"expected_version": 0, "annotations": [ann], "review": {"label_state": "capsule_ready"}},
    )
    assert r.status_code == 200, r.text

    blocked = client.patch(f"/api/datasets/{ds['id']}", json={"protocol": "coarse"})
    assert blocked.status_code == 409


def test_four_state_transitions_and_legacy_cleanup(client):
    ds, classes, img = setup_capsule_image(client, "claw_capsule_v2")
    url = f"/api/datasets/{ds['id']}/images/{img['id']}"
    anns = [
        {"id": "f1", "kind": "foreign", "type": "obb", "class_id": classes["rockbolt"]["id"], "obb": {"cx": 500, "cy": 500, "width": 200, "height": 20.5, "angle": 0}},
        {"id": "m1", "kind": "material", "type": "obb", "class_id": classes["material"]["id"], "obb": {"cx": 500, "cy": 530, "width": 30, "height": 20, "angle": 0}},
    ]
    r1 = client.put(
        url + "/annotations",
        json={"expected_version": 0, "annotations": anns, "review": {"foreign_reviewed": True, "legacy_material_reviewed": True}},
    )
    assert r1.status_code == 200, r1.text
    rev1 = client.get(url + "/review").json()["review"]
    assert rev1["label_state"] == "pending_capsule"
    assert "legacy_material_reviewed" not in rev1

    r_bad = client.patch(url + "/review", json={"expected_version": 1, "review": {"label_state": "invalid_state"}})
    assert r_bad.status_code == 422

    r_patch = client.patch(url + "/review", json={"expected_version": 1, "review": {"label_state": "capsule_ready"}})
    assert r_patch.status_code == 200, r_patch.text
    rev_ready = r_patch.json()["review"]
    assert rev_ready["label_state"] == "capsule_ready"
    assert rev_ready["roi_reviewed"] is True and rev_ready["foreign_reviewed"] is True and rev_ready["negative"] is False

    saved = r1.json()
    saved[1]["obb"]["cx"] = 505
    r_same_save = client.put(
        url + "/annotations",
        json={"expected_version": 2, "annotations": saved, "review": {"label_state": "capsule_ready"}},
    )
    assert r_same_save.status_code == 200, r_same_save.text
    rev_same_save = client.get(url + "/review").json()["review"]
    assert rev_same_save["label_state"] == "capsule_ready"
    assert rev_same_save["roi_reviewed"] is True

    saved[1]["obb"]["cx"] = 510
    r2 = client.put(url + "/annotations", json={"expected_version": 3, "annotations": saved})
    assert r2.status_code == 200, r2.text
    rev2 = client.get(url + "/review").json()["review"]
    assert rev2["label_state"] == "pending_capsule"
    assert rev2["roi_reviewed"] is False
    assert rev2["foreign_reviewed"] is True


def test_self_check_24h_gate_and_independent_double_review(client):
    ds, classes, img = setup_capsule_image(client, "claw_capsule_v2")
    url = f"/api/datasets/{ds['id']}/images/{img['id']}"
    ann = {"kind": "foreign", "type": "obb", "class_id": classes["rockbolt"]["id"], "obb": {"cx": 500, "cy": 500, "width": 200, "height": 20.5, "angle": 0}}
    saved = client.put(
        url + "/annotations",
        json={"expected_version": 0, "annotations": [ann], "review": {"foreign_reviewed": True, "reviewer": "alice"}},
    ).json()

    # Same reviewer immediately -> 422 self_check_too_early
    early = client.post(url + "/double-review", json={"expected_version": 1, "reviewer": "alice", "annotations": saved})
    assert early.status_code == 422
    assert early.json()["error"]["code"] == "self_check_too_early"

    # Independent reviewer immediately -> 200 mode=independent
    indep = client.post(url + "/double-review", json={"expected_version": 1, "reviewer": "bob", "annotations": saved})
    assert indep.status_code == 200, indep.text
    assert indep.json()["result"]["mode"] == "independent"

    # Backdate revision saved_at by 25 hours -> same reviewer succeeds with mode=self_check
    with client.app.state.database.session_factory() as session:
        rev = session.scalar(
            select(AnnotationRevision)
            .where(AnnotationRevision.image_id == img["id"])
            .order_by(AnnotationRevision.version.asc())
        )
        assert rev is not None
        rev.saved_at = utc_now() - timedelta(hours=25)
        session.commit()

    self_check = client.post(url + "/double-review", json={"expected_version": 2, "reviewer": "alice", "annotations": saved})
    assert self_check.status_code == 200, self_check.text
    assert self_check.json()["result"]["mode"] == "self_check"


def test_obb_boundary_epsilon_accepts_yolo_rounding_noise(client):
    ds, classes, img = setup_capsule_image(client, "claw_capsule_v2", width=1580, height=1080)
    url = f"/api/datasets/{ds['id']}/images/{img['id']}"
    ann = {
        "kind": "foreign",
        "type": "obb",
        "class_id": classes["rockbolt"]["id"],
        "obb": {"cx": 50.0, "cy": 10.0, "width": 100.0001, "height": 10.0, "angle": 0.0},
    }
    r = client.put(url + "/annotations", json={"expected_version": 0, "annotations": [ann]})
    assert r.status_code == 200, r.text
