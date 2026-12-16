import io
import json
import zipfile
from pathlib import Path
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from sqlalchemy import select
from app.main import create_app
from app.core.config import Settings
from app.core.models import Annotation, AnnotationRevision, ClassLabel, ImageItem

@pytest.fixture
def client(tmp_path):
    root=Path(__file__).resolve().parents[2]
    s=Settings(root,tmp_path/"data",tmp_path,f"sqlite:///{tmp_path/'test.db'}")
    with TestClient(create_app(s)) as c:yield c


def setup_image(c,task_type="obb"):
    ds=c.post("/api/datasets",json={"name":"test","task_type":task_type}).json()
    cls=c.post(f"/api/datasets/{ds['id']}/classes",json={"name":"foreign"}).json()
    out=io.BytesIO();Image.new("RGB",(100,100)).save(out,format="PNG")
    img=c.post(f"/api/datasets/{ds['id']}/images/upload",files=[("files",("test.png",out.getvalue(),"image/png"))]).json()["items"][0]
    return ds,cls,img,out.getvalue()


def seed_reference(c,ds,img,raw):
    from app.core.schemas import AnnotationInput
    data=AnnotationInput(**raw).model_dump(mode="json")
    data["id"]=raw.get("id","legacy-reference")
    data["instance_id"]=raw.get("instance_id") or data["id"]
    data["source"]="imported"
    with c.app.state.database.session_factory() as session:
        fields={k:data[k] for k in ["id","instance_id","class_id","type","polygon","obb","source","kind","occluded","ignore","visible_fraction","attributes"]}
        session.add(Annotation(image_id=img["id"],dataset_id=ds["id"],**fields));session.commit()
    return data


def test_mixed_stable_instances_history_conflict_and_roi(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    annotations=[{"id":"draft-1","instance_id":"obj1","kind":"foreign","type":"obb","class_id":cls["id"],"obb":{"cx":50,"cy":50,"width":20,"height":10,"angle":0}}, {"id":"draft-2","instance_id":"obj1","kind":"foreign","type":"polygon","class_id":cls["id"],"polygon":[[40,45],[60,45],[60,55],[40,55]]}]
    annotations[1]=seed_reference(client,ds,img,{**annotations[1],"id":"legacy-polygon"})
    r=client.put(url+"/annotations",json={"annotations":annotations,"expected_version":0,"review":{"foreign_reviewed":True}})
    assert r.status_code==200,r.text
    saved=r.json();assert len(saved)==2 and saved[0]["id"]!="draft-1"
    r=client.patch(url+"/review",json={"expected_version":1,"review":{"roi_reviewed":True}});assert r.status_code==200,r.text
    assert len(r.json()["rois"])==1 and r.json()["review"]["roi_reviewed"]
    r=client.put(url+"/annotations",json={"annotations":saved,"expected_version":2});assert r.status_code==200,r.text
    assert {a["id"] for a in r.json()}=={a["id"] for a in saved}
    assert client.get(url+"/review").json()["review"]["roi_reviewed"]
    assert client.put(url+"/annotations",json={"annotations":saved,"expected_version":2}).status_code==409
    assert len(client.get(url+"/history").json())==3


def test_image_page_returns_current_distinct_filter_classes(client):
    ds, first, img, _ = setup_image(client)
    base = f"/api/datasets/{ds['id']}"
    second = client.post(base + "/classes", json={"name": "coal"}).json()
    assert {c["id"] for c in client.get(base + "/classes").json()} == {first["id"], second["id"]}
    out = io.BytesIO()
    Image.new("RGB", (10, 10)).save(out, format="PNG")
    empty = client.post(base + "/images/upload", files={"files": ("a.png", out.getvalue(), "image/png")}).json()["items"][0]
    url = f"{base}/images/{img['id']}/annotations"
    box = {"type": "obb", "kind": "foreign", "obb": {"cx": 50, "cy": 50, "width": 40, "height": 30, "angle": 0}}
    boxes = [{**box, "class_id": c["id"]} for c in (first, first, second)]
    saved = client.put(url, json={"annotations": boxes, "expected_version": 0})
    assert saved.status_code == 200, saved.text
    pages = [client.get(base + "/images", params={"limit": 1, "offset": n}).json() for n in range(2)]
    assert all(page["total"] == 2 and len(page["items"]) == 1 for page in pages)
    assert {row["id"]: row["class_ids"] for page in pages for row in page["items"]} == {
        img["id"]: sorted([first["id"], second["id"]]), empty["id"]: [],
    }
    boxes = [{**boxes[0], "ignore": True}, boxes[-1]]
    assert client.put(url, json={"annotations": boxes, "expected_version": 1}).status_code == 200
    row = next(r for r in client.get(base + "/images").json()["items"] if r["id"] == img["id"])
    assert row["class_ids"] == [second["id"]]


def test_blind_review_hides_auto_annotations_and_capsule_rois(client):
    ds, cls, img, _ = setup_image(client)
    images_url = f"/api/datasets/{ds['id']}/images"
    url = f"{images_url}/{img['id']}"
    boxes = [
        {
            "id": source,
            "source": source,
            "type": "obb",
            "kind": "foreign",
            "class_id": cls["id"],
            "obb": {"cx": cx, "cy": 50, "width": 20, "height": 10, "angle": 0},
        }
        for source, cx in (("auto", 25), ("manual", 50), ("imported", 75))
    ]
    saved = client.put(url + "/annotations", json={"annotations": boxes, "expected_version": 0})
    assert saved.status_code == 200, saved.text

    for version, blind_mode in ((1, True), (3, False)):
        review = client.patch(
            url + "/review",
            json={"expected_version": version, "review": {"blind_mode": blind_mode}},
        )
        assert review.status_code == 200, review.text
        annotations = client.get(url + "/annotations")
        assert annotations.status_code == 200, annotations.text
        expected = {"manual", "imported"} if blind_mode else {"auto", "manual", "imported"}
        assert {row["id"] for row in annotations.json()} == expected
        history = client.get(url + "/history").json()
        for revision in history:
            assert {row["id"] for row in revision["snapshot"]["annotations"]} == expected
        for rois in (
            review.json()["rois"],
            client.get(url + "/review").json()["rois"],
            client.get(images_url).json()["items"][0]["rois"],
        ):
            assert {roi["id"] for roi in rois} == {f"roi_{annotation_id}" for annotation_id in expected}
        if blind_mode:
            saved = client.put(
                url + "/annotations",
                json={"annotations": annotations.json(), "expected_version": version + 1},
            )
            assert saved.status_code == 200, saved.text
            assert {row["id"] for row in saved.json()} == expected


def test_negative_and_review_flag_types(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    assert client.patch(url+"/review",json={"expected_version":0,"review":{"foreign_reviewed":"false"}}).status_code==422
    r=client.patch(url+"/review",json={"expected_version":0,"review":{"foreign_reviewed":True,"negative":True}})
    assert r.status_code==200,r.text
    image=client.get(f"/api/datasets/{ds['id']}/images").json()["items"][0]
    assert image["status"]=="negative"
    out=client.get(f"/api/datasets/{ds['id']}/export/yolo");assert out.status_code==200,out.text
    with zipfile.ZipFile(io.BytesIO(out.content)) as z:
        label=next(x for x in z.namelist() if x.startswith("labels/"))
        assert z.read(label)==b""


def test_duplicate_upload_and_shared_asset_delete(client):
    ds,cls,img,content=setup_image(client)
    r=client.post(f"/api/datasets/{ds['id']}/images/upload",files=[("files",("renamed.png",content,"image/png"))]);assert r.status_code==201,r.text
    assert client.get(f"/api/datasets/{ds['id']}/images").json()["total"]==1
    ds2=client.post("/api/datasets",json={"name":"second","task_type":"obb"}).json()
    img2=client.post(f"/api/datasets/{ds2['id']}/images/upload",files=[("files",("a.png",content,"image/png"))]).json()["items"][0]
    assert client.delete(f"/api/datasets/{ds['id']}/images/{img['id']}").status_code==204
    assert client.get(img2["file_url"]).status_code==200


def test_class_edit_keeps_index_geometry_and_drawing_group(client):
    ds, cls, img, _ = setup_image(client)
    base = f"/api/datasets/{ds['id']}"
    class_url = f"{base}/classes/{cls['id']}"
    image_url = f"{base}/images/{img['id']}/annotations"
    another = client.post(f"{base}/classes", json={"name": "coal"}).json()
    shape = {"type": "obb", "class_id": cls["id"], "kind": "foreign",
             "obb": {"cx": 50, "cy": 50, "width": 20, "height": 10, "angle": 15}}
    result = client.put(image_url, json={"annotations": [shape], "expected_version": 0,
                                        "review": {"foreign_reviewed": True}})
    assert result.status_code == 200
    saved = result.json()[0]
    assert client.put(class_url, json={"name": another["name"], "color": "#345678"}).status_code == 409
    assert client.put(class_url, json={"name": "锚杆", "color": "green"}).status_code == 422

    result = client.put(class_url, json={"name": " 锚杆 ", "color": "#345678"})
    assert result.status_code == 200, result.text
    edited, = [c for c in client.get(f"{base}/classes").json() if c["id"] == cls["id"]]
    assert edited["name"] == "锚杆" and edited["color"] == "#345678"
    assert edited["class_index"] == cls["class_index"] and edited["default_kind"] == "foreign"
    annotation, = client.get(image_url).json()
    assert annotation["label"] == "锚杆" and annotation["color"] == "#345678"
    assert all(annotation[key] == saved[key] for key in ("id", "class_id", "class_index", "kind", "obb"))
    other = client.post("/api/datasets", json={"name": "另一个数据集", "task_type": "obb"}).json()
    assert client.put(f"/api/datasets/{other['id']}/classes/{cls['id']}",
                      json={"name": "不应修改", "color": "#345678"}).status_code == 404
    export = client.get(f"{base}/export/yolo?scope=foreign")
    assert export.status_code == 200, export.text
    with zipfile.ZipFile(io.BytesIO(export.content)) as archive:
        assert "锚杆" in archive.read("data.yaml").decode()


def test_dataset_deletion_requires_matching_name_and_keeps_shared_images(client):
    ds, cls, img, content = setup_image(client)
    other = client.post("/api/datasets", json={"name": "另一个数据集", "task_type": "obb"}).json()
    other_image = client.post(f"/api/datasets/{other['id']}/images/upload", files=[("files", ("shared.png", content, "image/png"))]).json()["items"][0]
    url = f"/api/datasets/{ds['id']}"
    annotation = {"type": "obb", "class_id": cls["id"], "kind": "foreign",
                  "obb": {"cx": 50, "cy": 50, "width": 20, "height": 10, "angle": 0}}
    saved = client.put(f"{url}/images/{img['id']}/annotations", json={"expected_version": 0, "annotations": [annotation]})
    assert saved.status_code == 200, saved.text
    assert client.delete(url).status_code == 422
    mismatch = client.request("DELETE", url, json={"name": other["name"]})
    assert mismatch.status_code == 422
    assert mismatch.json()["error"]["code"] == "dataset_delete_confirmation"
    assert client.get(url).status_code == 200
    assert client.get(img["file_url"]).status_code == 200

    removed = client.request("DELETE", url, json={"name": ds["name"]})
    assert removed.status_code == 204, removed.text
    assert client.get(url).status_code == 404
    assert client.get(other_image["file_url"]).content == content
    with client.app.state.database.session_factory() as session:
        assert session.get(ImageItem, img["id"]) is None
        assert session.get(Annotation, saved.json()[0]["id"]) is None
        assert session.get(ClassLabel, cls["id"]) is None
        assert session.scalar(select(AnnotationRevision).where(AnnotationRevision.image_id == img["id"])) is None


def test_unreviewed_exports_rejected_and_project_keeps_drafts(client):
    ds,_,_,_=setup_image(client)
    assert client.get(f"/api/datasets/{ds['id']}/export/yolo?scope=obb").status_code==422
    assert client.get(f"/api/datasets/{ds['id']}/export/project").status_code==200


def test_local_export_writes_zip_and_returns_only_the_saved_path(client, tmp_path):
    ds, _, img, _ = setup_image(client)
    directory = tmp_path / "本机导出"
    directory.mkdir()
    url = f"http://localhost/api/datasets/{ds['id']}/export/local"
    payload = {"directory": str(directory), "scope": "foreign", "class_mode": "merged_foreign"}
    unreviewed = client.post(url, json=payload)
    assert unreviewed.status_code == 422
    assert unreviewed.json()["error"]["code"] == "no_reviewed_export"
    assert list(directory.iterdir()) == []

    review_url = f"/api/datasets/{ds['id']}/images/{img['id']}/review"
    assert client.patch(review_url, json={"expected_version": 0, "review": {"foreign_reviewed": True, "negative": True}}).status_code == 200
    result = client.post(url, json=payload, headers={"Origin": "http://localhost"})
    assert result.status_code == 201, result.text
    assert "content-disposition" not in result.headers
    path = Path(result.json()["path"])
    assert path.parent == directory.resolve()
    assert list(directory.iterdir()) == [path]
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert any(name.startswith("images/train/") for name in archive.namelist())
        assert json.loads(archive.read("review/summary.json"))["class_mode"] == "merged_foreign"

    second = client.post(url, json=payload).json()["path"]
    assert Path(second).is_file() and second != str(path) and path.is_file()
    for invalid_directory in ("relative-export", str(directory / "missing"), str(path)):
        rejected = client.post(url, json={**payload, "directory": invalid_directory})
        assert rejected.status_code == 422
    untrusted = client.post(url, json=payload, headers={"Origin": "https://untrusted.example"})
    assert untrusted.status_code == 422
    assert untrusted.json()["error"]["code"] == "local_export_origin"
    assert len(list(directory.iterdir())) == 2


def test_foreign_change_invalidates_roi_and_cleans_legacy_keys(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    ann={"type":"obb","class_id":cls["id"],"kind":"foreign","obb":{"cx":50,"cy":50,"width":20,"height":10,"angle":0}}
    saved=client.put(url+"/annotations",json={"expected_version":0,"annotations":[ann],"review":{"foreign_reviewed":True,"legacy_material_reviewed":True}}).json()
    client.patch(url+"/review",json={"expected_version":1,"review":{"roi_reviewed":True}})
    saved[0]["ignore"]=True
    assert client.put(url+"/annotations",json={"expected_version":2,"annotations":saved}).status_code==200
    review=client.get(url+"/review").json()["review"]
    assert not review["roi_reviewed"] and review["label_state"]=="pending_foreign"
    assert "legacy_material_reviewed" not in review and "roi_review_basis" not in review


def test_split_guards_cover_single_bulk_auto(client):
    ds,cls,img,_=setup_image(client)
    with client.app.state.database.session_factory() as session:
        image=session.get(ImageItem,img["id"])
        image.split="unassigned";image.source_group_id="held_out_day"
        image.review={"reserved_group_split":"test"}
        session.commit()
    url=f"/api/datasets/{ds['id']}"
    assert client.patch(url+f"/images/{img['id']}",json={"split":"train"}).status_code==422
    assert client.post(url+"/images/bulk-split",json={"image_ids":[img["id"]],"split":"val"}).status_code==422
    r=client.post(url+"/images/auto-split",json={"train_ratio":1,"val_ratio":0,"test_ratio":0})
    assert r.status_code==200,r.text
    assert client.get(url+"/images").json()["items"][0]["split"]=="test"


def test_segment_export_area_and_clipped_obb_not_segmentation(client):
    ds,cls,img,_=setup_image(client,"segment");base=f"/api/datasets/{ds['id']}";url=base+f"/images/{img['id']}"
    anns=[{"type":"polygon","class_id":cls["id"],"kind":"material","polygon":[[10,10],[40,10],[10,40]]},
          {"type":"polygon","class_id":cls["id"],"kind":"foreign","polygon":[[0,0],[20,0],[20,15],[0,10]],"attributes":{"original_type":"obb","segmentation_ground_truth":False,"original_points":[[0,0],[20,0],[20,15],[0,10]]}}]
    r=client.put(url+"/annotations",json={"expected_version":0,"annotations":anns,"review":{"foreign_reviewed":True}});assert r.status_code==200,r.text
    assert client.patch(url+"/review",json={"expected_version":1,"review":{"segmentation_reviewed":True,"roi_reviewed":True}}).status_code==200
    r=client.get(base+"/export/coco");assert r.status_code==200,r.text
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        coco=json.loads(z.read("annotations.json"))
        assert len(coco["annotations"])==1
        assert coco["annotations"][0]["area"]==450
    assert client.get(base+"/export/yolo?scope=foreign").status_code==422


def test_yolo_clipped_quad_import_preserves_geometry(client):
    image=io.BytesIO();Image.new("RGB",(100,100)).save(image,format="PNG")
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,"w") as z:
        z.writestr("data.yaml","names: [foreign]\n")
        z.writestr("images/train/a.png",image.getvalue())
        z.writestr("labels/train/a.txt","0 0 0 0.2 0 0.2 0.15 0 0.1\n")
    r=client.post("/api/datasets/import/yolo",data={"name":"clipped","task_type":"obb","protocol":"coarse"},files={"file":("a.zip",archive.getvalue(),"application/zip")})
    assert r.status_code==201,r.text
    ds=r.json()["dataset"];assert ds["protocol"]=="coarse"
    img=client.get(f"/api/datasets/{ds['id']}/images").json()["items"][0]
    ann=client.get(f"/api/datasets/{ds['id']}/images/{img['id']}/annotations").json()[0]
    assert ann["type"]=="polygon" and ann["kind"]=="foreign"
    assert ann["attributes"]["segmentation_ground_truth"] is False
    assert ann["polygon"]==[[0,0],[20,0],[20,15],[0,10]]


def test_double_review_preserves_primary_and_records_iou(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    ann={"type":"obb","class_id":cls["id"],"kind":"foreign","obb":{"cx":50,"cy":50,"width":20,"height":10,"angle":0}}
    saved=client.put(url+"/annotations",json={"expected_version":0,"annotations":[ann],"review":{"foreign_reviewed":True,"reviewer":"first"}}).json()
    assert client.post(url+"/double-review",json={"expected_version":1,"reviewer":"first","annotations":saved}).status_code==422
    independent=json.loads(json.dumps(saved));independent[0]["obb"]["cx"]=80
    r=client.post(url+"/double-review",json={"expected_version":1,"reviewer":"second","annotations":independent})
    assert r.status_code==200,r.text
    assert not r.json()["result"]["passed"] and r.json()["result"]["diffs"][0]["iou"]==0
    assert client.get(url+"/annotations").json()[0]["obb"]["cx"]==50
    assert len(r.json()["review"]["double_review"])==1
    r=client.post(url+"/double-review",json={"expected_version":2,"reviewer":"third","annotations":saved})
    assert r.json()["result"]["passed"]


def test_checksum_blocks_reupload_to_another_split(client):
    ds,_,img,content=setup_image(client)
    ds2=client.post("/api/datasets",json={"name":"test","task_type":"obb"}).json()
    r=client.post(f"/api/datasets/{ds2['id']}/images/upload",data={"split":"test"},files=[("files",("copy.png",content,"image/png"))])
    assert r.status_code==422 and r.json()["error"]["code"]=="image_split_leakage"
    assert client.get(img["file_url"]).status_code==200


def test_roi_export_excludes_outside_material_and_gates_segmentation(client):
    ds,cls,img,_=setup_image(client)
    url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    # Large canvas so the 200px minimum radius leaves an unsupervised outer region.
    with client.app.state.database.session_factory() as session:
        image=session.get(ImageItem,img["id"]);image.width=1000;image.height=1000;session.commit()
    annotations=[{"type":"obb","kind":"foreign","class_id":cls["id"],"obb":{"cx":100,"cy":100,"width":20,"height":10,"angle":0}},
                 {"type":"obb","kind":"material","class_id":cls["id"],"obb":{"cx":800,"cy":800,"width":20,"height":10,"angle":0}}]
    assert client.put(url+"/annotations",json={"expected_version":0,"annotations":annotations,"review":{"foreign_reviewed":True}}).status_code==200
    client.patch(url+"/review",json={"expected_version":1,"review":{"segmentation_reviewed":True}})
    assert client.get(f"/api/datasets/{ds['id']}/export/yolo?scope=segment").status_code==422
    client.patch(url+"/review",json={"expected_version":2,"review":{"roi_reviewed":True}})
    r=client.get(f"/api/datasets/{ds['id']}/export/yolo?scope=obb");assert r.status_code==200,r.text
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        labels=z.read(next(x for x in z.namelist() if x.startswith("labels/"))).decode().splitlines()
        assert len(labels)==1


def test_import_protocol_validation_and_shared_storage(client):
    archive=io.BytesIO();image=io.BytesIO();Image.new("RGB",(100,100)).save(image,format="PNG")
    with zipfile.ZipFile(archive,"w") as z:
        z.writestr("data.yaml","names: [foreign]\n");z.writestr("images/train/a.png",image.getvalue())
    invalid=client.post("/api/datasets/import/yolo",data={"name":"x","task_type":"obb","protocol":"invalid"},files={"file":("a.zip",archive.getvalue(),"application/zip")})
    assert invalid.status_code==422
    for name in ["one","two"]:
        r=client.post("/api/datasets/import/yolo",data={"name":name,"task_type":"obb","protocol":"claw_capsule_v2"},files={"file":("a.zip",archive.getvalue(),"application/zip")})
        assert r.status_code==201,r.text
        assert r.json()["dataset"]["protocol"]=="claw_capsule_v2"
    with client.app.state.database.session_factory() as session:
        rows=list(session.scalars(select(ImageItem)))
        assert len(rows)==2 and rows[0].storage_name==rows[1].storage_name and rows[0].storage_name.startswith("@asset/")


def test_clipped_polygon_is_preserved_by_ordinary_save_and_edit_rejected(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    points=[[0,0],[20,0],[20,15],[0,10]]
    ann=seed_reference(client,ds,img,{"id":"legacy-quad","type":"polygon","kind":"foreign","class_id":cls["id"],"polygon":points,"attributes":{"original_type":"obb","original_points":points,"segmentation_ground_truth":False}})
    r=client.put(url+"/annotations",json={"expected_version":0,"annotations":[ann],"review":{"foreign_reviewed":True}});assert r.status_code==200,r.text
    exported=client.get(f"/api/datasets/{ds['id']}/export/yolo?scope=foreign")
    with zipfile.ZipFile(io.BytesIO(exported.content)) as z:
        row=z.read(next(x for x in z.namelist() if x.startswith("labels/"))).decode().split()
        assert list(map(float,row[1:]))==[0,0,.2,0,.2,.15,0,.1]
    ann["polygon"]=[[x+5,y] for x,y in points]
    assert client.put(url+"/annotations",json={"expected_version":1,"annotations":[ann]}).status_code==422
    assert client.get(url+"/annotations").json()[0]["polygon"]==points
    assert client.put(url+"/annotations",json={"expected_version":1,"annotations":[]}).status_code==422


def test_new_material_ignore_threshold_and_square_angle_metadata(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    ann={"type":"obb","kind":"material","class_id":cls["id"],"visible_fraction":.2,"obb":{"cx":50,"cy":50,"width":8,"height":7,"angle":30}}
    r=client.put(url+"/annotations",json={"expected_version":0,"annotations":[ann]})
    assert r.status_code==200,r.text
    a=r.json()[0]
    assert a["ignore"] and a["attributes"]["ignore_reason"]=="visible_fraction_below_30_percent"
    assert not a["attributes"]["angle_valid"] and a["attributes"]["canonical_angle"]==0
    assert a["obb"]["angle"]==30


def test_segment_reclassifies_guide_from_contour_only(client):
    ds, cls, img, _ = setup_image(client, "segment")
    root = f"/api/datasets/{ds['id']}"
    url = f"{root}/images/{img['id']}/annotations"
    rod = client.post(root + "/classes", json={"name": "rockbolt"}).json()
    material = client.post(root + "/classes", json={"name": "surrounding_material"}).json()
    guide = seed_reference(client, ds, img, {
        "id": "guide", "instance_id": "one", "type": "obb", "kind": "foreign", "class_id": cls["id"],
        "obb": {"cx": 50, "cy": 50, "width": 50, "height": 10, "angle": 0},
        "attributes": {"sam3_guide": True, "source_annotation_id": "original", "segmentation_ground_truth": False},
    })
    contour = {"id": "p", "instance_id": "one", "type": "polygon", "kind": "foreign", "class_id": cls["id"],
               "polygon": [[25,45],[75,45],[74,55],[26,55]], "attributes": {"sam3_guide_id": "guide"}}

    def save(version, *items):
        return client.put(url, json={"annotations": items, "expected_version": version})

    assert save(0, guide, contour).status_code == 200
    for version, target, kind in [(1, rod, "foreign"), (2, material, "material")]:
        saved = {a["type"]: a for a in client.get(url).json()}
        changed = dict(saved["polygon"], class_id=target["id"], kind=kind)
        response = save(version, changed, saved["obb"])
        assert response.status_code == 200, response.text
        assert response.json() == client.get(url).json()
        for a in response.json():
            assert (a["class_id"], a["kind"], a["label"]) == (target["id"], kind, target["name"])
            if a["type"] == "obb":
                assert a["obb"] == guide["obb"] and a["attributes"] == guide["attributes"]
        assert save(version, changed, saved["obb"]).status_code == 409

    saved = {a["type"]: a for a in client.get(url).json()}
    box, poly = saved["obb"], saved["polygon"]
    assert save(3, poly).status_code == 422
    assert save(3, dict(box, obb=dict(box["obb"], cx=51)), poly).status_code == 422
    assert save(3, dict(box, class_id=cls["id"]), poly).status_code == 422
    assert save(3, box, poly, dict(poly, id="p2", class_id=cls["id"])).status_code == 422
    assert {a["type"]: a for a in client.get(url).json()} == saved


def test_segment_link_review_and_unlink(client):
    ds, cls, img, _ = setup_image(client, "segment")
    root = f"/api/datasets/{ds['id']}"
    url = f"{root}/images/{img['id']}"
    parts = [
        dict(id=name, instance_id=name, type="polygon", class_id=cls["id"], kind="foreign",
             polygon=[[x, 45], [x+20, 45], [x+20, 55], [x, 55]], occluded=True)
        for name, x in (("left", 5), ("right", 75))
    ]

    def save(version, annotations):
        response = client.put(url+"/annotations", json={
            "annotations": annotations, "expected_version": version, "review": {"reviewer": "primary"},
        })
        assert response.status_code == 200, response.text
        return response.json()

    before = save(0, parts)
    assert len(client.get(url+"/review").json()["rois"]) == 2
    assert client.patch(url+"/review", json={"expected_version": 1, "review": {"segmentation_reviewed": True}}).status_code == 200
    linked = save(2, [dict(a, instance_id="left") for a in before])
    assert {a["id"]:a["polygon"] for a in linked} == {a["id"]:a["polygon"] for a in before}
    check = client.get(url+"/review").json()
    assert not check["review"]["segmentation_reviewed"]
    roi, = check["rois"]
    assert roi["cx"] == pytest.approx(50) and roi["cy"] == pytest.approx(50)
    assert roi["instance_id"] == "left"
    report = client.get(root+"/quality/report").json()
    assert report["summary"]["annotation_count"] == report["class_distribution"][0]["count"] == 1
    response = client.post(url+"/double-review", json={
        "expected_version": 3, "reviewer": "second", "annotations": linked[:1],
    })
    result = response.json()["result"]
    assert not result["passed"] and result["diffs"][0]["iou"] == pytest.approx(.5)
    assert save(4, before)
    assert len(client.get(url+"/review").json()["rois"]) == 2


def test_segment_material_minimum_uses_both_fragments(client):
    ds, cls, img, _ = setup_image(client, "segment")
    url = f"/api/datasets/{ds['id']}/images/{img['id']}/annotations"
    parts = [dict(id=str(x), instance_id="particle", type="polygon", class_id=cls["id"], kind="material",
                  polygon=[[x, 20], [x+12, 20], [x+12, 30], [x, 30]]) for x in (10, 44)]
    saved = client.put(url, json={"expected_version":0,"annotations":parts}).json()
    assert len(saved)==2 and not any(a["ignore"] for a in saved)
    separated = [dict(a,instance_id=a["id"]) for a in saved]
    assert all(a["ignore"] for a in client.put(url, json={"expected_version":1,"annotations":separated}).json())


def test_same_instance_cannot_have_conflicting_semantics(client):
    ds,cls,img,_=setup_image(client)
    cls2=client.post(f"/api/datasets/{ds['id']}/classes",json={"name":"material"}).json()
    annotations=[{"instance_id":"one","type":"obb","kind":"foreign","class_id":cls["id"],"obb":{"cx":50,"cy":50,"width":20,"height":10,"angle":0}},
                 {"instance_id":"one","type":"obb","kind":"material","class_id":cls2["id"],"obb":{"cx":50,"cy":50,"width":20,"height":10,"angle":0}}]
    r=client.put(f"/api/datasets/{ds['id']}/images/{img['id']}/annotations",json={"annotations":annotations,"expected_version":0})
    assert r.status_code==422 and r.json()["error"]["code"]=="instance_semantic_conflict"


def test_roi_prefers_obb_over_different_polygon_for_same_instance(client):
    ds,cls,img,_=setup_image(client)
    url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    annotations=[{"id":"a-polygon","instance_id":"one","type":"polygon","kind":"foreign","class_id":cls["id"],"polygon":[[60,60],[70,60],[70,70],[60,70]]},
                 {"id":"z-obb","instance_id":"one","type":"obb","kind":"foreign","class_id":cls["id"],"obb":{"cx":50,"cy":50,"width":90,"height":20,"angle":0}}]
    annotations[0]=seed_reference(client,ds,img,annotations[0])
    r=client.put(url+"/annotations",json={"annotations":annotations,"expected_version":0})
    assert r.status_code==200,r.text
    rois=client.get(url+"/review").json()["rois"]
    assert len(rois)==1 and rois[0]["id"]=="roi_z-obb"
    assert rois[0]["shape"]=="capsule" and rois[0]["cx"]==50 and rois[0]["cy"]==50


def test_task_type_rejects_new_cross_family_even_with_fake_legacy_attributes(client):
    ds,cls,img,_=setup_image(client)
    url=f"/api/datasets/{ds['id']}/images/{img['id']}/annotations"
    polygon={"type":"polygon","class_id":cls["id"],"polygon":[[10,10],[30,10],[30,30],[10,30]],"attributes":{"original_type":"obb","clipped_quadrilateral":True}}
    assert client.put(url,json={"annotations":[polygon],"expected_version":0}).status_code==422
    ds,cls,img,_=setup_image(client,"segment")
    obb={"type":"obb","class_id":cls["id"],"obb":{"cx":50,"cy":50,"width":20,"height":10,"angle":0}}
    assert client.put(f"/api/datasets/{ds['id']}/images/{img['id']}/annotations",json={"annotations":[obb],"expected_version":0}).status_code==422


def test_explicit_clip_rebuild_requires_original_polygon_provenance(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    points=[[0,0],[20,0],[20,15],[0,10]]
    ann=seed_reference(client,ds,img,{"id":"clip","type":"polygon","kind":"foreign","class_id":cls["id"],"polygon":points,"attributes":{"original_type":"obb","original_points":points,"segmentation_ground_truth":False}})
    rebuilt={**ann,"type":"obb","polygon":None,"obb":{"cx":10,"cy":7.5,"width":20,"height":15,"angle":0}}
    assert client.put(url+"/annotations",json={"expected_version":0,"annotations":[rebuilt]}).status_code==422
    rebuilt["attributes"]={**ann["attributes"],"original_polygon":points,"reconstructed_from":"clipped_obb","clipped_quadrilateral":False}
    r=client.put(url+"/annotations",json={"expected_version":0,"annotations":[rebuilt]})
    assert r.status_code==200,r.text
    assert r.json()[0]["attributes"]["original_polygon"]==points
    assert r.json()[0]["type"]=="obb"


def test_legacy_clip_class_can_be_corrected_without_geometry_changes(client):
    ds,cls,img,_=setup_image(client);url=f"/api/datasets/{ds['id']}/images/{img['id']}"
    cls2=client.post(f"/api/datasets/{ds['id']}/classes",json={"name":"rockbolt"}).json()
    points=[[0,0],[20,0],[20,15],[0,10]]
    ann=seed_reference(client,ds,img,{"id":"clip","type":"polygon","kind":"foreign","class_id":cls["id"],"polygon":points,"attributes":{"original_type":"obb","original_points":points,"segmentation_ground_truth":False,"class_recovery":{"confirmation_pending":True}}})
    ann["class_id"]=cls2["id"]
    ann["attributes"]["class_recovery"]["confirmation_pending"]=False
    r=client.put(url+"/annotations",json={"expected_version":0,"annotations":[ann]})
    assert r.status_code==200,r.text
    assert r.json()[0]["class_id"]==cls2["id"] and r.json()[0]["polygon"]==points


def test_only_obb_and_segment_can_be_created(client):
    for task in ["detect","classify"]:
        assert client.post("/api/datasets",json={"name":"invalid","task_type":task}).status_code==422


def test_yolo_import_rejects_declared_cross_task(client):
    image=io.BytesIO();Image.new("RGB",(100,100)).save(image,format="PNG")
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,"w") as z:
        z.writestr("data.yaml","task: segment\nnames: [coal]\n")
        z.writestr("images/train/a.png",image.getvalue())
        z.writestr("labels/train/a.txt","0 .1 .1 .3 .1 .3 .3 .1 .3\n")
    r=client.post("/api/datasets/import/yolo",data={"name":"wrong","task_type":"obb"},files={"file":("a.zip",archive.getvalue(),"application/zip")})
    assert r.status_code==422 and r.json()["error"]["code"]=="import_task_mismatch"
