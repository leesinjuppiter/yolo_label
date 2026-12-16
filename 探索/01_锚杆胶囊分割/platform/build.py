"""Create two local datasets using the label catalog importer. No connection writes to the source DB."""
import json
import shutil
from contextlib import closing

from platform_common import (PILOT, LABEL, HERE, DATA, ROOT, SOURCE, OLD, NEW, read, dump,
                             sha, readonly, stamp, db_url)
from app.core.database import Database
from app.core.migrations import upgrade_database
from app.core.models import ImageItem
from app.core.storage import Storage
from app.dataset.catalog import load_catalog
from app.dataset.annotation.geometry import validate_polygon


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def manifests(conn, data, frames):
    cls = conn.execute("SELECT * FROM class_labels WHERE dataset_id='chs_v3_val' ORDER BY class_index").fetchall()
    classes = [{"name": c["name"], "color": c["color"]} for c in cls]
    names = {c["id"]:c["name"] for c in cls}
    mapping, results = {}, {OLD:[], NEW:[]}
    (data / "images").mkdir()
    for frame in frames:
        short, sid = frame["short"], frame["sample_id"]
        require(sid == "chs_v3_val:"+short and sid not in mapping, sid)
        original = conn.execute("SELECT * FROM image_items WHERE id=?", (sid,)).fetchone()
        require(original["source_checksum"] == frame["sha256"], sid)
        asset = (ROOT / frame["asset"]).resolve()
        require(asset.is_relative_to((ROOT / "dataset/images").resolve()), asset)
        require(original["storage_name"] == "@asset/" + asset.name and sha(asset) == frame["sha256"], asset)
        img = data/"images"/asset.name
        shutil.copyfile(asset, img)
        require(sha(img) == frame["sha256"], img)
        gold = {a["ann_id"]:a for a in frame["annotations"]}
        source = {a["id"]:a for a in conn.execute("SELECT * FROM annotations WHERE image_id=?", (sid,))}
        pred_file = PILOT/"samples"/short/"instances.json"
        pred = read(pred_file)
        lookup = {a["ann_id"]:a for a in pred}
        require(len(lookup) == len(pred) == len(frame["keys"]) and set(lookup) == set(frame["keys"]), sid)
        record = {"sample_id":sid,"target":frame["target"],"sha256":frame["sha256"],
                  "short":short,"instances_sha256":sha(pred_file),"annotations":[]}
        mapping[sid] = record
        for ds in [OLD, NEW]:
            new = ds == NEW
            annotations = []
            for pos, aid in enumerate(frame["keys"]):
                q, db, gt = lookup[aid], source[aid], gold[aid]
                cls_name = names[db["class_id"]]
                require(gt["kind"] == db["kind"] == q["kind"], aid)
                require((cls_name == "rockbolt" if pos == 0 else cls_name == "surrounding_material"), aid)
                require(db["type"] == "obb" and not db["ignore"], aid)
                obb = json.loads(db["obb"])
                require(obb == {("angle" if k=="angle_deg" else k):v for k,v in gt["obb"].items()}, aid)
                src_instance = db["instance_id"] or aid
                fields = dict(class_name=cls_name, instance_id=src_instance, kind=db["kind"],
                              ignore=False, occluded=bool(db["occluded"]), visible_fraction=db["visible_fraction"])
                # A linked read-only rod OBB keeps the editor ROI frozen when the polygon is changed.
                if not new or pos == 0:
                    ann = dict(fields, id=("guide_" if new else "ref_")+aid,
                               source=db["source"], type="obb", obb=obb,
                               attributes={"original_ann_id":aid, "guide_only":new})
                    annotations.append(ann)
                if new:
                    points = q["polygon"]
                    row = dict(ann_id=aid, original_instance_id=src_instance, class_name=gt["class_name"],
                               kind=gt["kind"], flags=q.get("flags", []), quality=q.get("quality"),
                               mask_file=q.get("mask_file"), linked_polygon_id=None)
                    record["annotations"].append(row)
                    if not points or len(points)<3:
                        row["missing_input_polygon"]=True
                        continue
                    validate_polygon(points,frame["width"],frame["height"])
                    row["linked_polygon_id"]="seg_"+aid
                    annotations.append(dict(fields, id=row["linked_polygon_id"], type="polygon", source="sam",
                                            polygon=points, attributes={"original_ann_id":aid,
                                            "proposal_source":"SAM3", "proposal_flags":row["flags"],
                                            "predicted_quality":row["quality"]}))
            old_review=json.loads(original["review"])
            status="pending_foreign" if new else "capsule_ready"
            review=dict(label_state=status, foreign_reviewed=not new, negative=False, roi_reviewed=not new,
                        segmentation_reviewed=False, event_id=frame["event"], capture_group=frame["capture_group"],
                        blind_mode=False, annotation_seconds=0,
                        note="SAM3 草稿，须复核全部轮廓。原锚杆框为胶囊定位参照。" if new else "原有 OBB 只读参照。",
                        source_image_id=sid)
            results[ds].append(dict(id=ds+":"+short, file_name=short+"__"+original["file_name"],
                    width=frame["width"],height=frame["height"],image_sha256=frame["sha256"],
                    storage_name=original["storage_name"],split=frame["split"],source_group_id=frame["capture_group"],
                    annotations=annotations,review=review,source_split=frame["split"],
                    source_review={k:old_review[k] for k in ("label_state","foreign_reviewed","roi_reviewed") if k in old_review}))
    specs=[]
    for ds in (OLD,NEW):
        new=ds==NEW
        manifest = ds+".jsonl"
        with (data/manifest).open("x",encoding="utf-8") as out:
            for item in results[ds]:
                out.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+"\n")
        specs.append(dict(id=ds, protocol="claw_capsule_v2", classes=classes, manifest=manifest,
                       task_type="segment" if new else "obb",
                       name="探索 01 · 锚杆与煤粒 SAM3 待复核" if new else "探索 01 · 原 OBB 只读参照",
                       description="独立探索库，原锚杆旋转框固定胶囊，不计作第二根杆。" if new else "与分割集同图同标注身份，仅供参照。"))
    dump(data/"catalog.json",dict(datasets=specs))
    return mapping


def main():
    if DATA.exists():
        raise FileExistsError("探索数据已经存在，拒绝覆盖。请直接运行 start.bat。")
    frames=read(PILOT/"selection.json")
    for f in frames:
        if not (PILOT/"samples"/f["short"]/"instances.json").is_file():
            raise FileNotFoundError("样本尚未准备好 "+f["short"])
    digest=sha(SOURCE)
    require(digest==read(PILOT/"source_lock.json")["label/.local/labels.db"],"原库与采样快照不一致")
    data=HERE/("build_"+stamp())
    data.mkdir()
    with closing(readonly(SOURCE,frozen=True)) as conn:
        mapping=manifests(conn,data,frames)
    url=db_url(data/"labels.db")
    upgrade_database(LABEL/"backend",url)
    db=Database(url)
    with db.session_factory() as session:
        summary=load_catalog(session,Storage(data,data),data/"catalog.json")
        for item in session.query(ImageItem):
            item.status=item.review["label_state"]
        session.commit()
    db.dispose()
    with closing(readonly(data/"labels.db")) as conn:
        require(conn.execute("PRAGMA integrity_check").fetchone()[0]=="ok","integrity")
        require(not conn.execute("PRAGMA foreign_key_check").fetchall(),"foreign keys")
    require(sha(SOURCE)==digest,"源数据已在构建期间发生变化")
    lock=dict(source_db_sha256=digest,selection_sha256=sha(PILOT/"selection.json"),
              initial_db_sha256=sha(data/"labels.db"),summary=summary, root_images=len(frames),
              initial_sam_sha256=sha(data/(NEW+".jsonl")),samples=mapping)
    dump(data/"source_map.json",lock)
    data.rename(DATA)
    print(summary)


if __name__=="__main__":
    main()
