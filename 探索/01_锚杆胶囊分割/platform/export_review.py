"""Export only current edited polygons. Never open the production database."""
from contextlib import closing
import json

from platform_common import HERE, DATA, NEW, read, readonly, stamp, dump, sha


def export(data=DATA, base=HERE/"exports"):
    meta=read(data/"source_map.json")
    manifest=data/(NEW+".jsonl")
    if sha(manifest)!=meta["initial_sam_sha256"]:
        raise ValueError("原始草稿快照已改变，停止差异导出。")
    originals={}
    for line in manifest.read_text(encoding="utf8").splitlines():
        for item in json.loads(line)["annotations"]:
            if item["type"]=="polygon":
                originals[item["id"]]=item
    states=[]
    all_frames={}
    ready={}
    with closing(readonly(data/"labels.db")) as conn:
        conn.execute("BEGIN")
        for sid, frame in meta["samples"].items():
            short=frame["short"]
            image=NEW+":"+short
            row=conn.execute("SELECT * FROM image_items WHERE id=? AND dataset_id=?",(image,NEW)).fetchone()
            review=json.loads(row["review"])
            approved=bool(row["version"]>0 and row["status"]=="capsule_ready" and
                          review.get("foreign_reviewed") and review.get("roi_reviewed") and
                          review.get("segmentation_reviewed"))
            records=conn.execute("""SELECT a.*,c.name AS cls FROM annotations a JOIN class_labels c ON c.id=a.class_id
                 WHERE a.image_id=? AND a.dataset_id=? AND a.type='polygon' ORDER BY a.created_at,a.id""",
                 (image,NEW)).fetchall()
            links={r["linked_polygon_id"]:r for r in frame["annotations"] if r["linked_polygon_id"]}
            final=[]
            edits=[]
            for item in records:
                lid=item["id"]
                orig=links.pop(lid,None)
                aid=orig["ann_id"] if orig else "new:"+lid
                polygon=json.loads(item["polygon"])
                cls=item["cls"]
                fields=dict(polygon=polygon, kind=item["kind"], class_name=cls, ignore=bool(item["ignore"]),
                            occluded=bool(item["occluded"]), visible_fraction=item["visible_fraction"])
                if orig:
                    before=originals[lid]
                    diffs=[k for k,v in fields.items() if before.get(k)!=v]
                    action="edited" if diffs else "unchanged"
                else:
                    diffs=list(fields)
                    action="added"
                fields["class_name"]="material" if cls=="surrounding_material" else cls
                flags=([] if orig else ["new"])+(["ignored"] if item["ignore"] else [])
                final.append(dict(ann_id=aid,annotation_id=lid,flags=flags,instance_id=item["instance_id"],
                                  proposal_flags=orig["flags"] if orig else [],**fields))
                edits.append(dict(ann_id=aid,annotation_id=lid,action=action,changed_fields=diffs))
            for lid, orig in links.items():
                edits.append(dict(ann_id=orig["ann_id"],annotation_id=lid,action="deleted"))
            for orig in frame["annotations"]:
                if not orig.get("linked_polygon_id"):
                    edits.append(dict(ann_id=orig["ann_id"],annotation_id=None,action="absent_at_import"))
            states.append(dict(sample_id=sid,short=short,sha256=frame["sha256"],status=row["status"],
                           version=row["version"],review=review,exported_for_review=approved,edits=edits))
            all_frames[short]=final
            if approved:
                ready[short]=final
    dest=base/stamp()
    dump(dest/"reviewed.json",ready)
    dump(dest/"all_drafts.json",all_frames)
    dump(dest/"changes.json",states)
    print(f"已导出 {len(ready)}/{len(all_frames)} 张胶囊完成且分割轮廓已复核的图像。版本、添加与删除记录见 changes.json。")
    print(dest)
    return dest


if __name__=="__main__":
    export()
