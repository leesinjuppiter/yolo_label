"""Check the full editor API on a disposable, independent copy of the pilot data."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from collections import Counter

from fastapi.testclient import TestClient

from platform_common import HERE, PILOT, DATA, SOURCE, PORT, NEW, OLD, read, readonly, sha, dump
from serve import build_app
from export_review import export


def main():
    original_hash=sha(SOURCE)
    frozen=sha(DATA/"labels.db")
    spec=read(DATA/"source_map.json")
    expected=read(PILOT/"selection.json")
    assert frozen==spec["initial_db_sha256"], "Use a new untouched experiment for the initial checks."
    assert original_hash==spec["source_db_sha256"]
    result={"input_db":original_hash,"initial_experiment_db":frozen}
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        test=Path(td)/"copy"
        shutil.copytree(DATA,test)
        with TestClient(build_app(test,PORT),base_url=f"http://127.0.0.1:{PORT}") as client:
            def get(url):
                resp=client.get(url)
                assert resp.status_code==200,(url,resp.text[:300])
                return resp.json()
            assert 'id="root"' in client.get("/").text
            assert get("/api/health")["status"]=="ok"
            assert set(t["id"] for t in get("/api/datasets"))=={NEW,OLD}
            rois={}
            for dataset in (NEW,OLD):
                endpoint="/api/datasets/"+dataset
                assert get(endpoint+"/quality/report")
                images=get(endpoint+"/images")
                assert images["total"]==len(expected)
                count=Counter()
                for i in images["items"]:
                    short=i["id"].split(":")[-1]
                    record=spec["samples"]["chs_v3_val:"+short]
                    assert hashlib.sha256(client.get(i["file_url"]).content).hexdigest()==record["sha256"]
                    assert i["status"]==("pending_foreign" if dataset==NEW else "capsule_ready")
                    items=get(endpoint+"/images/"+i["id"]+"/annotations")
                    review=get(endpoint+"/images/"+i["id"]+"/review")
                    assert len(review["rois"])==len(i["rois"])==1
                    roi=review["rois"][0]
                    # Ignore different annotation IDs, compare geometry and instance identity.
                    roi.pop("id")
                    if dataset==NEW:
                        rois[short]=roi
                        assert all(x["source"]=="sam" for x in items if x["type"]=="polygon")
                        assert not any(i["review"][k] for k in ("foreign_reviewed","roi_reviewed","segmentation_reviewed"))
                    else:
                        assert rois[short]==roi
                    assert len({a["instance_id"] for a in items})==len(record["annotations"])
                    count.update(a["type"] for a in items)
                result[dataset]=dict(count)
            assert not read(export(test,test/"exports")/"reviewed.json")
            short=expected[0]["short"]
            old=f"/api/datasets/{OLD}/images/{OLD}:{short}"
            new=f"/api/datasets/{NEW}/images/{NEW}:{short}"
            assert client.put(old+"/annotations",json={}).status_code==403
            assert client.patch(old+"/review",json={"review":{"annotation_seconds":10}}).status_code==200
            assert get(old+"/review")["version"]==0
            assert client.post("/api/datasets",json={}).status_code==403
            assert client.patch(new+"/review",json={},headers={"origin":"http://localhost:5190"}).status_code==403
            items=get(new+"/annotations")
            rod=next(x for x in items if x["type"]=="polygon" and x["kind"]=="foreign")
            rod["polygon"][0][0]+=.1
            deleted=next(x for x in items if x["kind"]=="material")
            items.remove(deleted)
            items.append({"type":"polygon","class_id":deleted["class_id"],"kind":"material",
                          "source":"manual","polygon":[[50,50],[100,50],[100,100],[50,100]]})
            payload=dict(expected_version=0,annotations=items,review={"label_state":"capsule_ready"})
            answer=client.put(new+"/annotations",json=payload)
            assert answer.status_code==200,answer.text[:400]
            assert client.put(new+"/annotations",json=payload).status_code==409
            assert get(new+"/review")["version"]==1
            assert get(old+"/review")["version"]==0
            assert not read(export(test,test/"exports")/"reviewed.json")
            latest=get(new+"/annotations")
            confirm=dict(expected_version=1,annotations=latest,
                         review={"label_state":"capsule_ready","segmentation_reviewed":True})
            second=client.put(new+"/annotations",json=confirm)
            assert second.status_code==200,second.text[:400]
            dest=export(test,test/"exports")
            assert set(read(dest/"reviewed.json"))=={short}
            entries=next(x for x in read(dest/"changes.json") if x["short"]==short)
            result["copy_only_edit_test"]=dict(Counter(x["action"] for x in entries["edits"]))
            assert {"deleted","edited","added","unchanged"}==set(result["copy_only_edit_test"])
    assert original_hash==sha(SOURCE) and frozen==sha(DATA/"labels.db")
    result.update(image_sha_checked=len(expected)*2,paired_capsules_identical=len(rois),
                  original_and_experiment_preserved=True)
    print(json.dumps(result,ensure_ascii=False))
    return result


if __name__=="__main__":
    result=main()
    dest=HERE/"qa_api.json"
    if not dest.exists():
        dump(dest,result)
