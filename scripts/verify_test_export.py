"""Export the fixed T724 set from a read-only DB and compare it with its source ZIP."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import zipfile
from collections import Counter

import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.core.storage import Storage
from app.dataset.exchange.task_export import export_task


def main():
    workspace=Path(__file__).resolve().parents[2]
    database=workspace/"label/.local/labels.db"
    engine=create_engine("sqlite://",creator=lambda:sqlite3.connect(database.as_uri()+"?mode=ro",uri=True))
    storage=Storage(workspace/"dataset",workspace/"dataset")
    storage.exports_dir=workspace/"label/.local/qa_exports"
    with Session(engine) as session:
        output=export_task(session,storage,"t724_test",scope="foreign",class_mode="merged_foreign")
        detailed=export_task(session,storage,"t724_test",scope="foreign",class_mode="detailed")
    engine.dispose()
    source=Path(Path.home() / "Desktop/new_dataset/4911_T724_independent_test_foreign_YOLO_OBB.zip")
    errors=[]
    images=labels=boxes=empty=clipped=0
    maximum_error=0.0
    maximum_pixel_error=0.0
    clipped_max_error=0.0
    detailed_counts=Counter()
    with zipfile.ZipFile(output) as exported,zipfile.ZipFile(source) as original,zipfile.ZipFile(detailed) as typed:
        merged_names = yaml.safe_load(exported.read("data.yaml"))["names"]
        detailed_names = yaml.safe_load(typed.read("data.yaml"))["names"]
        if list(merged_names.values() if isinstance(merged_names, dict) else merged_names) != ["foreign"]:
            errors.append({"reason":"merged_export_not_single_foreign_class"})
        for name in exported.namelist():
            if not name.startswith("review/") or name in {"review/summary.json","review/class_mapping.json"}:continue
            frame=json.loads(exported.read(name))
            stem=Path(name).stem
            image_path=f"images/{frame['split']}/{stem}.jpg"
            label_path=f"labels/{frame['split']}/{stem}.txt"
            images+=1
            labels+=label_path in exported.namelist()
            if frame["split"]!="test":errors.append({"image":frame["file_name"],"reason":"split_not_test"})
            if hashlib.sha256(exported.read(image_path)).digest()!=hashlib.sha256(original.read("images/test/"+frame["file_name"])).digest():
                errors.append({"image":frame["file_name"],"reason":"image_hash_mismatch"})
            got=[list(map(float,line.split())) for line in exported.read(label_path).decode().splitlines() if line.strip()]
            detailed_rows=[line.split() for line in typed.read(label_path).decode().splitlines() if line.strip()]
            detailed_counts.update(detailed_names[int(row[0])] for row in detailed_rows)
            typed_points=sorted(tuple(map(float,row[1:])) for row in detailed_rows)
            if typed_points != sorted(tuple(row[1:]) for row in got):
                errors.append({"image":frame["file_name"],"reason":"class_mode_changed_geometry"})
            if typed.getinfo(image_path).CRC != exported.getinfo(image_path).CRC:
                errors.append({"image":frame["file_name"],"reason":"class_mode_changed_image"})
            expected=[list(map(float,line.split())) for line in original.read("labels/test/"+Path(frame["file_name"]).stem+".txt").decode().splitlines() if line.strip()]
            boxes+=len(got)
            empty+=not got
            for annotation in frame['annotations']:
                if annotation['attributes'].get('clipped_quadrilateral'):
                    coordinates=[v/size for point in annotation['attributes']['original_points'] for v,size in zip(point,(frame['width'],frame['height']))]
                    error=min(max(abs(a-b) for a,b in zip(line[1:],coordinates)) for line in got)
                    clipped_max_error=max(clipped_max_error,error)
                    if error>5.1e-9:errors.append({'image':frame['file_name'],'reason':'clipped_original_points_changed'})
            if len(got)!=len(expected):errors.append({"image":frame["file_name"],"reason":"box_count_mismatch"})
            for row in expected:
                match=min(got,key=lambda item:max(abs(a-b) for a,b in zip(item,row))) if got else None
                deviation=max(abs(a-b) for a,b in zip(match,row)) if match else 1
                maximum_error=max(maximum_error,deviation)
                pixel_error=max(abs(a-b)*(frame['width'] if i%2 else frame['height']) for i,(a,b) in enumerate(zip(match[1:],row[1:]),1)) if match else 1000
                maximum_pixel_error=max(maximum_pixel_error,pixel_error)
                if pixel_error>0.001:errors.append({"image":frame["file_name"],"reason":"corner_mismatch","max_pixel_error":pixel_error})
                if match is not None:got.remove(match)
            clipped+=sum(a["attributes"].get("clipped_quadrilateral",False) for a in frame["annotations"])
    if (images,labels,boxes,empty)!=(724,724,256,476):errors.append({"reason":"total_count_mismatch"})
    if len(detailed_counts) < 2:errors.append({"reason":"detailed_export_lost_subtypes"})
    report={"database_read_only":True,"source":"4911_T724_independent_test_foreign_YOLO_OBB.zip","qa_export_path":str(output),"images":images,"labels":labels,"boxes":boxes,"empty_labels":empty,"all_splits_test":not any(e["reason"]=="split_not_test" for e in errors),"original_image_bytes_verified":images,"corner_tolerance_original_pixels":0.001,"max_normalized_corner_error":maximum_error,"max_original_pixel_corner_error":maximum_pixel_error,"nonrectangular_clipped_boxes_preserved":clipped,"clipped_original_points_max_normalized_error":clipped_max_error,"errors":errors,"passed":not errors}
    report.update(detailed_export_path=str(detailed), detailed_class_counts=dict(detailed_counts))
    (workspace/"dataset/reports/export_verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report["passed"] else 1


if __name__=="__main__":raise SystemExit(main())
