"""Independent synthetic audit. Uses an isolated temporary DB and image store."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from PIL import Image
from app.core.database import Base, Database
from app.core.models import Dataset, ClassLabel, ImageItem, Annotation
from app.core.storage import Storage
from app.dataset.exchange.task_export import export_task
from app.dataset.images import _stage_image
from app.core.errors import ValidationError
from app.core.schemas import AnnotationInput
from app.dataset.annotation.service import list_annotations, replace_annotations


def labels(path):
    with zipfile.ZipFile(path) as z:
        return [line for name in z.namelist() if name.startswith("labels/") for line in z.read(name).decode().splitlines()]


def main():
    results = {}
    with tempfile.TemporaryDirectory(prefix="label-export-audit-") as tmp:
        root = Path(tmp)
        db = Database("sqlite:///" + (root / "audit.db").as_posix())
        Base.metadata.create_all(db.engine)
        storage = Storage(root, root)
        buf = io.BytesIO()
        Image.new("RGB", (1000, 1000)).save(buf, format="JPEG")
        content = buf.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        path = root / "images" / (digest + ".jpg")
        path.parent.mkdir()
        path.write_bytes(content)
        with db.session_factory() as s:
            s.add(Dataset(id="audit", name="audit", task_type="obb", protocol="plan_v1_2"))
            s.add(Dataset(id="segment", name="segment", task_type="segment", protocol="plan_v1_2"))
            s.add(Dataset(id="upload", name="upload", task_type="obb", protocol="plan_v1_2"))
            s.flush()
            s.add_all([ClassLabel(id="foreign",dataset_id="audit",class_index=0,name="foreign",color="#00ff00"),ClassLabel(id="material",dataset_id="audit",class_index=1,name="material",color="#ffff00")])
            s.add_all([ClassLabel(id="seg-foreign",dataset_id="segment",class_index=0,name="foreign",color="#00ff00"),ClassLabel(id="seg-material",dataset_id="segment",class_index=1,name="material",color="#ffff00")])
            s.flush()
            s.add(ImageItem(id="im",dataset_id="audit",file_name="audit.jpg",storage_name="@asset/"+path.name,width=1000,height=1000,split="test",source_checksum=digest,review={"foreign_reviewed":True,"roi_reviewed":True,"segmentation_reviewed":True}))
            s.add(ImageItem(id="seg-im",dataset_id="segment",file_name="audit.jpg",storage_name="@asset/"+path.name,width=1000,height=1000,split="test",source_checksum=digest,review={"foreign_reviewed":True,"roi_reviewed":True,"segmentation_reviewed":True}))
            s.flush()
            shapes = [
                ("f","f","foreign","foreign","obb",{"cx":100,"cy":100,"width":20,"height":10,"angle":0},None,{},False),
                ("f-poly","f","foreign","foreign","polygon",None,[[90,95],[110,95],[110,105],[90,105]],{},False),
                ("near","near","material","material","obb",{"cx":140,"cy":100,"width":10,"height":10,"angle":0},None,{},False),
                ("near-poly","near","material","material","polygon",None,[[135,95],[145,95],[145,105],[135,105]],{},False),
                ("far","far","material","material","polygon",None,[[795,795],[805,795],[805,805],[795,805]],{},False),
                ("clip","clip","material","material","polygon",None,[[0,100],[10,90],[20,100],[0,120]],{"original_type":"obb","original_points":[[0,100],[10,90],[20,100],[0,120]],"segmentation_ground_truth":False},False),
                ("ignore-bool","ig1","material","material","polygon",None,[[150,100],[160,100],[160,110],[150,110]],{},True),
                ("ignore-kind","ig2","material","ignore","polygon",None,[[170,100],[180,100],[180,110],[170,110]],{},False),
            ]
            for aid, iid, cid, kind, typ, obb, poly, attrs, ign in shapes:
                s.add(Annotation(id=aid,instance_id=iid,image_id="im",dataset_id="audit",class_id=cid,kind=kind,type=typ,obb=obb,polygon=poly,attributes=attrs,ignore=ign,source="manual"))
                if typ == "polygon":
                    s.add(Annotation(id="seg-"+aid,instance_id=iid,image_id="seg-im",dataset_id="segment",class_id="seg-"+cid,kind=kind,type=typ,polygon=poly,attributes=attrs,ignore=ign,source="manual"))
            s.commit()
            foreign = labels(export_task(s,storage,"audit",scope="foreign"))
            obb = labels(export_task(s,storage,"audit",scope="obb"))
            segment = labels(export_task(s,storage,"segment",scope="segment"))
            results["foreign_duplicate_representations_export_once"] = len(foreign)==1
            results["obb_material_outside_roi_excluded"] = len(obb)==3
            results["segment_material_outside_roi_excluded"] = len(segment)==2
            original = "1 0.00000000 0.10000000 0.01000000 0.09000000 0.02000000 0.10000000 0.00000000 0.12000000"
            results["clipped_original_quad_preserved_in_obb"] = original in obb
            results["clip_not_misrepresented_as_segment"] = not any("0.00000000 0.10000000 0.01000000 0.09000000" in line for line in segment)
            results["ignore_annotations_excluded"] = not any("0.15000000 0.10000000" in line or "0.17000000 0.10000000" in line for line in segment)
            image = s.get(ImageItem,"seg-im")
            image.review={"foreign_reviewed":False,"roi_reviewed":False,"segmentation_reviewed":True}
            s.commit()
            try:
                export_task(s,storage,"segment",scope="segment")
                results["segment_requires_roi_foreign_completion"] = False
            except ValidationError:
                results["segment_requires_roi_foreign_completion"] = True
            try:
                _stage_image(s,storage,"upload","uploaded.jpg",content,"train")
                results["exact_test_image_upload_cannot_enter_train"] = False
            except ValidationError:
                results["exact_test_image_upload_cannot_enter_train"] = True
            s.rollback()
            # Some older revisions already contain corrections to these compatibility quads.
            clipped = s.get(Annotation,"clip")
            clipped.polygon = [[x+5,y] for x,y in clipped.polygon]
            s.commit()
            edited=labels(export_task(s,storage,"audit",scope="obb"))
            results['edited_clipped_quad_exports_current_coordinates']="1 0.00500000 0.10000000 0.01500000 0.09000000 0.02500000 0.10000000 0.00500000 0.12000000" in edited
            conflicting=[]
            for annotation in list_annotations(s,"im"):
                raw=annotation.model_dump()
                if raw['id']=='near':raw['class_id']='foreign'
                conflicting.append(AnnotationInput.model_validate(raw))
            try:
                replace_annotations(s,"im",conflicting,expected_version=s.get(ImageItem,"im").version)
                results['same_instance_conflicting_class_rejected']=False
            except ValidationError:
                results['same_instance_conflicting_class_rejected']=True
        db.dispose()
    report={"synthetic_only":True,"production_data_modified":False,"checks":results,"passed":all(results.values())}
    output=Path(__file__).resolve().parents[2]/"dataset/reports/export_semantics_audit.json"
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
