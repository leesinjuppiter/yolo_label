"""Import the audited, content-addressed task catalog without overwriting later edits."""
import json
from pathlib import Path
from sqlalchemy import select
from app.core.models import Dataset, ClassLabel, ImageItem, Annotation
from app.dataset.service import refresh_dataset_counts


def load_catalog(session, storage, catalog_path):
    catalog_path = Path(catalog_path).resolve()
    root = storage.data_dir
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    result = []
    for spec in catalog["datasets"]:
        if session.get(Dataset,spec["id"]):
            result.append({"id":spec["id"],"skipped_existing":True})
            continue
        dataset = Dataset(id=spec["id"],name=spec["name"],description=spec.get("description"),task_type=spec["task_type"],protocol=spec["protocol"])
        session.add(dataset)
        class_ids = {}
        for index,item in enumerate(spec["classes"]):
            class_id = spec["id"]+":cls:"+str(index)
            class_ids[item["name"]] = class_id
            session.add(ClassLabel(id=class_id,dataset_id=dataset.id,class_index=index,name=item["name"],color=item["color"]))
        session.flush()
        manifest = (root / spec["manifest"]).resolve()
        if not manifest.is_relative_to(root): raise ValueError("Manifest outside dataset root")
        images, annotations = [], []
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                review = row.get("review",{})
                review["source_split"] = row.get("source_split")
                review["source_review"] = row.get("source_review",{})
                if row.get("reserved_group_split"): review["reserved_group_split"] = row["reserved_group_split"]
                if review.get("unreadable"):
                    review.update(label_state="unreadable", negative=False, roi_reviewed=False, foreign_reviewed=False, segmentation_reviewed=False)
                image_id = row["id"]
                images.append(dict(id=image_id,dataset_id=dataset.id,file_name=row["file_name"],storage_name=row["storage_name"],width=row["width"],height=row["height"],split=row["split"],source_group_id=row.get("source_group_id"),source_checksum=row["image_sha256"],review=review,version=row.get("version",0),status="unreadable" if review.get("unreadable") else "reviewed_negative" if review.get("negative") else "annotated" if row["annotations"] else "unannotated"))
                for raw in row["annotations"]:
                    annotation = {k:raw[k] for k in ["id","instance_id","kind","type","obb","polygon","source","occluded","ignore","visible_fraction","attributes"] if k in raw}
                    annotation.update(image_id=image_id,dataset_id=dataset.id,class_id=class_ids[raw["class_name"]])
                    annotations.append(annotation)
        session.bulk_insert_mappings(ImageItem,images)
        session.bulk_insert_mappings(Annotation,annotations)
        refresh_dataset_counts(session,dataset.id)
        session.commit()
        result.append({"id":dataset.id,"images":len(images),"annotations":len(annotations)})
    return result
