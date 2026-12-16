"""Task-aware exports preserve supervision boundaries and reviewed negatives."""
import json
import zipfile
import hashlib
from itertools import combinations, pairwise
from pathlib import Path
import yaml
from sqlalchemy import select
from app.core.models import Annotation, ClassLabel, ImageItem, AnnotationRevision
from app.core.errors import ValidationError
from app.core.ids import new_id
from app.dataset.service import get_dataset
from app.dataset.annotation.service import _resolve_label_state, image_rois
from app.dataset.annotation.geometry import obb_corners, enclosing_obb, polygon_area
from app.dataset.annotation.roi import MATERIAL_MIN_LONG_SIDE, RSAFE_PX, geometry_center, material_long_side, point_in_capsule
from app.core.schemas import OBB


def _union_area(polygons):
    """Integrate visible vertical spans, without counting overlapping contours twice."""
    if len(polygons) == 1:
        return polygon_area(polygons[0])
    # At vertex x positions the active set of edges changes. Inside each strip
    # their vertical order changes only at intersections between different parts.
    events = {}
    for part, points in enumerate(polygons):
        for i, (x0, y0) in enumerate(points):
            x1, y1 = points[i - 1]
            if x0 == x1:
                continue
            slope = (y1 - y0) / (x1 - x0)
            key = (part, i)
            events.setdefault(min(x0, x1), {})[key] = (part, slope, y0 - slope * x0)
            events.setdefault(max(x0, x1), {})[key] = None
    area, active = 0.0, {}
    for left, right in pairwise(sorted(events)):
        for key, edge in events[left].items():
            if edge is None:
                active.pop(key)
            else:
                active[key] = edge
        cuts = {left, right}
        for (p, m, b), (q, n, c) in combinations(active.values(), 2):
            if p != q and m != n:
                x = (c - b) / (m - n)
                if left < x < right:
                    cuts.add(x)
        for start, end in pairwise(sorted(cuts)):
            # Union span is linear in x here, so its midpoint gives exact area.
            mid = (start + end) / 2
            inside, previous = set(), 0.0
            for y, part in sorted((m * mid + b, p) for p, m, b in active.values()):
                if inside:
                    area += (end - start) * (y - previous)
                inside.symmetric_difference_update({part})
                previous = y
    return area


def _segment_instances(annotations, rois):
    groups = {}
    for ann in annotations:
        if ann.type != "polygon" or not ann.polygon or ann.ignore or ann.kind == "ignore":
            continue
        if ann.attributes.get("segmentation_ground_truth") is False:
            continue
        if ann.visible_fraction is not None and ann.visible_fraction < .3:
            continue
        groups.setdefault(ann.instance_id or ann.id, []).append(ann)
    for parts in groups.values():
        first = parts[0]
        if first.kind == "material":
            if len(parts) > 1:
                box = enclosing_obb([p for a in parts for p in a.polygon])
                long_side, center = max(box["width"], box["height"]), (box["cx"], box["cy"])
            else:
                long_side = material_long_side(first)
                center = (first.obb["cx"], first.obb["cy"]) if first.obb else geometry_center(first.polygon)
            if long_side is not None and long_side < MATERIAL_MIN_LONG_SIDE:
                continue
            if not any(point_in_capsule(*center, roi) for roi in rois):
                continue
        yield parts


def export_task(session, storage, dataset_id, *, format="yolo", scope="foreign", class_mode="detailed", output: Path | None = None):
    dataset = get_dataset(session,dataset_id)
    if scope not in {"foreign","obb","segment","archive"}: raise ValidationError("export_scope","请选择 foreign、obb、segment 或 archive。")
    if class_mode not in {"detailed","merged_foreign"}:raise ValidationError("export_class_mode","类别模式须为 detailed 或 merged_foreign。")
    if format not in {"yolo","coco"}:raise ValidationError("export_format","不支持的导出格式。")
    if scope in {"foreign","obb"} and dataset.task_type!="obb":raise ValidationError("export_task_mismatch","OBB 导出仅适用于旋转框数据集。")
    if scope=="segment" and dataset.task_type!="segment":raise ValidationError("export_task_mismatch","分割导出仅适用于实例分割数据集。")
    if format=="coco" and scope not in {"segment","archive"}:raise ValidationError("coco_scope","COCO 导出需要分割任务。")
    classes = list(session.scalars(select(ClassLabel).where(ClassLabel.dataset_id==dataset_id).order_by(ClassLabel.class_index)))
    images = list(session.scalars(select(ImageItem).where(ImageItem.dataset_id==dataset_id).order_by(ImageItem.id)))
    all_ann = list(session.scalars(select(Annotation).where(Annotation.dataset_id==dataset_id).order_by(Annotation.id)))
    effective_mode="detailed" if scope=="archive" else class_mode
    names=[c.name for c in classes] if effective_mode=="detailed" else ["foreign"]+([] if scope=="foreign" else [c.name for c in classes if any(a.class_id==c.id and a.kind!="foreign" and a.kind!="ignore" for a in all_ann)])
    names=list(dict.fromkeys(names))
    class_map={c.id:names.index(c.name) for c in classes if c.name in names}
    def class_index(annotation):
        return 0 if effective_mode=="merged_foreign" and annotation.kind=="foreign" else class_map[annotation.class_id]
    mapping={"requested_mode":class_mode,"effective_mode":effective_mode,"names":names,
             "foreign_rule":"kind=foreign -> foreign" if effective_mode=="merged_foreign" else "preserve concrete class",
             "source_classes":[{"id":c.id,"name":c.name,"color":c.color,"source_index":c.class_index} for c in classes],
             "annotation_mapping":[]}
    for cid,kind in sorted({(a.class_id,a.kind) for a in all_ann}):
        index=0 if effective_mode=="merged_foreign" and kind=="foreign" else class_map.get(cid)
        if kind=="ignore" or scope=="foreign" and kind!="foreign":index=None
        mapping["annotation_mapping"].append({"source_class_id":cid,"kind":kind,"output_index":index,"output_name":names[index] if index is not None else None})
    by_image = {}
    for ann in all_ann: by_image.setdefault(ann.image_id,[]).append(ann)
    selected=[]
    state_counts={}
    for image in images:
        r=image.review or {}
        state=_resolve_label_state(r,None,image.status)
        state_counts[state]=state_counts.get(state,0)+1
        if scope=="archive": selected.append((image,state));continue
        if image.split=="unassigned":continue
        if scope=="foreign":
            ready = state in {"negative","pending_capsule","capsule_ready"}
        elif scope=="segment":
            ready = state=="capsule_ready" and bool(r.get("segmentation_reviewed"))
        else:
            ready = state in {"negative","capsule_ready"}
        if ready:selected.append((image,state))
    if not selected:raise ValidationError("no_reviewed_export","没有符合所选任务复核要求的样本，请先完成标注与复核。完整项目归档可保留全部草稿。")
    # Validate before opening the ZIP. A YOLO row cannot encode disconnected
    # polygons as one instance, and separate rows would change the ground truth.
    segments, segment_rois = {}, {}
    multipart = False
    if scope == "segment":
        for image, _ in selected:
            rois = image_rois(session, image.id, protocol=dataset.protocol, image=image)
            segment_rois[image.id] = rois
            groups = list(_segment_instances(by_image.get(image.id, []), rois))
            segments[image.id] = groups
            if any(len(parts) > 1 for parts in groups):
                multipart = True
                if format == "yolo":
                    raise ValidationError("multipart_yolo_unsupported",
                        f"图片「{image.file_name}」含同一实例的多个轮廓。YOLO 分割格式无法保留关联，请改用 COCO 导出。")
    out=output if output is not None else storage.export_path(new_id("export")+".zip")
    summary={
        "dataset_id":dataset_id,
        "protocol":dataset.protocol,
        "scope":scope,
        "class_mode":effective_mode,
        "images":len(selected),
        "skipped":len(images)-len(selected),
        "state_counts":state_counts,
        "supervision":"foreign full frame; material center inside reviewed capsule ROIs (long side >= 29px, visible >= 30%); outside ROI ignored",
        "training_loader_required":scope in {"obb","segment"},
        "roi_rule":{
            "protocol":"claw_capsule_v2",
            "material_membership":"center_inside_capsule",
            "material_min_long_side_px":29,
            "capsule_corner_radius_px":round(RSAFE_PX, 2),
            "min_visible_fraction":0.3,
            "crop_margin_per_side":0.2,
            "crop_truncated_visibility_ignore_below":0.5,
            "unknown_foreign_bound_px":210,
        },
    }
    coco={"images":[],"annotations":[],"categories":[{"id":i+1,"name":name} for i,name in enumerate(names)]}
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        if not multipart:
            z.writestr("data.yaml",yaml.safe_dump({"train":"images/train","val":"images/val","test":"images/test","names":names},allow_unicode=True))
        z.writestr("review/class_mapping.json",json.dumps(mapping,ensure_ascii=False,indent=2))
        z.writestr("review/summary.json",json.dumps(summary,ensure_ascii=False,indent=2))
        for number,(image,state) in enumerate(selected,1):
            annotations=by_image.get(image.id,[])
            stem=hashlib.sha256(image.id.encode()).hexdigest()[:16]+"_"+Path(image.file_name).stem
            image_file=f"images/{image.split}/{stem}{Path(image.file_name).suffix.lower()}"
            z.write(storage.image_path(dataset_id,image.storage_name),image_file)
            supervision={"foreign":"full_frame" if state not in {"pending_foreign","unreadable"} else "none","material":"capsule_only" if state=="capsule_ready" else "none"}
            rois = segment_rois[image.id] if scope == "segment" else image_rois(session,image.id,protocol=dataset.protocol,image=image)
            snapshot={"id":image.id,"file_name":image.file_name,"width":image.width,"height":image.height,"split":image.split,"label_state":state,"supervision":supervision,"source_checksum":image.source_checksum,"source_group_id":image.source_group_id,"review":image.review,"version":image.version,"rois":rois,"annotations":[{k:getattr(a,k) for k in ("id","instance_id","class_id","kind","type","obb","polygon","source","occluded","ignore","visible_fraction","attributes")} for a in annotations]}
            z.writestr("review/"+stem+".json",json.dumps(snapshot,ensure_ascii=False))
            if scope=="archive":
                history=[{"version":r.version,"saved_at":r.saved_at.isoformat(),"snapshot":r.snapshot} for r in session.scalars(select(AnnotationRevision).where(AnnotationRevision.image_id==image.id))]
                z.writestr("history/"+stem+".json",json.dumps(history,ensure_ascii=False))
                continue
            labels=[];seen=set()
            if scope == "segment":
                groups = segments[image.id]
            else:
                groups = [[a] for a in sorted(annotations,key=lambda a:(a.type!="obb",a.id))]
            for parts in groups:
                a = parts[0]
                if scope != "segment":
                    if a.ignore or a.kind=="ignore" or (a.instance_id or a.id) in seen:continue
                    if scope=="foreign" and a.kind!="foreign":continue
                    if a.visible_fraction is not None and a.visible_fraction < .3:continue
                    if a.kind=="material":
                        long_side=material_long_side(a)
                        if long_side is not None and long_side < MATERIAL_MIN_LONG_SIDE:continue
                        center=(a.obb["cx"],a.obb["cy"]) if a.obb else geometry_center(a.polygon) if a.polygon else None
                        if center is None or not any(point_in_capsule(center[0],center[1],roi) for roi in rois):continue
                    points=obb_corners(OBB(**a.obb)) if a.obb else a.polygon if a.attributes.get("original_type")=="obb" else None
                    if not points or len(points)!=4:continue
                    seen.add(a.instance_id or a.id)
                else:
                    points=a.polygon
                if not multipart:
                    normalized=" ".join(f"{min(1,max(0,x/image.width)):.8f} {min(1,max(0,y/image.height)):.8f}" for x,y in points)
                    labels.append(f"{class_index(a)} {normalized}")
                if format=="coco":
                    polygons=[part.polygon for part in parts]
                    xs,ys=zip(*(p for contour in polygons for p in contour))
                    coco["annotations"].append({
                        "id":len(coco["annotations"])+1, "image_id":number, "category_id":class_index(a)+1,
                        "instance_id":a.instance_id or a.id, "annotation_ids":[part.id for part in parts],
                        "segmentation":[[v for p in contour for v in p] for contour in polygons],
                        "area":_union_area(polygons), "bbox":[min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys)],
                        "iscrowd":0,
                    })
            if not multipart:
                z.writestr(f"labels/{image.split}/{stem}.txt","\n".join(labels)+("\n" if labels else ""))
            coco["images"].append({"id":number,"file_name":image_file,"width":image.width,"height":image.height,"split":image.split})
        if format=="coco":z.writestr("annotations.json",json.dumps(coco,ensure_ascii=False))
    return out
