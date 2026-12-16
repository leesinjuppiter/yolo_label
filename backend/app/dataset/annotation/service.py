from __future__ import annotations

import sys
from typing import get_args

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, joinedload

from app.core.errors import ValidationError, ConflictError
from app.core.ids import new_id
from app.core.models import Annotation, ClassLabel, AnnotationRevision, ImageItem
from app.core.schemas import AnnotationInput, AnnotationResponse, BBox, LabelState, OBB
from app.core.task_types import annotation_type_for
from app.dataset.annotation.geometry import enclosing_obb, validate_bbox, validate_obb, validate_polygon
from app.dataset.annotation.roi import MATERIAL_MIN_LONG_SIDE, claw_capsule
from app.dataset.images import get_image
from app.dataset.service import get_dataset

LABEL_STATES = get_args(LabelState)


def _resolve_label_state(existing_review: dict, incoming_review: dict | None, existing_status: str) -> str:
    incoming = incoming_review or {}
    was_unreadable = existing_review.get("unreadable") or existing_review.get("label_state", existing_status) == "unreadable"
    if incoming.get("unreadable", was_unreadable):
        return "unreadable"
    if was_unreadable and "label_state" not in incoming:
        existing_review = {**existing_review, "label_state": "pending_foreign"}
        existing_status = "pending_foreign"
    if incoming_review is not None and "label_state" in incoming_review:
        state = incoming_review["label_state"]
        if state not in LABEL_STATES:
            raise ValidationError("invalid_label_state", "无效的标注状态。")
        return state
    if incoming_review is not None and any(k in incoming_review for k in ("foreign_reviewed", "negative", "roi_reviewed")):
        merged_flags = {**existing_review, **incoming_review}
        if not merged_flags.get("foreign_reviewed"):
            return "pending_foreign"
        if merged_flags.get("negative"):
            return "negative"
        if merged_flags.get("roi_reviewed"):
            return "capsule_ready"
        return "pending_capsule"
    if existing_review.get("label_state") in LABEL_STATES:
        return existing_review["label_state"]
    if existing_status in LABEL_STATES:
        return existing_status
    if not existing_review.get("foreign_reviewed"):
        return "pending_foreign"
    if existing_review.get("negative"):
        return "negative"
    if existing_review.get("roi_reviewed"):
        return "capsule_ready"
    return "pending_capsule"


def _response(annotation: Annotation) -> AnnotationResponse:
    class_label = annotation.class_label
    bbox = None
    if annotation.type == "bbox":
        bbox = BBox(x=annotation.x or 0, y=annotation.y or 0, width=annotation.width or 0, height=annotation.height or 0)
    polygon = [tuple(point) for point in annotation.polygon] if annotation.polygon else None
    obb = OBB(**annotation.obb) if annotation.type in ("obb","polygon") and annotation.obb else None
    return AnnotationResponse(
        id=annotation.id,
        image_id=annotation.image_id,
        dataset_id=annotation.dataset_id,
        class_id=annotation.class_id,
        class_index=class_label.class_index,
        label=class_label.name,
        color=class_label.color,
        type=annotation.type,
        bbox=bbox,
        polygon=polygon,
        obb=obb,
        source=annotation.source, instance_id=annotation.instance_id, kind=annotation.kind,
        occluded=annotation.occluded, ignore=annotation.ignore, visible_fraction=annotation.visible_fraction, attributes=annotation.attributes,
        created_at=annotation.created_at,
        updated_at=annotation.updated_at,
    )


def list_annotations(session: Session, image_id: str, *, include_hidden_auto: bool = False) -> list[AnnotationResponse]:
    image = get_image(session, image_id)
    query = (
        select(Annotation)
        .options(joinedload(Annotation.class_label))
        .where(Annotation.image_id == image_id)
        .order_by(Annotation.created_at, Annotation.id)
    )
    if not include_hidden_auto and (image.review or {}).get("blind_mode") is True:
        query = query.where(Annotation.source != "auto")
    return [_response(item) for item in session.scalars(query)]


def _validate_input(item: AnnotationInput, image_width: int, image_height: int) -> None:
    if item.type == "bbox" and item.bbox is not None:
        validate_bbox(item.bbox, image_width, image_height)
    elif item.type == "polygon" and item.polygon is not None:
        validate_polygon(item.polygon, image_width, image_height)
    elif item.type == "obb" and item.obb is not None:
        validate_obb(item.obb, image_width, image_height)
        if item.polygon is not None:
            validate_polygon(item.polygon, image_width, image_height)


def replace_annotations(session, image_id, items, *, expected_version=None, review=None):
    image = get_image(session, image_id)
    old_version = image.version
    if expected_version is None:
        raise ConflictError("version_required", "请刷新图片并携带版本号保存。")
    if expected_version != old_version:
        raise ConflictError("stale_annotation_version", "标注已被更新，请刷新后重新编辑。")
    old = list_annotations(session, image_id)
    previous_shapes = {a.id:a.model_dump(mode="json") for a in old}
    classes = set(session.scalars(select(ClassLabel.id).where(ClassLabel.dataset_id == image.dataset_id)))
    existing = {a.id: a for a in session.scalars(select(Annotation).where(Annotation.image_id == image_id))}
    dataset=get_dataset(session,image.dataset_id)
    expected_type=annotation_type_for(dataset.task_type)
    incoming_ids={item.id for item in items}
    readonly_keys=("class_id","type","bbox","polygon","obb","source","instance_id","kind","occluded","ignore","visible_fraction","attributes")
    for annotation_id,previous in previous_shapes.items():
        if previous["type"] != expected_type and annotation_id not in incoming_ids:
            raise ValidationError("readonly_reference_missing","普通保存必须保留历史只读参照，不能静默丢弃。")
    for item in items:
        previous=previous_shapes.get(item.id)
        payload=item.model_dump(mode="json")
        legacy_clip=bool(previous and previous["type"]=="polygon" and len(previous.get("polygon") or [])==4 and (previous["attributes"].get("original_type")=="obb" or previous["attributes"].get("clipped_quadrilateral") is True))
        rebuilding=bool(legacy_clip and expected_type=="obb" and item.type=="obb" and item.attributes.get("reconstructed_from")=="clipped_obb" and item.attributes.get("original_polygon")==previous["polygon"])
        if rebuilding:continue
        if legacy_clip:
            frozen=("type","bbox","polygon","obb","source")
            provenance=("original_type","original_points","clipped_quadrilateral","segmentation_ground_truth")
            if any(previous.get(key)!=payload.get(key) for key in frozen) or any(previous["attributes"].get(key)!=item.attributes.get(key) for key in provenance):
                raise ValidationError("readonly_legacy_geometry","历史裁边四点与来源只能原样保存；重建须显式确认。")
            continue
        if item.type==expected_type:
            if previous and previous["type"]!=expected_type:
                raise ValidationError("readonly_type_change","历史参照不能在普通保存中更换几何类型。")
            continue
        if not previous or any(previous.get(key)!=payload.get(key) for key in readonly_keys):
            raise ValidationError("annotation_task_mismatch","标注类型不符合数据集任务；历史跨类型几何只能原样保留。")
    created, seen = [], set()
    for item in items:
        if item.class_id not in classes:
            raise ValidationError("class_not_in_dataset", "标注类别不属于当前数据集。")
        _validate_input(item, image.width, image.height)
        annotation_id = item.id if item.id and not item.id.startswith("draft-") else new_id("ann")
        if annotation_id in seen:
            raise ValidationError("duplicate_annotation_id", "同一图片出现重复标注 ID。")
        seen.add(annotation_id)
        if annotation_id not in existing and session.get(Annotation, annotation_id):
            raise ValidationError("annotation_id_collision", "标注 ID 已被另一图片使用。")
        ann = existing.get(annotation_id) or Annotation(id=annotation_id, image_id=image.id, dataset_id=image.dataset_id)
        ann.class_id, ann.type, ann.source = item.class_id, item.type, item.source
        ann.instance_id = item.instance_id or annotation_id
        ann.kind, ann.occluded, ann.ignore = item.kind, item.occluded, item.ignore
        ann.visible_fraction, ann.attributes = item.visible_fraction, dict(item.attributes)
        previous=previous_shapes.get(annotation_id)
        incoming=item.model_dump(mode="json")
        shape_changed=previous is None or any(previous.get(key)!=incoming.get(key) for key in ("type","obb","polygon","bbox","visible_fraction"))
        if shape_changed:
            if item.type=="polygon" and ann.attributes.get("original_type")=="obb":
                if len(item.polygon)==4:ann.attributes["original_points"]=[list(p) for p in item.polygon]
                else:
                    ann.attributes.pop("original_points",None)
                    ann.attributes.pop("original_type",None)
            dimensions = item.obb.model_dump() if item.obb else None
            if not dimensions and item.polygon:
                dimensions=enclosing_obb([list(p) for p in item.polygon])
            if dimensions:
                long_side=max(dimensions["width"],dimensions["height"])
                short_side=min(dimensions["width"],dimensions["height"])
                angle_valid=long_side/max(short_side,1e-9)>=1.25
                ann.attributes.update(angle_valid=angle_valid,canonical_angle=dimensions["angle"] if angle_valid else 0)
                if item.kind=="material" and long_side < MATERIAL_MIN_LONG_SIDE and not (dataset.task_type=="segment" and item.type=="polygon"):
                    ann.ignore=True
                    ann.attributes["ignore_reason"]="visible_long_side_below_29px"
            if item.kind=="material" and item.visible_fraction is not None and item.visible_fraction<.3:
                ann.ignore=True
                ann.attributes["ignore_reason"]="visible_fraction_below_30_percent"
        ann.x = item.bbox.x if item.bbox else None
        ann.y = item.bbox.y if item.bbox else None
        ann.width = item.bbox.width if item.bbox else None
        ann.height = item.bbox.height if item.bbox else None
        ann.polygon = [list(point) for point in item.polygon] if item.polygon else None
        ann.obb = item.obb.model_dump() if item.obb else None
        if item.type == "polygon" and dataset.task_type == "segment" and item.polygon:
            # Regenerate the paired box for changed contours. Do not rewrite old reference geometry.
            if previous is None or previous.get("polygon") != incoming.get("polygon"):
                ann.obb = enclosing_obb(item.polygon)
            else:
                ann.obb = previous.get("obb")
        created.append(ann)
    if dataset.task_type == "segment":
        # The minimum size applies to a particle, not to each exposed fragment.
        previous_particles = {}
        for ann in old:
            if ann.type == "polygon" and ann.kind == "material" and not ann.ignore:
                previous_particles.setdefault(ann.instance_id, set()).add(ann.id)
        particles = {}
        for ann in created:
            if ann.type == "polygon" and ann.kind == "material" and not ann.ignore:
                particles.setdefault(ann.instance_id, []).append(ann)
        for instance_id, parts in particles.items():
            if previous_particles.get(instance_id) == {a.id for a in parts} and all(
                previous_shapes[a.id]["polygon"] == a.polygon for a in parts
            ):
                continue
            box = parts[0].obb if len(parts) == 1 else None
            if not box:
                box = enclosing_obb([point for part in parts for point in part.polygon])
            if max(box["width"], box["height"]) < MATERIAL_MIN_LONG_SIDE:
                for part in parts:
                    part.ignore = True
                    part.attributes = {**part.attributes, "ignore_reason": "visible_long_side_below_29px"}
        # The client submits hidden guides unchanged. Only the linked contour
        # supplies their category; the read-only checks above protect geometry.
        contours = {a.instance_id: a for a in created if a.type == "polygon"}
        for ann in created:
            if ann.type != "obb" or ann.attributes.get("sam3_guide") is not True:
                continue
            contour = contours.get(ann.instance_id)
            if contour is not None:
                ann.class_id, ann.kind = contour.class_id, contour.kind
    semantics = {}
    for ann in created:
        value=(ann.class_id,ann.kind)
        if ann.instance_id in semantics and semantics[ann.instance_id]!=value:
            raise ValidationError("instance_semantic_conflict","同一实例的框与轮廓必须使用一致的类别和分组。")
        semantics[ann.instance_id]=value
    merged = dict(image.review or {})
    if review is not None:
        for key in ("foreign_reviewed","negative","roi_reviewed","segmentation_reviewed","blind_mode","unreadable"):
            if key in review and type(review[key]) is not bool:
                raise ValidationError("invalid_review_flag", "复核状态必须为布尔值。")
        if "annotation_seconds" in review:
            total = review["annotation_seconds"]
            if type(total) not in (int, float) or not 0 <= total <= sys.float_info.max:
                raise ValidationError("invalid_annotation_seconds", "标注耗时必须是非负的有限秒数。")
            merged["annotation_seconds"] = max(merged.get("annotation_seconds", 0), float(total))
        if "event_id" in review and not isinstance(review["event_id"], str):
            raise ValidationError("invalid_event_id", "事件 ID 必须为字符串。")
        allowed = {"unreadable","event_id","blind_mode","migration_source","label_state","foreign_reviewed","negative","roi_reviewed","segmentation_reviewed","note","reviewer","double_review","ignore_regions"}
        merged.update({key: value for key, value in review.items() if key in allowed})
    for legacy_key in ("legacy_material_reviewed", "legacy_review_confirmation", "roi_review_basis", "roi_protocol"):
        merged.pop(legacy_key, None)
    state = _resolve_label_state(image.review or {}, review, image.status)
    old_foreign = sorted([(a.id,a.instance_id,a.obb.model_dump() if a.obb else None,a.polygon,a.class_id,a.ignore,a.occluded) for a in old if a.kind == "foreign"], key=lambda a:a[0])
    new_foreign = sorted([(a.id,a.instance_id,a.obb,a.polygon,a.class_id,a.ignore,a.occluded) for a in created if a.kind == "foreign"], key=lambda a:a[0])
    import json
    if json.dumps(old_foreign,sort_keys=True) != json.dumps(new_foreign,sort_keys=True):
        if state != "unreadable" and (review is None or (not review.get("foreign_reviewed") and "label_state" not in review)):
            state = "pending_foreign"
        elif state == "capsule_ready" and "label_state" not in review and not review.get("roi_reviewed"):
            state = "pending_capsule"
        merged["segmentation_reviewed"] = False
    old_material = [a.model_dump(mode="json",exclude={"created_at","updated_at"}) for a in old if a.kind != "foreign"]
    material_keys = ("id","instance_id","class_id","type","obb","polygon","ignore","occluded","visible_fraction")
    new_material = [{k:getattr(a,k) for k in material_keys} for a in created if a.kind != "foreign"]
    old_material = [{k:a[k] for k in material_keys} for a in old_material]
    if json.dumps(sorted(old_material,key=lambda a:a["id"]),sort_keys=True) != json.dumps(sorted(new_material,key=lambda a:a["id"]),sort_keys=True):
        if state == "capsule_ready" and (review is None or ("label_state" not in review and not review.get("roi_reviewed"))):
            state = "pending_capsule"
        merged["segmentation_reviewed"] = False
    if state != "unreadable" and review is not None and "label_state" not in review:
        if review.get("negative") and not merged.get("foreign_reviewed"):
            raise ValidationError("negative_not_reviewed", "无异物状态需先完成全帧异物复核。")
        if review.get("roi_reviewed") and not merged.get("foreign_reviewed"):
            raise ValidationError("roi_without_foreign_review", "请先完成全帧异物复核。")
    if state == "negative" and any(a.kind == "foreign" and not a.ignore for a in created):
        raise ValidationError("negative_has_foreign", "存在异物实例，不能确认为无异物。")
    merged["label_state"] = state
    merged["unreadable"] = state == "unreadable"
    if merged["unreadable"]:
        merged["segmentation_reviewed"] = False
    merged["foreign_reviewed"] = state not in ("pending_foreign", "unreadable")
    merged["negative"] = state == "negative"
    merged["roi_reviewed"] = state == "capsule_ready"
    updated = session.execute(update(ImageItem).where(ImageItem.id == image_id, ImageItem.version == old_version).values(version=old_version+1))
    if not updated.rowcount:
        session.rollback()
        raise ConflictError("stale_annotation_version", "标注已被更新，请刷新。")
    blind_mode = (image.review or {}).get("blind_mode") is True
    for annotation_id, ann in existing.items():
        if annotation_id not in seen and not (blind_mode and ann.source == "auto"):
            session.delete(ann)
    session.add_all(created)
    image.review, image.version = merged, old_version + 1
    image.status = state
    session.flush()
    session.add(AnnotationRevision(image_id=image_id, version=image.version, snapshot={
        "annotations": [a.model_dump(mode="json") for a in list_annotations(session, image_id, include_hidden_auto=True)],
        "review": merged, "version":image.version}))
    session.commit()
    return list_annotations(session, image_id)


def image_rois(session, image_id, *, protocol=None, image=None):
    if image is None:
        image = get_image(session, image_id)
    if protocol is None:
        protocol = get_dataset(session, image.dataset_id).protocol
    rois = []
    query = (
        select(Annotation, ClassLabel.name)
        .join(ClassLabel, Annotation.class_id == ClassLabel.id)
        .where(Annotation.image_id == image_id, Annotation.kind == "foreign", Annotation.ignore == False)
        .order_by(Annotation.type != "obb", Annotation.id)
    )
    if (image.review or {}).get("blind_mode") is True:
        query = query.where(Annotation.source != "auto")
    groups = {}
    for annotation, class_name in session.execute(query):
        groups.setdefault(annotation.instance_id or annotation.id, []).append((annotation, class_name))
    for instance_id, group in groups.items():
        annotation, class_name = group[0]
        # Explicit OBB references still take priority over fitted segment boxes.
        parts = [a for a, _ in group if a.type == "polygon" and a.polygon
                 and a.attributes.get("original_type") != "obb" and not a.attributes.get("clipped_quadrilateral")
                 and a.attributes.get("segmentation_ground_truth") is not False]
        if annotation.type != "obb" and len(parts) > 1:
            b = enclosing_obb([point for a in parts for point in a.polygon])
        elif annotation.obb:
            b = annotation.obb
        elif annotation.polygon:
            b = enclosing_obb(annotation.polygon)
        else:
            continue
        rois.append({
            "id": "roi_" + annotation.id,
            "instance_id": instance_id,
            "protocol": protocol,
            **claw_capsule(b, class_name, image.width, image.height),
        })
    return rois
