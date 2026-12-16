"""Independent second annotation snapshots, compared without replacing the primary."""
from datetime import timedelta
import json
import math
import numpy as np
import cv2
from sqlalchemy import select
from app.core.errors import ValidationError
from app.core.models import AnnotationRevision
from app.core.schemas import AnnotationInput
from app.core.time import ensure_utc, utc_now
from app.dataset.annotation.geometry import obb_corners
from app.dataset.annotation.service import list_annotations, replace_annotations, _validate_input
from app.dataset.images import get_image


def points(annotation):
    if annotation.obb:return obb_corners(annotation.obb)
    if annotation.polygon:return annotation.polygon
    if annotation.bbox:
        b=annotation.bbox
        return [(b.x,b.y),(b.x+b.width,b.y),(b.x+b.width,b.y+b.height),(b.x,b.y+b.height)]
    return []


def iou(first,second):
    a=np.asarray(first,dtype=np.float32);b=np.asarray(second,dtype=np.float32)
    if len(a)<3 or len(b)<3:return 0,"missing_geometry"
    if cv2.isContourConvex(a) and cv2.isContourConvex(b):
        intersection,_=cv2.intersectConvexConvex(a,b)
        union=abs(cv2.contourArea(a))+abs(cv2.contourArea(b))-intersection
        return float(intersection/union) if union else 0,"convex_polygon"
    # Non-convex contours use an explicitly reported pixel-mask approximation.
    lo=np.floor(np.minimum(a.min(axis=0),b.min(axis=0))).astype(int)
    hi=np.ceil(np.maximum(a.max(axis=0),b.max(axis=0))).astype(int)
    shape=(int(hi[1]-lo[1]+1),int(hi[0]-lo[0]+1))
    ma=np.zeros(shape,np.uint8);mb=np.zeros(shape,np.uint8)
    cv2.fillPoly(ma,[np.rint(a-lo).astype(np.int32)],1)
    cv2.fillPoly(mb,[np.rint(b-lo).astype(np.int32)],1)
    union=np.count_nonzero(ma|mb)
    return float(np.count_nonzero(ma&mb)/union) if union else 0,"pixel_mask_approximation"


def _multipart_iou(first, second, image):
    # Fill each piece separately so overlaps stay foreground and gaps stay empty.
    def mask(parts):
        result = np.zeros((image.height, image.width), np.uint8)
        for part in parts:
            cv2.fillPoly(result, [np.rint(part.polygon).astype(np.int32)], 1)
        return result

    left, right = mask(first), mask(second)
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 0


def _annotation_sig(items):
    keys = ("id", "instance_id", "class_id", "kind", "type", "obb", "polygon", "bbox", "ignore", "visible_fraction", "occluded")
    normalized = sorted(
        [{k: item.get(k) for k in keys} for item in items],
        key=lambda item: str(item.get("id") or ""),
    )
    return json.dumps(normalized, sort_keys=True)


def _primary_saved_at(session, image, primary):
    revisions = list(
        session.scalars(
            select(AnnotationRevision)
            .where(AnnotationRevision.image_id == image.id)
            .order_by(AnnotationRevision.version.asc())
        )
    )
    current_sig = _annotation_sig([a.model_dump(mode="json") for a in primary])
    saved_at = None
    for rev in revisions:
        snap_anns = (rev.snapshot or {}).get("annotations") or []
        if _annotation_sig(snap_anns) == current_sig:
            if saved_at is None:
                saved_at = ensure_utc(rev.saved_at)
        else:
            saved_at = None
    if saved_at is None:
        created_times = [ensure_utc(a.created_at) for a in primary if a.created_at is not None]
        saved_at = min(created_times) if created_times else ensure_utc(image.updated_at)
    return saved_at


def submit_double_review(session,image_id,reviewer,annotations,expected_version):
    image=get_image(session,image_id)
    reviewer=str(reviewer or "").strip()
    primary_reviewer=str(image.review.get("reviewer") or "").strip()
    if not primary_reviewer:raise ValidationError("primary_reviewer_required","请先记录主标注人的姓名，再进行复核。")
    if not reviewer:raise ValidationError("independent_reviewer_required","复核人不能为空。")
    primary=list_annotations(session,image_id)
    primary_saved_at=_primary_saved_at(session,image,primary)
    mode="self_check" if reviewer==primary_reviewer else "independent"
    if mode=="self_check" and primary_saved_at is not None:
        elapsed=utc_now()-primary_saved_at
        if elapsed < timedelta(hours=24):
            remaining_hours=max(1,math.ceil((timedelta(hours=24)-elapsed).total_seconds()/3600))
            raise ValidationError("self_check_too_early",f"同一人自检须在主标注保存满 24 小时后进行，还需约 {remaining_hours} 小时。")
    secondary=[AnnotationInput(**a) for a in annotations]
    for a in secondary:
        _validate_input(a,image.width,image.height)
    def groups(items):
        result={}
        for a in sorted(items,key=lambda a:a.type!="obb"):
            key=a.instance_id or a.id
            if not key:raise ValidationError("instance_required","第二人复核标注须携带稳定实例 ID。")
            result.setdefault(key,[]).append(a)
        return result
    first,second=groups(primary),groups(secondary)
    diffs=[]
    for key in sorted(first.keys() & second.keys()):
        left, right = first[key], second[key]
        a, b = left[0], right[0]
        if len(left)+len(right)>2 and all(p.type=="polygon" for p in left+right):
            score,iou_mode=_multipart_iou(left,right,image),"multipart_pixel_mask"
            class_equal=all(p.class_id==a.class_id for p in left+right)
            kind_equal=all(p.kind==a.kind for p in left+right)
            ignore_equal=sorted(p.ignore for p in left)==sorted(p.ignore for p in right)
        else:
            score,iou_mode=iou(points(a),points(b))
            class_equal,kind_equal,ignore_equal=a.class_id==b.class_id,a.kind==b.kind,a.ignore==b.ignore
        passed=score>=.85 and class_equal and kind_equal and ignore_equal
        diffs.append({"instance_id":key,"iou":score,"iou_mode":iou_mode,"passed":passed,"class_equal":class_equal,"kind_equal":kind_equal,"ignore_equal":ignore_equal})
    missing_primary=sorted(first.keys()-second.keys());missing_secondary=sorted(second.keys()-first.keys())
    result={"mode":mode,"primary_saved_at":primary_saved_at.isoformat() if primary_saved_at else None,"reviewer":reviewer,"primary_reviewer":primary_reviewer,"threshold":.85,"diffs":diffs,"unmatched_primary":missing_primary,"unmatched_secondary":missing_secondary,"passed":not missing_primary and not missing_secondary and all(d["passed"] for d in diffs)}
    records=list(image.review.get("double_review") or [])
    records.append({"result":result,"primary_version":image.version,"annotations":[a.model_dump(mode="json") for a in secondary]})
    unchanged=[AnnotationInput(**a.model_dump()) for a in primary]
    replace_annotations(session,image_id,unchanged,expected_version=expected_version,review={"double_review":records})
    return {"result":result,"review":image.review,"version":image.version}
