"""Per-image SAM3 and editing API. All write operations use the existing versioned save route."""
from __future__ import annotations

import base64
import io
import json
import logging
import tempfile
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
import zipfile
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.api.dependencies import get_session, get_storage
from app.core.errors import NotFoundError
from app.dataset.annotation.geometry import enclosing_obb, validate_polygon
from app.dataset.annotation.roi import claw_capsule
from app.dataset.annotation.service import list_annotations
from app.dataset.images import get_image, list_images
from app.dataset.sam3.polygons import outline, simple_ring

router=APIRouter(prefix='/datasets/{dataset_id}/images/{image_id}/sam3')
dataset_router=APIRouter(prefix='/datasets/{dataset_id}/sam3')
log=logging.getLogger(__name__)

class Body(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)

class Prompt(Body):
    points:list[tuple[int,int,Literal[0,1]]]=Field(default_factory=list,max_length=48)
    box:tuple[int,int,int,int]|None=None

class Brush(Body):
    polygon:list[tuple[float,float]]=Field(min_length=3,max_length=5000)
    path:list[tuple[int,int]]=Field(min_length=1,max_length=5000)
    radius:int=Field(ge=1,le=80)
    mode:Literal['add','erase']

def page(dataset_id:str,image_id:str,session=Depends(get_session)):
    item=get_image(session,image_id)
    if item.dataset_id!=dataset_id:
        raise NotFoundError('image_not_found','图片不属于此数据集。')
    return item

def source(request:Request,image=Depends(page),storage=Depends(get_storage)):
    path=storage.image_path(image.dataset_id,image.storage_name)
    if not path.is_file():
        raise NotFoundError('image_file_not_found','找不到该样本的原图。')
    model=request.app.state.sam3
    if not model.configured:
        raise HTTPException(503,'SAM3 未配置。请检查 LABEL_SAM3_HOME 和本地权重。')
    return model,path,(image.width,image.height)

def inference(fn,*args):
    try:
        return fn(*args)
    except ValueError as error:
        raise HTTPException(422,str(error)) from error
    except Exception as error:
        log.exception('SAM3 failed')
        raise HTTPException(503,'SAM3 暂不可用，可继续手绘。'+str(error)[:180]) from error

@router.post('/prepare')
def prepare(src=Depends(source)):
    model,path,size=src
    _,sha,cache,ms=inference(model.prepare,path,size)
    return dict(image_sha256=sha,source=cache,prepare_ms=ms)

@router.post('/predict')
def predict(body:Prompt,src=Depends(source)):
    model,path,size=src
    w,h=size
    b=body.box
    if b and not (0<=b[0]<b[2]<w and 0<=b[1]<b[3]<h and min(b[2]-b[0],b[3]-b[1])>=3):
        raise HTTPException(422,'提示框越界或过小。')
    if not b and not any(t for _,_,t in body.points):
        raise HTTPException(422,'先在目标内部添加正点，或拖出提示框。')
    if any(not(0<=x<w and 0<=y<h) for x,y,_ in body.points):
        raise HTTPException(422,'提示点在图像之外。')
    return inference(model.predict,path,size,body.points,b)

@router.post('/brush')
def brush(body:Brush,image=Depends(page)):
    w,h=image.width,image.height
    if any(not(0<=x<w and 0<=y<h) for x,y in body.path):
        raise HTTPException(422,'笔迹超出图像。')
    if any(not(0<=x<=w and 0<=y<=h) for x,y in body.polygon):
        raise HTTPException(422,'源轮廓超出图像。')
    mask=np.zeros((h,w),np.uint8)
    cv2.fillPoly(mask,[np.rint(body.polygon).astype('int32')],1)
    ink=np.zeros_like(mask)
    stroke=np.int32(body.path)
    cv2.polylines(ink,[stroke],False,1,body.radius*2-1)
    for p in (stroke[0],stroke[-1]):
        cv2.circle(ink,tuple(p),body.radius,1,-1)
    if not (mask & ink).any():
        raise HTTPException(422,'笔画须与选中区域相连。')
    if body.mode=='add':
        mask|=ink
    else:
        mask[ink>0]=0
    if cv2.connectedComponents(mask)[0]!=2:
        raise HTTPException(422,'本次修改将切断或删除实例，请沿外边缘修补。')
    _,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if tree is None or len(tree[0])!=1:
        raise HTTPException(422,'单轮廓不能留内孔，请从边缘擦除。')
    rec=outline(mask,[],[],.6)
    if not rec:
        raise HTTPException(422,'无法形成有效轮廓，请调整笔画。')
    return rec

@router.post('/fit')
def fit(body:dict,image=Depends(page)):
    try:
        poly=np.asarray(body.get('polygon'),dtype=float)
    except (ValueError,TypeError):
        raise HTTPException(422,'轮廓格式异常。')
    if poly.ndim!=2 or poly.shape[1]!=2 or not 3<=len(poly)<=1800 or not np.isfinite(poly).all() or not simple_ring(poly):
        raise HTTPException(422,'轮廓有自交、重合点或点数不合规，已保留原轮廓。')
    validate_polygon(poly.tolist(),image.width,image.height)
    return dict(obb=enclosing_obb(poly.tolist()))

def _part_metadata(archive, annotation, filename):
    prompt = annotation.attributes.get("sam3")
    prompt = dict(prompt) if isinstance(prompt, dict) else {}
    raw = prompt.pop("raw_png", None)
    raw_path = None
    if isinstance(raw, str) and len(raw) < 3000000:
        try:
            data = base64.b64decode(raw, validate=True)
            if data.startswith(b"\x89PNG\r\n\x1a\n"):
                raw_path = "raw/" + filename
                archive.writestr(raw_path, data)
        except ValueError:
            pass
    return dict(id=annotation.id, polygon=annotation.polygon, raw=raw_path, prompt=prompt,
                stored_obb=annotation.obb.model_dump() if annotation.obb else None,
                ignore=annotation.ignore, occluded=annotation.occluded,
                visible_fraction=annotation.visible_fraction, source=annotation.source)


def archive_frame(image,session):
    """Per-frame research archive. No training export or review status implied."""
    meta=dict(image_id=image.id,file_name=image.file_name,width=image.width,height=image.height,
              version=image.version,source_checksum=image.source_checksum,review=image.review)
    seg=[];boxes=[];skipped=[]
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        instances = {}
        for a in list_annotations(session,image.id):
            if not a.polygon or a.attributes.get('original_type')=='obb' or a.attributes.get('clipped_quadrilateral'):
                skipped.append(a.id)
                continue
            instances.setdefault(a.instance_id or a.id, []).append(a)
        for instance_id, parts in instances.items():
            a = parts[0]
            obb = enclosing_obb([point for part in parts for point in part.polygon])
            ignored = all(part.ignore for part in parts)
            fraction = a.visible_fraction if all(p.visible_fraction == a.visible_fraction for p in parts) else None
            link = dict(id=a.id, instance_id=instance_id, class_id=a.class_id, label=a.label, kind=a.kind,
                        ignore=ignored, source=a.source, visible_fraction=fraction, occluded=any(p.occluded for p in parts))
            if len(parts) > 1:
                link["annotation_ids"] = [p.id for p in parts]
            capsule=claw_capsule(obb,a.label,image.width,image.height) if a.kind=='foreign' and not ignored else None
            stem = f'{len(seg):04}'
            name = f'masks/{stem}.png'
            mask=np.zeros((image.height,image.width),np.uint8)
            records = []
            for index, part in enumerate(parts):
                # Fill each independently. Passing all parts at once would erase overlaps.
                cv2.fillPoly(mask,[np.rint(part.polygon).astype('int32')],255)
                filename = f"{stem}.png" if len(parts) == 1 else f"{stem}_{index:04}.png"
                records.append(_part_metadata(z, part, filename))
            z.writestr(name,cv2.imencode('.png',mask)[1].tobytes())
            if len(parts) == 1:
                record = records[0]
                seg.append(dict(**link,polygon=a.polygon,mask=name,raw=record["raw"],prompt=record["prompt"]))
                stored = record["stored_obb"]
            else:
                seg.append(dict(**link,mask=name,parts=records))
                stored = None
            boxes.append(dict(**link,obb=obb,stored_obb=stored,capsule=capsule))
        meta.update(skipped_without_contour=skipped)
        for name,rows in (('polygon',seg),('obb',boxes)):
            z.writestr(name+'.json',json.dumps(dict(**meta,items=rows),ensure_ascii=False))
    return stream.getvalue(),len(seg)


@router.get('/pairs.zip')
def pairs(image=Depends(page),session=Depends(get_session)):
    body,_=archive_frame(image,session)
    return Response(body,media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="paired-labels.zip"'})


@dataset_router.get('/pairs.zip')
def dataset_pairs(dataset_id:str,session=Depends(get_session)):
    # Explicit export only. Keep the archive on disk rather than buffering all frames.
    from sqlalchemy import select
    from app.core.models import Annotation
    images=list_images(session,dataset_id)
    source_ids=set(session.scalars(select(Annotation.image_id).where(
        Annotation.dataset_id==dataset_id,Annotation.polygon.is_not(None),Annotation.polygon!='null').distinct()))
    archive=tempfile.TemporaryFile()
    manifest=[]
    try:
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as output:
            for image in images:
                if image.id not in source_ids:
                    continue
                body,n=archive_frame(image,session)
                if not n:continue
                folder=f'frames/{len(manifest):06d}'
                with zipfile.ZipFile(io.BytesIO(body)) as one:
                    for name in one.namelist():
                        output.writestr(folder+'/'+name,one.read(name))
                manifest.append(dict(folder=folder,image_id=image.id,file_name=image.file_name,instances=n))
            output.writestr('manifest.json',json.dumps(dict(dataset_id=dataset_id,
                source_frames=len(images),frames=manifest,includes_unreviewed=True),ensure_ascii=False))
        archive.seek(0)
    except BaseException:
        archive.close()
        raise
    return StreamingResponse(iter(lambda:archive.read(1024*1024),b''),background=BackgroundTask(archive.close),
        media_type='application/zip',headers={'Content-Disposition':'attachment; filename="paired-dataset.zip"'})
