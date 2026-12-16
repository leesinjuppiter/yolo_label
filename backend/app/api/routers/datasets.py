from __future__ import annotations

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import get_session, get_settings, get_storage
from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.schemas import (
    AnnotationResponse,
    AutoSplitRequest,
    BulkImageSplitUpdate,
    ClassLabelCreate,
    ClassLabelResponse,
    ClassLabelUpdate,
    DatasetCreate,
    DatasetDeleteConfirmation,
    DatasetDetailResponse,
    DatasetResponse,
    DatasetUpdate,
    DuplicateReport,
    ImageItemResponse,
    ImagePage,
    ImageSplitUpdate,
    LocalExportRequest,
    LocalExportResponse,
    ReplaceAnnotationsRequest,
    ScanImagesRequest,
    ScanImagesResponse,
    SplitOperationResponse,
    TileDatasetRequest,
    TileDatasetResponse,
    SplitName,
    UploadImagesResponse,
    ValidationReport,
    YoloImportResponse,
)
from app.core.storage import Storage
from app.core.task_types import TaskType
from app.dataset.annotation.service import list_annotations, replace_annotations
from app.dataset.exchange.yolo import YoloArchiveLimits, export_dataset, import_dataset
from app.dataset.exchange.coco import export_coco, import_coco
from app.dataset.quality.schemas import DatasetQualityReport
from app.dataset.quality.service import DatasetQualityService
from app.dataset.images import (
    add_uploaded_images,
    auto_split_images,
    delete_image,
    get_image,
    list_images,
    scan_images,
    update_image_split,
    update_image_splits,
)
from app.dataset.preparation.duplicates import DuplicateDetector
from app.dataset.preparation.tiling import DatasetTiler
from app.dataset.service import (
    create_class,
    create_dataset,
    delete_class,
    delete_dataset,
    get_dataset,
    list_classes,
    list_datasets,
    update_dataset,
    update_class,
)
from app.dataset.validation import validate_dataset


router = APIRouter(prefix="/datasets", tags=["datasets"])
file_router = APIRouter(prefix="/images", tags=["images"])


def _dataset_response(dataset: Dataset, *, annotated_image_count: int = 0, state_counts: dict[str, int] | None = None) -> DatasetResponse:
    return DatasetResponse(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        task_type=dataset.task_type,
        protocol=dataset.protocol,
        image_count=dataset.image_count,
        annotated_image_count=annotated_image_count,
        state_counts=state_counts or {},
        class_count=dataset.class_count,
        created_at=dataset.created_at,
        updated_at=dataset.updated_at,
    )


def _dataset_responses(session: Session, datasets: list[Dataset]) -> list[DatasetResponse]:
    if not datasets:
        return []
    ids = [dataset.id for dataset in datasets]
    annotated = dict(
        session.execute(
            select(Annotation.dataset_id, func.count(func.distinct(Annotation.image_id)))
            .where(Annotation.dataset_id.in_(ids))
            .group_by(Annotation.dataset_id)
        ).all()
    )
    state_rows = session.execute(
        select(ImageItem.dataset_id, ImageItem.status, func.count())
        .where(ImageItem.dataset_id.in_(ids))
        .group_by(ImageItem.dataset_id, ImageItem.status)
    ).all()
    states_by_ds: dict[str, dict[str, int]] = {}
    for ds_id, status_name, cnt in state_rows:
        states_by_ds.setdefault(ds_id, {})[status_name] = int(cnt)
    return [
        _dataset_response(
            dataset,
            annotated_image_count=annotated.get(dataset.id, 0),
            state_counts=states_by_ds.get(dataset.id, {}),
        )
        for dataset in datasets
    ]


def _class_response(item: ClassLabel) -> ClassLabelResponse:
    return ClassLabelResponse.model_validate(item)


def _image_response(item: ImageItem) -> ImageItemResponse:
    return ImageItemResponse(
        id=item.id,
        dataset_id=item.dataset_id,
        file_name=item.file_name,
        width=item.width,
        height=item.height,
        split=item.split,
        status=item.status,
        review=item.review, version=item.version,
        source_type=item.source_type,
        source_file=item.source_file,
        source_group_id=item.source_group_id,
        source_video_task_id=item.source_video_task_id,
        source_checksum=item.source_checksum,
        frame_index=item.frame_index,
        timestamp=item.timestamp,
        file_url=f"/api/images/{item.id}/file",
        created_at=item.created_at,
        updated_at=item.updated_at,
    )


async def _read_upload(file: UploadFile, max_bytes: int):
    # UploadFile is already spooled to disk; ZipFile can consume it directly.
    file.file.seek(0,2)
    size=file.file.tell()
    file.file.seek(0)
    if size > max_bytes:
        raise ValidationError("upload_too_large", "压缩包超过配置大小上限。")
    return file.file


@router.post("/import/yolo", response_model=YoloImportResponse, status_code=201)
async def import_yolo_archive(
    file: UploadFile = File(...),
    name: str = Form(...),
    task_type: Literal["obb","segment"] = Form(...),
    protocol: Literal["claw_capsule_v2","coarse"] = Form(default="claw_capsule_v2"),
    description: str | None = Form(default=None),
    default_split: SplitName = Form(default="train"),
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> YoloImportResponse:
    content = await _read_upload(file, settings.max_upload_bytes)
    if not name.strip():
        raise ValidationError("dataset_name_required", "Dataset name is required.")
    dataset, imported_images, imported_annotations = import_dataset(
        session,
        storage,
        content,
        DatasetCreate(name=name, description=description, task_type=task_type, protocol=protocol),
        default_split,
        limits=YoloArchiveLimits(
            max_members=settings.max_yolo_archive_members,
            max_member_bytes=settings.max_yolo_archive_member_bytes,
            max_total_uncompressed_bytes=settings.max_yolo_archive_uncompressed_bytes,
            max_compression_ratio=settings.max_yolo_archive_compression_ratio,
        ),
    )
    return YoloImportResponse(
        dataset=_dataset_responses(session, [dataset])[0],
        imported_images=imported_images,
        imported_annotations=imported_annotations,
    )


@router.post("/import/coco", response_model=YoloImportResponse, status_code=201)
async def import_coco_archive(
    file: UploadFile = File(...),
    name: str = Form(...),
    task_type: Literal["obb","segment"] = Form(...),
    protocol: Literal["claw_capsule_v2","coarse"] = Form(default="claw_capsule_v2"),
    description: str | None = Form(default=None),
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> YoloImportResponse:
    dataset, images, annotations = import_coco(
        session,
        storage,
        await _read_upload(file, settings.max_upload_bytes),
        DatasetCreate(name=name, description=description, task_type=task_type, protocol=protocol),
        limits=YoloArchiveLimits(
            max_members=settings.max_yolo_archive_members,
            max_member_bytes=settings.max_yolo_archive_member_bytes,
            max_total_uncompressed_bytes=settings.max_yolo_archive_uncompressed_bytes,
            max_compression_ratio=settings.max_yolo_archive_compression_ratio,
        ),
    )
    return YoloImportResponse(dataset=_dataset_responses(session, [dataset])[0], imported_images=images, imported_annotations=annotations)


@router.get("", response_model=list[DatasetResponse])
def get_datasets(session: Session = Depends(get_session)) -> list[DatasetResponse]:
    return _dataset_responses(session, list_datasets(session))


@router.post("", response_model=DatasetResponse, status_code=201)
def post_dataset(payload: DatasetCreate, session: Session = Depends(get_session)) -> DatasetResponse:
    return _dataset_response(create_dataset(session, payload))


@router.get("/{dataset_id}", response_model=DatasetDetailResponse)
def get_dataset_detail(dataset_id: str, session: Session = Depends(get_session)) -> DatasetDetailResponse:
    dataset = get_dataset(session, dataset_id)
    classes = list_classes(session, dataset_id)
    return DatasetDetailResponse(
        **_dataset_responses(session, [dataset])[0].model_dump(),
        classes=[_class_response(item) for item in classes],
        image_total=dataset.image_count,
    )


@router.patch("/{dataset_id}", response_model=DatasetResponse)
def patch_dataset(dataset_id: str, payload: DatasetUpdate, session: Session = Depends(get_session)) -> DatasetResponse:
    return _dataset_response(update_dataset(session, dataset_id, payload))


@router.delete("/{dataset_id}", status_code=204, response_class=Response, response_model=None)
def remove_dataset(dataset_id: str, payload: DatasetDeleteConfirmation, session: Session = Depends(get_session), storage: Storage = Depends(get_storage)) -> None:
    delete_dataset(session, storage, dataset_id, confirmed_name=payload.name)


@router.get("/{dataset_id}/classes", response_model=list[ClassLabelResponse])
def get_classes(dataset_id: str, session: Session = Depends(get_session)) -> list[ClassLabelResponse]:
    return [_class_response(item) for item in list_classes(session, dataset_id)]


@router.post("/{dataset_id}/classes", response_model=ClassLabelResponse, status_code=201)
def post_class(dataset_id: str, payload: ClassLabelCreate, session: Session = Depends(get_session)) -> ClassLabelResponse:
    return _class_response(create_class(session, dataset_id, payload))


@router.put("/{dataset_id}/classes/{class_id}", response_model=ClassLabelResponse)
def put_class(dataset_id: str, class_id: str, payload: ClassLabelUpdate, session: Session = Depends(get_session)) -> ClassLabelResponse:
    return _class_response(update_class(session, dataset_id, class_id, payload))


@router.delete("/{dataset_id}/classes/{class_id}", status_code=204, response_class=Response, response_model=None)
def remove_class(dataset_id: str, class_id: str, session: Session = Depends(get_session)) -> None:
    delete_class(session, dataset_id, class_id)


@router.get("/{dataset_id}/images", response_model=ImagePage)
def get_images(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
    session: Session = Depends(get_session),
) -> ImagePage:
    dataset = get_dataset(session, dataset_id)
    items = list_images(session, dataset_id)
    from app.dataset.annotation.service import image_rois
    page_items = items[offset:offset+limit]
    page_ids = [item.id for item in page_items]
    class_ids_by_img: dict[str, set[str]] = {}
    if page_ids:
        blind_ids = {item.id for item in page_items if (item.review or {}).get("blind_mode") is True}
        ann_rows = session.execute(
            select(Annotation.image_id, Annotation.class_id, Annotation.source)
            .where(Annotation.image_id.in_(page_ids), Annotation.ignore.is_(False))
        ).all()
        for img_id, cid, src in ann_rows:
            if img_id in blind_ids and src == "auto":
                continue
            class_ids_by_img.setdefault(img_id, set()).add(cid)
    responses=[]
    for item in page_items:
        response=_image_response(item)
        response.rois=image_rois(session,item.id,protocol=dataset.protocol,image=item)
        response.class_ids=sorted(class_ids_by_img.get(item.id, ()))
        responses.append(response)
    return ImagePage(items=responses,total=len(items))


@router.post("/{dataset_id}/images/upload", response_model=UploadImagesResponse, status_code=201)
async def upload_images(
    dataset_id: str,
    files: list[UploadFile] = File(...),
    split: SplitName = Form(default="train"),
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> UploadImagesResponse:
    uploads: list[tuple[str, bytes]] = []
    total = 0
    for file in files:
        content = await file.read(settings.max_upload_bytes - total + 1)
        total += len(content)
        if total > settings.max_upload_bytes:
            raise ValidationError("upload_too_large", "The combined image upload exceeds the configured limit.")
        uploads.append((file.filename or "image", content))
    items = add_uploaded_images(session, storage, dataset_id, uploads, split)
    return UploadImagesResponse(imported=len(items), items=[_image_response(item) for item in items])


@router.post("/{dataset_id}/images/scan", response_model=ScanImagesResponse)
def scan_dataset_images(
    dataset_id: str,
    payload: ScanImagesRequest,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> ScanImagesResponse:
    return scan_images(session, storage, dataset_id, payload.path, payload.recursive, payload.split)


@router.patch("/{dataset_id}/images/{image_id}", response_model=ImageItemResponse)
def patch_image(
    dataset_id: str,
    image_id: str,
    payload: ImageSplitUpdate,
    session: Session = Depends(get_session),
) -> ImageItemResponse:
    image = get_image(session, image_id)
    if image.dataset_id != dataset_id:
        raise NotFoundError("image_not_found", "Image was not found in this dataset.")
    return _image_response(update_image_split(session, image_id, payload.split))


@router.post("/{dataset_id}/images/bulk-split", response_model=SplitOperationResponse)
def bulk_update_image_split(dataset_id: str, payload: BulkImageSplitUpdate, session: Session = Depends(get_session)) -> SplitOperationResponse:
    return update_image_splits(session, dataset_id, payload)


@router.post("/{dataset_id}/images/auto-split", response_model=SplitOperationResponse)
def auto_split_dataset_images(dataset_id: str, payload: AutoSplitRequest, session: Session = Depends(get_session)) -> SplitOperationResponse:
    return auto_split_images(session, dataset_id, payload)


@router.delete("/{dataset_id}/images/{image_id}", status_code=204, response_class=Response, response_model=None)
def remove_image(
    dataset_id: str,
    image_id: str,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> None:
    image = get_image(session, image_id)
    if image.dataset_id != dataset_id:
        raise NotFoundError("image_not_found", "Image was not found in this dataset.")
    delete_image(session, storage, image_id)


@router.get("/{dataset_id}/images/{image_id}/annotations", response_model=list[AnnotationResponse])
def get_image_annotations(dataset_id: str, image_id: str, session: Session = Depends(get_session)) -> list[AnnotationResponse]:
    image = get_image(session, image_id)
    if image.dataset_id != dataset_id:
        raise NotFoundError("image_not_found", "Image was not found in this dataset.")
    return list_annotations(session, image_id)


@router.put("/{dataset_id}/images/{image_id}/annotations", response_model=list[AnnotationResponse])
def put_image_annotations(
    dataset_id: str,
    image_id: str,
    payload: ReplaceAnnotationsRequest,
    session: Session = Depends(get_session),
) -> list[AnnotationResponse]:
    image = get_image(session, image_id)
    if image.dataset_id != dataset_id:
        raise NotFoundError("image_not_found", "Image was not found in this dataset.")
    return replace_annotations(session, image_id, payload.annotations, expected_version=payload.expected_version, review=payload.review)


@router.post("/{dataset_id}/validate", response_model=ValidationReport)
def validate_dataset_route(
    dataset_id: str,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> ValidationReport:
    return validate_dataset(session, storage, dataset_id)


@router.get("/{dataset_id}/quality/report", response_model=DatasetQualityReport)
def get_dataset_quality_report(dataset_id: str, session: Session = Depends(get_session)) -> DatasetQualityReport:
    return DatasetQualityService().report(session, dataset_id)


@router.get("/{dataset_id}/duplicates", response_model=DuplicateReport)
def get_duplicate_report(
    dataset_id: str,
    phash_distance: int = Query(default=8, ge=0, le=64),
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> DuplicateReport:
    return DuplicateReport.model_validate(DuplicateDetector().analyze(list_images(session, dataset_id), storage, phash_distance))


@router.post("/{dataset_id}/tile", response_model=TileDatasetResponse, status_code=201)
def tile_dataset(
    dataset_id: str,
    payload: TileDatasetRequest,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> TileDatasetResponse:
    return DatasetTiler().create(session, storage, dataset_id, payload)


@router.post("/{dataset_id}/export/local", response_model=LocalExportResponse, status_code=201)
def export_to_local(
    dataset_id: str,
    payload: LocalExportRequest,
    request: Request,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> LocalExportResponse:
    from app.dataset.exchange.task_export import export_task

    origin = request.headers.get("origin")
    local_origin = f"{request.url.scheme}://{request.url.netloc}"
    if request.url.hostname not in {"localhost", "127.0.0.1", "::1"} or (
        origin and origin not in (local_origin, *settings.cors_origins)
    ):
        raise ValidationError("local_export_origin", "请从本机标注平台执行本地导出。")

    directory = Path(payload.directory.strip().strip('"'))
    if not directory.is_absolute() or directory.drive.startswith(("\\\\", "//")):
        raise ValidationError("export_directory_absolute", "请输入本机目录的完整路径，例如 D:\\数据集导出。")
    dataset = get_dataset(session, dataset_id)
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in dataset.name)[:48].strip("_-") or "dataset"
    scope = payload.scope
    format_name = "project" if scope == "archive" else payload.format
    class_mode = "detailed" if scope == "archive" else payload.class_mode
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        directory = directory.resolve()
        if directory.drive.startswith(("\\\\", "//")) or not directory.is_dir():
            raise ValidationError("export_directory_missing", "该本机目录不存在，请在资源管理器中创建后再导出。")
        filename = f"{name}_{scope}_{format_name}_{class_mode}_{stamp}_{new_id('export')[-8:]}.zip"
        destination = directory / filename
        with TemporaryDirectory(prefix=".label-export-", dir=directory) as staging:
            archive = export_task(
                session, storage, dataset_id, format="yolo" if scope == "archive" else payload.format,
                scope=scope, class_mode=class_mode, output=Path(staging) / filename,
            )
            archive.rename(destination)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValidationError("export_write_failed", "无法写入导出包，请检查目录权限、路径和磁盘空间。") from exc
    return LocalExportResponse(path=str(destination))


@router.get("/{dataset_id}/export/yolo")
def export_yolo_archive(dataset_id: str, scope: str = "foreign", class_mode: Literal["detailed","merged_foreign"] = "detailed", session: Session = Depends(get_session), storage: Storage = Depends(get_storage)):
    from app.dataset.exchange.task_export import export_task
    out=export_task(session,storage,dataset_id,scope=scope,class_mode=class_mode)
    return FileResponse(out,media_type="application/zip",filename=f"{dataset_id}_{scope}.zip")


@router.get("/{dataset_id}/export/coco")
def export_coco_archive(dataset_id: str, class_mode: Literal["detailed","merged_foreign"] = "detailed", session: Session = Depends(get_session), storage: Storage = Depends(get_storage)):
    from app.dataset.exchange.task_export import export_task
    out=export_task(session,storage,dataset_id,format="coco",scope="segment",class_mode=class_mode)
    return FileResponse(out,media_type="application/zip",filename=f"{dataset_id}_segment_coco.zip")


@router.get("/{dataset_id}/export/project")
def export_project(dataset_id: str, session: Session = Depends(get_session), storage: Storage = Depends(get_storage)):
    from app.dataset.exchange.task_export import export_task
    out=export_task(session,storage,dataset_id,scope="archive")
    return FileResponse(out,media_type="application/zip",filename=f"{dataset_id}_project.zip")


@file_router.get("/{image_id}/file", name="get_image_file")
def get_image_file(image_id: str, session: Session = Depends(get_session), storage: Storage = Depends(get_storage)) -> FileResponse:
    image = get_image(session, image_id)
    path = storage.image_path(image.dataset_id, image.storage_name)
    if not path.is_file():
        raise NotFoundError("image_file_not_found", "The managed image file was not found.")
    return FileResponse(path, media_type=_media_type(path), filename=image.file_name)


def _media_type(path: Path) -> str:
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "application/octet-stream")


@router.get("/{dataset_id}/images/{image_id}/review")
def get_review(dataset_id: str, image_id: str, session: Session = Depends(get_session)):
    from app.dataset.annotation.service import image_rois
    image = get_image(session,image_id)
    if image.dataset_id != dataset_id: raise NotFoundError("image_not_found","图片不属于此数据集。")
    return {"review":image.review,"version":image.version,"rois":image_rois(session,image_id,image=image)}


@router.patch("/{dataset_id}/images/{image_id}/review")
def patch_review(dataset_id: str, image_id: str, payload: dict, session: Session = Depends(get_session)):
    from app.core.schemas import AnnotationInput
    image = get_image(session,image_id)
    if image.dataset_id != dataset_id: raise NotFoundError("image_not_found","图片不属于此数据集。")
    items = [AnnotationInput(**a.model_dump()) for a in list_annotations(session,image_id)]
    replace_annotations(session,image_id,items,expected_version=payload.get("expected_version"),review=payload.get("review",{}))
    return get_review(dataset_id,image_id,session)


@router.get("/{dataset_id}/images/{image_id}/history")
def image_history(dataset_id: str, image_id: str, session: Session = Depends(get_session)):
    from app.core.models import AnnotationRevision
    image = get_image(session,image_id)
    if image.dataset_id != dataset_id: raise NotFoundError("image_not_found","图片不属于此数据集。")
    revisions = [{"version":r.version,"saved_at":r.saved_at,"snapshot":r.snapshot} for r in session.scalars(select(AnnotationRevision).where(AnnotationRevision.image_id == image_id).order_by(AnnotationRevision.version.desc()))]
    if (image.review or {}).get("blind_mode") is True:
        for revision in revisions:
            snapshot = revision["snapshot"]
            if "annotations" in snapshot:
                revision["snapshot"] = {
                    **snapshot,
                    "annotations": [ann for ann in snapshot["annotations"] if ann.get("source") != "auto"],
                }
    return revisions


@router.get("/{dataset_id}/review-sample")
def review_sample(dataset_id: str, session: Session = Depends(get_session)):
    import hashlib, math
    images = list_images(session,dataset_id)
    selected = sorted(images,key=lambda i:hashlib.sha256(i.id.encode()).hexdigest())[:math.ceil(len(images)*.1)]
    return {"fraction":.1,"iou_threshold":.85,"image_ids":[i.id for i in selected]}


@router.post("/{dataset_id}/images/{image_id}/double-review")
def double_review(dataset_id: str, image_id: str, payload: dict, session: Session = Depends(get_session)):
    from app.dataset.annotation.double_review import submit_double_review
    image=get_image(session,image_id)
    if image.dataset_id!=dataset_id:raise NotFoundError("image_not_found","图片不属于此数据集。")
    return submit_double_review(session,image_id,payload.get("reviewer"),payload.get("annotations",[]),payload.get("expected_version"))
