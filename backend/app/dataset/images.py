from __future__ import annotations

import random
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.models import ImageItem
from app.core.schemas import AutoSplitRequest, BulkImageSplitUpdate, ScanImagesResponse, SplitName, SplitOperationResponse
from app.core.storage import SUPPORTED_IMAGE_SUFFIXES, Storage
from app.dataset.service import get_dataset, refresh_dataset_counts


def get_image(session: Session, image_id: str) -> ImageItem:
    image = session.get(ImageItem, image_id)
    if image is None:
        raise NotFoundError("image_not_found", "Image was not found.")
    return image


def list_images(session: Session, dataset_id: str) -> list[ImageItem]:
    get_dataset(session, dataset_id)
    query = select(ImageItem).where(ImageItem.dataset_id == dataset_id).order_by(ImageItem.created_at, ImageItem.id)
    return list(session.scalars(query))


def _stage_image(session, storage, dataset_id, original_name, content, split):
    from hashlib import sha256
    digest = sha256(content).hexdigest()
    existing = session.scalar(select(ImageItem).where(ImageItem.dataset_id==dataset_id,ImageItem.source_checksum==digest))
    if existing: return existing
    image_id = new_id("img")
    suffix = Path(original_name).suffix.lower()
    storage.safe_storage_name(original_name,image_id)
    storage_name = "@asset/"+digest+suffix
    path = storage.image_path(dataset_id,storage_name)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file(): width,height = storage._verify_image(path)
    else: width,height = storage.write_image(dataset_id,storage_name,content)
    image = ImageItem(id=image_id,dataset_id=dataset_id,file_name=Path(original_name).name,storage_name=storage_name,width=width,height=height,split=split,status="unannotated",source_checksum=digest)
    check_split(session,image,split)
    session.add(image)
    session.flush()
    return image


def add_uploaded_images(
    session: Session,
    storage: Storage,
    dataset_id: str,
    uploads: list[tuple[str, bytes]],
    split: SplitName,
) -> list[ImageItem]:
    get_dataset(session, dataset_id)
    staged: list[ImageItem] = []
    try:
        for file_name, content in uploads:
            staged.append(_stage_image(session, storage, dataset_id, file_name, content, split))
        session.flush()
        refresh_dataset_counts(session, dataset_id)
        session.commit()
    except Exception:
        session.rollback()
        for image in staged:
            if not image.storage_name.startswith("@asset/"):
                storage.image_path(dataset_id, image.storage_name).unlink(missing_ok=True)
        raise
    for image in staged:
        session.refresh(image)
    return staged


def scan_images(
    session: Session,
    storage: Storage,
    dataset_id: str,
    requested_path: str,
    recursive: bool,
    split: SplitName,
) -> ScanImagesResponse:
    get_dataset(session, dataset_id)
    root = storage.resolve_import_directory(requested_path)
    paths = sorted(path for path in (root.rglob("*") if recursive else root.iterdir()) if path.is_file())
    total_found = len(paths)
    skipped = 0
    invalid = 0
    uploads: list[tuple[str, bytes]] = []
    for path in paths:
        if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            skipped += 1
            continue
        try:
            resolved = storage.resolve_import_file(path)
            uploads.append((path.name, resolved.read_bytes()))
        except (OSError, ValidationError):
            invalid += 1
    imported = 0
    for file_name, content in uploads:
        try:
            add_uploaded_images(session, storage, dataset_id, [(file_name, content)], split)
            imported += 1
        except ValidationError:
            invalid += 1
    return ScanImagesResponse(total_found=total_found, imported=imported, skipped=skipped, invalid=invalid)


def update_image_split(session: Session, image_id: str, split: SplitName) -> ImageItem:
    image = get_image(session, image_id)
    check_split(session,image,split)
    image.split = split
    session.commit()
    session.refresh(image)
    return image


def split_counts(session: Session, dataset_id: str) -> dict[SplitName, int]:
    counts: dict[SplitName, int] = {"train": 0, "val": 0, "test": 0}
    counts.update(dict(session.execute(select(ImageItem.split, func.count(ImageItem.id)).where(ImageItem.dataset_id == dataset_id).group_by(ImageItem.split)).all()))
    return counts


def update_image_splits(session: Session, dataset_id: str, payload: BulkImageSplitUpdate) -> SplitOperationResponse:
    get_dataset(session, dataset_id)
    ids = list(dict.fromkeys(payload.image_ids))
    images = list(session.scalars(select(ImageItem).where(ImageItem.dataset_id == dataset_id, ImageItem.id.in_(ids))))
    if len(images) != len(ids):
        raise NotFoundError("image_not_found", "One or more images were not found in this dataset.")
    for image in images:
        check_split(session,image,payload.split)
        image.split = payload.split
    session.commit()
    return SplitOperationResponse(updated=len(images), split_counts=split_counts(session, dataset_id))


def auto_split_images(session, dataset_id, payload):
    """Assign only unassigned images, keeping capture groups together."""
    get_dataset(session,dataset_id)
    images = list_images(session,dataset_id)
    groups = {}
    for image in images:
        if image.split == "unassigned": groups.setdefault(image.source_group_id or image.id,[]).append(image)
    keys = list(groups)
    random.Random(payload.seed).shuffle(keys)
    ratios = {"train":payload.train_ratio,"val":payload.val_ratio,"test":payload.test_ratio}
    counts = split_counts(session,dataset_id)
    updated = 0
    for key in keys:
        rows = groups[key]
        assigned = set(session.scalars(select(ImageItem.split).where(ImageItem.source_group_id == key,ImageItem.split != "unassigned")))
        reserved = {i.review.get("reserved_group_split") for i in rows if i.review.get("reserved_group_split")}
        fixed = assigned | reserved
        if len(fixed) > 1: raise ValidationError("capture_group_conflict","采集组已有冲突划分，请先人工处理。")
        split = next(iter(fixed)) if fixed else min((k for k in ratios if ratios[k]>0),key=lambda k:counts[k]/ratios[k])
        for image in rows:
            check_split(session,image,split)
            image.split = split
            updated += 1
        counts[split] += len(rows)
    session.commit()
    return SplitOperationResponse(updated=updated,split_counts=split_counts(session,dataset_id))


def delete_image(session: Session, storage: Storage, image_id: str) -> None:
    image = get_image(session, image_id)
    dataset_id = image.dataset_id
    path = storage.image_path(dataset_id, image.storage_name)
    session.delete(image)
    session.flush()
    refresh_dataset_counts(session, dataset_id)
    session.commit()
    if not image.storage_name.startswith("@asset/"):
        path.unlink(missing_ok=True)


def check_split(session, image, split):
    if image.dataset_id == "t724_test" and split != "test":
        raise ValidationError("fixed_test_split", "独立测试集不能改为训练或验证。")
    reserved = (image.review or {}).get("reserved_group_split")
    if reserved and split != "unassigned" and split != reserved:
        raise ValidationError("reserved_capture_group", "该采集组已有固定用途，不能跨集合分配。")
    if split != "unassigned" and image.source_checksum:
        checksum_conflict=session.scalar(select(ImageItem.id).where(ImageItem.source_checksum == image.source_checksum,ImageItem.split.not_in([split,"unassigned"]),ImageItem.id != image.id))
        if checksum_conflict:raise ValidationError("image_split_leakage","相同图片已属于另一固定集合，不能重复分配。")
    if split != "unassigned" and image.source_group_id:
        conflicting = session.scalar(select(ImageItem.id).where(ImageItem.source_group_id == image.source_group_id,ImageItem.split.not_in([split,"unassigned"]),ImageItem.id != image.id))
        if conflicting:
            raise ValidationError("capture_group_leakage", "该采集组已在另一个集合中，不能跨集合分配。")
