from __future__ import annotations

import io

import re

import shutil

from hashlib import sha256

from pathlib import Path

from typing import BinaryIO

from PIL import Image, UnidentifiedImageError

from app.core.errors import ValidationError

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")

def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False

class Storage:
    def __init__(self, data_dir: Path, import_root: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.import_root = import_root.resolve()
        self.datasets_dir = self.data_dir / "datasets"
        self.exports_dir = self.data_dir / "exports"
        self.training_dir = self.data_dir / "runs" / "training"
        self.evaluation_dir = self.data_dir / "runs" / "evaluation"
        self.auto_annotation_dir = self.data_dir / "runs" / "auto-annotation"
        self.models_dir = self.data_dir / "models"
        self.tmp_dir = self.data_dir / "tmp"
        self.video_imports_dir = self.data_dir / "video-imports"

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.datasets_dir / dataset_id

    def images_dir(self, dataset_id: str) -> Path:
        path = self.dataset_dir(dataset_id) / "images"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def image_path(self, dataset_id: str, storage_name: str) -> Path:
        if storage_name.startswith("@asset/"):
            asset_root = self.data_dir / "images"
            candidate = (asset_root / storage_name[7:]).resolve()
            if not _is_within(candidate, asset_root.resolve()):
                raise ValidationError("unsafe_path", "Asset path escapes managed image directory.")
            return candidate
        candidate = (self.images_dir(dataset_id) / storage_name).resolve()
        if not _is_within(candidate, self.images_dir(dataset_id).resolve()):
            raise ValidationError("unsafe_path", "Image path escapes the managed dataset directory.")
        return candidate

    def resolve_import_directory(self, requested: str) -> Path:
        raw = Path(requested).expanduser()
        candidate = raw.resolve() if raw.is_absolute() else (self.import_root / raw).resolve()
        if not _is_within(candidate, self.import_root):
            raise ValidationError("import_path_outside_root", "Import path must be inside YWA_IMPORT_ROOT.")
        if not candidate.is_dir():
            raise ValidationError("import_directory_missing", "Import directory does not exist.")
        return candidate

    def resolve_import_file(self, candidate: Path) -> Path:
        """Resolve one scanned file without allowing symlinks to escape the import root."""

        resolved = candidate.resolve()
        if not _is_within(resolved, self.import_root):
            raise ValidationError("import_path_outside_root", "Import file must stay inside YWA_IMPORT_ROOT.")
        if not resolved.is_file():
            raise ValidationError("import_file_missing", "Import file does not exist.")
        return resolved

    def safe_storage_name(self, original_name: str, image_id: str) -> str:
        source = Path(original_name).name
        suffix = Path(source).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValidationError("unsupported_image_format", f"Unsupported image format: {suffix or 'unknown'}.")
        stem = _SAFE_NAME.sub("_", Path(source).stem).strip("._") or "image"
        return f"{image_id}_{stem}{suffix}"

    def _verify_image(self, destination: Path) -> tuple[int, int]:
        """Validate a newly written managed image and return its dimensions."""

        try:
            with Image.open(destination) as image:
                image.verify()
            with Image.open(destination) as image:
                width, height = image.size
        except (OSError, UnidentifiedImageError) as exc:
            destination.unlink(missing_ok=True)
            raise ValidationError("invalid_image", "The uploaded file is not a readable image.") from exc
        if width <= 0 or height <= 0:
            destination.unlink(missing_ok=True)
            raise ValidationError("invalid_image_size", "Image dimensions must be greater than zero.")
        return width, height

    def write_image_stream(
        self,
        dataset_id: str,
        storage_name: str,
        source: BinaryIO,
        *,
        max_bytes: int,
        chunk_bytes: int = 1024 * 1024,
    ) -> tuple[int, int]:
        """Stream an image into managed storage without buffering the source in memory."""

        destination = self.image_path(dataset_id, storage_name)
        try:
            total = 0
            with destination.open("wb") as target:
                while chunk := source.read(chunk_bytes):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValidationError("image_too_large", "Image exceeds the configured archive member limit.")
                    target.write(chunk)
        except (OSError, ValidationError):
            destination.unlink(missing_ok=True)
            raise
        return self._verify_image(destination)

    def write_image(self, dataset_id: str, storage_name: str, content: bytes) -> tuple[int, int]:
        return self.write_image_stream(dataset_id, storage_name, io.BytesIO(content), max_bytes=len(content))

    def read_image(self, dataset_id: str, storage_name: str) -> bytes:
        path = self.image_path(dataset_id, storage_name)
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ValidationError("image_read_failed", "Could not read the managed image file.") from exc

    def copy_image(self, source: Path, dataset_id: str, storage_name: str) -> tuple[int, int]:
        try:
            content = source.read_bytes()
        except OSError as exc:
            raise ValidationError("image_read_failed", f"Could not read {source.name}.") from exc
        return self.write_image(dataset_id, storage_name, content)

    def remove_dataset(self, dataset_id: str) -> None:
        root = self.datasets_dir.resolve()
        directory = (root / dataset_id).resolve()
        if directory.parent == root and directory.name == dataset_id and directory.is_dir():
            shutil.rmtree(directory)

    def export_path(self, file_name: str) -> Path:
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        candidate = (self.exports_dir / Path(file_name).name).resolve()
        if not _is_within(candidate, self.exports_dir.resolve()):
            raise ValidationError("unsafe_path", "Export path escapes the managed export directory.")
        return candidate


    def promote_asset(self,dataset_id,storage_name):
        """Move a validated import staging file to its immutable content address."""
        source=self.image_path(dataset_id,storage_name)
        digest=sha256(source.read_bytes()).hexdigest()
        shared_name="@asset/"+digest+source.suffix.lower()
        target=self.image_path(dataset_id,shared_name)
        target.parent.mkdir(parents=True,exist_ok=True)
        if source!=target:
            if target.is_file():source.unlink()
            else:source.replace(target)
        return shared_name,digest
