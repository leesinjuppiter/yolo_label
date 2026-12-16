from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    import_root: Path
    database_url: str
    host: str = "127.0.0.1"
    port: int = 5190
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:5176", "http://localhost:5176")
    max_upload_bytes: int = 2 * 1024 ** 3
    max_yolo_archive_members: int = 50000
    max_yolo_archive_member_bytes: int = 100 * 1024 ** 2
    max_yolo_archive_uncompressed_bytes: int = 10 * 1024 ** 3
    max_yolo_archive_compression_ratio: float = 200.0

    @classmethod
    def from_env(cls):
        root = Path(__file__).resolve().parents[3]
        data = Path(os.getenv("LABEL_DATA_DIR", str(root.parent / "dataset"))).resolve()
        local = root / ".local"
        return cls(root, data, Path(os.getenv("LABEL_IMPORT_ROOT", str(root.parent))).resolve(),
                   os.getenv("LABEL_DATABASE_URL", f"sqlite:///{local / 'labels.db'}"),
                   port=int(os.getenv("LABEL_PORT", "5190")))

    def ensure_directories(self):
        for path in (self.project_root / ".local", self.data_dir, self.import_root):
            path.mkdir(parents=True, exist_ok=True)
