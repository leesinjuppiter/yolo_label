"""Shared paths and IDs for the isolated label experiment."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
LABEL = HERE.parents[2]
ROOT = LABEL.parent
sys.path.insert(0, str(LABEL / "backend"))

SOURCE = LABEL / ".local/labels.db"
DATA = HERE / "data"
OLD = "explore_rod_obb"
NEW = "chs_v3_explore_rod_sam3"
PORT = 5198


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readonly(path, frozen=False):
    # Immutable mode is only safe for a verified frozen SQLite file without WAL.
    if frozen and any(Path(str(path) + x).exists() for x in ("-wal", "-journal")):
        raise RuntimeError(f"源库有写入日志，暂勿复制 {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro" + ("&immutable=1" if frozen else ""), uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def db_url(path):
    return "sqlite:///" + path.resolve().as_posix()
