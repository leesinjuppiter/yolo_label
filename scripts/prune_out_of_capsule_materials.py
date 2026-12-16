"""Remove material annotations outside every claw capsule on their image."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / ".local" / "labels.db"
DEFAULT_DATASET = "chs_v3_train"
DEFAULT_STATUS = "capsule_ready"

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "backend"))

from app.core.schemas import OBB
from app.dataset.annotation.geometry import obb_corners
from app.dataset.annotation.roi import claw_capsule


def _point_segment_distance_sq(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    px, py = point[0] - start[0], point[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return px * px + py * py
    t = max(0.0, min(1.0, (px * dx + py * dy) / length_sq))
    return (px - t * dx) ** 2 + (py - t * dy) ** 2


def poly_intersects_capsule(poly: Sequence[Sequence[float]], roi: dict) -> bool:
    """Test a convex polygon against the closed, rotated rounded rectangle."""
    if not poly:
        return False

    angle = math.radians(roi["angle"])
    c, s = math.cos(angle), math.sin(angle)
    offsets = [(x - roi["cx"], y - roi["cy"]) for x, y in poly]
    vertices = [(x * c + y * s, -x * s + y * c) for x, y in offsets]
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))
    radius = roi["r"]
    cu = max(roi["width"] / 2 - radius, 0.0)
    cv = max(roi["height"] / 2 - radius, 0.0)

    # Separating-axis test for overlap with the core, including containment.
    axes = [(1.0, 0.0), (0.0, 1.0)]
    axes.extend((y0 - y1, x1 - x0) for (x0, y0), (x1, y1) in edges)
    for ax, ay in axes:
        projections = [u * ax + v * ay for u, v in vertices]
        extent = cu * abs(ax) + cv * abs(ay)
        if min(projections) > extent or max(projections) < -extent:
            break
    else:
        return True

    # For disjoint convex shapes, a closest pair has a vertex on one side.
    radius_sq = radius * radius
    if any(max(abs(u) - cu, 0.0) ** 2 + max(abs(v) - cv, 0.0) ** 2 <= radius_sq for u, v in vertices):
        return True
    core = [(-cu, -cv), (cu, -cv), (cu, cv), (-cu, cv)]
    return any(
        _point_segment_distance_sq(corner, start, end) <= radius_sq
        for corner in core
        for start, end in edges
    )


def _backup(db: Path, dataset: str) -> Path:
    folder = db.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename_dataset = re.sub(r"[^A-Za-z0-9_.-]", "_", dataset)
    path = folder / f"before-prune-wild-materials-{filename_dataset}-{timestamp}.db"
    path.touch(exist_ok=False)
    try:
        # The writer holds BEGIN IMMEDIATE. Use a separate reader for the backup.
        with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(path)) as destination:
                source.backup(destination)
    except Exception:
        path.unlink()
        raise
    return path


def run(
    db: str | Path = DEFAULT_DB,
    dataset: str = DEFAULT_DATASET,
    status: str = DEFAULT_STATUS,
    *,
    apply: bool = False,
) -> dict:
    """Return counts for the proposed or applied deletions."""
    db = Path(db).resolve()
    mode = "rw" if apply else "ro"
    backup_path = None
    skipped_no_foreign = 0
    skipped_no_polygon = 0
    materials_checked = 0
    deletions = []
    affected_images = set()
    by_source = Counter()

    with closing(sqlite3.connect(f"{db.as_uri()}?mode={mode}", uri=True)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
        images = conn.execute(
            "SELECT id, width, height FROM image_items WHERE dataset_id = ? AND status = ?",
            (dataset, status),
        ).fetchall()

        for image in images:
            annotations = conn.execute(
                """
                SELECT a.id, a.kind, a.type, a.obb, a.polygon, a.source, cl.name AS class_name
                FROM annotations AS a
                LEFT JOIN class_labels AS cl ON cl.id = a.class_id
                WHERE a.image_id = ? AND a.dataset_id = ? AND a.kind IN ('foreign', 'material')
                """,
                (image["id"], dataset),
            ).fetchall()
            capsules = []
            for annotation in annotations:
                if annotation["kind"] == "foreign":
                    obb = json.loads(annotation["obb"] or "null")
                    if obb is not None:
                        capsules.append(claw_capsule(obb, annotation["class_name"], image["width"], image["height"]))
            if not capsules:
                skipped_no_foreign += 1
                continue

            for annotation in annotations:
                if annotation["kind"] != "material":
                    continue
                materials_checked += 1
                if annotation["type"] == "obb":
                    obb = json.loads(annotation["obb"] or "null")
                    poly = obb_corners(OBB.model_validate(obb)) if obb is not None else None
                else:
                    poly = json.loads(annotation["polygon"] or "null")
                if not poly:
                    skipped_no_polygon += 1
                    continue
                if not any(poly_intersects_capsule(poly, capsule) for capsule in capsules):
                    deletions.append((annotation["id"], image["id"], dataset))
                    affected_images.add(image["id"])
                    by_source[annotation["source"]] += 1

        if apply:
            backup_path = _backup(db, dataset)
            conn.executemany(
                "DELETE FROM annotations WHERE id = ? AND image_id = ? AND dataset_id = ? AND kind = 'material'",
                deletions,
            )
            updated_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(" ", timespec="microseconds")
            conn.executemany(
                """
                UPDATE image_items SET version = version + 1, updated_at = ?
                WHERE id = ? AND dataset_id = ? AND status = ?
                """,
                ((updated_at, image_id, dataset, status) for image_id in affected_images),
            )

    return {
        "backup_path": backup_path,
        "images_checked": len(images),
        "skipped_no_foreign": skipped_no_foreign,
        "materials_checked": materials_checked,
        "skipped_no_polygon": skipped_no_polygon,
        "deletion_count": len(deletions),
        "deletions_by_source": dict(by_source),
        "affected_images": len(affected_images),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--status", default=DEFAULT_STATUS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", dest="apply", action="store_false", help="Preview deletions (default).")
    modes.add_argument("--apply", action="store_true", help="Back up the database and delete matching materials.")
    parser.set_defaults(apply=False)
    args = parser.parse_args()

    result = run(args.db, args.dataset, args.status, apply=args.apply)
    print(f"Mode: {'apply' if args.apply else 'dry-run'}")
    print(f"Dataset: {args.dataset} | Status: {args.status}")
    print(f"Backup: {result['backup_path'] or 'none (dry-run)'}")
    print(f"Images checked: {result['images_checked']}")
    print(f"skipped_no_foreign: {result['skipped_no_foreign']}")
    print(f"Material boxes checked: {result['materials_checked']}")
    print(f"skipped_no_polygon: {result['skipped_no_polygon']}")
    action = "Deleted" if args.apply else "Would delete"
    print(f"{action}: {result['deletion_count']}")
    for source, count in sorted(result["deletions_by_source"].items()):
        print(f"  {source}: {count}")
    print(f"Affected images: {result['affected_images']}")


if __name__ == "__main__":
    main()
