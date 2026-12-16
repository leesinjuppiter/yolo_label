"""Copy the coal dataset into shared assets and preserve source annotation snapshots.

Uses only the standard library. Sources are never modified. Re-running verifies
existing assets and rewrites deterministic manifests, not platform review data.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import zipfile
from class_recovery import ClassRecovery, extend_classes, recover_record

RAW_CLASSES = {0: "coal", 1: "rockbolt", 2: "mesh", 3: "stick", 4: "board", 5: "cap", 6: "bottle"}
ARCHIVES = {
    "b1189_local": "4911_B1189_foreign_material_0p5L_YOLO_OBB_val_v3_pending_review.zip",
    "t724_test": "4911_T724_independent_test_foreign_YOLO_OBB.zip",
}
COLORS = ["#f4b942", "#48bb78", "#38bdf8", "#f472b6", "#a78bfa", "#fb923c", "#2dd4bf"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jpeg_size(content):
    """Read JPEG SOF dimensions without image dependencies."""
    offset = 2
    while offset < len(content):
        if content[offset] != 255:
            offset += 1
            continue
        while content[offset] == 255:
            offset += 1
        marker = content[offset]
        offset += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        length = struct.unpack(">H", content[offset:offset + 2])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            height, width = struct.unpack(">HH", content[offset + 3:offset + 7])
            return width, height
        offset += length
    raise ValueError("JPEG dimensions not found")


def geometry(points):
    """Preserve clipped quadrilaterals as polygons rather than silently fitting."""
    edges = [(points[(i + 1) % 4][0] - points[i][0], points[(i + 1) % 4][1] - points[i][1]) for i in range(4)]
    lengths = [math.hypot(*edge) for edge in edges]
    tolerance = 0.02  # 0.02 original pixels, above YOLO decimal rounding noise.
    rectangular = min(lengths) > 0 and all(
        abs(edges[i][0] + edges[i + 2][0]) <= tolerance and abs(edges[i][1] + edges[i + 2][1]) <= tolerance
        for i in (0, 1)
    ) and abs(sum(a * b for a, b in zip(edges[0], edges[1]))) / max(lengths[0], lengths[1]) <= tolerance
    if not rectangular:
        return {"type": "polygon", "polygon": points, "attributes": {"original_type": "obb", "original_points": points, "clipped_quadrilateral": True, "segmentation_ground_truth": False}}
    return {"type": "obb", "obb": {"cx": sum(p[0] for p in points) / 4, "cy": sum(p[1] for p in points) / 4, "width": lengths[0], "height": lengths[1], "angle": math.degrees(math.atan2(edges[0][1], edges[0][0]))}, "attributes": {"original_points": points}}


def annotations(text, dataset_id, sample_id, width, height, classes, frame=None):
    result = []
    foreign = iter((frame or {}).get("foreign", []))
    material = iter((frame or {}).get("material_ids", []))
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 9:
            raise ValueError(f"{sample_id}:{line_no}: expected class + 4 corner pairs")
        class_id = int(values[0])
        coords = [float(v) for v in values[1:]]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError(f"{sample_id}:{line_no}: invalid normalized coordinates")
        name = classes[class_id]
        kind = "material" if name in ("coal", "surrounding_material") else "foreign"
        meta = next(foreign, {}) if frame and kind == "foreign" else {}
        legacy_id = meta.get("id") if meta else next(material, None) if frame and kind == "material" else None
        object_id = legacy_id or f"row-{line_no}"
        stable_id = f"{dataset_id}:{sample_id}:{object_id}"
        instance_id = f"{sample_id}:{object_id}"
        shape = geometry([[coords[i] * width, coords[i + 1] * height] for i in range(0, 8, 2)])
        shape["attributes"].update(subtype=meta.get("subtype", name), original_class_id=class_id, source_line=line_no)
        result.append({"id": stable_id, "instance_id": instance_id, "class_name": name, "kind": kind, "subtype": meta.get("subtype", name), "source": "imported", "occluded": False, "ignore": False, "visible_fraction": None, **shape})
    return result


def write_manifest(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--archives", type=Path, default=Path(Path.home() / "Desktop/new_dataset"))
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    class_resolver = ClassRecovery(args.archives)
    root, output = workspace / "dataset_root", workspace / "dataset"
    assets = output / "images"
    assets.mkdir(parents=True, exist_ok=True)
    source_manifest = args.archives / "sample_manifest.csv"
    source_groups = {}
    with source_manifest.open(encoding="utf-8-sig", newline="") as stream:
        for source_row in csv.DictReader(stream):
            source_name = Path(source_row["source_image"]).name
            group = source_row["capture_group"].strip()
            if source_name in source_groups and source_groups[source_name] != group:
                raise ValueError(f"Conflicting capture groups: {source_name}")
            source_groups[source_name] = group
    report = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(), "image_copy_mismatches": [], "source_files": {}, "datasets": {}}
    records, lookup = [], {}
    classes = [{"name": name, "color": COLORS[i], "kind": "material" if name == "coal" else "foreign"} for i, name in RAW_CLASSES.items()]
    for image in sorted((root / "images").rglob("*.jpg")):
        content = image.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        target = assets / (digest + image.suffix.lower())
        if not target.exists():
            shutil.copy2(image, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Asset checksum mismatch: {target}")
        width, height = jpeg_size(content)
        if not source_groups.get(image.name):
            raise ValueError(f"Source manifest capture group missing: {image.name}")
        source_split = image.parent.name
        label = root / "labels" / source_split / (image.stem + ".txt")
        row = {"id": f"d4911_raw:{image.stem}", "sample_id": image.stem, "file_name": image.name, "image_sha256": digest, "asset_path": f"images/{target.name}", "storage_name": f"@asset/{target.name}", "width": width, "height": height, "split": "unassigned", "source_split": source_split, "source_group_id": source_groups[image.name], "review": {"foreign_reviewed": False, "negative": False, "legacy_material_reviewed": False, "roi_reviewed": False, "segmentation_reviewed": False, "note": "原始粗标注，未确认完整性", "reviewer": ""}, "version": 0, "annotations": annotations(label.read_text(encoding="utf-8-sig"), "d4911_raw", image.stem, width, height, RAW_CLASSES)}
        if image.name in lookup:
            raise ValueError(f"Duplicate source name: {image.name}")
        lookup[image.name] = row
        records.append(row)
    source_raw = output / "sources" / "dataset_root"
    shutil.copytree(root / "labels", source_raw / "labels", dirs_exist_ok=True)
    for path in root.iterdir():
        if path.is_file():
            shutil.copy2(path, source_raw / path.name)
    shutil.copy2(source_manifest, output / "sources" / "sample_manifest.csv")
    datasets = [{"id": "d4911_raw", "name": "4911 全局粗标注底库", "description": "原始七类标签完整保留；旧划分仅作来源记录，未复核数据不自动进入训练。", "task_type": "obb", "protocol": "coarse", "classes": classes}]
    all_rows = {"d4911_raw": records}
    selected, hashes, capture_groups = set(), {}, {}
    for dataset_id, archive_name in ARCHIVES.items():
        archive_path = args.archives / archive_name
        report["source_files"][archive_name] = {"sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(), "bytes": archive_path.stat().st_size}
        destination = output / "sources" / dataset_id
        rows = []
        with zipfile.ZipFile(archive_path) as archive:
            frames = {f["name"]: f for f in json.loads(archive.read("review/frames.json"))}
            for entry in archive.namelist():
                if not entry.endswith("/") and not entry.startswith("images/"):
                    path = destination / entry
                    if not path.resolve().is_relative_to(destination.resolve()):
                        raise ValueError("Unsafe archive member")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(entry))
            for entry in archive.namelist():
                if not entry.startswith("images/") or not entry.lower().endswith(".jpg"):
                    continue
                split, file_name = entry.split("/")[1:]
                frame = frames[file_name]
                original = lookup[file_name]
                if frame["capture_group"] != source_groups[file_name]:
                    raise ValueError(f"Capture group disagreement between archive and source manifest: {file_name}")
                digest = hashlib.sha256(archive.read(entry)).hexdigest()
                if digest != original["image_sha256"] or frame.get("image_sha256", digest) != digest:
                    raise ValueError(f"Source mismatch: {file_name}")
                selected.add(file_name)
                hashes.setdefault(split, set()).add(digest)
                capture_groups.setdefault(split, set()).add(frame["capture_group"])
                negative = frame["negative"]
                review = {"foreign_reviewed": frame["foreign_reviewed"], "negative": negative, "legacy_material_reviewed": dataset_id == "b1189_local" and not negative, "roi_reviewed": False, "segmentation_reviewed": False, "note": frame.get("note", ""), "reviewer": "source_review"}
                if dataset_id == "b1189_local":
                    review.update(legacy_review_confirmation={"basis": "用户于本次任务明确确认0.5L物料已人工复核", "confirmed_on": "2026-11-26", "original_material_reviewed": frame.get("material_reviewed", False)})
                label = "labels/" + split + "/" + Path(file_name).stem + ".txt"
                classes_map = {0: "foreign", 1: "surrounding_material"} if dataset_id == "b1189_local" else {0: "foreign"}
                rows.append({**{k: v for k, v in original.items() if k not in ("id", "sample_id", "review", "annotations", "version")}, "id": f"{dataset_id}:{frame['id']}", "sample_id": frame["id"], "split": split, "source_group_id": frame["capture_group"], "source_review": frame, "review": review, "version": 0, "annotations": annotations(archive.read(label).decode("utf-8-sig"), dataset_id, frame["id"], original["width"], original["height"], classes_map, frame)})
        all_rows[dataset_id] = [recover_record(row, class_resolver) for row in rows]
        datasets.append({"id": dataset_id, "name": "1189 训练 + 300 验证 · 0.5L 已复核" if dataset_id == "b1189_local" else "724 独立异物测试集", "description": "旧0.5L人工复核已确认；正式ROI扩大区域待补标。" if dataset_id == "b1189_local" else "全帧异物已复核；无颗粒精标；固定测试用途。", "task_type": "obb", "protocol": "legacy_0p5L" if dataset_id == "b1189_local" else "plan_v1_2", "classes": extend_classes([{"name": name, "color": COLORS[i], "kind": "foreign" if i == 0 else "material"} for i, name in classes_map.items()])})
    reserved = {group: split for split, groups in capture_groups.items() for group in groups}
    for row in records:
        row["reserved_group_split"] = reserved.get(row["source_group_id"])
    pool = []
    for original in records:
        if original["file_name"] in selected:
            continue
        sample_id = original["sample_id"]
        row = {**original, "id": f"candidate_pool:{sample_id}", "reserved_group_split": reserved.get(original["source_group_id"]), "annotations": [{**ann, "id": ann["id"].replace("d4911_raw:", "candidate_pool:", 1)} for ann in original["annotations"]]}
        pool.append(row)
    all_rows["candidate_pool"] = pool
    datasets.append({"id": "candidate_pool", "name": "2698 待整理候选池", "description": "保留粗标参考；未分配训练用途，按采集组排除验证与测试泄漏。", "task_type": "obb", "protocol": "coarse", "classes": classes})
    for definition in datasets:
        dataset_id = definition["id"]
        rows = all_rows[dataset_id]
        definition.update(manifest=f"manifests/datasets/{dataset_id}.jsonl", image_count=len(rows))
        write_manifest(output / definition["manifest"], rows)
        report["datasets"][dataset_id] = {"images": len(rows), "splits": dict(Counter(r["split"] for r in rows)), "annotations": sum(len(r["annotations"]) for r in rows), "classes": dict(Counter(a["class_name"] for r in rows for a in r["annotations"])), "clipped_quadrilaterals_preserved": sum(a["attributes"].get("clipped_quadrilateral", False) for r in rows for a in r["annotations"]), "confirmed_negative": sum(r["review"]["negative"] for r in rows)}
    report.update(capture_group_source="sources/sample_manifest.csv", capture_group_source_sha256=hashlib.sha256(source_manifest.read_bytes()).hexdigest(), unique_source_images=len(records), unique_asset_hashes=len({r["image_sha256"] for r in records}), reviewed_images=len(selected), candidate_images=len(pool), cross_split_hash_overlap={f"{a}-{b}": len(hashes[a] & hashes[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}, cross_split_group_overlap={f"{a}-{b}": sorted(capture_groups[a] & capture_groups[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]})
    assert len(records) == 4911 and len(pool) == 2698
    assert not any(report["cross_split_hash_overlap"].values()) and not any(report["cross_split_group_overlap"].values())
    write_json(output / "manifests/catalog.json", {"schema_version": 1, "asset_root": "images", "datasets": datasets, "migration": {"legacy_material_review_confirmation": "user-confirmed 2026-11-26", "formal_roi": "R=max(2.5D,200px)", "source_splits_preserved_as_metadata": True}})
    write_json(output / "reports/preparation_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
