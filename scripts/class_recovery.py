"""Recover reviewed foreign subtypes using explicit instance identity, never proximity."""
import csv
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

FOREIGN_CLASSES = ("rockbolt", "mesh", "stick", "board", "cap", "bottle")
COLORS = ("#48bb78", "#38bdf8", "#f472b6", "#a78bfa", "#fb923c", "#2dd4bf")


class ClassRecovery:
    def __init__(self, source_dir):
        self.source_dir = Path(source_dir)
        self.rows = {}
        with (self.source_dir / "sample_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                self.rows[Path(row["source_image"]).name] = row
        self.xml_cache = {}

    def resolve(self, file_name, annotation):
        """Only the current generic foreign class is eligible for recovery."""
        if annotation.get("class_name") != "foreign" or annotation.get("kind") != "foreign":
            return None
        attributes = annotation.get("attributes", {})
        if attributes.get("class_recovery"):
            return None
        subtype = attributes.get("subtype", "foreign")
        instance = annotation["id"].rsplit(":", 1)[-1]
        source = self.rows.get(file_name)
        evidence = {"previous_class": "foreign", "reviewed_subtype": subtype, "source_instance_id": instance}
        original = None
        if source and instance.startswith("legacy-") and instance[7:].isdigit():
            relative = Path(source["relative_image"])
            xml = self.source_dir / relative.parent.parent / "legacy_xml" / relative.with_suffix(".xml").name
            if xml.is_file():
                if xml not in self.xml_cache:
                    content = xml.read_bytes()
                    self.xml_cache[xml] = (ET.fromstring(content).findall("object"), hashlib.sha256(content).hexdigest())
                objects, checksum = self.xml_cache[xml]
                ordinal = int(instance[7:])
                if 0 < ordinal <= len(objects):
                    original = objects[ordinal - 1].findtext("name", "").strip()
                    evidence.update(source_xml=str(xml.relative_to(self.source_dir)), source_xml_sha256=checksum, source_object_ordinal=ordinal, original_class=original)
        if original == "stick" and subtype == "board":
            resolved, basis, pending = "stick", "documented_stick_to_board_merge_reversed", False
        elif subtype in FOREIGN_CLASSES:
            resolved, basis = subtype, "reviewed_subtype"
            pending = original is not None and original != subtype
        elif original in FOREIGN_CLASSES:
            resolved, basis, pending = original, "original_xml_same_instance", False
        else:
            resolved, basis, pending = "foreign", "insufficient_specific_evidence", True
        evidence.update(resolved_class=resolved, basis=basis, confirmation_pending=pending)
        if pending and original is not None and subtype in FOREIGN_CLASSES and original != subtype:
            evidence["source_conflict"] = True
        return resolved, evidence


def extend_classes(classes):
    existing = {item["name"] for item in classes}
    return classes + [{"name": name, "color": color, "kind": "foreign"} for name, color in zip(FOREIGN_CLASSES, COLORS) if name not in existing]


def recover_record(record, resolver):
    for annotation in record["annotations"]:
        result = resolver.resolve(record["file_name"], annotation)
        if result is None:
            continue
        name, evidence = result
        annotation["class_name"] = name
        annotation["subtype"] = name
        annotation["attributes"] = dict(annotation.get("attributes", {}), subtype=name, class_recovery=evidence)
    return record
