"""Plan a class-only migration; production writes require explicit --apply PLAN."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from class_recovery import ClassRecovery, FOREIGN_CLASSES, COLORS, extend_classes, recover_record

TARGETS = ("b1189_local", "t724_test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_fingerprint(connection):
    result = hashlib.sha256()
    for table in ("image_items", "annotation_revisions"):
        order = "id" if table == "image_items" else "image_id,version"
        for row in connection.execute(f"SELECT * FROM {table} ORDER BY {order}"):
            value=dict(row)
            if table=='image_items':value.pop('version')
            result.update(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())
    for row in connection.execute("SELECT * FROM annotations ORDER BY id"):
        value = dict(row)
        value.pop("class_id")
        attrs = json.loads(value.pop("attributes"))
        attrs.pop("subtype", None)
        attrs.pop("class_recovery", None)
        value["attributes"] = attrs
        result.update(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())
    return result.hexdigest()


def plan(workspace, archives, output):
    resolver = ClassRecovery(archives)
    database = workspace / "label/.local/labels.db"
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    root = workspace / "dataset"
    catalog_path = root / "manifests/catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    result = {"schema_version": 1, "production_modified": False, "protected_db_fingerprint": protected_fingerprint(connection), "files": [], "updates": [], "image_versions":{}, "datasets": {}}
    source_xmls = {}
    for spec in catalog["datasets"]:
        if spec["id"] not in TARGETS:
            continue
        dataset_id = spec["id"]
        manifest = root / spec["manifest"]
        records = [recover_record(json.loads(line), resolver) for line in manifest.read_text(encoding="utf-8").splitlines()]
        staged = output / (dataset_id + ".jsonl")
        staged.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records), encoding="utf-8")
        result["files"].append({"target": str(manifest), "staged": str(staged), "before_sha256": digest(manifest), "after_sha256": digest(staged)})
        spec["classes"] = extend_classes(spec["classes"])
        image_names = {r["id"]: r["file_name"] for r in connection.execute("SELECT id,file_name FROM image_items WHERE dataset_id=?", (dataset_id,))}
        counts, bases, pending = Counter(), Counter(), 0
        skipped_specific = 0
        for annotation in connection.execute("SELECT a.*,c.name AS class_name FROM annotations a JOIN class_labels c ON c.id=a.class_id WHERE a.dataset_id=? AND a.kind='foreign' ORDER BY a.id", (dataset_id,)):
            current = dict(annotation)
            current["attributes"] = json.loads(current["attributes"])
            resolution = resolver.resolve(image_names[annotation["image_id"]], current)
            if resolution is None:
                counts[current["class_name"]] += 1
                skipped_specific += current["class_name"] != "foreign"
                continue
            name, evidence = resolution
            attributes = dict(current["attributes"], subtype=name, class_recovery=evidence)
            result["updates"].append({"id": current["id"], "dataset_id": dataset_id, "previous_class_id": current["class_id"], "previous_attributes": current["attributes"], "class_name": name, "attributes": attributes})
            result['image_versions'][current['image_id']]=connection.execute('SELECT version FROM image_items WHERE id=?',(current['image_id'],)).fetchone()[0]
            counts[name] += 1
            bases[evidence["basis"]] += 1
            pending += evidence["confirmation_pending"]
            if evidence.get("source_xml"):
                source_xmls[evidence["source_xml"]] = evidence["source_xml_sha256"]
        result["datasets"][dataset_id] = {"foreign_class_counts": dict(counts), "resolution_bases": dict(bases), "confirmation_pending": pending, "already_specific_annotations_preserved": skipped_specific}
    staged_catalog = output / "catalog.json"
    staged_catalog.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result["files"].append({"target": str(catalog_path), "staged": str(staged_catalog), "before_sha256": digest(catalog_path), "after_sha256": digest(staged_catalog)})
    for file in result['files']:
        staged=Path(file['staged'])
        if staged.suffix=='.jsonl':
            rows=[json.loads(line) for line in staged.read_text(encoding='utf-8').splitlines()]
            for row in rows:
                if row['id'] in result['image_versions']:row['version']=result['image_versions'][row['id']]+1
            staged.write_text(''.join(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n' for row in rows),encoding='utf-8')
            file['after_sha256']=digest(staged)
    result["source_xmls"] = [{"path": str(archives / name), "relative": name, "sha256": checksum} for name, checksum in source_xmls.items()]
    plan_path = output / "plan.json"
    plan_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    connection.close()
    print(json.dumps({"dry_run": True, "plan": str(plan_path), "database_annotation_updates": len(result["updates"]), "datasets": result["datasets"]}, ensure_ascii=False, indent=2))


def apply(workspace, path):
    proposal = json.loads(path.read_text(encoding="utf-8"))
    database = workspace / "label/.local/labels.db"
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    if all(digest(Path(file['target']))==file['after_sha256'] for file in proposal['files']):
        already=True
        for update in proposal['updates']:
            current=connection.execute('SELECT c.name,a.attributes FROM annotations a JOIN class_labels c ON c.id=a.class_id WHERE a.id=?',(update['id'],)).fetchone()
            already=already and current is not None and current['name']==update['class_name'] and json.loads(current['attributes'])==update['attributes']
        for image_id,version in proposal['image_versions'].items():
            current=connection.execute('SELECT version FROM image_items WHERE id=?',(image_id,)).fetchone()
            already=already and current is not None and current['version']==version+1
        if already:
            print(json.dumps({'already_applied':True,'additional_writes':0,'plan':str(path)}))
            connection.close()
            return
    if protected_fingerprint(connection) != proposal["protected_db_fingerprint"]:
        raise ValueError("Database protected contents changed since dry run; regenerate plan")
    for file in proposal["files"]:
        if digest(Path(file["target"])) != file["before_sha256"] or digest(Path(file["staged"])) != file["after_sha256"]:
            raise ValueError("Manifest changed since dry run; regenerate plan")
    for source in proposal["source_xmls"]:
        if digest(Path(source["path"])) != source["sha256"]:
            raise ValueError("Original XML evidence changed since dry run")
    backup_path = path.parent / "before.db"
    backup=sqlite3.connect(backup_path)
    connection.backup(backup)
    backup.close()
    backups = {file["target"]: Path(file["target"]).read_bytes() for file in proposal["files"]}
    try:
        with connection:
            for dataset in TARGETS:
                existing = {r["name"]: r["id"] for r in connection.execute("SELECT id,name FROM class_labels WHERE dataset_id=?", (dataset,))}
                next_index = connection.execute("SELECT coalesce(max(class_index),-1)+1 FROM class_labels WHERE dataset_id=?", (dataset,)).fetchone()[0]
                for name, color in zip(FOREIGN_CLASSES, COLORS):
                    if name not in existing:
                        class_id = dataset + ":specific:" + name
                        connection.execute("INSERT INTO class_labels(id,dataset_id,class_index,name,color,created_at,updated_at) VALUES(?,?,?,?,?,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)", (class_id, dataset, next_index, name, color))
                        existing[name] = class_id
                        next_index += 1
                for update in proposal["updates"]:
                    if update["dataset_id"] != dataset:
                        continue
                    current = connection.execute("SELECT class_id,attributes FROM annotations WHERE id=?", (update["id"],)).fetchone()
                    if current["class_id"] != update["previous_class_id"] or json.loads(current["attributes"]) != update["previous_attributes"]:
                        raise ValueError("Annotation manually changed since dry run: " + update["id"])
                    connection.execute("UPDATE annotations SET class_id=?,attributes=? WHERE id=?", (existing[update["class_name"]], json.dumps(update["attributes"], ensure_ascii=False), update["id"]))
                connection.execute("UPDATE datasets SET class_count=(SELECT count(*) FROM class_labels WHERE dataset_id=?) WHERE id=?", (dataset, dataset))
            for image_id,version in proposal['image_versions'].items():
                cursor=connection.execute('UPDATE image_items SET version=version+1 WHERE id=? AND version=?',(image_id,version))
                if cursor.rowcount!=1:raise ValueError('Image version changed since dry run: '+image_id)
            if protected_fingerprint(connection) != proposal["protected_db_fingerprint"]:
                raise ValueError("Migration modified protected geometry/review/split/version contents")
            for file in proposal["files"]:
                shutil.copyfile(file["staged"], file["target"])
    except Exception:
        for target, content in backups.items():
            Path(target).write_bytes(content)
        raise
    for source in proposal["source_xmls"]:
        destination = workspace / "dataset/sources/class_recovery_xml" / source["relative"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source["path"], destination)
    result = {"applied": True, "plan": str(path), "datasets": proposal["datasets"], "annotation_updates": len(proposal["updates"]), "geometry_reviews_splits_preserved": True, "stale_draft_guard_versions_incremented_once":{image_id:{'old':version,'new':version+1} for image_id,version in proposal['image_versions'].items()}, "backup": str(backup_path)}
    (workspace / "dataset/reports/specific_class_migration.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    connection.close()
    print(json.dumps({key:value for key,value in result.items() if key!='stale_draft_guard_versions_incremented_once'} | {'image_versions_incremented':len(proposal['image_versions'])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--archives", type=Path, default=Path(Path.home() / "Desktop/new_dataset"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--apply", type=Path)
    args = parser.parse_args()
    if args.apply:
        apply(args.workspace.resolve(), args.apply.resolve())
    else:
        plan(args.workspace.resolve(), args.archives.resolve(), (args.output or args.workspace / "label/.local/specific_class_migration").resolve())
