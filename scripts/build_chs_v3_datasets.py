"""Build the clean-slate `chs_v3` 5-partition datasets inside `label/.local/labels.db`
and export zero-leakage `new_model/runs/benchmark_v3/` manifests.

Strictly follows the Codex + Reviewer clean-slate blueprint:
  - Always creates an online SQLite backup of `labels.db` first; NEVER modifies any legacy dataset.
  - 5 new independent `claw_capsule_v2` datasets:
      1. `chs_v3_train`            (13 historical shifts, 2,741 frames)
      2. `chs_v3_val`              ( 6 historical shifts, 1,000 frames)
      3. `chs_v3_test_id`          ( 6 historical shifts, 1,170 frames)
      4. `chs_v3_test_oot_running` (04-21 shift3 220 + 04-29 shift3 77 = 297 frames)
      5. `chs_v3_stream_0420`      (04-20 shift1 = 861 frames, active-learning pool)
  - Losslessly migrates verified `capsule_ready` / `negative` annotations by SHA-256 from
    existing fine-reviewed datasets (`b1189_local`, `t724_test`, `field_0429_test`,
    `review_train_aux_stick_3`, `review_val_aux_neg_312`).
  - For unreviewed historical positives (`d4911_raw`), carries over ONLY foreign OBBs
    (stripping coarse whole-image coal boxes) and sets `status="pending_roi"`.
  - For new `04-21` / `04-29` running frames not yet reviewed, imports 100% blind
    (`status="pending_foreign"`, 0 prelabels, `blind_mode=True`).
  - Computes deterministic `<5s` burst `event_id` clusters per `capture_group` and saves
    them into `ImageItem.review["event_id"]` and exported CSVs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import uuid

LABEL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = LABEL_ROOT.parent
sys.path.insert(0, str(LABEL_ROOT / "backend"))

from sqlalchemy import select

from app.core.database import Database
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem

DB_PATH = LABEL_ROOT / ".local" / "labels.db"
ASSET_IMAGES_DIR = WORKSPACE_ROOT / "dataset" / "images"
RUN_FIELD_DIR = WORKSPACE_ROOT / "new_field_1158_dataset"
STAGE0_FULL = WORKSPACE_ROOT / "new_model" / "runs" / "field_stage0" / "full"
HEALTH_JSON = STAGE0_FULL / "image_health_summary.json"
OUT_V3_DIR = WORKSPACE_ROOT / "new_model" / "runs" / "benchmark_v3"
REFERENCE_DATASET = "b1189_local"

V3_HIST_SHIFTS = {
    "chs_v3_train": {
        "name": "CHS-v3 训练集（13 班次，2,741 张）",
        "split": "train",
        "blind": False,
        "shifts": {
            "20250522", "20250526", "20250527", "20250531", "20250603",
            "20250618", "20250621", "20250630", "20250712", "20250720",
            "20250722", "20250726", "20250730",
        },
    },
    "chs_v3_val": {
        "name": "CHS-v3 验证集（6 班次，1,000 张）",
        "split": "val",
        "blind": False,
        "shifts": {"20250529", "20250610", "20250704", "20250713", "20250728", "20250729"},
    },
    "chs_v3_test_id": {
        "name": "CHS-v3 同期盲测集 Test-ID（6 班次，1,170 张）",
        "split": "test",
        "blind": True,
        "shifts": {"20250523", "20250528", "20250614", "20250702", "20250711", "20250727"},
    },
}

FINE_SOURCE_PRIORITY = [
    "field_0429_test",
    "t724_test",
    "b1189_local",
    "review_train_aux_stick_3",
    "review_val_aux_neg_312",
]

TS_RE = re.compile(r"^(\d{8})_(\d{6})(\d{3})_")


def parse_timestamp_sec(file_name: str) -> float | None:
    m = TS_RE.match(file_name)
    if not m:
        return None
    d_str, t_str, ms_str = m.groups()
    dt = datetime.strptime(f"{d_str}{t_str}", "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return dt.timestamp() + int(ms_str) / 1000.0


def assign_event_clusters(items: list[dict], gap_sec: float = 5.0) -> None:
    """Assign deterministic `event_id` per capture_group grouping frames with consecutive gap < gap_sec."""
    by_g: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_g[it["capture_group"]].append(it)
    for g, grows in sorted(by_g.items()):
        grows.sort(key=lambda x: x["file_name"])
        cluster_idx = 0
        prev_ts: float | None = None
        for r in grows:
            ts = r.get("timestamp")
            if prev_ts is None or ts is None or (ts - prev_ts) >= gap_sec:
                cluster_idx += 1
            r["event_id"] = f"{g}:ev{cluster_idx:04d}"
            prev_ts = ts


def backup_sqlite(db_path: Path, prefix: str = "before-chs-v3-build") -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    backup = db_path.parent / f"{prefix}-{stamp}.db"
    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(backup))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return backup


def load_source_annotations(raw_conn: sqlite3.Connection, dataset_id: str) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    imgs = raw_conn.execute(
        "SELECT id, file_name, storage_name, width, height, status, source_group_id, source_checksum, review FROM image_items WHERE dataset_id=?",
        (dataset_id,),
    ).fetchall()
    anns = raw_conn.execute(
        """
        SELECT a.image_id, c.name, a.kind, a.type, a.obb, a.polygon, a.source, a.instance_id, a.occluded, a."ignore", a.attributes
        FROM annotations a JOIN class_labels c ON a.class_id = c.id
        WHERE a.dataset_id=?
        """,
        (dataset_id,),
    ).fetchall()
    anns_by_img: dict[str, list[dict]] = defaultdict(list)
    for row in anns:
        anns_by_img[row[0]].append(
            {
                "class_name": row[1],
                "kind": row[2],
                "type": row[3],
                "obb": json.loads(row[4]) if isinstance(row[4], str) else row[4],
                "polygon": json.loads(row[5]) if isinstance(row[5], str) else row[5],
                "source": row[6] or "manual",
                "instance_id": row[7] or "",
                "occluded": bool(row[8]),
                "ignore": bool(row[9]),
                "attributes": json.loads(row[10]) if isinstance(row[10], str) else (row[10] or {}),
            }
        )
    by_sha: dict[str, dict] = {}
    for iid, fn, sname, w, h, st, cg, sha, rev_raw in imgs:
        rev = json.loads(rev_raw) if isinstance(rev_raw, str) else (rev_raw or {})
        by_sha[sha] = {
            "source_dataset": dataset_id,
            "source_image_id": iid,
            "file_name": fn,
            "storage_name": sname,
            "width": w,
            "height": h,
            "status": st,
            "capture_group": cg or "",
            "sha256": sha,
            "review": rev,
        }
    return by_sha, anns_by_img


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    assert DB_PATH.is_file(), f"Missing DB: {DB_PATH}"
    ASSET_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_V3_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Online SQLite backup first
    backup_path = backup_sqlite(DB_PATH)
    print(f"[Backup] {backup_path}")

    raw_conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    # Collect verified fine annotations by SHA-256 (highest priority first)
    fine_by_sha: dict[str, tuple[dict, list[dict]]] = {}
    for ds_id in FINE_SOURCE_PRIORITY:
        img_map, ann_map = load_source_annotations(raw_conn, ds_id)
        for sha, info in img_map.items():
            if sha not in fine_by_sha and info["status"] in ("capsule_ready", "negative"):
                fine_by_sha[sha] = (info, ann_map.get(info["source_image_id"], []))

    # Collect d4911_raw base items + coarse foreign boxes
    d4911_imgs, d4911_anns = load_source_annotations(raw_conn, "d4911_raw")
    raw_conn.close()

    # Load field stage0 health + human-curated new_field_1158_dataset
    health = json.loads(HEALTH_JSON.read_text(encoding="utf-8"))
    health_by_fn = {it["file_name"]: it for it in health["items"]}
    running_fns = sorted(
        p.name for p in RUN_FIELD_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    assert len(running_fns) == 1158

    # Assemble all 5 v3 datasets
    v3_specs: dict[str, dict] = {}
    for ds_id, cfg in V3_HIST_SHIFTS.items():
        items: list[dict] = []
        for sha, info in d4911_imgs.items():
            if info["capture_group"] not in cfg["shifts"]:
                continue
            ts = parse_timestamp_sec(info["file_name"])
            if sha in fine_by_sha:
                finfo, fanns = fine_by_sha[sha]
                items.append(
                    {
                        "file_name": info["file_name"],
                        "sha256": sha,
                        "src_img_path": ASSET_IMAGES_DIR / f"{sha}.jpg",
                        "width": info["width"],
                        "height": info["height"],
                        "capture_group": info["capture_group"],
                        "timestamp": ts,
                        "status": finfo["status"],
                        "anns": fanns,
                        "migration_source": f"reused:{finfo['source_dataset']}",
                        "blind_mode": False,
                    }
                )
            else:
                coarse_f = [
                    a for a in d4911_anns.get(info["source_image_id"], [])
                    if a["kind"] != "material" and a["class_name"] not in ("coal", "surrounding_material", "material")
                ]
                items.append(
                    {
                        "file_name": info["file_name"],
                        "sha256": sha,
                        "src_img_path": ASSET_IMAGES_DIR / f"{sha}.jpg",
                        "width": info["width"],
                        "height": info["height"],
                        "capture_group": info["capture_group"],
                        "timestamp": ts,
                        "status": "pending_roi" if coarse_f else "pending_foreign",
                        "anns": coarse_f,
                        "migration_source": "d4911_raw_foreign_only" if coarse_f else "d4911_raw_neg_candidate",
                        "blind_mode": cfg["blind"] and not coarse_f,
                    }
                )
        assign_event_clusters(items)
        v3_specs[ds_id] = {**cfg, "items": items}

    # Field datasets: chs_v3_stream_0420 (861) and chs_v3_test_oot_running (297 = 220 + 77)
    stream_items: list[dict] = []
    oot_items: list[dict] = []
    for fn in running_fns:
        it = health_by_fn[fn]
        cg = it["capture_group"]
        sha = it["sha256"]
        src_p = STAGE0_FULL / it["image_path"]
        assert src_p.is_file(), f"Missing rectified image: {src_p}"
        ts = float(it["timestamp_ms"]) / 1000.0
        base = {
            "file_name": fn,
            "sha256": sha,
            "src_img_path": src_p,
            "width": int(it["width"]),
            "height": int(it["height"]),
            "capture_group": cg,
            "timestamp": ts,
        }
        if cg == "20260420_shift1_1838_0638":
            stream_items.append(
                {**base, "status": "pending_foreign", "anns": [], "migration_source": "field_running_unlabeled", "blind_mode": False}
            )
        elif cg in ("20260421_shift3_1428_2355", "20260429_shift3_2258_2358"):
            if sha in fine_by_sha:
                finfo, fanns = fine_by_sha[sha]
                oot_items.append(
                    {**base, "status": finfo["status"], "anns": fanns, "migration_source": f"reused:{finfo['source_dataset']}", "blind_mode": False}
                )
            else:
                oot_items.append(
                    {**base, "status": "pending_foreign", "anns": [], "migration_source": "field_running_blind", "blind_mode": True}
                )
        else:
            raise ValueError(f"Unexpected running capture_group: {cg}")

    assign_event_clusters(stream_items)
    assign_event_clusters(oot_items)
    v3_specs["chs_v3_stream_0420"] = {
        "name": "CHS-v3 主动学习流 CHS-Stream（04-20 运转，861 张）",
        "split": "train",
        "blind": False,
        "items": stream_items,
    }
    v3_specs["chs_v3_test_oot_running"] = {
        "name": "CHS-v3 跨年运转盲测集 Test-OOT-Running（04-21+04-29，297 张）",
        "split": "test",
        "blind": True,
        "items": oot_items,
    }

    # 2. Strict zero-leakage check across all 5 partitions before touching DB
    part_shas = {k: {x["sha256"] for x in v["items"]} for k, v in v3_specs.items()}
    part_cgs = {k: {x["capture_group"] for x in v["items"]} for k, v in v3_specs.items()}
    keys = list(v3_specs.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            assert len(part_shas[a] & part_shas[b]) == 0, f"SHA overlap {a} vs {b}"
            assert len(part_cgs[a] & part_cgs[b]) == 0, f"Shift overlap {a} vs {b}"

    # 3. Write all 5 datasets into labels.db
    db = Database(f"sqlite:///{DB_PATH.as_posix()}")
    gen = db.sessions()
    session = next(gen)
    summary: dict = {"created_at": datetime.now(timezone.utc).isoformat(), "strict_zero_leakage": True, "datasets": {}}
    try:
        ref_classes = list(
            session.scalars(
                select(ClassLabel).where(ClassLabel.dataset_id == REFERENCE_DATASET).order_by(ClassLabel.class_index)
            )
        )
        assert ref_classes

        for ds_id, spec in v3_specs.items():
            if session.get(Dataset, ds_id) is not None:
                raise RuntimeError(f"Dataset '{ds_id}' already exists! Aborting.")
            items = spec["items"]
            ds = Dataset(
                id=ds_id,
                name=spec["name"],
                description=f"CHS-v3 全新零包袱分区（{len(items)} 张），按班次严格隔离并绑定 event_id 事件簇。",
                protocol="claw_capsule_v2",
                task_type="obb",
                image_count=len(items),
                class_count=len(ref_classes),
            )
            session.add(ds)
            session.flush()
            cls_by_name: dict[str, ClassLabel] = {}
            for rc in ref_classes:
                cl = ClassLabel(
                    id=f"{ds_id}:cls:{rc.class_index}",
                    dataset_id=ds_id,
                    class_index=rc.class_index,
                    name=rc.name,
                    color=rc.color,
                    default_kind=rc.default_kind,
                )
                session.add(cl)
                cls_by_name[rc.name] = cl
            session.flush()

            copied_assets = 0
            ann_total = 0
            csv_rows: list[dict] = []
            for idx, item in enumerate(items, start=1):
                sha = item["sha256"]
                dst_img = ASSET_IMAGES_DIR / f"{sha}.jpg"
                if not dst_img.exists():
                    shutil.copy2(item["src_img_path"], dst_img)
                    copied_assets += 1

                st = item["status"]
                is_neg = st == "negative"
                is_cap = st == "capsule_ready"
                img_id = f"{ds_id}:{idx:04d}"
                session.add(
                    ImageItem(
                        id=img_id,
                        dataset_id=ds_id,
                        file_name=item["file_name"],
                        storage_name=f"@asset/{sha}.jpg",
                        width=item["width"],
                        height=item["height"],
                        split=spec["split"],
                        status=st,
                        version=0,
                        source_type="image",
                        source_file=item["file_name"],
                        source_group_id=item["capture_group"],
                        source_checksum=sha,
                        timestamp=item["timestamp"],
                        review={
                            "foreign_reviewed": is_neg or is_cap or st == "pending_roi",
                            "negative": is_neg,
                            "roi_reviewed": is_cap,
                            "segmentation_reviewed": False,
                            "unreadable": False,
                            "blind_mode": bool(item["blind_mode"]),
                            "event_id": item["event_id"],
                            "migration_source": item["migration_source"],
                            "annotation_seconds": 0.0,
                            "capture_group": item["capture_group"],
                            "label_state": st,
                            "note": "",
                            "reviewer": "",
                        },
                    )
                )
                session.flush()

                f_cnt = 0
                m_cnt = 0
                f_cls = set()
                for ann in item["anns"]:
                    cname = ann["class_name"]
                    if cname == "coal":
                        cname = "surrounding_material"
                    cl = cls_by_name.get(cname, cls_by_name["foreign"])
                    session.add(
                        Annotation(
                            id=f"ann_{uuid.uuid4().hex}",
                            image_id=img_id,
                            dataset_id=ds_id,
                            class_id=cl.id,
                            type=ann["type"],
                            obb=ann["obb"],
                            polygon=ann["polygon"],
                            source=ann["source"],
                            instance_id=ann["instance_id"],
                            kind=ann["kind"],
                            occluded=ann["occluded"],
                            ignore=ann["ignore"],
                            attributes=ann["attributes"],
                        )
                    )
                    ann_total += 1
                    if ann["kind"] == "material" or cname == "surrounding_material":
                        m_cnt += 1
                    elif not ann["ignore"]:
                        f_cnt += 1
                        f_cls.add(cname)

                csv_rows.append(
                    {
                        "image_id": img_id,
                        "file_name": item["file_name"],
                        "capture_group": item["capture_group"],
                        "event_id": item["event_id"],
                        "sha256": sha,
                        "status": st,
                        "blind_mode": item["blind_mode"],
                        "migration_source": item["migration_source"],
                        "foreign_boxes": f_cnt,
                        "material_boxes": m_cnt,
                        "foreign_classes": ",".join(sorted(f_cls)),
                    }
                )

            write_csv(OUT_V3_DIR / f"{ds_id}.csv", list(csv_rows[0].keys()), csv_rows)
            st_counts = dict(Counter(x["status"] for x in items))
            ev_count = len({x["event_id"] for x in items})
            summary["datasets"][ds_id] = {
                "images": len(items),
                "shifts": len(part_cgs[ds_id]),
                "event_clusters": ev_count,
                "status_counts": st_counts,
                "migrated_annotations": ann_total,
                "copied_assets": copied_assets,
            }
            print(f"[Created] {ds_id:24s} | n={len(items):4d} | events={ev_count:4d} | status={st_counts} | anns={ann_total}")

        session.commit()
        (OUT_V3_DIR / "benchmark_v3_audit_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[Saved] {OUT_V3_DIR / 'benchmark_v3_audit_summary.json'}")
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
