"""Build a standalone exploration viewer from frozen geometry results and local images."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
WORKSPACE = HERE.parents[3]
PLANS = ("Gold", "A", "B", "C", "D")


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def contours(mask, width, height):
    raster = cv2.imdecode(np.frombuffer(mask.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    require(raster is not None and raster.shape == (height, width), f"Invalid mask {mask}")
    rings = cv2.findContours((raster > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    return [ring.reshape(-1, 2).tolist() for ring in rings if len(ring) >= 3]


def scene(frame, result, exact=False):
    key = frame["short"]
    require(key == result["short"] and frame["target"] == result["target"], key)
    require(result["mode"] == "sam3_draft", "Refusing to combine reviewed polygons with unreviewed masks")
    require(exact == (result.get("mask_source")=="exterior_no_simplification"), "Wrong mask source")
    w, h = frame["width"], frame["height"]
    asset = (WORKSPACE / frame["asset"]).resolve()
    require(asset.is_relative_to(WORKSPACE), asset)
    data = asset.read_bytes()
    require(hashlib.sha256(data).hexdigest() == frame["sha256"], f"Source image mismatch {key}")
    size = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE).shape
    require(size == (h, w), f"Source geometry mismatch {key}")
    sample = (EXP / "geometry" / "exact" if exact else EXP) / "samples" / key
    instances = read(sample / "instances.json")
    ids = [a["ann_id"] for a in instances]
    require(len(set(ids)) == len(ids) and set(frame["keys"]) == set(ids), key)
    require(sum(a["kind"] == "foreign" for a in instances) == 1, key)
    objects = []
    n = 0
    for a in instances:
        rod = a["kind"] == "foreign"
        if not rod:
            n += 1
        f = (sample / a["mask_file"]).resolve()
        require(f.is_relative_to(sample), f)
        rings = contours(f, w, h)
        objects.append(dict(id=a["ann_id"], k="rod" if rod else "coal",
                            label="杆" if rod else str(n), original=a["source_poly"],
                            obb=a["fit_poly"], rings=rings, poly=a["polygon"],
                            flags=a.get("flags") or [], score=a.get("quality")))
    candidates = sorted(result["candidates"], key=lambda c: c["id"])
    require([c["id"] for c in candidates] == list(range(50)), f"Missing candidate in {key}")
    for k in PLANS:
        p = result["plans"][k]
        cp = [c["plans"][k] for c in candidates]
        for i, field in ((1,"first"), (2,"second")):
            valid = [j for j, row in enumerate(cp) if row[f"free{i}"]]
            require(valid == sorted(p[field]), f"{key} {k} {field}")
            for row in cp:
                unknown = set(row[f"blocked{i}"]) - set(ids)
                require(not unknown, f"{key} {k} unknown blockers {unknown}")
        if p["stage"]:
            require(p["index"] in p["first" if p["stage"] == 1 else "second"], f"{key} {k} choice")
        else:
            require(p["index"] is None, f"{key} rejected plan with candidate")
    return dict(key=key, width=w, height=h, sha=frame["sha256"], shift=frame["capture_group"],
                filename=frame["file_name"], target=frame["target"], items=objects, count=n,
                img="data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"),
                cap=result["cap"], opening=result["opening_mm"], tier=result["tier"], sizes=result["sizes"],
                plans=result["plans"], candidates=candidates,
                ignores=[a["poly"] for a in frame["annotations"] if a.get("ignore") or a["kind"]=="ignore"])


def sensitivity(content):
    path = EXP / "geometry" / "raw_token_check.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    index = {(x["short"],x["shape"],x["arm"]): x for x in records}
    require(len(index) == len(records), "Duplicated mask comparisons")
    sizes = {}
    for representation in ("draft_polygon","raw_token"):
        chosen = {}
        for arm in ("A","D"):
            subset = []
            for item in content:
                row = index[item["key"], representation, arm]
                if representation == "draft_polygon":
                    plan = item["plans"][arm]
                    require(int(row["first"]) == len(plan["first"]) and int(row["second"]) == len(plan["second"])
                            and plan["gold"]["status"] == row["gold"] and plan["proxy"]["status"] == row["own_mask"],
                            f"Stale mask comparison {item['key']} {arm}")
                subset.append(row)
            chosen[arm] = dict(first=sum(int(x["first"]) for x in subset),second=sum(int(x["second"]) for x in subset),
                               gold=sum(x["gold"]=="Q" for x in subset),mask=sum(x["own_mask"]=="Q" for x in subset))
        sizes[representation]=chosen
    def pair(shape, field):
        return "→".join(str(sizes[shape][arm][field]) for arm in ("A","D"))
    qualifies = {item[key] for group in sizes.values() for item in group.values() for key in ("gold","mask")}
    require(len(qualifies)==1, "Qualification counts changed; revise the sensitivity statement")
    return (f"A→D 可编辑多边形草稿一级 {pair('draft_polygon','first')}，二级 {pair('draft_polygon','second')}。"
            f"未简化原始掩膜一级 {pair('raw_token','first')}，二级 {pair('raw_token','second')}。"
            f"两种处理下合格均为 {next(iter(qualifies))}/{len(content)}。")


def exact_note(content):
    with (EXP / "geometry" / "component_check.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = {(x["short"],x["arm"]):x for x in csv.DictReader(f) if x["shape"]=="exterior"}
    with (EXP / "geometry" / "raw_token_check.csv").open(encoding="utf-8-sig",newline="") as f:
        draft = {(x["short"],x["arm"]):x for x in csv.DictReader(f) if x["shape"]=="draft_polygon"}
    require(len(rows)==len(content)*4==len(draft), "Raw check not complete")
    for item in content:
        for arm in "ABCD":
            result = item["plans"][arm]
            check = rows[item["key"],arm]
            require((result["stage"], result["index"], result["gold"]["status"], result["proxy"]["status"]) ==
                    (int(check["stage"]), int(check["index"]) if check["index"] else None,
                     check["gold"],check["own_mask"]), f"Mismatch {item['key']} {arm}")
            for phase in ("first","second"):
                require(len(result[phase])==int(check[phase]) and
                        result[phase]==[int(x) for x in check[phase+"_ids"].split("|") if x], phase)
    def pair(entries, field):
        return "→".join(str(sum(int(x[field]) for x in entries.values() if x["arm"]==a)) for a in "AD")
    q={sum(x[k]=="Q" for x in tab.values() if x["arm"]==a)
       for a in "AD" for k in ("gold","own_mask") for tab in (rows,draft)}
    require(len(q)==1, "Update sensitivity claims for changed qualifications")
    return (f"A→D 未简化主轮廓一级 {pair(rows,'first')}，二级 {pair(rows,'second')}。"
            f"可编辑多边形草稿一级 {pair(draft,'first')}，二级 {pair(draft,'second')}。"
            f"两种处理下合格均为 {next(iter(q))}/{len(content)}。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=EXP / "geometry" / "results.json")
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    parser.add_argument("--preview", action="store_true", help="QA subset; cannot replace the normal index")
    parser.add_argument("--exact",action="store_true", help="Build the unsimplified component page separately")
    args = parser.parse_args()
    if args.exact:
        require(not args.preview, "Use complete results for exact summaries")
        args.results=EXP / "geometry" / "exact" / "results.json"
        args.out=HERE / "exact.html"
    frames = read(EXP / "selection.json")
    results = read(args.results)
    if args.preview:
        require(args.out.resolve() != HERE / "index.html", "Preview needs a separate output")
        frames=[f for f in frames if f["short"] in results]
    require(frames and len(results) == len(frames), "Expected exactly one result for each selected image")
    content = [scene(f, results[f["short"]],args.exact) for f in frames]
    template = (HERE / "viewer.template.html").read_text(encoding="utf-8")
    require(template.count("__CASES__") == 1, "Missing data location")
    payload = json.dumps(content, ensure_ascii=False, separators=(",",":"), allow_nan=False)
    html = template.replace("__CASES__", payload.replace("<",chr(92)+"u003c"))
    if args.exact:
        html=html.replace('data-mask="draft"','data-mask="exact"')
        html=html.replace("SAM3 可编辑多边形草稿 · 待人工复核","SAM3 未简化主轮廓 · 待复核")
        html=html.replace("可编辑多边形草稿栅格化后的掩膜","SAM3 保留提示主连通域、填充外轮廓后的未简化掩膜")
        html=html.replace("__SENSITIVITY__",exact_note(content))
        html=html.replace("一级可选</th><th>新增 / 失去","一级可选</th><th>二级可选</th><th>二级新增 / 失去")
    else:
        html = html.replace("__SENSITIVITY__", sensitivity(content) if not args.preview else "局部预览，不统计全组差异。")
    require(args.out.resolve().is_relative_to(HERE) and args.out.suffix == ".html"
            and args.out.name != "viewer.template.html", "Output must be a viewer/*.html derivative")
    pending = args.out.with_suffix(".html.tmp")
    pending.write_text(html,encoding="utf-8")
    pending.replace(args.out)
    print(f"{args.out}: {len(content)} rods, {sum(s['count'] for s in content)} particles, "
          f"{len(content) * 50} candidate pairs, {args.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
