"""Fixed-pose val-only rod experiment. Use the existing yolo26obb interpreter with -B."""
import argparse
import ast
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
WORK = EXP.parents[2]
ROOT = WORK / "new_vision_model"
PAPER = ROOT / "paper_prep/1"
GOLD = ROOT / "manifests/benchmark_v3/gold/chs_v3_val.json"
ARCHIVE = PAPER / "v20/validation_targets.csv"
SCORER = PAPER / "v20/analysis/paired_replay.py"
SELECTION = EXP / "selection.json"
ARMS = ("Gold","A","B","C","D")
STATUS = "QBHCUR"
PAIRS = (("A","B"),("A","C"),("A","D"),("B","D"),("C","D"),("Gold","A"),("Gold","D"))

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write_table(path, rows):
    with path.open("x", encoding="utf-8-sig",newline="") as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

def write_json(path, obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))

def verify(paths):
    pins={r["source"]:r["sha256"] for r in csv_rows(PAPER/"v21/planner/planner_sources.csv")}
    actual={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    for name,h in actual.items():
        if pins[name]!=h:
            raise ValueError(f"Archived planner or input changed: {name}")
    return actual

if not __debug__:
    raise RuntimeError("Use normal Python with assertions enabled")
sources=verify([SCORER,GOLD,ARCHIVE,PAPER/"audit.py",PAPER.parent/"2026-12-10/scripts/recheck_roi.py",
                ROOT/"src/chs_new_model/simulation/claw_simulator.py",ROOT/"src/chs_new_model/core/geometry.py",
                ROOT/"src/chs_new_model/core/capsule_roi.py"])
sys.dont_write_bytecode=True
sys.path.insert(0,str(PAPER))
import audit as j
assert j.sim.fix_legacy_bugs and j.sim.num_candidates==50 and j.sim.safe_margin_px==5
cv2.setNumThreads(1)

def get_referee():
    # As in v22/seed0_analysis/fixed_replay.py, avoid importing the test registry or output writers.
    node,=[n for n in ast.parse(SCORER.read_text(encoding="utf-8-sig")).body
           if isinstance(n,ast.FunctionDef) and n.name=="geometry_score"]
    env={"j":j,"np":np,"cv2":cv2}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(SCORER),"exec"),env)
    return env["geometry_score"]

geometry_score=get_referee()

def as_poly(ann):
    return np.asarray(ann["poly"],dtype=float).reshape(4,2)

def status(unknown,hit_ids,aligned,big_ids):
    big=any(k in big_ids for k in hit_ids)
    state="U" if unknown else ("B" if big else "H") if hit_ids else "Q" if aligned else "C"
    return dict(status=state,hit_ids=hit_ids,aligned=bool(aligned),unknown=unknown,big=big)

def released(candidates,arm):
    first=[c["id"] for c in candidates if c["plans"][arm]["free1"]]
    second=[c["id"] for c in candidates if c["plans"][arm]["free2"]]
    allowed=[c["id"] for c in candidates if c["plans"][arm]["support"]]
    assert set(first)<=set(second)<=set(allowed)
    stage=1 if first else 2 if second else 0
    index=(first or second or [None])[0]
    reason="first" if first else "fallback" if second else "blocked" if allowed else "no_support"
    r=dict(first=first,second=second,supported=allowed,stage=stage,index=index,reason=reason)
    for tag in ("gold","proxy"):
        if index is None:
            r[tag]=dict(status="R",hit_ids=[],aligned=None,big=False,unknown=[])
        elif tag in candidates[index]:
            r[tag]=candidates[index][tag]
    return r

def plan(support,blocks,ids1,ids2):
    b1=[k for k in blocks if k in ids1]
    b2=[k for k in blocks if k in ids2]
    return dict(support=bool(support),free1=bool(support and not b1),free2=bool(support and not b2),
                blocked1=b1,blocked2=b2)

def original_case(frame,history):
    ids=frame["keys"]
    entries={o["ann_id"]:o for o in frame["annotations"]}
    rod=entries[ids[0]]
    assert rod["kind"]=="foreign" and rod["class_name"]=="rockbolt" and not rod["ignore"]
    gt=as_poly(rod)
    mode,rects=j.candidates(gt,"rockbolt")
    assert mode=="slide" and len(rects)==50
    cap=j.sim.capsule_calc.compute_capsule(j.poly_to_obb(gt),"rockbolt",frame["width"],frame["height"])
    assert cap.to_dict()==frame["cap"]
    coal=[o for o in frame["annotations"] if o["kind"]=="material" and not o["ignore"]
          and j.poly_intersects_capsules_numpy(as_poly(o),[cap])]
    assert {a["ann_id"] for a in coal}==set(ids[1:]) and len(ids)==len(coal)+1
    truth=[SimpleNamespace(ann_id=o["ann_id"],poly=as_poly(o)) for o in coal]
    sizes=np.array([j.poly_edge_lengths(t.poly)[0] for t in truth])
    include=np.rint(sizes)>=29
    ids1={t.ann_id for t,yes in zip(truth,include) if yes}
    ids2={t.ann_id for t,yes in zip(truth,sizes>120) if yes}
    blocks=j.conflicts(rects,[t.poly for t in truth])
    out=[]
    for i,rect in enumerate(rects):
        left,right,cavity=j.bands(rect,20,True)
        ctr=rect.mean(0)
        _,raw,off,ignore,hits,big=geometry_score(frame,cap,truth,sizes,rect)
        unknown=[]
        if not j.points_in_capsules_numpy(np.vstack((left,right)),[cap]).all():unknown.append("capsule")
        if off:unknown.append("frame")
        if ignore:unknown.append("ignore")
        target=cv2.convexHull(gt.astype("f"))
        margin=cv2.pointPolygonTest(target,tuple(ctr.tolist()),True)
        overlap=sum(max(0.,cv2.intersectConvexConvex(target,band.astype("f"))[0]) for band in (left,right))
        gold=status(unknown,hits.split("|") if hits else [],margin>=0 and overlap<=1e-5,ids2)
        assert raw=={"Q":"C","B":"H"}.get(gold["status"],gold["status"]) and gold["big"]==bool(big)
        obs=[t.ann_id for t,yes in zip(truth,blocks[i]) if yes]
        out.append(dict(id=i,cx=float(ctr[0]),cy=float(ctr[1]),outer=rect.tolist(),left=left.tolist(),
                        right=right.tolist(),cavity=cavity.tolist(),gold=gold,
                        plans={"Gold":plan(True,obs,ids1,ids2)}))
    g= released(out,"Gold")
    assert (g["stage"],len(g["first"]))==(frame["gold_stage"],frame["gold_free"])
    old={"reject":"R","unknown":"U","clear":"C","overlap":"H"}
    assert len(history)==9
    for row in history:
        keep=np.rint(sizes)>=int(row["T"])
        stage,k=j.select("slide",blocks,sizes>120,keep)
        assert (stage,k,int((~blocks[:,keep].any(1)).sum()))==(
            int(row["stage"]),int(row["idx"]) if row["idx"] else None,int(row["free"]))
        if k is not None:
            assert np.allclose(rects[k],json.loads(row["rect"]),atol=1e-6,rtol=0)
            state=out[k]["gold"]["status"]
            assert old[row["strict"]]=={"Q":"C","B":"H"}.get(state,state)
        else:
            assert old[row["strict"]]=="R"
        if row["T"]=="29":assert (g["stage"],g["index"])==(stage,k)
    return dict(short=frame["short"],target=frame["target"],cap=cap.to_dict(),tier=cap.tier,
                opening_mm=cap.span_mm-38,candidates=out,
                sizes={t.ann_id:float(s) for t,s in zip(truth,sizes)},ids1=sorted(ids1),ids2=sorted(ids2))

def locked_frames():
    old=read(SELECTION)
    archived={f["sample_id"]:f for f in read(GOLD)}
    rows=csv_rows(ARCHIVE)
    result={}
    for f in old:
        target=f["target"]
        assert f["short"] not in result
        assert f["sample_id"]==target.split("::")[0]
        assert all(f[k]==v for k,v in archived[f["sample_id"]].items())
        assert sha(WORK/f["asset"])==f["sha256"]
        case=original_case(f,[t for t in rows if t["target"]==target])
        g=released(case["candidates"],"Gold")
        print(f["short"],g["stage"],g["index"],len(g["first"]),len(g["second"]),g["gold"]["status"])
        result[f["short"]]=(f,case)
    assert len(result)>0
    return result


@dataclass
class Patch:
    x:int
    y:int
    values:np.ndarray

    def contains(self,x,y):
        i,j=int(np.floor(x+.5))-self.x,int(np.floor(y+.5))-self.y
        return 0<=j<self.values.shape[0] and 0<=i<self.values.shape[1] and bool(self.values[j,i])

    def count(self,other):
        x0=max(self.x,other.x); y0=max(self.y,other.y)
        x1=min(self.x+self.values.shape[1],other.x+other.values.shape[1])
        y1=min(self.y+self.values.shape[0],other.y+other.values.shape[0])
        if x1<=x0 or y1<=y0:return 0
        m=self.values[y0-self.y:y1-self.y,x0-self.x:x1-self.x]
        n=other.values[y0-other.y:y1-other.y,x0-other.x:x1-other.x]
        return int(np.count_nonzero(m&n))

def quad_pixels(p,shape,buffer=0.,*,enclose=False):
    """Pixel-centre sampling of a convex quadrilateral. Distance is measured to finite edges."""
    q=np.asarray(p,float).reshape(4,2)
    h,w=shape
    x0,y0=np.maximum(0,np.floor(q.min(0)-buffer-1)).astype(int)
    x1,y1=np.minimum([w,h],np.ceil(q.max(0)+buffer+2)).astype(int)
    if x1<=x0 or y1<=y0:return Patch(x0,y0,np.zeros((0,0),bool))
    yy,xx=np.ogrid[y0:y1,x0:x1]
    inside=np.ones((y1-y0,x1-x0),bool)
    near=np.zeros_like(inside)
    sign=np.sign(cv2.contourArea(q.astype("f"),oriented=True))
    assert sign!=0
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        x,y=xx-a[0],yy-a[1]
        u,v=b-a
        d2=u*u+v*v
        assert d2>0
        cross=sign*(u*y-v*x)
        inside&=(cross>=-1.e-3*math.sqrt(d2)) if enclose else (cross>1.e-10*math.sqrt(d2))
        if buffer>0:
            t=(x*u+y*v)/d2
            np.clip(t,0.,1.,out=t)
            near|=(x-t*u)**2+(y-t*v)**2 < buffer**2-1.e-10
    return Patch(x0,y0,inside|near)

def binary_mask(row,frame,reviewed):
    h,w=frame['height'],frame['width']
    if reviewed:
        polygon=np.asarray(row['polygon'],float)
        assert polygon.ndim==2 and len(polygon)>=3 and polygon.shape[1]==2 and np.isfinite(polygon).all()
        mask=np.zeros((h,w),np.uint8)
        cv2.fillPoly(mask,[np.rint(polygon).astype('int32')],1)
    else:
        source=(EXP/'samples'/frame['short']).resolve()
        path=(source/row['mask_file']).resolve()
        assert path.is_relative_to(source)
        mask=cv2.imdecode(np.frombuffer(path.read_bytes(),dtype='uint8'),cv2.IMREAD_GRAYSCALE)
        assert mask is not None and mask.shape==(h,w)
    pts=cv2.findNonZero(mask)
    if pts is None:raise ValueError('Empty instance '+row['ann_id'])
    x,y,ww,hh=cv2.boundingRect(pts)
    foreground=Patch(x,y,mask[y:y+hh,x:x+ww]!=0)
    fit=cv2.boxPoints(cv2.minAreaRect(pts)).astype(float)
    if not reviewed:
        # Require consistency with the full-resolution stored mask, independent of polygon simplification.
        provided=np.asarray(row["fit_poly"],float).reshape(4,2)
        tol=np.linalg.norm(fit[:,None]-provided[None,:],axis=2).min(1).max()
        if tol>.02:raise ValueError(f"Mismatch in OBB corner coordinates {tol} px for {row['ann_id']}")
    fitted=quad_pixels(fit,mask.shape,enclose=True)
    if foreground.count(fitted)!=np.count_nonzero(foreground.values):
        raise ValueError('Mask exceeds fitted OBB '+row['ann_id'])
    return dict(mask=foreground,obb=fitted,fit=fit)

def qualify(c,side,ref):
    aligned=side["rod_ok"]
    return status(c["gold"]["unknown"],side["hit_ids"],aligned,ref)

def collisions(outer,left,right,instances,labels,target,cxy,variant):
    rod=instances[target][variant]
    centre=rod.contains(*cxy)
    rod_contact=bool(left.count(rod) or right.count(rod))
    blocked=[];hit_ids=[]
    for key in labels:
        shape=instances[key][variant]
        if outer.count(shape):blocked.append(key)
        if left.count(shape) or right.count(shape):hit_ids.append(key)
    return dict(rod_ok=bool(centre and not rod_contact),on_target=centre,
                rod_contact=rod_contact,blocked=blocked,hit_ids=hit_ids)

def evaluate(frame,data,rows,reviewed=False):
    labels=list(data['sizes'])
    target=frame['keys'][0]
    id1,id2=set(data["ids1"]),set(data["ids2"])
    ann={o['ann_id']:o for o in frame['annotations']}
    assert len(rows)==len({r['ann_id'] for r in rows}) and {r['ann_id'] for r in rows}==set(frame['keys'])
    shapes={}
    for r in rows:
        key=r["ann_id"]
        assert r["kind"]==ann[key]["kind"]
        if not reviewed:
            assert np.allclose(r['source_poly'],ann[key]['poly'],atol=1e-4,rtol=0)
        shapes[key]=binary_mask(r,frame,reviewed)
    data['flags']={r['ann_id']:r.get('flags',[]) for r in rows if r.get('flags')}
    data['mode']='reviewed_poly' if reviewed else 'sam3_draft'
    shape=(frame['height'],frame['width'])
    rects=[np.array(c["outer"]) for c in data["candidates"]]
    continuous=j.conflicts(rects,[shapes[k]["fit"] for k in labels])
    fitted_rod=cv2.convexHull(shapes[target]['fit'].astype('f'))
    for c in data["candidates"]:
        outer=quad_pixels(c['outer'],shape,5.)
        left=quad_pixels(c['left'],shape);right=quad_pixels(c['right'],shape)
        xy=(c["cx"],c["cy"])
        mask,box=[collisions(outer,left,right,shapes,labels,target,xy,t) for t in ("mask","obb")]
        assert set(mask["blocked"])<=set(box["blocked"]) and set(mask['hit_ids'])<=set(box['hit_ids'])
        c['proxy']=qualify(c,mask,id2)
        c['target_support']={t:{k:record[k] for k in ('on_target','rod_contact','rod_ok')}
                             for t,record in [('obb',box),('mask',mask)]}
        for arm,rod,coal in [('A',box,box),('B',mask,box),('C',box,mask),('D',mask,mask)]:
            c["plans"][arm]=plan(rod["rod_ok"],coal["blocked"],id1,id2)
        for bef,aft in [('A','C'),('B','D')]:
            for k in ('free1','free2'):
                assert not c['plans'][bef][k] or c['plans'][aft][k]
        touch=sum(max(0.,cv2.intersectConvexConvex(fitted_rod,np.array(c[band],'f'))[0]) for band in ('left','right'))
        support=(cv2.pointPolygonTest(fitted_rod,xy,False)>=0 and touch<=1e-5)
        blocked=[k for k,m in zip(labels,continuous[c['id']]) if m]
        c['plans']['continuous_A']=plan(support,blocked,id1,id2)
    data["plans"]={k:released(data["candidates"],k) for k in (*ARMS,'continuous_A')}
    data['sensitivity']=data['plans'].pop('continuous_A')
    for c in data['candidates']:
        c['sensitivity']=c['plans'].pop('continuous_A')
    return data


def extract_case(case,arm):
    plan=case["plans"][arm]
    valid=plan['index'] is not None
    cand=case["candidates"]
    row=dict(short=case["short"],target=case['target'],arm=arm,n=len(cand),n_coal=len(case["sizes"]),
             flagged=len(case["flags"]),supports=len(plan["supported"]),first=len(plan['first']),
             second=len(plan['second']),stage=plan['stage'],index=plan["index"],reason=plan['reason'])
    for tier in (1,2):
        row[f"obstacles_only_{tier}"]=sum(not c["plans"][arm][f"blocked{tier}"] for c in cand)
    for ref in ("gold","proxy"):
        r=plan[ref]
        row[ref]=r["status"]
        row[ref+"_contacts"]="|".join(r["hit_ids"])
        row[ref+"_big"]=int(valid and r["big"])
        row[ref+"_unknown"]="|".join(r['unknown'])
        for stage in ("first","second"):
            row[ref+"_Q_"+stage]=sum(cand[j0][ref]["status"]=="Q" for j0 in plan[stage])
    if valid:
        c=cand[plan['index']]
        row.update(cx=c['cx'],cy=c['cy'])
    return row

def compare(case,before,after):
    a,b=case['plans'][before],case['plans'][after]
    cand=case['candidates']
    i,k=a['index'],b['index']
    both=i is not None and k is not None
    row=dict(short=case["short"],pair=before+"-"+after,idx_before=i,idx_after=k,
             stage_before=a["stage"],stage_after=b["stage"],
             stage_switch=int(both and a['stage']!=b['stage']),
             moved=int(both and i!=k),
             new_release=int(i is None and k is not None),new_reject=int(i is not None and k is None))
    if both:row["shift_px"]=math.hypot(cand[k]["cx"]-cand[i]["cx"],cand[k]["cy"]-cand[i]["cy"])
    for ref in ("gold","proxy"):
        x,y=a[ref]["status"],b[ref]["status"]
        row[ref+"_states"]=x+y
        row[ref+"_Q_gain"]=int(x!="Q" and y=="Q")
        row[ref+"_Q_loss"]=int(x=="Q" and y!="Q")
    for stage in ("first","second"):
        gains=set(b[stage])-set(a[stage]); losses=set(a[stage])-set(b[stage])
        row[stage+"_gain"]=len(gains)
        row[stage+"_loss"]=len(losses)
        for ref in ("gold","proxy"):
            for flag,subset in [('gain',gains),('loss',losses)]:
                row[stage+"_"+ref+"_"+flag+"_Q"]=sum(cand[i][ref]['status']=='Q' for i in subset)
    return row

def summarize(results,outdir):
    details=[extract_case(c,k) for c in results.values() for k in ARMS]
    effects=[compare(c,p,q) for c in results.values() for p,q in PAIRS]
    totals=[];deltas=[];discrete=[]
    for arm in ARMS:
        block=[r for r in details if r["arm"]==arm]
        sums=dict(arm=arm,n_rod=len(block),n_candidates=sum(r['n'] for r in block),
                  first_release=sum(r['stage']==1 for r in block),second_release=sum(r['stage']==2 for r in block))
        for k in ('supports','first','second','obstacles_only_1','obstacles_only_2',
                  'gold_Q_first','proxy_Q_first','gold_Q_second','proxy_Q_second'):
            sums[k]=sum(t[k] for t in block)
        for ref in ("gold","proxy"):
            states=Counter(r[ref] for r in block)
            assert set(states)<=set(STATUS) and sum(states.values())==len(results)
            sums.update({ref+"_"+k:states[k] for k in STATUS})
        totals.append(sums)
    for before,after in PAIRS:
        tag=before+"-"+after
        block=[r for r in effects if r["pair"]==tag]
        sums=dict(pair=tag,n_rod=len(block))
        for k in block[0]:
            if k in ("short","pair","idx_before","idx_after","stage_before","stage_after","shift_px") or k.endswith("_states"):continue
            sums[k]=sum(t[k] for t in block)
        for ref in ("gold","proxy"):
            sums[ref+"_Q_net"]=sums[ref+"_Q_gain"]-sums[ref+"_Q_loss"]
        deltas.append(sums)
    for c in results.values():
        a,r=c['plans']['A'],c['sensitivity']
        discrete.append(dict(short=c['short'],raster_first=len(a['first']),continuous_first=len(r['first']),
                             first_disagree=len(set(a['first'])^set(r['first'])),raster_second=len(a['second']),
                             continuous_second=len(r['second']),second_disagree=len(set(a['second'])^set(r['second'])),
                             raster_index=a['index'],continuous_index=r['index'],raster_stage=a['stage'],
                             continuous_stage=r['stage'],raster_proxy=a['proxy']['status'],continuous_proxy=r['proxy']['status']))
    write_table(outdir/'per_target.csv',details)
    write_table(outdir/'summary.csv',totals)
    write_table(outdir/'transitions.csv',effects)
    write_table(outdir/'paired.csv',deltas)
    write_table(outdir/'raster_check.csv',discrete)
    write_json(outdir/'results.json',results)
    for r in totals:print(r)
    print('A to D',deltas[2])

def check_review(frame,rows):
    if not rows:return "no_reviewed_annotations"
    expected={a['ann_id']:a for a in frame['annotations'] if a['ann_id'] in frame['keys']}
    ids={r['ann_id'] for r in rows}
    conflicts=[]
    if len(ids)!=len(rows):conflicts.append("duplicate_identity")
    if ids-set(expected):conflicts.append("added")
    if set(expected)-ids:conflicts.append("deleted")
    for r in rows:
        ann=expected.get(r['ann_id'])
        if ann and (ann['kind']!=r["kind"] or ann['class_name']!=r["class_name"]):
            conflicts.append("kind_or_class_changed")
        if r.get("ignore") or 'ignored' in r.get("flags",[]):conflicts.append("ignored")
    return "|".join(sorted(set(conflicts)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviewed",type=Path,help="platform/exports/<stamp>/reviewed.json")
    p.add_argument("--check-original",action="store_true")
    args=p.parse_args()
    frames=locked_frames()
    if args.check_original:return
    old_inputs={str(SELECTION.relative_to(WORK)):sha(SELECTION)}
    selected=read(args.reviewed) if args.reviewed else None
    if selected is not None:
        assert isinstance(selected,dict) and set(selected)<=frames.keys()
        if not selected:raise SystemExit("No capsule-ready human reviews. Draft results left unchanged.")
        old_inputs["reviewed.json"]=sha(args.reviewed)
        dest=HERE/"reviewed"/args.reviewed.resolve().parent.name
        dest.mkdir(parents=True,exist_ok=False)
    else:
        dest=HERE
    for name in ("results.json","per_target.csv","summary.csv","transitions.csv","paired.csv","raster_check.csv","audit.json"):
        if (dest/name).exists():raise FileExistsError(f"Refusing to replace existing results: {dest/name}")
    results={};exclusions={}
    for short,(frame,data) in frames.items():
        if selected is not None:
            if short not in selected:
                exclusions[short]="pending_review";continue
            rows=selected[short]
            reason=check_review(frame,rows)
            if reason:
                exclusions[short]=reason;continue
        else:
            path=EXP/"samples"/short/"instances.json"
            rows=read(path)
            old_inputs[str(path.relative_to(WORK))]=sha(path)
            for r in rows:
                if r.get("ignore"):raise ValueError(f"Ignored source {short} {r['ann_id']}")
                png=(path.parent/r["mask_file"]).resolve()
                old_inputs[str(png.relative_to(WORK))]=sha(png)
        results[short]=evaluate(frame,data,rows,selected is not None)
    if results:summarize(results,dest)
    audit=dict(script_sha256=sha(Path(__file__)),mode="reviewed" if args.reviewed else "sam3_draft",n_eligible=len(results),
               exclusions=exclusions,n_original_decisions_checked=len(frames)*9,n_candidates=len(results)*50,
               accepted=list(results),fixed_planner_sha256=sources,inputs_sha256=old_inputs)
    write_json(dest/'audit.json',audit)
    print('Result',dest,'Eligible',len(results),'Excluded',exclusions)
    if not results:raise SystemExit("No paired frames. See audit.json for exclusions.")

if __name__=="__main__":
    main()
