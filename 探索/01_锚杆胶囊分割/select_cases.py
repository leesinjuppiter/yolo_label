"""Select small fixed validation strata before any SAM3 outputs are inspected."""
from pathlib import Path
import sqlite3, csv, json, hashlib, sys
from collections import Counter
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P=ROOT/"new_vision_model/paper_prep/1"
sys.path.insert(0,str(P/"v22/code/src"))
from chs_new_model.core.geometry import poly_to_obb,poly_edge_lengths
from chs_new_model.core.capsule_roi import ClawCapsuleCalculator

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def select():
    db=ROOT/"label/.local/labels.db"
    assert not Path(str(db)+"-wal").exists()
    con=sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)
    con.row_factory=sqlite3.Row
    images={s['id']:s for s in con.execute("SELECT * FROM image_items WHERE dataset_id='chs_v3_val'")}
    gold=ROOT/'new_vision_model/manifests/benchmark_v3/gold/chs_v3_val.json'
    targets=P/'v20/validation_targets.csv'
    archive={a['frame']:a for a in csv.DictReader(targets.open(encoding='utf-8-sig')) if a['T']=='29' and a['category']=='rockbolt'}
    calc=ClawCapsuleCalculator()
    pool=[]
    for im in json.loads(gold.read_text(encoding="utf-8-sig")):
        fid=im['sample_id']
        if fid not in archive or not im['roi_reviewed'] or im['status']!='capsule_ready':continue
        if im['roi_review_basis']!='claw_capsule_v2':continue
        if any(a['ignore'] or a['kind']=='ignore' for a in im['annotations']):continue
        rods=[a for a in im['annotations'] if a['kind']=='foreign']
        if len(rods)!=1 or rods[0]['class_name']!='rockbolt': continue
        cap=calc.compute_capsule(poly_to_obb(rods[0]['poly']),'rockbolt',im['width'],im['height'])
        if cap.mode!='slide': continue
        # Conservative complete neighbourhood. Reject a capsule whose unrounded enclosing rectangle crosses an edge.
        angle=np.radians(cap.angle)
        a,b=abs(np.cos(angle)),abs(np.sin(angle))
        wr=(cap.width-2*cap.r)/2
        hr=(cap.height-2*cap.r)/2
        dx=a*wr+b*hr+cap.r
        dy=b*wr+a*hr+cap.r
        if not(dx<cap.cx<im['width']-dx and dy<cap.cy<im['height']-dy):continue
        mat=[q for q in im['annotations'] if q['kind']=='material' and cap.intersects_poly(np.array(q['poly'],float))]
        n=len(mat)
        if n<1:continue
        if any(np.min(q['poly'])<=0 or np.max(np.array(q['poly'])[:,0])>=im['width']-1 or
               np.max(np.array(q['poly'])[:,1])>=im['height']-1 for q in mat):continue
        row=images[fid]
        assert row['source_checksum']==im['sha256'] and row['status']=='capsule_ready'
        img=ROOT/'dataset/images'/Path(row['storage_name']).name
        assert img.is_file()
        raw=archive[fid]
        im.update(short=fid.rsplit(':',1)[1],asset=img.relative_to(ROOT).as_posix(),target=raw['target'],
               event=json.loads(row['review']).get('event_id',fid),cap=cap.to_dict(),n=n,
               n_large=sum(poly_edge_lengths(q['poly'])[0]>120 for q in mat),
               gold_stage=int(raw['stage']),gold_free=int(raw['free']),
               stratum=1+int(n>6)+int(n>12)+int(n>19),
               keys=[rods[0]['ann_id']]+[q['ann_id'] for q in mat],
               order=hashlib.sha256(('rod-pilot-v1/'+fid).encode()).hexdigest())
        pool.append(im)
    pool.sort(key=lambda s:s['order'])
    print('pool',len(pool),'strata/stages',Counter((s['stratum'],s['gold_stage']) for s in pool))
    print([(s['short'],s['n'],s['capture_group'],s['gold_stage'],s['gold_free']) for s in pool[:30]])
    return pool,con,db,gold,targets

if __name__=="__main__":
    pool,con,db,gold,targets=select()
    used=Counter()
    picked=[]
    schedule=[(1,1),(1,2),(2,1),(2,0),(3,1),(3,2),(4,2),(4,0)]
    for st,stage in schedule:
        options=[s for s in pool if s['stratum']==st and s['gold_stage']==stage and s['event'] not in [p['event'] for p in picked]]
        a=min(options,key=lambda s:(used[s['capture_group']],s['order']))
        assert sha(ROOT/a['asset'])==a['sha256']
        ids={q[0] for q in con.execute('select id from annotations where image_id=?',(a['sample_id'],))}
        assert ids=={q['ann_id'] for q in a['annotations']}
        picked.append(a);used[a['capture_group']]+=1
    con.close()
    print('selected',[(s['short'],s['n'],s['capture_group'],s['gold_stage'],s['gold_free']) for s in picked])
    header=['short','target','event','capture_group','stratum','n','n_large','gold_free','gold_stage','order','sha256']
    with (HERE/'sampling_pool.csv').open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['selected']+header,extrasaction='ignore')
        wr.writeheader()
        wr.writerows(dict(s,selected=int(s in picked)) for s in pool)
    reference=[db,gold,targets,ROOT/'label/frontend/src/App.tsx',P/'field_rod_20261216/astra_sam3/run_sam3_points.py',
        ROOT/'label/scripts/build_chs_v3_datasets.py',P/'audit.py',P/'v22/code/src/chs_new_model/core/capsule_roi.py']
    (HERE/'source_lock.json').write_text(json.dumps({f.relative_to(ROOT).as_posix():sha(f) for f in reference},indent=2),encoding='utf8')
    with (HERE/'selection.json').open('x',encoding='utf8') as f:json.dump(picked,f,ensure_ascii=False,indent=1)
