"""Read-only input audit. Test 3/5/7 px clearance using oriented rectangle distances."""
from pathlib import Path
from collections import Counter, defaultdict
import json, csv, hashlib, math, argparse
import numpy as np
import cv2
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
SAVE=D
load=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(name,items):
    with (SAVE/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def geometry(q):
    q=np.array(q)
    edges=np.array([q[1]-q[0],q[3]-q[0]])
    size=np.linalg.norm(edges,axis=1)
    unit=edges/size[:,None]
    assert abs(np.dot(unit[0],unit[1])) < 1.e-4
    return q.mean(0),unit,size*.5
def inside_box(q,shape):
    p,v,s=geometry(q)
    q=np.array(q)
    x0,y0=np.maximum(0,np.floor(q.min(0)-1)).astype(int)
    x1,y1=np.minimum(shape[::-1],np.ceil(q.max(0)+2)).astype(int)
    coords=np.mgrid[x0:x1,y0:y1].reshape(2,-1).T
    return coords[(np.abs((coords-p)@v.T)<=s+.001).all(1)]
def distance(test,obs):
    p,v,s=geometry(test)
    # Finite rectangle: zero inside, Euclidean distance outside.
    if np.linalg.norm(obs.mean(0)-p)>np.linalg.norm(s)+np.abs(obs-obs.mean(0)).max()*1.42+12:return float('inf')
    x,y=(obs-p).T
    u=np.maximum(0,np.abs(x*v[0,0]+y*v[0,1])-s[0])
    w=np.maximum(0,np.abs(x*v[1,0]+y*v[1,1])-s[1])
    return math.sqrt(np.min(u*u+w*w))
def evaluate(exact=False):
    global SAVE
    data=(D/'geometry/exact') if exact else D
    if exact:
        SAVE=D/'checks_exact'
        SAVE.mkdir(exist_ok=True)
    frames=load(D/'selection.json');result=load(data/'results.json' if exact else D/'geometry/results.json')
    detail=[];effects=[];inventory=[];critical=[];changes=[];pairs=[];review=[]
    for f in frames:
        short=f['short'];base=data/'samples'/short
        assert sha(ROOT/f['asset'])==f['sha256']
        e=result[short];refs=load(base/'instances.json')
        assert [r['ann_id'] for r in refs]==f['keys']
        assert len(refs)==f['n']+1 and len(e['candidates'])==50
        ids={a['ann_id']:a['id'] for a in refs}
        mats={};maskpts={};bits={}
        for row in refs:
            m=cv2.imdecode(np.frombuffer((base/row['mask_file']).read_bytes(),np.uint8),0)
            assert m.shape==(f['height'],f['width']) and np.count_nonzero(m)==row['mask_area']
            assert np.array_equal(m,cv2.fillPoly(np.zeros_like(m),[np.int32(row['polygon'])],255))
            k=row['ann_id'];P=cv2.findNonZero(m).reshape(-1,2)
            B=inside_box(row['fit_poly'],m.shape)
            obs=np.zeros_like(m);obs[B[:,1],B[:,0]]=1
            assert np.all(obs[P[:,1],P[:,0]])
            mats[k]={'A':B,'D':P}
            bits[k]=m>0
            rec=dict(short=short,id=ids[k],ann_id=k,kind=row['kind'],label=row['class_name'],area_px=len(P),fit_area_px=len(B),
               extra_px=len(B)-len(P),extra_fraction=1-len(P)/len(B),prior_iou=row['box_iou'],quality=row['quality'],
               raw_mask_area=row['raw_mask_area'],flags='|'.join(row['flags']),reviewed=False)
            inventory.append(rec)
            if rec['flags']:review.append(rec)
        for i,k in enumerate(f['keys']):
            for k1 in f['keys'][:i]:
                common=int(np.count_nonzero(bits[k]&bits[k1]))
                if common:
                    pairs.append(dict(short=short,id=ids[k],other=ids[k1],common_pixels=common,
                                        fraction=common/min(len(mats[k]['D']),len(mats[k1]['D']))))
        pool=e['candidates'];coals=e['ids1']
        quality={tag:[a['id'] for a in pool if a[tag]['status']=='Q'] for tag in ('gold','proxy')}
        p0=e['plans']['Gold'];pa=e['plans']['A'];pd=e['plans']['D']
        def count(set0,set1):return len(set(set1)-set(set0))
        effects.append(dict(short=short,n_coal=f['n'],gold_n1=len(p0['first']),A_n1=len(pa['first']),D_n1=len(pd['first']),
            A_n2=len(pa['second']),D_n2=len(pd['second']),gold_Q_any=len(quality['gold']),proxy_Q_any=len(quality['proxy']),
            A_idx=pa['index'],D_idx=pd['index'],gold_A=pa['gold']['status'],gold_D=pd['gold']['status'],proxy_A=pa['proxy']['status'],proxy_D=pd['proxy']['status'],
            proxy_contacts='|'.join(ids[a] for a in pd['proxy']['hit_ids'])))
        for n in (1,2):
            for c in pool:
                key='free'+str(n)
                if not c['plans']['A'][key] and c['plans']['D'][key]:
                    old=c['plans']['A']['blocked'+str(n)]
                    critical.append(dict(short=short,stage=n,candidate=c['id'],affected_coal='|'.join(ids[k] for k in old),
                        removed_blocker_long_px='|'.join(str(round(e['sizes'][k],2)) for k in old),
                        gold=c['gold']['status'],proxy=c['proxy']['status'],gold_contacts='|'.join(ids[k] for k in c['gold']['hit_ids']),
                        proxy_contacts='|'.join(ids[k] for k in c['proxy']['hit_ids'])))
        choices={}
        for arm in ('A','D'):
            ds=[]
            for c in pool:
                di={}
                for k in coals:
                    pts=mats[k][arm]
                    # Skip well-separated AABBs to accelerate pure pixel-distance validation.
                    a=np.asarray(c['outer'])
                    if (a.max(0)+8 < pts.min(0)).any() or (a.min(0)-8 > pts.max(0)).any():continue
                    di[k]=distance(a,pts)
                ds.append(di)
            for margin in (3,5,7):
                p1=[];p2=[]
                for c,di in zip(pool,ds):
                    prior=c['plans'][arm]
                    b1={k for k in coals if di.get(k,1000)<margin-1e-8}
                    b2=set(e['ids2'])&b1
                    if margin==5:
                        assert b1==set(prior['blocked1']) and b2==set(prior['blocked2']),(short,arm,c['id'])
                    if prior['support']:
                        if not b1:p1.append(c['id'])
                        if not b2:p2.append(c['id'])
                chosen=(p1 or p2 or [None])[0]
                status=lambda tag:pool[chosen][tag]['status'] if chosen is not None else 'R'
                if margin==5:assert chosen==e['plans'][arm]['index']
                choices[arm,margin]=p1
                detail.append(dict(short=short,margin=margin,arm=arm,first=len(p1),second=len(p2),idx=chosen,
                                 gold=status('gold'),proxy=status('proxy'),candidates='|'.join(map(str,p1))))
        aa=set(choices['D',5])-set(choices['A',5])
        changes.append(dict(short=short,gain5=len(aa),still_open_at_7=len(aa.intersection(choices['D',7]))))
    assert len(frames)==8 and len(inventory)==116
    table('mask_inventory.csv',inventory);table('review_flags.csv',review)
    table('overlap_pairs.csv',pairs);table('target_effects.csv',effects)
    table('added_candidates.csv',critical);table('margin_test.csv',detail);table('margin_robustness.csv',changes)
    summary={}
    for kind in ['foreign','material']:
        subset=[x for x in inventory if x['kind']==kind]
        summary[kind]=dict(n=len(subset),flagged=sum(bool(v['flags']) for v in subset),pixels=sum(v['area_px'] for v in subset),
           box_pixels=sum(v['fit_area_px'] for v in subset),median_extra=float(np.median([v['extra_fraction'] for v in subset])))
    for m in [3,5,7]:
        for arm in ['A','D']:
            blk=[t for t in detail if t['arm']==arm and t['margin']==m]
            summary[arm+str(m)]=dict(first=sum(t['first'] for t in blk),second=sum(t['second'] for t in blk),
                gold=Counter(t['gold'] for t in blk),proxy=Counter(t['proxy'] for t in blk))
    summary['retained_at_7']=sum(t['still_open_at_7'] for t in changes)
    summary['gold_Q_any']=sum(bool(t['gold_Q_any']) for t in effects)
    summary['proxy_Q_any']=sum(bool(t['proxy_Q_any']) for t in effects)
    summary['source_verified']=all(sha(ROOT/f)==h for f,h in load(D/'source_lock.json').items())
    assert summary['source_verified']
    print(summary,flush=True)
    (SAVE/'audit_effects.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--exact',action='store_true')
    evaluate(parser.parse_args().exact)
