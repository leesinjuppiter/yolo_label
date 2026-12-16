"""Cross-check all raster decisions with bit planes and sensitivity to raw SAM3 tokens."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import cv2

sys.dont_write_bytecode=True
from replay import HERE, EXP, sha, read, locked_frames, status, check_review, write_table, write_json, evaluate

def fitted_pixels(mask):
    (cx,cy),(w,h),theta=cv2.minAreaRect(cv2.findNonZero(mask))
    ang=np.radians(theta)
    u,v=np.cos(ang),np.sin(ang)
    x,y,w0,h0=cv2.boundingRect(cv2.boxPoints(((cx,cy),(w,h),theta)))
    H,W=mask.shape
    y0,x0=max(y-1,0),max(x-1,0)
    yy,xx=np.ogrid[y0:min(y+h0+1,H),x0:min(x+w0+1,W)]
    dx,dy=xx-cx,yy-cy
    box=np.zeros((H,W),bool)
    box[y0:y0+len(dy),x0:x0+dx.shape[1]]=(abs(dx*u+dy*v)<=w/2+.001)&(abs(-dx*v+dy*u)<=h/2+.001)
    assert not np.any((mask>0)&~box)
    return box

def paint(src,m,start):
    src[m!=0]|=np.uint32(1<<start)

def calc_overlaps(images,key,polygon):
    arr=np.asarray(polygon,float)
    h,w=images[0].shape
    pad=7
    x,y,r,b=cv2.boundingRect(arr.astype('f'))
    xx0,yy0=max(0,x-pad),max(0,y-pad)
    yy,xx=np.ogrid[yy0:min(h,y+b+pad),xx0:min(w,x+r+pad)]
    q=arr[0]
    u,v=arr[1]-q,arr[3]-q
    # Independent rectangular-distance formula for the planning envelope,
    # inverse affine coordinates for the anisotropic contact bands.
    tx,ty=xx-q[0],yy-q[1]
    a=np.linalg.inv(np.array([u,v]).T)
    s,t=a[0,0]*tx+a[0,1]*ty,a[1,0]*tx+a[1,1]*ty
    if key=='outer':
        assert np.isclose(u@v,0.,atol=1e-6)
        ds=np.maximum(abs(s-.5)-.5,0.)*np.linalg.norm(u)
        dt=np.maximum(abs(t-.5)-.5,0.)*np.linalg.norm(v)
        active=(ds**2+dt**2)<25-1e-10
    else:
        active=(s>1e-12)&(s<1-1e-12)&(t>1e-12)&(t<1-1e-12)
    return [int(np.bitwise_or.reduce(img[yy0:yy0+active.shape[0],xx0:xx0+active.shape[1]][active],initial=0)) for img in images]

def bits(frame,rows,raw):
    shape=frame['height'],frame['width']
    assert len(rows)<32 and rows[0]["kind"]=="foreign"
    mask=np.zeros(shape,np.uint32)
    boxes=np.zeros_like(mask)
    root=EXP/'samples'/frame["short"]
    with np.load(root/"raw_crops.npz") as tokens:
        for i,r in enumerate(rows):
            if raw:
                l,t,x2,y2=r["source_crop"]
                m=np.zeros(shape,np.uint8)
                m[t:y2,l:x2]=tokens[r["id"]][r["token"]]
                assert int(m.sum())==r["raw_mask_area"]
            else:
                m=cv2.imdecode(np.frombuffer((root/r['mask_file']).read_bytes(),'uint8'),0)
                assert int(np.count_nonzero(m))==r["mask_area"]
            paint(mask,m,i)
            paint(boxes,fitted_pixels(m),i)
    return boxes,mask

def ids(bits_value,rows):
    return {r["ann_id"] for i,r in enumerate(rows) if i and bits_value&(1<<i)}

def check(frame,data,rows,raw):
    grids=bits(frame,rows,raw)
    history={k:dict(first=[],second=[],support=[]) for k in 'ABCD'}
    proxy=[]
    ids1,ids2=set(data["ids1"]),set(data["ids2"])
    for c in data['candidates']:
        i=c["id"]
        edges={k:calc_overlaps(grids,k,c[k]) for k in ('outer','left','right')}
        support=[];blocked=[]
        for m,img in enumerate(grids):
            bits_band=edges['left'][m]|edges['right'][m]
            x,y=int(c['cx']+.5),int(c['cy']+.5)
            on_target=0<=x<frame['width'] and 0<=y<frame['height'] and int(img[y,x])&1
            support.append(bool(on_target and not bits_band&1))
            blocked.append(ids(edges["outer"][m],rows))
            if m==1:
                hits=ids(bits_band,rows)
                ref=status(c["gold"]["unknown"],sorted(hits),support[1],ids2)
                if not raw:
                    assert ref['status']==c['proxy']['status'] and hits==set(c['proxy']['hit_ids'])
                    assert ref['aligned']==c['proxy']['aligned'] and ref['big']==c['proxy']['big']
                proxy.append(ref['status'])
        for arm,r,b in [('A',0,0),('B',1,0),('C',0,1),('D',1,1)]:
            h=history[arm]
            if support[r]:h["support"].append(i)
            if not raw:assert support[r]==c['plans'][arm]['support']
            for st,eligible,key in [(1,ids1,"first"),(2,ids2,"second")]:
                blocked_ids=blocked[b]&eligible
                free=support[r] and not blocked_ids
                if free:h[key].append(i)
                if not raw:
                    p=c["plans"][arm]
                    assert free==p['free'+str(st)] and blocked_ids==set(p['blocked'+str(st)]),(data['short'],i,arm,st)
    result=[]
    for arm,h in history.items():
        if h["first"]:stage,index=1,h["first"][0]
        elif h["second"]:stage,index=2,h["second"][0]
        else:stage,index=0,None
        gold=data["candidates"][index]["gold"]["status"] if stage else "R"
        own=proxy[index] if stage else "R"
        selected=data["plans"][arm]
        if not raw:
            assert (stage,index)==(selected["stage"],selected["index"])
            assert h["first"]==selected['first'] and h["second"]==selected['second']
            assert gold==selected['gold']['status'] and own==selected['proxy']['status']
        result.append(dict(short=data["short"],shape="raw_token" if raw else "draft_polygon",arm=arm,
                           first=len(h['first']),second=len(h['second']),supported=len(h["support"]),
                           stage=stage,index=index,gold=gold,own_mask=own,
                           first_changed="|".join(str(i) for i in sorted(set(h['first'])^set(selected['first']))),
                           second_changed="|".join(str(i) for i in sorted(set(h['second'])^set(selected['second']))),
                           changed_choice=int(index!=selected["index"])))
    return result

def main(save):
    audit=read(HERE/'audit.json')
    original=read(HERE/'results.json')
    assert audit['script_sha256']==sha(HERE/'replay.py')
    for path,digest in audit['inputs_sha256'].items():
        assert sha(EXP.parents[2]/path)==digest,path
    frames=locked_frames()
    assert set(original)==set(frames)
    all_rows=[]
    raw_hashes={}
    for short,(frame,baseline) in frames.items():
        data=original[short]
        path=EXP/'samples'/short/'instances.json'
        rows=read(path)
        raw_hashes[short]=sha(path.with_name("raw_crops.npz"))
        assert not check_review(frame,rows)
        assert check_review(frame,rows[1:])
        assert check_review(frame,[dict(rows[0],ignore=True)]+rows[1:])=="ignored"
        assert check_review(frame,rows+[dict(rows[0],ann_id='new')])=="added"
        # Platform-shaped original polygons must replay like their draft PNGs.
        exported=[dict(ann_id=r["ann_id"],polygon=r["polygon"],kind=r["kind"],class_name=r["class_name"]) for r in rows]
        recalced=evaluate(frame,baseline,exported,True)
        assert data['plans']==recalced['plans']
        assert data['candidates']==recalced['candidates']
        all_rows+=check(frame,data,rows,False)
        all_rows+=check(frame,data,rows,True)
    assert len(all_rows)==len(frames)*8
    report=dict(replay_sha256=audit['script_sha256'],validation_sha256=sha(Path(__file__)),
                verified_candidates=len(frames)*50,verified_arm_stage_choices=len(frames)*50*4*2,
                verified_draft_roundtrip=len(frames),review_export_not_actual_manual=True,
                raw_token_hashes=raw_hashes,changed_raw_choices=sum(r["changed_choice"] for r in all_rows))
    print('PASS',report['verified_candidates'],'candidates',report['verified_arm_stage_choices'],'decisions')
    for arm in 'AD':
        for shape in ('draft_polygon','raw_token'):
            sub=[r for r in all_rows if r['shape']==shape and r['arm']==arm]
            print(arm,shape, 'first',sum(r["first"] for r in sub),'second',sum(r["second"] for r in sub),
                  'changes', [(r["short"],r["index"]) for r in sub if r["changed_choice"]],
                  'gold',[r['gold'] for r in sub],'proxy',[r['own_mask'] for r in sub])
    if save:
        write_table(HERE/'raw_token_check.csv',all_rows)
        write_json(HERE/'verified.json',report)
    else:
        assert read(HERE/'verified.json')==report
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true')
    main(parser.parse_args().save)
